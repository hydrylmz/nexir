# Audio DSP Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the serializable master effect-chain model, real-time processor lifecycle, smoothing/bypass primitives, legacy compatibility processor, and project-format migration used by every audio effect.

**Architecture:** Project state stores ordered immutable configurations with stable slot IDs; prepared chains own mutable DSP state and all preallocated buffers. Version-1 projects and new projects receive an explicit legacy master limiter so existing output does not change.

**Tech Stack:** Rust 2021, serde/serde_json, existing Nexir audio mixer and persistence tests.

**Spec:** `docs/superpowers/specs/2026-09-12-audio-effects-design.md`

## Global Constraints

- Process only planar stereo `f32` at 48,000 Hz; reject other preparation specs.
- Support block lengths `1..=2_048` with equal channel lengths.
- `AudioProcessor::process` may not allocate, resize, lock, log, panic, or perform I/O.
- Sanitize non-finite input before persistent state and flush state below `1e-20`.
- Continuous parameter transitions use 20 ms smoothing; bypass uses a 10 ms equal-power crossfade.
- Preserve disabled-slot latency by latency-aligning dry and wet paths.
- Do not introduce JUCE code or a JUCE dependency.
- The repository is already dirty: stage only files named by the current task; never clean, reset, or include unrelated changes.
- Every commit message ends with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## File map

- `src/audio/effects/config.rs` — persisted effect/slot/chain configuration, defaults, mutation API, and validation.
- `src/audio/effects/processor.rs` — fixed format, error type, processor trait, and finite-sample helpers.
- `src/audio/effects/smoothing.rs` — allocation-free one-pole and finite-length equal-power transitions.
- `src/audio/effects/bypass.rs` — latency-aligned dry path and click-free bypass wrapper.
- `src/audio/effects/chain.rs` — processor factory, serial chain, and legacy soft-limiter adapter.
- `src/audio/effects/mod.rs` — focused public exports.
- `src/audio/mod.rs` — registers the effects module while preserving existing mixer exports.
- `src/project.rs` — owns the master-chain configuration and initializes new projects.
- `src/project_file.rs` — format-v2 serialization and v0/v1 migration.
- `src/tests/project_persistence.rs` — non-default round-trip, migration, idempotence, and future-version tests.
- `ui/src/history.rs` — includes master-chain configuration in undo/redo snapshots.

---

### Task 1: Typed effect configurations and stable chain IDs

**Files:**
- Create: `src/audio/effects/config.rs`
- Create: `src/audio/effects/mod.rs`
- Modify: `src/audio/mod.rs:1-11`

**Interfaces:**
- Consumes: serde derives already used by the engine.
- Produces: `AudioEffectId`, `AudioEffectKind`, five parameter structs, `AudioEffectConfig`, `AudioEffectSlot`, `AudioEffectChainConfig`, and `AudioConfigError` exactly as specified.

- [ ] **Step 1: Write failing configuration tests**

Add `#[cfg(test)] mod tests` to `config.rs` with concrete cases:

```rust
#[test]
fn defaults_validate_and_add_remove_move_preserves_ids() {
    let mut chain = AudioEffectChainConfig::default();
    let compressor = chain.add(AudioEffectKind::Compressor).unwrap();
    let delay = chain.add(AudioEffectKind::Delay).unwrap();
    assert_ne!(compressor, delay);
    chain.move_slot(delay, 0).unwrap();
    chain.remove(compressor).unwrap();
    assert_eq!(chain.slots.iter().map(|s| s.id).collect::<Vec<_>>(), vec![delay]);
    assert_eq!(chain.add(AudioEffectKind::Reverb).unwrap(), AudioEffectId(2));
    chain.validate().unwrap();
}

#[test]
fn duplicate_ids_and_non_finite_parameters_are_rejected() {
    let mut chain = AudioEffectChainConfig::default();
    let id = chain.add(AudioEffectKind::Compressor).unwrap();
    chain.slots.push(chain.slots[0].clone());
    assert!(matches!(chain.validate(), Err(AudioConfigError::DuplicateId(v)) if v == id));
    chain.slots.pop();
    if let AudioEffectConfig::Compressor(config) = &mut chain.slots[0].effect {
        config.threshold_db = f32::NAN;
    }
    assert!(matches!(chain.validate(), Err(AudioConfigError::NonFinite { .. })));
}
```

- [ ] **Step 2: Run the tests and confirm the module is absent**

Run: `cargo test -p nexir --lib audio::effects::config`

Expected: FAIL because `audio::effects`/configuration types do not exist.

- [ ] **Step 3: Implement the exact configuration model**

Implement every type and range in specification sections 3 and 6. `add` uses `next_id`, checked increment, enabled defaults to true, and the requested kind's default config. `move_slot` rejects `new_index >= slots.len()`. `validate` checks duplicate IDs, every finite/ranged parameter, and repairs IDs only in a separate `repair_next_id()` used by loading/migration. Implement:

```rust
impl AudioEffectChainConfig {
    pub fn add(&mut self, kind: AudioEffectKind) -> Result<AudioEffectId, AudioConfigError>;
    pub fn remove(&mut self, id: AudioEffectId) -> Result<(), AudioConfigError>;
    pub fn move_slot(&mut self, id: AudioEffectId, new_index: usize)
        -> Result<(), AudioConfigError>;
    pub fn slot_mut(&mut self, id: AudioEffectId) -> Option<&mut AudioEffectSlot>;
    pub fn validate(&self) -> Result<(), AudioConfigError>;
    pub fn repair_next_id(&mut self) -> Result<(), AudioConfigError>;
    pub fn legacy_default_master() -> Self;
}
```

Register `pub mod effects;` in `src/audio/mod.rs`; `effects/mod.rs` initially exports only `config`.

- [ ] **Step 4: Run focused configuration tests**

Run: `cargo test -p nexir --lib audio::effects::config`

Expected: PASS, including all defaults, minimum/maximum values, duplicate IDs, overflow, missing IDs, and non-finite values.

- [ ] **Step 5: Commit only the task files**

```bash
git add src/audio/effects/config.rs src/audio/effects/mod.rs src/audio/mod.rs
git commit -m "feat(audio): add typed effect chain configuration

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 2: Processor format and smoothing primitives

**Files:**
- Create: `src/audio/effects/processor.rs`
- Create: `src/audio/effects/smoothing.rs`
- Modify: `src/audio/effects/mod.rs`

**Interfaces:**
- Consumes: `AudioEffectConfig` from Task 1.
- Produces: `ProcessSpec`, `AudioProcessError`, `AudioProcessor`, `sanitize_sample`, `OnePoleSmoother`, and `EqualPowerTransition`.

- [ ] **Step 1: Write failing lifecycle and transition tests**

```rust
#[test]
fn process_spec_accepts_only_the_fixed_internal_format() {
    assert!(ProcessSpec::internal().validate().is_ok());
    assert!(ProcessSpec { sample_rate: 44_100, ..ProcessSpec::internal() }.validate().is_err());
    assert!(ProcessSpec { channels: 1, ..ProcessSpec::internal() }.validate().is_err());
    assert!(ProcessSpec { max_block_frames: 2_049, ..ProcessSpec::internal() }.validate().is_err());
}

#[test]
fn equal_power_transition_has_exact_duration_and_endpoints() {
    let mut x = EqualPowerTransition::new(480);
    x.start(false, true);
    assert_eq!(x.next(), (1.0, 0.0));
    for _ in 1..480 { x.next(); }
    assert_eq!(x.next(), (0.0, 1.0));
}

#[test]
fn sanitize_sample_blocks_non_finite_state_poisoning() {
    assert_eq!(sanitize_sample(f32::NAN), 0.0);
    assert_eq!(sanitize_sample(f32::INFINITY), 0.0);
    assert_eq!(sanitize_sample(0.25), 0.25);
}
```

- [ ] **Step 2: Run and observe unresolved types**

Run: `cargo test -p nexir --lib audio::effects::processor && cargo test -p nexir --lib audio::effects::smoothing`

Expected: FAIL because processor and smoothing modules do not exist.

- [ ] **Step 3: Implement lifecycle and transitions without heap work in sample methods**

Use the exact trait from specification section 4. `OnePoleSmoother::set_target(value, milliseconds, sample_rate)` precomputes its coefficient; `next()` performs only arithmetic. `EqualPowerTransition` stores start/end state, current frame, total frames, and computes cosine/sine gains with exact endpoint branches. Tests also cover reset and partition independence.

- [ ] **Step 4: Run focused tests**

Run: `cargo test -p nexir --lib audio::effects::processor && cargo test -p nexir --lib audio::effects::smoothing`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/audio/effects/processor.rs src/audio/effects/smoothing.rs src/audio/effects/mod.rs
git commit -m "feat(audio): add processor lifecycle and smoothing

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 3: Latency-aligned bypass wrapper

**Files:**
- Create: `src/audio/effects/bypass.rs`
- Modify: `src/audio/effects/mod.rs`

**Interfaces:**
- Consumes: `AudioProcessor`, `ProcessSpec`, `EqualPowerTransition`, and one slot configuration.
- Produces: `BypassedProcessor::prepare`, `process`, `set_enabled`, `update_config`, `reset`, `latency_frames`, and `tail_frames`.

- [ ] **Step 1: Write an impulse-latency test using a test processor**

```rust
#[test]
fn wet_and_bypassed_impulses_have_the_same_latency() {
    let spec = ProcessSpec::internal();
    let mut wrapped = BypassedProcessor::prepare(
        Box::new(TestDelayProcessor::new(7)), spec, true,
    ).unwrap();
    let wet_peak = render_impulse_peak(&mut wrapped, 32);
    wrapped.reset();
    wrapped.set_enabled(false);
    let dry_peak = render_impulse_peak(&mut wrapped, 32);
    assert_eq!(wet_peak, 7);
    assert_eq!(dry_peak, wet_peak);
}
```

Define the test support in the same `#[cfg(test)]` module before these assertions: `TestDelayProcessor { delay_frames, left_ring, right_ring, write_index, processed_frames }` implements `AudioProcessor`, allocates its two `delay_frames.max(1)` rings in `prepare`, emits each input exactly `delay_frames` later, increments `processed_frames` for every frame, and clears rings/index/count in `reset`; `render_impulse_peak(processor, frames)` processes a unit stereo impulse followed by zeros in one block and returns the first left index whose magnitude exceeds `1e-6`. Add `bypass_transition_finishes_after_exactly_480_frames`, which processes 479 silent frames after disabling, requires `is_transitioning()`, processes one more frame, then requires `is_fully_dry()`. Add `wrapped_processor_advances_while_bypassed`, `reset_clears_the_dry_delay`, and `legal_minimum_and_maximum_blocks_process`. Add `mismatched_channel_lengths_panic_before_processor_entry` with `#[should_panic]` and assert the wrapped processor's entry counter remains zero using shared test-only atomic state.

- [ ] **Step 2: Run and confirm missing wrapper**

Run: `cargo test -p nexir --lib audio::effects::bypass`

Expected: FAIL because `BypassedProcessor` does not exist.

- [ ] **Step 3: Implement preallocated dry delay and transition mixing**

Allocate left/right dry rings sized `latency + max_block_frames` in `prepare`. Copy dry input before wet processing, advance both paths every sample, and combine latency-aligned dry and wet using equal-power bypass gains. `set_enabled` changes only transition state. Disabled-at-render-start effects return zero audible tail while retaining latency.

- [ ] **Step 4: Run focused tests**

Run: `cargo test -p nexir --lib audio::effects::bypass`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/audio/effects/bypass.rs src/audio/effects/mod.rs
git commit -m "feat(audio): add latency-aligned effect bypass

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 4: Serial chain and legacy limiter adapter

**Files:**
- Create: `src/audio/effects/chain.rs`
- Modify: `src/audio/effects/mod.rs`
- Modify: `src/audio/audio_mixer.rs:47-63,174-183`

**Interfaces:**
- Consumes: configuration, processor trait, bypass wrapper, and existing `soft_limiter` sample function.
- Produces: `AudioEffectChain` API and a factory that initially supports `LegacySoftLimiter`; later effect plans add the five production variants.

- [ ] **Step 1: Write failing chain-order and compatibility tests**

```rust
#[test]
fn legacy_processor_matches_existing_sample_function() {
    let config = AudioEffectChainConfig::legacy_default_master();
    let mut chain = AudioEffectChain::prepare(&config, ProcessSpec::internal()).unwrap();
    let mut left = vec![-2.0, -0.8, 0.0, 0.8, 2.0];
    let mut right = left.clone();
    let expected = left.iter().copied().map(soft_limiter).collect::<Vec<_>>();
    chain.process(&mut left, &mut right);
    assert_eq!(left, expected);
    assert_eq!(right, expected);
}

#[test]
fn chain_reports_summed_serial_latency() {
    let chain = test_chain_with_latencies(&[3, 5, 11]);
    assert_eq!(chain.latency_frames(), 19);
}
```

Define `test_chain_with_latencies(latencies)` in the test module by wrapping one prepared test delay processor per entry, in order, using the bypass wrapper with every slot enabled. Add named tests `missing_slot_updates_return_unknown_id`, `wrong_config_variant_is_rejected`, `processors_run_in_serial_slot_order`, `reset_reaches_every_processor`, `disabled_slots_contribute_no_tail_after_bypass_finishes`, and `aggregate_tail_is_capped_at_1440000_frames`. Use test processors with counters and fixed gain/offset behavior so order and reset propagation are directly observable; for the disabled-tail case, process exactly 480 silent frames after disabling before asserting zero audible tail.

- [ ] **Step 2: Run and observe missing chain**

Run: `cargo test -p nexir --lib audio::effects::chain`

Expected: FAIL because `AudioEffectChain` does not exist.

- [ ] **Step 3: Implement chain API and compatibility processor**

```rust
impl AudioEffectChain {
    pub fn prepare(config: &AudioEffectChainConfig, spec: ProcessSpec)
        -> Result<Self, AudioProcessError>;
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32]);
    pub fn update_slot(&mut self, id: AudioEffectId, config: &AudioEffectConfig)
        -> Result<(), AudioProcessError>;
    pub fn set_enabled(&mut self, id: AudioEffectId, enabled: bool)
        -> Result<(), AudioProcessError>;
    pub fn reset(&mut self);
    pub fn latency_frames(&self) -> usize;
    pub fn tail_frames(&self) -> usize;
}
```

`LegacySoftLimiterProcessor::process` calls the existing `soft_limiter` for each sample. Keep existing public helper functions and their tests until export/preview integration removes direct production calls.

- [ ] **Step 4: Run chain and mixer regression tests**

Run: `cargo test -p nexir --lib audio::effects::chain && cargo test -p nexir --lib audio::audio_mixer`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/audio/effects/chain.rs src/audio/effects/mod.rs src/audio/audio_mixer.rs
git commit -m "feat(audio): add serial effect chain and legacy limiter

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 5: Project format v2 and explicit legacy migration

**Files:**
- Modify: `src/project.rs:38-73`
- Modify: `src/project_file.rs:12-29,47-75,149-200`
- Modify: `src/tests/project_persistence.rs:61-286,288-380`
- Modify: `ui/src/history.rs:29-49`

**Interfaces:**
- Consumes: `AudioEffectChainConfig::legacy_default_master` and validation/repair from Task 1.
- Produces: `Project.master_audio_effects`, `ProjectFile.master_audio_effects`, and deterministic v0/v1-to-v2 migration.

- [ ] **Step 1: Add failing persistence and migration tests**

Extend `build_project` with two non-default master slots and compare them in `assert_same_edit`. Add:

```rust
#[test]
fn version_one_project_migrates_to_explicit_legacy_master_limiter() {
    let mut value = serde_json::to_value(ProjectFile::from(&Project::new("v1"))).unwrap();
    value["format_version"] = serde_json::json!(1);
    value.as_object_mut().unwrap().remove("master_audio_effects");
    let loaded = ProjectFile::load_json_value(value).unwrap();
    assert_eq!(loaded.master_audio_effects, AudioEffectChainConfig::legacy_default_master());
}

#[test]
fn future_format_version_is_still_rejected() {
    let mut value = serde_json::to_value(ProjectFile::from(&Project::new("future"))).unwrap();
    value["format_version"] = serde_json::json!(3);
    assert!(ProjectFile::load_json_value(value).is_err());
}
```

Add `master_chain_mutation_round_trips_through_history` in `ui/src/history.rs`: create a project with one Compressor slot, record it, remove that slot, call undo and assert the slot is restored with the same ID/config, then call redo and assert it is absent again.

- [ ] **Step 2: Run tests and confirm absent field/migration**

Run: `cargo test -p nexir --lib project_persistence && cargo test -p ui history`

Expected: FAIL because projects do not own master effects and v2 migration is absent.

- [ ] **Step 3: Implement migration before typed deserialization**

Raise `FORMAT_VERSION` to 2. Parse raw JSON as `serde_json::Value`, reject a missing/non-integer/future version, inject `master_audio_effects` for versions 0 and 1, set version 2, then deserialize `ProjectFile`, repair and validate chain IDs, and convert to `Project`. New constructors use `legacy_default_master()`.

Add `master_audio_effects` to `ProjectSnapshot::capture` and `restore`; continue excluding source registry/runtime processors.

- [ ] **Step 4: Run persistence and UI history tests**

Run: `cargo test -p nexir --lib project_persistence && cargo test -p ui history`

Expected: PASS, including byte-identical resave of migrated v2 state and future-version refusal.

- [ ] **Step 5: Commit**

```bash
git add src/project.rs src/project_file.rs src/tests/project_persistence.rs ui/src/history.rs
git commit -m "feat(project): persist master audio effect chains

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
