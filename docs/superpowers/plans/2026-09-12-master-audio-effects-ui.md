# Master Audio Effects UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add complete master-chain controls to the Audio inspector with correct undo/redo and live preview publication.

**Architecture:** Pure configuration mutation helpers are separate from egui rendering. The inspector clones the project chain, records history once per logical change, writes validated state back, then sends scalar updates or a prepared structural replacement to preview.

**Tech Stack:** Rust 2024 UI crate, egui, Nexir project/config/history APIs, preview renderer handle.

**Spec:** `docs/superpowers/specs/2026-09-12-audio-effects-design.md`

## Global Constraints

- Complete foundation and preview runtime integration before final wiring.
- The editor controls only `Project.master_audio_effects`; effects are not stored per clip or in visual `EffectStore`.
- Add menu exposes compressor, true-peak limiter, noise reduction, reverb, and delay; never legacy limiter.
- Every control uses exact range/default from specification section 6.
- One undo snapshot per logical edit or drag, never one per rendered frame.
- Structural changes prepare replacement chains off the render thread.
- Stage only named files and preserve unrelated dirty changes.
- Every commit ends with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## File map

- `ui/src/layout/audio_effects.rs` — pure chain mutations, effect-specific egui controls, drag-session tracking, and tests.
- `ui/src/layout/mod.rs` — registers focused panel helper.
- `ui/src/layout/inspector.rs` — delegates Master Effects section from selected clip's Audio panel.
- `ui/src/app.rs` — converts edit outcomes into scalar commands or prepared replacement chains.
- `ui/src/history.rs` — already captures master effects after foundation; receives any focused regression test needed.

---

### Task 1: Pure master-chain mutation helpers

**Files:**
- Create: `ui/src/layout/audio_effects.rs`
- Modify: `ui/src/layout/mod.rs`

**Interfaces:**
- Consumes: `AudioEffectChainConfig`, IDs, kinds, and parameter structs.
- Produces: `add_effect`, `remove_effect`, `move_effect`, `set_enabled`, `assign_parameter`, and `AudioChainEditKind::{Scalar, Structural}`.

- [ ] **Step 1: Write failing mutation tests**

```rust
#[test]
fn add_remove_move_and_enable_preserve_ids_and_order() {
    let mut chain = AudioEffectChainConfig::legacy_default_master();
    let compressor = add_effect(&mut chain, AudioEffectKind::Compressor).unwrap();
    let delay = add_effect(&mut chain, AudioEffectKind::Delay).unwrap();
    assert_eq!(move_effect(&mut chain, delay, 0).unwrap(), AudioChainEditKind::Structural);
    set_enabled(&mut chain, compressor, false).unwrap();
    remove_effect(&mut chain, compressor).unwrap();
    assert_eq!(chain.slots[0].id, delay);
    assert!(chain.slots.iter().all(|s| s.id != compressor));
}

#[test]
fn move_boundaries_are_rejected_without_mutation() {
    let mut chain = two_effect_chain();
    let before = chain.clone();
    assert!(move_effect(&mut chain, chain.slots[0].id, usize::MAX).is_err());
    assert_eq!(chain, before);
}
```

Define `two_effect_chain()` by starting from `AudioEffectChainConfig::default()`, adding Compressor then Delay, and returning the chain. Add table-driven `every_parameter_accepts_inclusive_bounds_and_rejects_outside_values`, with one row for each `AudioParameter` variant and the exact section-6 minimum/maximum; clone the chain before each rejected assignment and require equality afterward. Add `wrong_parameter_type_restores_original_chain`, `scalar_edits_preserve_ids_and_order`, and `structural_edits_change_only_the_selected_slot`, each comparing complete pre/post slot vectors except for the explicitly edited field.

- [ ] **Step 2: Run and confirm helper module is absent**

Run: `cargo test -p ui audio_effects::tests`

Expected: FAIL because `audio_effects.rs` does not exist.

- [ ] **Step 3: Implement typed mutations**

Use an `AudioParameter` enum with explicit variants for every setting; do not use stringly typed property names. Validate after mutation and restore the old value on error. Classify add/remove/move as structural and enable/parameter as scalar.

- [ ] **Step 4: Run helper tests**

Run: `cargo test -p ui audio_effects::tests`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add ui/src/layout/audio_effects.rs ui/src/layout/mod.rs
git commit -m "feat(ui): add master audio chain mutations

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 2: Draw ordered effect cards and exact controls

**Files:**
- Modify: `ui/src/layout/audio_effects.rs`
- Modify: `ui/src/layout/inspector.rs` in `InspectorPanel::Audio`

**Interfaces:**
- Consumes: pure helpers and selected Audio inspector context.
- Produces: `draw_master_effects(ui, chain, edit_session) -> Option<AudioChainEdit>`.

- [ ] **Step 1: Add failing presentation-state tests**

Test extracted card/view models rather than pixels:

```rust
#[test]
fn add_menu_exposes_exactly_five_public_effects() {
    assert_eq!(public_effect_kinds(), &[
        AudioEffectKind::Compressor,
        AudioEffectKind::TruePeakLimiter,
        AudioEffectKind::NoiseReduction,
        AudioEffectKind::Reverb,
        AudioEffectKind::Delay,
    ]);
}

#[test]
fn legacy_slot_is_named_and_parameterless_but_removable() {
    let model = slot_view_model(&AudioEffectChainConfig::legacy_default_master(), 0);
    assert_eq!(model.name, "Legacy soft limiter");
    assert!(model.parameters.is_empty());
    assert!(model.can_remove);
}
```

Define `slot_view_model(chain, index)` to derive the display name, parameter descriptors, move-button availability, removal availability, and read-only latency/tail text from the indexed slot; define `public_effect_kinds()` as a static slice in the exact order shown above. Add `first_and_last_cards_disable_out_of_bounds_moves`, `latency_and_tail_are_read_only_labels`, and `every_control_uses_the_section_six_inclusive_range`; the last test compares a table containing every `AudioParameter` descriptor against the exact specification minima and maxima.

- [ ] **Step 2: Run and observe missing view model**

Run: `cargo test -p ui audio_effects::tests`

Expected: FAIL until presentation model/drawing exists.

- [ ] **Step 3: Implement egui cards**

In the selected clip's Audio panel, add a `Master effects` collapsing section. Show enabled checkbox, effect name, up/down/remove, reported latency/tail, and exact effect controls. Clone chain before drawing and return edits instead of directly touching runtime state. Keep this code outside the already large inspector file except for one delegation call.

- [ ] **Step 4: Run focused and full UI tests**

Run: `cargo test -p ui audio_effects && cargo test -p ui inspector`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add ui/src/layout/audio_effects.rs ui/src/layout/inspector.rs
git commit -m "feat(ui): draw master audio effect controls

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 3: One-shot history and preview publication

**Files:**
- Modify: `ui/src/layout/audio_effects.rs`
- Modify: `ui/src/layout/inspector.rs`
- Modify: `ui/src/app.rs`
- Modify: `ui/src/history.rs`

**Interfaces:**
- Consumes: `HistoryState`, preview renderer handle, `AudioChainEditKind`.
- Produces: one history entry per edit/drag, scalar block-boundary commands, structural prepared-chain swaps.

- [ ] **Step 1: Add failing edit-session and undo tests**

```rust
#[test]
fn numeric_drag_records_exactly_one_history_entry() {
    let mut harness = EffectUiHarness::default();
    harness.drag_parameter(AudioParameter::CompressorThreshold, [-18.0, -20.0, -24.0]);
    assert_eq!(harness.history_delta(), 1);
    assert_eq!(harness.project_threshold(), -24.0);
}

#[test]
fn undo_redo_restores_master_chain_and_publishes_replacement() {
    let mut harness = EffectUiHarness::default();
    harness.add(AudioEffectKind::Delay);
    assert!(harness.undo());
    assert!(!harness.has_delay());
    assert!(harness.redo());
    assert!(harness.has_delay());
    assert_eq!(harness.structural_replacements(), 3);
}
```

Define `EffectUiHarness` in the `#[cfg(test)]` module as a real composition of `Project`, `HistoryState`, `AudioEditSession`, and a `RecordingPreviewPublisher` implementing the same publication trait used by production. `drag_parameter(parameter, values)` calls the production drag-start path once, applies each value through `assign_parameter`, then calls drag-release; `history_delta` compares `HistoryState::change_token`; `project_threshold` reads the compressor config; `add`, `undo`, and `redo` call the production transaction functions; `has_delay` inspects project slots; `structural_replacements` counts `RecordingPreviewPublisher::replace_chain` calls. Initialize the harness with one compressor and no delay, and assert that add, undo, and redo each publish exactly one replacement.

- [ ] **Step 2: Run and observe duplicate/no history publication**

Run: `cargo test -p ui audio_effects::tests && cargo test -p ui history::tests`

Expected: FAIL until edit sessions and runtime publication are wired.

- [ ] **Step 3: Implement transactional edits**

Track active drag widget ID. On drag start, record the project once; apply subsequent finite values without new snapshots; clear session on drag release. For button/checkbox operations, record immediately before mutation. Scalar outcomes call renderer `update_slot`/`set_enabled`; structural outcomes call a helper that prepares `AudioEffectChain` on the UI/control thread and sends it to renderer. Undo/redo always publishes a replacement matching restored project state.

- [ ] **Step 4: Run all UI tests**

Run: `cargo test -p ui`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add ui/src/layout/audio_effects.rs ui/src/layout/inspector.rs ui/src/app.rs ui/src/history.rs
git commit -m "feat(ui): wire audio effects to history and preview

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
