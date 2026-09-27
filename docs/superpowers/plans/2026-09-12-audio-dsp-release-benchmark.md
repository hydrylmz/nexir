# Audio DSP Release Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a reproducible release benchmark that proves the master DSP chain performs without processing allocations and keeps representative-chain P99 below half of the real-time block deadline.

**Architecture:** A dedicated `audio_dsp_bench` binary prepares production processors once, generates deterministic input outside measured regions, and records per-block wall time and checksums. A testable statistics/report module owns percentile math, acceptance rules, allocation deltas, and machine-readable output; preview-graph measurement reuses the production renderer without opening CPAL.

**Tech Stack:** Rust 2021 engine, Rust 2024 UI crate, `std::time::Instant`, production `AudioEffectChain`, preview renderer test seam, platform allocation counter, JSON output.

**Spec:** `docs/superpowers/specs/2026-09-12-audio-effects-design.md`

## Global Constraints

- Complete the foundation, all five effects, export, preview, and UI plans before applying the release gate.
- Benchmark 1,024-frame blocks at 48,000 Hz; the block deadline is 21.333 ms and the representative-chain P99 limit is 10.667 ms.
- Warm every case for two seconds, then run five measured repetitions of at least ten seconds each.
- Inputs are deterministic noise, impulses, and near-Nyquist tones generated before timing begins.
- Measure every effect, `NoiseReduction -> Compressor -> Delay -> Reverb -> TruePeakLimiter`, and the full preview graph.
- Count allocations strictly around processing; setup, input generation, report formatting, and teardown are outside the count.
- Never fabricate unavailable CPU, OS, timing, or allocation data; report an explicit unsupported reason instead.
- Stage only named files and preserve unrelated dirty changes.
- Every commit ends with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## File map

- `src/audio/effects/benchmark.rs` — deterministic workloads, percentile/statistics types, checksums, acceptance evaluation, JSON report schema, and unit tests.
- `src/audio/effects/mod.rs` — exports benchmark support only for the benchmark binary and tests.
- `src/bin/audio_dsp_bench.rs` — release-mode CLI runner for effects and the representative chain.
- `ui/src/audio_mixer.rs` — exposes a bounded synchronous preview-render benchmark seam backed by production mixing and chain processing.
- `ui/src/bin/audio_preview_bench.rs` — measures the full preview graph without CPAL or hardware dependence by including the production mixer module by path.
- `Cargo.toml` — registers the engine benchmark binary explicitly.
- `ui/Cargo.toml` — registers the preview benchmark binary explicitly.
- `docs/superpowers/audio-dsp-benchmark.md` — exact commands, output fields, acceptance interpretation, and baseline-capture policy.

---

### Task 1: Deterministic statistics and release acceptance

**Files:**
- Create: `src/audio/effects/benchmark.rs`
- Modify: `src/audio/effects/mod.rs`

**Interfaces:**
- Consumes: nanosecond block samples, per-repetition durations, allocation deltas, output samples, and case names.
- Produces:

```rust
pub fn percentile_nearest_rank(samples: &[u64], percentile: f64) -> Option<u64>;
pub fn checksum_samples(samples: &[f32]) -> u64;
pub fn evaluate_release_gate(readings: &[BenchmarkReading]) -> ReleaseGate;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkReading {
    pub name: String,
    pub checksum: u64,
    pub p50_ns: u64,
    pub p95_ns: u64,
    pub p99_ns: u64,
    pub median_realtime_factor: f64,
    pub repetition_min_ns: u64,
    pub repetition_max_ns: u64,
    pub allocation_calls: u64,
    pub allocation_bytes: u64,
    pub processed_frames: u64,
    pub input_seed: u64,
    pub unsupported_reason: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub cpu: String,
    pub os: String,
    pub sample_rate: u32,
    pub block_frames: usize,
    pub warmup_seconds: u64,
    pub repetitions: usize,
    pub measured_seconds_per_repetition: u64,
    pub cases: Vec<BenchmarkReading>,
    pub gate: ReleaseGate,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ReleaseGate { Pass, Fail(Vec<String>) }
```

- [ ] **Step 1: Write failing statistics and gate tests**

```rust
#[test]
fn nearest_rank_percentiles_and_checksum_are_deterministic() {
    let samples = vec![10_u64, 40, 20, 50, 30];
    assert_eq!(percentile_nearest_rank(&samples, 0.50), Some(30));
    assert_eq!(percentile_nearest_rank(&samples, 0.95), Some(50));
    let pcm = [0.0_f32, -0.0, 0.5, -0.25];
    assert_eq!(checksum_samples(&pcm), checksum_samples(&pcm));
    assert_ne!(checksum_samples(&pcm), checksum_samples(&[0.0, 0.0, 0.5, -0.25]));
}

#[test]
fn gate_requires_zero_allocations_and_representative_p99_limit() {
    let passing = BenchmarkReading::test_value("representative_chain", 10_666_999, 0);
    assert_eq!(evaluate_release_gate(&[passing]), ReleaseGate::Pass);

    let slow = BenchmarkReading::test_value("representative_chain", 10_667_000, 0);
    assert_eq!(evaluate_release_gate(&[slow]), ReleaseGate::Fail(vec![
        "representative_chain p99 10.667000 ms is not below 10.667 ms".into(),
    ]));

    let allocating = BenchmarkReading::test_value("compressor", 1_000, 1);
    assert!(matches!(evaluate_release_gate(&[allocating]), ReleaseGate::Fail(_)));
}
```

Define `BenchmarkReading::test_value` under `#[cfg(test)]` in this module so the tests construct complete readings without an external fixture.

- [ ] **Step 2: Run and confirm benchmark module is absent**

Run: `cargo test -p nexir --lib audio::effects::benchmark::tests`

Expected: FAIL because `benchmark.rs` and its exported functions do not exist.

- [ ] **Step 3: Implement statistics and report schema**

Use nearest-rank percentile indexing `ceil(p * n) - 1` after sorting a copy. Compute the checksum by feeding every raw `f32::to_bits()` value through a documented 64-bit FNV-1a accumulator. Store per-case P50/P95/P99 nanoseconds, median real-time factor, repetition min/max, allocation count/bytes, total processed frames, input seed, checksum, CPU/OS strings, and an optional unsupported reason. The gate fails for any measured processing allocation and additionally requires the exact case name `representative_chain` to have P99 strictly below 10,667,000 ns.

- [ ] **Step 4: Run benchmark support tests**

Run: `cargo test -p nexir --lib audio::effects::benchmark::tests`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/audio/effects/benchmark.rs src/audio/effects/mod.rs
git commit -m "test(audio): add DSP benchmark statistics

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 2: Measure every processor and representative chain

**Files:**
- Create: `src/bin/audio_dsp_bench.rs`
- Modify: `Cargo.toml`
- Modify: `src/audio/effects/benchmark.rs`

**Interfaces:**
- Consumes: production configs, `AudioEffectChain::prepare`, deterministic input generator, and allocation counter.
- Produces: `cargo run --release --bin audio_dsp_bench -- --json <path>` and engine benchmark report cases.

- [ ] **Step 1: Add failing workload and runner-seam tests**

```rust
#[test]
fn deterministic_workload_has_all_three_required_signals() {
    let a = deterministic_stereo_workload(48_000, 0x4e45_5849_52);
    let b = deterministic_stereo_workload(48_000, 0x4e45_5849_52);
    assert_eq!(a, b);
    assert_eq!(a.left[0], 1.0);
    assert!(a.left.iter().zip(&a.right).any(|(l, r)| l != r));
    assert!(near_nyquist_energy(&a.left, 48_000) > 1.0);
}

#[test]
fn case_catalog_contains_effects_and_exact_chain_order() {
    let cases = engine_case_catalog();
    assert_eq!(cases.names(), [
        "compressor",
        "true_peak_limiter",
        "noise_reduction",
        "reverb",
        "delay",
        "representative_chain",
    ]);
    assert_eq!(cases.representative_kinds(), [
        AudioEffectKind::NoiseReduction,
        AudioEffectKind::Compressor,
        AudioEffectKind::Delay,
        AudioEffectKind::Reverb,
        AudioEffectKind::TruePeakLimiter,
    ]);
}
```

- [ ] **Step 2: Run and observe absent workloads/catalog**

Run: `cargo test -p nexir --lib audio::effects::benchmark::tests`

Expected: FAIL because deterministic workload generation and the engine case catalog are not implemented.

- [ ] **Step 3: Implement the release runner**

Generate one reusable 480,256-frame stereo input (469 complete 1,024-frame blocks) containing a unit impulse at frame zero, seeded xorshift noise scaled to `0.1`, and a `23_500 Hz` sine scaled to `0.05`; sanitize the sum to finite `f32`. Prepare each production chain before timing. Process 94 blocks for warmup (2.005 seconds), reset and warm again before each of five repetitions, then time 469 blocks per repetition (10.005 seconds). Copy the next prebuilt input block into fixed planar scratch before entering the allocation/timing guard, process exactly 1,024 frames inside it, and accumulate the checksum afterward. Do not include JSON serialization or console output in measured regions.

Implement a counting global allocator for this binary using atomics for allocation calls and bytes. Snapshot counters immediately before and after each `AudioEffectChain::process` call; aggregate deltas. On platforms where the allocator cannot be installed, emit an unsupported allocation-counter reason and fail the release gate rather than claiming zero.

- [ ] **Step 4: Validate tests and run the release binary**

Run: `cargo test -p nexir --lib audio::effects::benchmark::tests && cargo run --release -p nexir --bin audio_dsp_bench -- --json target/audio-dsp-engine.json`

Expected: tests PASS; the binary writes measured JSON, prints all six cases and a truthful PASS/FAIL gate, and exits nonzero when the gate fails.

- [ ] **Step 5: Commit**

```bash
git add Cargo.toml src/bin/audio_dsp_bench.rs src/audio/effects/benchmark.rs
git commit -m "perf(audio): benchmark production DSP chain

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 3: Measure the full preview graph

**Files:**
- Modify: `ui/src/audio_mixer.rs`
- Create: `ui/src/bin/audio_preview_bench.rs`
- Modify: `ui/Cargo.toml`

**Interfaces:**
- Consumes: production preview source summing, `AudioEffectChain`, source/master rings, and engine report types.
- Produces: `render_preview_block_for_benchmark` and a `preview_graph` benchmark report.

- [ ] **Step 1: Add failing synchronous preview-seam test**

```rust
#[test]
fn preview_benchmark_seam_reads_sources_processes_and_writes_master() {
    let config = representative_chain_config_for_benchmark();
    let source_a = Arc::new(AudioRingBuffer::new(4_096));
    let source_b = Arc::new(AudioRingBuffer::new(4_096));
    let master = Arc::new(AudioRingBuffer::new(4_096));
    source_a.write(&interleave_constant(1_024, 0.1, -0.1));
    source_b.write(&interleave_constant(1_024, 0.2, 0.3));

    let mut renderer = PreviewBenchmarkRenderer::new(
        config.clone(),
        vec![source_a, source_b],
        Arc::clone(&master),
        1_024,
    ).unwrap();
    renderer.render_one_block();

    let mut actual = vec![0.0; 2_048];
    master.read(&mut actual);
    let expected = process_master_for_benchmark(
        config,
        interleave_constant(1_024, 0.3, 0.2),
    );
    assert_samples_eq(&actual, &expected, 1e-6);
}
```

Keep `representative_chain_config_for_benchmark`, `interleave_constant`, `process_master_for_benchmark`, and `assert_samples_eq` in the `#[cfg(test)]` module. `interleave_constant` returns exactly `frames * 2` samples; `process_master_for_benchmark` deinterleaves, prepares and processes the chain, then reinterleaves; `assert_samples_eq` checks equal lengths and every sample with absolute tolerance `1e-6`.

- [ ] **Step 2: Run and observe missing benchmark seam**

Run: `cargo test -p ui audio_mixer::tests::preview_benchmark_seam_reads_sources_processes_and_writes_master`

Expected: FAIL because `PreviewBenchmarkRenderer` is absent.

- [ ] **Step 3: Implement synchronous production-path measurement**

Extract the renderer's exact between-block ring-read, source summing, chain invocation, interleaving, and master-ring write into a `pub(crate)` allocation-free block function used by both the background renderer and `PreviewBenchmarkRenderer`. The seam owns two prefilled source rings, a master ring, planar mix/output scratch, and the representative chain; it does not spawn a thread, open CPAL, sleep, or include ring waiting in measurements. Before each timed block, refill the source rings outside the allocation/timing guard; inside the guard, call only `render_one_block`, which consumes source rings and writes the master ring. Drain the master ring and update the checksum after timing. In `audio_preview_bench.rs`, declare `#[path = "../audio_mixer.rs"] mod audio_mixer;` so the benchmark compiles the exact production module without turning the UI binary's private app/layout modules into a new public library API.

The preview binary follows the same 94-block warmup, five repetitions, 469 measured blocks, timing, allocation snapshots, checksums, and JSON schema as Task 2. It emits one exact case name, `preview_graph`, and combines its report with `target/audio-dsp-engine.json` when evaluating the complete gate.

- [ ] **Step 4: Run UI tests and preview benchmark**

Run: `cargo test -p ui audio_mixer && cargo run --release -p ui --bin audio_preview_bench -- --engine-report target/audio-dsp-engine.json --json target/audio-dsp-report.json`

Expected: tests PASS; the final report includes seven measured cases, machine information, timing distributions, real-time factors, checksums, allocation deltas, and a truthful complete gate result.

- [ ] **Step 5: Commit**

```bash
git add ui/Cargo.toml ui/src/audio_mixer.rs ui/src/bin/audio_preview_bench.rs
git commit -m "perf(audio): benchmark full preview graph

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 4: Document and enforce repeatable release evidence

**Files:**
- Create: `docs/superpowers/audio-dsp-benchmark.md`
- Modify: `src/audio/effects/benchmark.rs`

**Interfaces:**
- Consumes: complete combined JSON report and release acceptance rules.
- Produces: reproducible operator instructions and schema validation tests.

- [ ] **Step 1: Add failing report-schema regression test**

```rust
#[test]
fn combined_report_contains_required_release_evidence() {
    let report = BenchmarkReport::test_complete();
    let value = serde_json::to_value(report).unwrap();
    for field in ["cpu", "os", "sample_rate", "block_frames", "warmup_seconds",
                  "repetitions", "measured_seconds_per_repetition", "cases", "gate"] {
        assert!(value.get(field).is_some(), "missing {field}");
    }
    let representative = value["cases"].as_array().unwrap().iter()
        .find(|case| case["name"] == "representative_chain").unwrap();
    for field in ["checksum", "p50_ns", "p95_ns", "p99_ns", "median_realtime_factor",
                  "repetition_min_ns", "repetition_max_ns", "allocation_calls", "allocation_bytes"] {
        assert!(representative.get(field).is_some(), "missing {field}");
    }
}
```

Define `BenchmarkReport::test_complete` under `#[cfg(test)]` with all seven required case names and fixed synthetic values; it tests serialization only and is never presented as measured data.

- [ ] **Step 2: Run and observe missing schema fields**

Run: `cargo test -p nexir --lib audio::effects::benchmark::tests::combined_report_contains_required_release_evidence`

Expected: FAIL until every required field serializes under its documented name.

- [ ] **Step 3: Finalize schema and operator guide**

Document prerequisites, the two exact release commands, why release mode is mandatory, workload seed/signal composition, measured-region boundaries, output schema, exit codes, and the distinction between measured reports and committed baselines. Require reviewers to attach `target/audio-dsp-report.json` from the target release machine; do not commit machine-specific performance numbers as universal expectations. State that a skipped or unsupported allocator/clock/preview case is not a pass.

- [ ] **Step 4: Run complete validation**

Run: `cargo test -p nexir --lib audio::effects::benchmark && cargo test -p ui audio_mixer && cargo run --release -p nexir --bin audio_dsp_bench -- --json target/audio-dsp-engine.json && cargo run --release -p ui --bin audio_preview_bench -- --engine-report target/audio-dsp-engine.json --json target/audio-dsp-report.json`

Expected: all tests PASS. Both binaries produce real measurements; the final command reports PASS only when all processing allocation deltas are zero and `representative_chain` P99 is strictly below 10.667 ms.

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/audio-dsp-benchmark.md src/audio/effects/benchmark.rs
git commit -m "docs(audio): define DSP release gate

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
