# Audio Release Validation

## Status

Planned after processors, export, preview, and UI are complete.

## Goal

Produce reproducible evidence for correctness, allocation behavior, and real-time performance.

## Work

- Add deterministic workloads and checksum reporting.
- Measure every processor and the representative chain.
- Measure the production preview graph without CPAL hardware.
- Count allocations strictly around processing.
- Emit machine-readable JSON with CPU, OS, input seed, repetitions, percentiles, and unsupported reasons.
- Fail the gate for allocations, fabricated counters, missing provenance, or representative-chain P99 at or above 10.667 ms for 1,024-frame blocks.

## Acceptance

- Warmup and repeat policy is fixed and documented.
- P50, P95, P99, spread, checksum, and allocation deltas are present for every case.
- Unavailable measurements are explicit failures or skips, never invented values.
- Release evidence is retained under `target/` and not committed by default.

## Verification

```text
cargo test -p nexir --lib audio::effects
cargo test -p ui
cargo run --release -p nexir --bin audio_dsp_bench -- --json target/audio-dsp-engine.json
```
