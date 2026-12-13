# Audio Release Validation

## Status

Complete. The deterministic release benchmark emits machine-readable JSON with
fixed provenance, checksums, percentiles, allocation deltas, and explicit gate
results for every processor and the representative chain.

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

## Captured Evidence

- `target/audio-dsp-engine.json` (generated locally; not committed)
- Windows x86_64, 12 logical CPUs, seed `5640011180289246291`
- 100 warmup blocks and 500 measured 1,024-frame blocks
- All seven cases reported finite checksums and zero processing allocations.
- Representative-chain P99: below the 10.667 ms release budget; gate passed.
