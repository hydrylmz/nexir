# Audio Effects Foundation

## Status

Implemented and retained as the baseline. Reopen only for a failing regression.

## Scope

- Fixed format: 48 kHz, planar stereo `f32`, blocks of 1..=2048 frames.
- Typed serializable configurations with stable IDs.
- Allocation-free prepared processors.
- Latency-aligned bypass and deterministic reset.
- Serial chain with legacy soft-limiter compatibility.
- Project persistence and migration.

## Acceptance

- Configuration validation rejects invalid, duplicate, non-finite, and overflowed data.
- Disabled effects preserve latency.
- Processing accepts all legal partitions and does not allocate.
- Legacy projects preserve their master sound.

## Verification

```text
cargo test -p nexir --lib audio::effects::config
cargo test -p nexir --lib audio::effects::processor
cargo test -p nexir --lib audio::effects::bypass
cargo test -p nexir --lib audio::effects::chain
cargo test -p nexir --lib tests::project_persistence
```
