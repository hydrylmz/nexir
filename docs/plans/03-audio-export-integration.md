# Audio Export Integration

## Status

In progress. The project master chain is passed into export, processed in
bounded blocks with latency discard and tail flushing, and streamed into the
audio encoder without materialising a second processed-program buffer.
An FFmpeg-backed master-chain equivalence test now covers the real export and
decode path; local runtime verification remains pending because this checkout's
environment does not provide `cargo` on PATH.

## Goal

Use the same prepared `AudioEffectChain` for export without buffering the whole program.

## Work

- Stream bounded planar master blocks through the chain.
- Feed complete encoder frames incrementally from the bounded chain stream.
- Discard initial chain latency exactly once.
- Render only the bounded audible tail.
- Preserve valid sample PTS and codec padding rules.
- Remove direct production use of the old standalone limiter path.
- Prove output against synthetic and FFmpeg-backed fixtures.

## Acceptance

- Export and direct chain processing match within `1e-6` for identical PCM and legal partitions.
- Output begins at PTS zero after latency removal.
- Tail length is bounded and no stale state survives reset or seek.
- Existing projects retain legacy limiter behavior through the compatibility slot.

## Verification

```text
cargo test -p nexir --lib export
cargo test -p nexir --lib tests::export_validation
cargo test -p nexir --lib tests::project_persistence
```
