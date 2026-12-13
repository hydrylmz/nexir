# Audio Preview Integration

## Status

Complete at the implementation level. The shared master chain runs in the
background preview renderer, with callback-only draining, latency pre-roll,
reset handling, and off-thread chain replacement. Bounded tail flushing and
preview/direct-chain parity are validated at the processor boundary. Full
UI/audio-device verification remains environment-dependent.

## Goal

Move all master mixing and DSP off the CPAL callback into one background renderer and one master SPSC ring.

## Work

- Keep source decoder rings as producers.
- Add preallocated renderer scratch and an owned prepared master chain.
- Apply scalar changes between blocks and structural replacements off the render thread.
- Make CPAL only drain, zero-fill underruns, and advance the clock outside latency pre-roll.
- Reset source rings, master ring, chain state, and pre-roll on seek and stop.
- Publish prepared chain replacements at renderer block boundaries.

## Acceptance

- Callback allocates nothing, locks nothing, and invokes no processor.
- Preview and export match for identical master PCM within `1e-6`.
- Chain latency is pre-rolled without advancing the timeline clock.
- Natural completion renders the bounded tail.

The callback/renderer boundary, latency reset behavior, bounded tail flush,
and preview/direct-chain parity are covered by `audio::output_stream` unit
tests. Full UI/audio verification remains environment-dependent on the local
FFmpeg runtime and audio device.

## Verification

```text
cargo test -p nexir --lib audio::output_stream
cargo test -p nexir --lib audio::ring_buffer
cargo test -p ui
```
