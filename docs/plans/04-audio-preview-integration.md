# Audio Preview Integration

## Status

Planned. Start after export integration establishes parity behavior.

## Goal

Move all master mixing and DSP off the CPAL callback into one background renderer and one master SPSC ring.

## Work

- Keep source decoder rings as producers.
- Add preallocated renderer scratch and an owned prepared master chain.
- Apply scalar changes between blocks and structural replacements off the render thread.
- Make CPAL only drain, zero-fill underruns, and advance the clock outside latency pre-roll.
- Reset source rings, master ring, chain state, and pre-roll on seek and stop.

## Acceptance

- Callback allocates nothing, locks nothing, and invokes no processor.
- Preview and export match for identical master PCM within `1e-6`.
- Chain latency is pre-rolled without advancing the timeline clock.
- Natural completion renders the bounded tail.

## Verification

```text
cargo test -p nexir --lib audio::output_stream
cargo test -p nexir --lib audio::ring_buffer
cargo test -p ui
```
