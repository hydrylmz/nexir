# Master Audio Effects UI

## Status

Complete. The inspector exposes the five public master effects and publishes
validated chain replacements through the existing preview runtime boundary.
Focused history/menu tests and the full display-free UI test suite pass.

## Goal

Edit `Project.master_audio_effects` in the inspector with validated controls and reliable history.

## Work

- Add typed mutation helpers for add, remove, reorder, enable, and parameters.
- Draw ordered cards for the five public effects only.
- Record one history snapshot per logical edit or drag.
- Publish scalar changes at block boundaries.
- Prepare structural chain replacements away from the audio thread.
- Ensure undo and redo restore both project state and preview state.

## Acceptance

- Invalid values are rejected without partial mutation.
- IDs and order survive all edits.
- Legacy compatibility remains hidden from the Add Effect menu.
- UI behavior has focused tests without requiring a display.

## Verification

```text
cargo test -p ui
```
