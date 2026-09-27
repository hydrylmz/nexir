# Audio Effects Design Specification

**Status:** Implementation target  
**Date:** 2026-09-12  
**Scope:** Nexir project-level master audio effects

## 1. Goal and non-goals

Nexir will provide five production-quality, serial audio effects: a compressor, true-peak limiter, spectral noise reduction, stereo reverb, and stereo delay/echo. The same processor implementations and ordered chain will run in preview and export.

This first increment intentionally places one effect chain on the project master bus. It does not add clip or track effect chains, plugin hosting, sidechains, multichannel processing, sample-rate conversion, automation curves, loudness normalization, or a JUCE dependency. Configuration and processor names remain generic so a later track-effects project can reuse them.

JUCE informs lifecycle, smoothing, delay allocation, dry/wet latency alignment, oversampling, and chain organization. Nexir implements those concepts in Rust and does not copy or link JUCE code.

## 2. Fixed processing format

The first release accepts only this `ProcessSpec`:

- sample rate: 48,000 Hz;
- channels: two, planar `f32` stereo;
- maximum block length: 2,048 frames;
- process calls: any equal left/right length from 1 through 2,048 frames.

Preparation rejects incompatible specifications. A processor never silently resamples or changes channel count.

## 3. Configuration model

The persisted representation is immutable data and contains no runtime buffers, FFT plans, coefficients, or synchronization primitives.

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AudioEffectId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioEffectKind {
    Compressor,
    TruePeakLimiter,
    NoiseReduction,
    Reverb,
    Delay,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "params", rename_all = "snake_case")]
pub enum AudioEffectConfig {
    Compressor(CompressorConfig),
    TruePeakLimiter(TruePeakLimiterConfig),
    NoiseReduction(NoiseReductionConfig),
    Reverb(ReverbConfig),
    Delay(DelayConfig),
    LegacySoftLimiter,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioEffectSlot {
    pub id: AudioEffectId,
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub effect: AudioEffectConfig,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AudioEffectChainConfig {
    #[serde(default)]
    pub slots: Vec<AudioEffectSlot>,
    #[serde(default)]
    next_id: u64,
}
```

`AudioEffectChainConfig` supplies add, remove, move, lookup, validation, and legacy-default construction. Validation rejects duplicate IDs, non-finite values, values outside the ranges in section 6, and arithmetic overflow. Deserialization/migration repairs `next_id` to at least one greater than the highest existing ID.

`LegacySoftLimiter` is serializable only for compatibility. It reproduces Nexir's current thresholded `tanh` operation, is removable, and is never offered by the Add Effect menu.

## 4. Processor and chain contract

```rust
pub const AUDIO_SAMPLE_RATE: u32 = 48_000;
pub const AUDIO_CHANNELS: usize = 2;
pub const MAX_BLOCK_FRAMES: usize = 2_048;
pub const MAX_TAIL_FRAMES: usize = 30 * AUDIO_SAMPLE_RATE as usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessSpec {
    pub sample_rate: u32,
    pub channels: usize,
    pub max_block_frames: usize,
}

pub trait AudioProcessor: Send {
    fn prepare(&mut self, spec: ProcessSpec) -> Result<(), AudioProcessError>;
    fn process(&mut self, left: &mut [f32], right: &mut [f32]);
    fn update_config(
        &mut self,
        config: &AudioEffectConfig,
    ) -> Result<(), AudioProcessError>;
    fn reset(&mut self);
    fn latency_frames(&self) -> usize;
    fn tail_frames(&self) -> usize;
}
```

`prepare` may allocate and build plans. `process` must not allocate, resize storage, lock, log, panic, perform I/O, or construct/destroy processors. All processors sanitize non-finite input to zero before it can enter persistent state, produce finite output for every valid configuration, and flush state magnitudes below `1e-20` to zero.

A prepared `AudioEffectChain` owns runtime processors in serialized slot order. Chain latency is the sum of slot latencies, including disabled slots so bypass never shifts timing. Its audible tail excludes effects disabled before rendering starts. Structural changes build a replacement chain off the render thread and swap it between blocks.

## 5. Smoothing, bypass, dry/wet, reset, latency, and tails

- Continuous scalar parameters use a 20 ms one-pole target smoother unless a dedicated transition is stated below.
- Bypass transitions use a 10 ms equal-power crossfade.
- Each slot's dry signal passes through a preallocated delay equal to that processor's latency; dry and wet are sample-aligned.
- The processor continues to advance while bypassed so re-enabling does not reveal stale state.
- Detector-mode and routing-mode changes keep both states active and crossfade over 20 ms.
- Delay-time changes use a dedicated 50 ms dual-tap equal-power crossfade.
- `reset` clears all detector, envelope, FFT, overlap-add, delay, feedback, dry-delay, bypass, and smoothing state to deterministic defaults.
- Manual stop and seek reset the chain and cut tails. Natural timeline completion feeds zero blocks until the reported tail ends or the 30-second cap is reached.
- Export feeds `timeline_frames + chain_latency + bounded_tail` frames, discards the first `chain_latency` output frames, and encodes exactly `timeline_frames + bounded_tail` valid frames before codec padding.
- Preview pre-rolls `chain_latency` frames without advancing the timeline clock, then advances normally.

## 6. Effects

### 6.1 Compressor

| Parameter | Range | Default |
|---|---:|---:|
| detector | Peak / RMS | RMS |
| threshold | -60 to 0 dBFS | -18 dBFS |
| ratio | 1:1 to 20:1 | 4:1 |
| knee | 0 to 24 dB | 6 dB |
| attack | 0.1 to 200 ms | 10 ms |
| release | 10 to 2,000 ms | 100 ms |
| makeup | -12 to +24 dB | 0 dB |

Use one stereo-linked feed-forward detector. Peak input is `max(abs(left), abs(right))`. RMS input is the square root of a 10 ms one-pole smoothing of `0.5 * (left² + right²)`. Both detector states stay warm.

For input `x`, threshold `t`, ratio `r`, and knee width `k`, all in dB:

```text
x < t-k/2: y = x
x > t+k/2: y = t + (x-t)/r
otherwise: y = x + (1/r-1) * (x-t+k/2)^2 / (2k)
gain_db = y - x + makeup_db
```

Use hard-knee behavior when `k == 0`, `20*log10(max(envelope, 1e-12))`, shared left/right gain, and attack/release envelope smoothing. Latency and tail are zero.

### 6.2 True-peak limiter

| Parameter | Range | Default |
|---|---:|---:|
| ceiling | -12 to 0 dBTP | -1 dBTP |
| release | 20 to 1,000 ms | 100 ms |
| lookahead | fixed 5 ms | 5 ms |
| oversampling | fixed 4x | 4x |

Generate a deterministic 64-tap Kaiser-windowed sinc interpolator during preparation: four polyphase branches of 16 taps, Kaiser beta 8.6, unity DC normalization per phase. The conservative reported interpolation delay is eight base-rate frames. With 240 lookahead frames, total latency is 248 frames.

For each frame, reconstruct four phases for both channels, link on the greatest absolute reconstructed value, derive required gain `min(1, ceiling_linear / max(peak, 1e-12))`, attenuate immediately, and recover exponentially at the configured release. Apply identical gain to both channels and retain a 0.1 dB internal safety margin. The output must pass an independent 4x true-peak meter at no more than configured ceiling plus 0.05 dB. Tail is zero.

This meter/limiter design follows the oversampled true-peak concept in ITU-R BS.1770-5. The -1 dBTP default is a Nexir delivery default, not a claim that every delivery standard requires it.

### 6.3 Spectral noise reduction

Pin `rustfft = "=6.4.1"` and commit the resulting lockfile. Use preplanned forward/inverse transforms and `process_with_scratch`; allocate all buffers and scratch in `prepare`.

| Parameter | Range | Default |
|---|---:|---:|
| threshold above estimate | -10 to +30 dB | +6 dB |
| maximum reduction | 0 to 40 dB | 18 dB |
| gain attack | 1 to 100 ms | 10 ms |
| gain release | 20 to 1,000 ms | 120 ms |
| frequency smoothing radius | 0 to 4 bins | 2 bins |
| mix | 0 to 1 | 1 |

Fixed STFT design:

- FFT size 1,024;
- hop 256, 75% overlap;
- square-root Hann analysis and synthesis windows;
- reported latency 768 frames;
- linked spectral gain with independent channel phase.

Compute linked bin power as the mean of left/right powers and smooth it with a 50 ms exponential time constant. Divide a 1.5-second history into fifteen 100 ms subwindows. Maintain each subwindow's per-bin minimum in preallocated arrays. Estimated noise power is `1.5 * minimum(all available subwindow minima)`, using completed subwindows plus the current subwindow during startup. This is a deterministic subwindow-minimum tracker, not the Martin minimum-statistics estimator; do not describe it as implementing Martin's bias correction, optimal smoothing, or equivalent statistics.

Compute `snr_db = 10*log10(smoothed_power / max(noise_power, epsilon))`. Across a fixed 6 dB knee centered on the configured threshold, use cubic smoothstep to interpolate target gain from `-maximum_reduction` to 0 dB. Apply temporal attack/release smoothing, then a symmetric moving average over the configured neighboring bins. Apply the same magnitude gain to both channels. Reset clears the estimator and overlap history.

### 6.4 Stereo reverb

| Parameter | Range | Default |
|---|---:|---:|
| room size | 0 to 1 | 0.5 |
| damping | 0 to 1 | 0.5 |
| stereo width | 0 to 1 | 1 |
| mix | 0 to 1 | 0.25 |

Use the canonical Freeverb topology at 48 kHz: eight parallel feedback combs followed by four serial allpasses per channel.

```text
left combs:     1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617
right combs:    left + 23
left allpasses: 556, 441, 341, 225
right allpasses:left + 23
input gain:     0.015
comb feedback:  0.7 + 0.28 * room_size
comb damping:   0.4 * damping
allpass feedback: 0.5
```

Apply Freeverb's stereo width matrix before constant-power dry/wet mixing. Latency is zero. Estimate decay below -80 dB from the longest comb and current feedback, include one traversal of the allpass path, and clamp the aggregate chain tail to 30 seconds.

### 6.5 Stereo delay/echo

| Parameter | Range | Default |
|---|---:|---:|
| left delay | 1 to 2,000 ms | 250 ms |
| right delay | 1 to 2,000 ms | 375 ms |
| feedback | 0 to 0.9 | 0.35 |
| feedback low-pass | 200 to 20,000 Hz | 8,000 Hz |
| mix | 0 to 1 | 0.25 |
| ping-pong | false / true | false |

Allocate each channel's ring for 2,000 ms at 48 kHz plus four guard samples in `prepare`. Read fractional positions with four-point Hermite interpolation. Delay-time changes assign the new target to an inactive tap and equal-power crossfade over 2,400 frames; subsequent updates during a transition retain only the latest pending target.

Place a one-pole low-pass in the feedback path using `a = exp(-2*pi*cutoff/sample_rate)`. Normal mode feeds each channel back to itself; ping-pong cross-feeds channels. Crossfade the routing matrix over 20 ms. Clamp feedback before processing.

Latency is zero. Tail equals the longer delay multiplied by the number of repeats required for feedback to decay below -80 dB; feedback zero still reports one delay period. Clamp aggregate chain tail to 30 seconds.

All wet/dry controls use constant-power coefficients:

```text
dry = cos(mix * pi/2)
wet = sin(mix * pi/2)
```

## 7. Project persistence and compatibility

`Project` and `ProjectFile` own `master_audio_effects: AudioEffectChainConfig`. The `.nexp` format advances from version 1 to version 2.

Before typed v2 deserialization, loaders for versions 0 and 1 inject `AudioEffectChainConfig::legacy_default_master()` and rewrite the JSON version to 2. New projects also begin with that compatibility slot, preserving Nexir's current default master sound. A future version remains an error.

The chain participates in save/load, byte-identical resave, autosave, and UI undo/redo. Runtime processors never enter project state or history snapshots.

## 8. Preview and export architecture

### Export

Export decodes source PCM as it does today but processes bounded master blocks rather than allocating a full-program left/right pair. Each block is cleared, intersecting decoded clip ranges are mixed into it, then the shared `AudioEffectChain` runs. Initial chain latency is discarded; zero input renders the bounded tail; only the final codec frame is padded. The unconditional `soft_limit_buffer` calls are removed because migrated projects obtain identical behavior through `LegacySoftLimiter`.

### Preview

A background preview audio renderer owns the master `AudioEffectChain`, preallocated planar/interleaved scratch, and one SPSC master output ring. Existing decoder workers write clip audio to source rings. The renderer sums them into master blocks, applies the chain, and writes processed interleaved audio to the master ring.

The CPAL callback reads only this ring, zero-fills underruns, handles latency pre-roll, and advances the clock. It never locks a bus list, mixes clips, allocates, or invokes processors.

Scalar configuration changes are applied between blocks and smoothed by processors. Structural changes prepare a replacement chain off-thread, swap it at a block boundary, and return the old chain to a non-real-time owner for destruction.

Preview/export parity means equal output within `1e-6` when the same planar master PCM and configuration are processed under different legal block partitions. It does not promise byte-identical output from independently scheduled FFmpeg decoders.

## 9. UI

The selected clip's Audio inspector gains a Master Effects editor; selection is only the inspector entry point and does not make effects clip-local. Each slot exposes enable/bypass, name, move up/down, remove, latency, estimated tail, and type-specific controls using section 6 ranges. The Add menu exposes the five new effects only. `LegacySoftLimiter` is shown as a removable compatibility slot without parameters.

Pure mutation helpers are tested independently. Each meaningful edit records one history snapshot before replacing configuration. Numeric dragging records one snapshot at drag start, not one per frame.

## 10. Verification and release gate

Every processor test suite covers defaults, parameter boundaries, deterministic reset, arbitrary legal block partitions, finite silence/denormals/full-scale input, stereo linking where applicable, and update smoothing. Dedicated tests cover transfer curves, true-peak ceiling, WOLA reconstruction and estimator rotation, Freeverb decay/decorrelation, delay interpolation/routing/crossfades, bypass latency, chain order, serialization migration, export latency/tails, CPAL underruns/pre-roll, and preview/export parity.

A release benchmark runs 1,024-frame blocks at 48 kHz over deterministic noise, impulses, and near-Nyquist tones. It measures each effect, a representative chain (`NoiseReduction -> Compressor -> Delay -> Reverb -> TruePeakLimiter`), and the full preview graph. After two seconds of warmup, five repetitions each process at least ten seconds. It reports CPU/OS, checksum, P50/P95/P99 block time, median real-time factor, repetition min/max, and allocations counted strictly around `process`.

Release acceptance requires zero allocations during processing and representative-chain P99 below 10.667 ms, half of the 21.333 ms deadline for a 1,024-frame block.

## 11. References

- JUCE `ProcessSpec`: https://docs.juce.com/master/structdsp_1_1ProcessSpec.html
- JUCE `SmoothedValue`: https://docs.juce.com/master/classjuce_1_1SmoothedValue.html
- JUCE `DryWetMixer`: https://docs.juce.com/master/classjuce_1_1dsp_1_1DryWetMixer.html
- JUCE `DelayLine`: https://docs.juce.com/master/classjuce_1_1dsp_1_1DelayLine.html
- JUCE `Oversampling`: https://docs.juce.com/master/classjuce_1_1dsp_1_1Oversampling.html
- JUCE `ProcessorChain`: https://docs.juce.com/master/classdsp_1_1ProcessorChain.html
- ITU-R BS.1770-5: https://www.itu.int/rec/R-REC-BS.1770-5-202311-I/en
- EBU R 128: https://tech.ebu.ch/publications/r128
- Freeverb reference implementation: https://github.com/sinshu/freeverb
