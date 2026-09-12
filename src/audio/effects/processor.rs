use super::config::AudioEffectConfig;
use std::error::Error;
use std::fmt;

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

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AudioProcessError {
    InvalidSampleRate(u32),
    InvalidChannelCount(usize),
    InvalidMaxBlockFrames(usize),
    InvalidConfiguration(&'static str),
    UnsupportedEffect(&'static str),
}

impl fmt::Display for AudioProcessError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSampleRate(rate) => {
                write!(formatter, "unsupported audio sample rate {rate} Hz")
            }
            Self::InvalidChannelCount(channels) => {
                write!(formatter, "unsupported audio channel count {channels}")
            }
            Self::InvalidMaxBlockFrames(frames) => {
                write!(formatter, "invalid maximum audio block length {frames}")
            }
            Self::InvalidConfiguration(message) => {
                write!(formatter, "invalid audio effect configuration: {message}")
            }
            Self::UnsupportedEffect(effect) => {
                write!(formatter, "unsupported audio effect: {effect}")
            }
        }
    }
}

impl Error for AudioProcessError {}

impl ProcessSpec {
    pub const fn internal() -> Self {
        Self {
            sample_rate: AUDIO_SAMPLE_RATE,
            channels: AUDIO_CHANNELS,
            max_block_frames: MAX_BLOCK_FRAMES,
        }
    }

    pub fn validate(self) -> Result<(), AudioProcessError> {
        if self.sample_rate != AUDIO_SAMPLE_RATE {
            return Err(AudioProcessError::InvalidSampleRate(self.sample_rate));
        }
        if self.channels != AUDIO_CHANNELS {
            return Err(AudioProcessError::InvalidChannelCount(self.channels));
        }
        if !(1..=MAX_BLOCK_FRAMES).contains(&self.max_block_frames) {
            return Err(AudioProcessError::InvalidMaxBlockFrames(
                self.max_block_frames,
            ));
        }
        Ok(())
    }
}

pub fn sanitize_sample(sample: f32) -> f32 {
    if !sample.is_finite() || sample.abs() < 1e-20 {
        0.0
    } else {
        sample
    }
}

pub trait AudioProcessor: Send {
    fn prepare(&mut self, spec: ProcessSpec) -> Result<(), AudioProcessError>;
    fn process(&mut self, left: &mut [f32], right: &mut [f32]);
    fn update_config(&mut self, config: &AudioEffectConfig) -> Result<(), AudioProcessError>;
    fn reset(&mut self);
    fn latency_frames(&self) -> usize;
    fn tail_frames(&self) -> usize;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_spec_accepts_only_the_fixed_internal_format() {
        assert!(ProcessSpec::internal().validate().is_ok());
        assert!(ProcessSpec {
            sample_rate: 44_100,
            ..ProcessSpec::internal()
        }
        .validate()
        .is_err());
        assert!(ProcessSpec {
            channels: 1,
            ..ProcessSpec::internal()
        }
        .validate()
        .is_err());
        assert!(ProcessSpec {
            max_block_frames: 2_049,
            ..ProcessSpec::internal()
        }
        .validate()
        .is_err());
    }

    #[test]
    fn process_spec_rejects_zero_maximum_block_length() {
        assert!(ProcessSpec {
            max_block_frames: 0,
            ..ProcessSpec::internal()
        }
        .validate()
        .is_err());
    }

    #[test]
    fn sanitize_sample_blocks_non_finite_state_poisoning() {
        assert_eq!(sanitize_sample(f32::NAN), 0.0);
        assert_eq!(sanitize_sample(f32::INFINITY), 0.0);
        assert_eq!(sanitize_sample(f32::NEG_INFINITY), 0.0);
        assert_eq!(sanitize_sample(0.25), 0.25);
    }

    #[test]
    fn sanitize_sample_flushes_tiny_magnitudes() {
        assert_eq!(sanitize_sample(0.0), 0.0);
        assert_eq!(sanitize_sample(0.5e-20), 0.0);
        assert_eq!(sanitize_sample(-0.5e-20), 0.0);
        assert_eq!(sanitize_sample(1.0e-20), 1.0e-20);
        assert_eq!(sanitize_sample(-1.0e-20), -1.0e-20);
    }
}
