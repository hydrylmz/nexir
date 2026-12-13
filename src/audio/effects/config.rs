use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::error::Error;
use std::fmt;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectorMode {
    Peak,
    Rms,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompressorConfig {
    pub detector: DetectorMode,
    pub threshold_db: f32,
    pub ratio: f32,
    pub knee_db: f32,
    pub attack_ms: f32,
    pub release_ms: f32,
    pub makeup_db: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TruePeakLimiterConfig {
    pub ceiling_dbtp: f32,
    pub release_ms: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NoiseReductionConfig {
    pub threshold_above_estimate_db: f32,
    pub maximum_reduction_db: f32,
    pub gain_attack_ms: f32,
    pub gain_release_ms: f32,
    pub frequency_smoothing_radius: u8,
    pub mix_ratio: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReverbConfig {
    pub room_size: f32,
    pub damping: f32,
    pub stereo_width: f32,
    pub mix_ratio: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DelayConfig {
    pub left_delay_ms: f32,
    pub right_delay_ms: f32,
    pub feedback: f32,
    pub feedback_low_pass_hz: f32,
    pub mix_ratio: f32,
    pub ping_pong: bool,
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AudioConfigError {
    DuplicateId(AudioEffectId),
    MissingId(AudioEffectId),
    InvalidIndex(usize),
    NonFinite { parameter: &'static str },
    OutOfRange { parameter: &'static str },
    IdOverflow,
}

impl fmt::Display for AudioConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateId(id) => write!(formatter, "duplicate audio effect id {}", id.0),
            Self::MissingId(id) => write!(formatter, "audio effect id {} was not found", id.0),
            Self::InvalidIndex(index) => {
                write!(formatter, "audio effect index {index} is out of range")
            }
            Self::NonFinite { parameter } => write!(formatter, "{parameter} must be finite"),
            Self::OutOfRange { parameter } => write!(formatter, "{parameter} is out of range"),
            Self::IdOverflow => formatter.write_str("audio effect id overflow"),
        }
    }
}

impl Error for AudioConfigError {}

fn default_true() -> bool {
    true
}

impl Default for CompressorConfig {
    fn default() -> Self {
        Self {
            detector: DetectorMode::Rms,
            threshold_db: -18.0,
            ratio: 4.0,
            knee_db: 6.0,
            attack_ms: 10.0,
            release_ms: 100.0,
            makeup_db: 0.0,
        }
    }
}

impl Default for TruePeakLimiterConfig {
    fn default() -> Self {
        Self {
            ceiling_dbtp: -1.0,
            release_ms: 100.0,
        }
    }
}

impl Default for NoiseReductionConfig {
    fn default() -> Self {
        Self {
            threshold_above_estimate_db: 6.0,
            maximum_reduction_db: 18.0,
            gain_attack_ms: 10.0,
            gain_release_ms: 120.0,
            frequency_smoothing_radius: 2,
            mix_ratio: 1.0,
        }
    }
}

impl Default for ReverbConfig {
    fn default() -> Self {
        Self {
            room_size: 0.5,
            damping: 0.5,
            stereo_width: 1.0,
            mix_ratio: 0.25,
        }
    }
}

impl Default for DelayConfig {
    fn default() -> Self {
        Self {
            left_delay_ms: 250.0,
            right_delay_ms: 375.0,
            feedback: 0.35,
            feedback_low_pass_hz: 8_000.0,
            mix_ratio: 0.25,
            ping_pong: false,
        }
    }
}

impl AudioEffectKind {
    fn default_config(self) -> AudioEffectConfig {
        match self {
            Self::Compressor => AudioEffectConfig::Compressor(CompressorConfig::default()),
            Self::TruePeakLimiter => {
                AudioEffectConfig::TruePeakLimiter(TruePeakLimiterConfig::default())
            }
            Self::NoiseReduction => {
                AudioEffectConfig::NoiseReduction(NoiseReductionConfig::default())
            }
            Self::Reverb => AudioEffectConfig::Reverb(ReverbConfig::default()),
            Self::Delay => AudioEffectConfig::Delay(DelayConfig::default()),
        }
    }
}

impl AudioEffectChainConfig {
    pub fn add(&mut self, kind: AudioEffectKind) -> Result<AudioEffectId, AudioConfigError> {
        let id = AudioEffectId(self.next_id);
        let next_id = self
            .next_id
            .checked_add(1)
            .ok_or(AudioConfigError::IdOverflow)?;
        self.slots.push(AudioEffectSlot {
            id,
            enabled: true,
            effect: kind.default_config(),
        });
        self.next_id = next_id;
        Ok(id)
    }

    pub fn remove(&mut self, id: AudioEffectId) -> Result<(), AudioConfigError> {
        let index = self
            .slots
            .iter()
            .position(|slot| slot.id == id)
            .ok_or(AudioConfigError::MissingId(id))?;
        self.slots.remove(index);
        Ok(())
    }

    pub fn move_slot(
        &mut self,
        id: AudioEffectId,
        new_index: usize,
    ) -> Result<(), AudioConfigError> {
        if new_index >= self.slots.len() {
            return Err(AudioConfigError::InvalidIndex(new_index));
        }
        let old_index = self
            .slots
            .iter()
            .position(|slot| slot.id == id)
            .ok_or(AudioConfigError::MissingId(id))?;
        if old_index != new_index {
            let slot = self.slots.remove(old_index);
            self.slots.insert(new_index, slot);
        }
        Ok(())
    }

    pub fn slot_mut(&mut self, id: AudioEffectId) -> Option<&mut AudioEffectSlot> {
        self.slots.iter_mut().find(|slot| slot.id == id)
    }

    pub fn validate(&self) -> Result<(), AudioConfigError> {
        let mut ids = HashSet::with_capacity(self.slots.len());
        for slot in &self.slots {
            if !ids.insert(slot.id) {
                return Err(AudioConfigError::DuplicateId(slot.id));
            }
            slot.effect.validate()?;
        }
        self.required_next_id()?;
        Ok(())
    }

    pub fn repair_next_id(&mut self) -> Result<(), AudioConfigError> {
        self.next_id = self.next_id.max(self.required_next_id()?);
        Ok(())
    }

    pub fn legacy_default_master() -> Self {
        Self {
            slots: vec![AudioEffectSlot {
                id: AudioEffectId(0),
                enabled: true,
                effect: AudioEffectConfig::LegacySoftLimiter,
            }],
            next_id: 1,
        }
    }

    fn required_next_id(&self) -> Result<u64, AudioConfigError> {
        match self.slots.iter().map(|slot| slot.id.0).max() {
            Some(maximum) => maximum.checked_add(1).ok_or(AudioConfigError::IdOverflow),
            None => Ok(0),
        }
    }
}

impl AudioEffectConfig {
    fn validate(&self) -> Result<(), AudioConfigError> {
        match self {
            Self::Compressor(config) => {
                finite_range("compressor.threshold_db", config.threshold_db, -60.0, 0.0)?;
                finite_range("compressor.ratio", config.ratio, 1.0, 20.0)?;
                finite_range("compressor.knee_db", config.knee_db, 0.0, 24.0)?;
                finite_range("compressor.attack_ms", config.attack_ms, 0.1, 200.0)?;
                finite_range("compressor.release_ms", config.release_ms, 10.0, 2_000.0)?;
                finite_range("compressor.makeup_db", config.makeup_db, -12.0, 24.0)
            }
            Self::TruePeakLimiter(config) => {
                finite_range(
                    "true_peak_limiter.ceiling_dbtp",
                    config.ceiling_dbtp,
                    -12.0,
                    0.0,
                )?;
                finite_range(
                    "true_peak_limiter.release_ms",
                    config.release_ms,
                    20.0,
                    1_000.0,
                )
            }
            Self::NoiseReduction(config) => {
                finite_range(
                    "noise_reduction.threshold_above_estimate_db",
                    config.threshold_above_estimate_db,
                    -10.0,
                    30.0,
                )?;
                finite_range(
                    "noise_reduction.maximum_reduction_db",
                    config.maximum_reduction_db,
                    0.0,
                    40.0,
                )?;
                finite_range(
                    "noise_reduction.gain_attack_ms",
                    config.gain_attack_ms,
                    1.0,
                    100.0,
                )?;
                finite_range(
                    "noise_reduction.gain_release_ms",
                    config.gain_release_ms,
                    20.0,
                    1_000.0,
                )?;
                integer_range(
                    "noise_reduction.frequency_smoothing_radius",
                    config.frequency_smoothing_radius,
                    0,
                    4,
                )?;
                finite_range("noise_reduction.mix_ratio", config.mix_ratio, 0.0, 1.0)
            }
            Self::Reverb(config) => {
                finite_range("reverb.room_size", config.room_size, 0.0, 1.0)?;
                finite_range("reverb.damping", config.damping, 0.0, 1.0)?;
                finite_range("reverb.stereo_width", config.stereo_width, 0.0, 1.0)?;
                finite_range("reverb.mix_ratio", config.mix_ratio, 0.0, 1.0)
            }
            Self::Delay(config) => {
                finite_range("delay.left_delay_ms", config.left_delay_ms, 1.0, 2_000.0)?;
                finite_range("delay.right_delay_ms", config.right_delay_ms, 1.0, 2_000.0)?;
                finite_range("delay.feedback", config.feedback, 0.0, 0.9)?;
                finite_range(
                    "delay.feedback_low_pass_hz",
                    config.feedback_low_pass_hz,
                    200.0,
                    20_000.0,
                )?;
                finite_range("delay.mix_ratio", config.mix_ratio, 0.0, 1.0)
            }
            Self::LegacySoftLimiter => Ok(()),
        }
    }
}

fn finite_range(
    parameter: &'static str,
    value: f32,
    minimum: f32,
    maximum: f32,
) -> Result<(), AudioConfigError> {
    if !value.is_finite() {
        Err(AudioConfigError::NonFinite { parameter })
    } else if !(minimum..=maximum).contains(&value) {
        Err(AudioConfigError::OutOfRange { parameter })
    } else {
        Ok(())
    }
}

fn integer_range(
    parameter: &'static str,
    value: u8,
    minimum: u8,
    maximum: u8,
) -> Result<(), AudioConfigError> {
    if !(minimum..=maximum).contains(&value) {
        Err(AudioConfigError::OutOfRange { parameter })
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_validate_and_add_remove_move_preserves_ids() {
        let mut chain = AudioEffectChainConfig::default();
        let compressor = chain.add(AudioEffectKind::Compressor).unwrap();
        let delay = chain.add(AudioEffectKind::Delay).unwrap();
        assert_ne!(compressor, delay);
        chain.move_slot(delay, 0).unwrap();
        chain.remove(compressor).unwrap();
        assert_eq!(
            chain.slots.iter().map(|slot| slot.id).collect::<Vec<_>>(),
            vec![delay]
        );
        assert_eq!(
            chain.add(AudioEffectKind::Reverb).unwrap(),
            AudioEffectId(2)
        );
        chain.validate().unwrap();
    }

    #[test]
    fn duplicate_ids_and_non_finite_parameters_are_rejected() {
        let mut chain = AudioEffectChainConfig::default();
        let id = chain.add(AudioEffectKind::Compressor).unwrap();
        chain.slots.push(chain.slots[0].clone());
        assert!(matches!(
            chain.validate(),
            Err(AudioConfigError::DuplicateId(value)) if value == id
        ));
        chain.slots.pop();
        if let AudioEffectConfig::Compressor(config) = &mut chain.slots[0].effect {
            config.threshold_db = f32::NAN;
        }
        assert!(matches!(
            chain.validate(),
            Err(AudioConfigError::NonFinite { .. })
        ));
    }

    #[test]
    fn defaults_match_the_specification() {
        let compressor = CompressorConfig::default();
        assert_eq!(compressor.detector, DetectorMode::Rms);
        assert_eq!(compressor.threshold_db, -18.0);
        assert_eq!(compressor.ratio, 4.0);
        assert_eq!(compressor.knee_db, 6.0);
        assert_eq!(compressor.attack_ms, 10.0);
        assert_eq!(compressor.release_ms, 100.0);
        assert_eq!(compressor.makeup_db, 0.0);

        let limiter = TruePeakLimiterConfig::default();
        assert_eq!(limiter.ceiling_dbtp, -1.0);
        assert_eq!(limiter.release_ms, 100.0);

        let noise_reduction = NoiseReductionConfig::default();
        assert_eq!(noise_reduction.threshold_above_estimate_db, 6.0);
        assert_eq!(noise_reduction.maximum_reduction_db, 18.0);
        assert_eq!(noise_reduction.gain_attack_ms, 10.0);
        assert_eq!(noise_reduction.gain_release_ms, 120.0);
        assert_eq!(noise_reduction.frequency_smoothing_radius, 2);
        assert_eq!(noise_reduction.mix_ratio, 1.0);

        let reverb = ReverbConfig::default();
        assert_eq!(reverb.room_size, 0.5);
        assert_eq!(reverb.damping, 0.5);
        assert_eq!(reverb.stereo_width, 1.0);
        assert_eq!(reverb.mix_ratio, 0.25);

        let delay = DelayConfig::default();
        assert_eq!(delay.left_delay_ms, 250.0);
        assert_eq!(delay.right_delay_ms, 375.0);
        assert_eq!(delay.feedback, 0.35);
        assert_eq!(delay.feedback_low_pass_hz, 8_000.0);
        assert_eq!(delay.mix_ratio, 0.25);
        assert!(!delay.ping_pong);
    }

    #[test]
    fn every_default_and_inclusive_range_boundary_validates() {
        let effects = [
            AudioEffectConfig::Compressor(CompressorConfig::default()),
            AudioEffectConfig::TruePeakLimiter(TruePeakLimiterConfig::default()),
            AudioEffectConfig::NoiseReduction(NoiseReductionConfig::default()),
            AudioEffectConfig::Reverb(ReverbConfig::default()),
            AudioEffectConfig::Delay(DelayConfig::default()),
            AudioEffectConfig::LegacySoftLimiter,
        ];
        for effect in effects {
            effect.validate().unwrap();
        }

        for threshold_db in [-60.0, 0.0] {
            AudioEffectConfig::Compressor(CompressorConfig {
                threshold_db,
                ratio: if threshold_db < 0.0 { 1.0 } else { 20.0 },
                knee_db: if threshold_db < 0.0 { 0.0 } else { 24.0 },
                attack_ms: if threshold_db < 0.0 { 0.1 } else { 200.0 },
                release_ms: if threshold_db < 0.0 { 10.0 } else { 2_000.0 },
                makeup_db: if threshold_db < 0.0 { -12.0 } else { 24.0 },
                ..Default::default()
            })
            .validate()
            .unwrap();
        }
        AudioEffectConfig::TruePeakLimiter(TruePeakLimiterConfig {
            ceiling_dbtp: -12.0,
            release_ms: 20.0,
        })
        .validate()
        .unwrap();
        AudioEffectConfig::TruePeakLimiter(TruePeakLimiterConfig {
            ceiling_dbtp: 0.0,
            release_ms: 1_000.0,
        })
        .validate()
        .unwrap();
        AudioEffectConfig::NoiseReduction(NoiseReductionConfig {
            threshold_above_estimate_db: -10.0,
            maximum_reduction_db: 0.0,
            gain_attack_ms: 1.0,
            gain_release_ms: 20.0,
            frequency_smoothing_radius: 0,
            mix_ratio: 0.0,
        })
        .validate()
        .unwrap();
        AudioEffectConfig::NoiseReduction(NoiseReductionConfig {
            threshold_above_estimate_db: 30.0,
            maximum_reduction_db: 40.0,
            gain_attack_ms: 100.0,
            gain_release_ms: 1_000.0,
            frequency_smoothing_radius: 4,
            mix_ratio: 1.0,
        })
        .validate()
        .unwrap();
        AudioEffectConfig::Reverb(ReverbConfig {
            room_size: 0.0,
            damping: 0.0,
            stereo_width: 0.0,
            mix_ratio: 0.0,
        })
        .validate()
        .unwrap();
        AudioEffectConfig::Reverb(ReverbConfig {
            room_size: 1.0,
            damping: 1.0,
            stereo_width: 1.0,
            mix_ratio: 1.0,
        })
        .validate()
        .unwrap();
        AudioEffectConfig::Delay(DelayConfig {
            left_delay_ms: 1.0,
            right_delay_ms: 1.0,
            feedback: 0.0,
            feedback_low_pass_hz: 200.0,
            mix_ratio: 0.0,
            ping_pong: false,
        })
        .validate()
        .unwrap();
        AudioEffectConfig::Delay(DelayConfig {
            left_delay_ms: 2_000.0,
            right_delay_ms: 2_000.0,
            feedback: 0.9,
            feedback_low_pass_hz: 20_000.0,
            mix_ratio: 1.0,
            ping_pong: true,
        })
        .validate()
        .unwrap();
    }

    #[test]
    fn out_of_range_values_are_rejected() {
        let cases = [
            AudioEffectConfig::Compressor(CompressorConfig {
                ratio: 20.1,
                ..Default::default()
            }),
            AudioEffectConfig::TruePeakLimiter(TruePeakLimiterConfig {
                ceiling_dbtp: 0.1,
                ..Default::default()
            }),
            AudioEffectConfig::NoiseReduction(NoiseReductionConfig {
                frequency_smoothing_radius: 5,
                ..Default::default()
            }),
            AudioEffectConfig::Reverb(ReverbConfig {
                room_size: -0.1,
                ..Default::default()
            }),
            AudioEffectConfig::Delay(DelayConfig {
                feedback: 0.91,
                ..Default::default()
            }),
        ];
        for effect in cases {
            assert!(matches!(
                effect.validate(),
                Err(AudioConfigError::OutOfRange { .. })
            ));
        }
    }

    #[test]
    fn missing_ids_and_invalid_moves_do_not_mutate_the_chain() {
        let mut chain = AudioEffectChainConfig::default();
        let id = chain.add(AudioEffectKind::Delay).unwrap();
        let original = chain.clone();
        assert_eq!(
            chain.remove(AudioEffectId(99)),
            Err(AudioConfigError::MissingId(AudioEffectId(99)))
        );
        assert_eq!(chain, original);
        assert_eq!(
            chain.move_slot(AudioEffectId(99), 0),
            Err(AudioConfigError::MissingId(AudioEffectId(99)))
        );
        assert_eq!(chain, original);
        assert_eq!(
            chain.move_slot(id, 1),
            Err(AudioConfigError::InvalidIndex(1))
        );
        assert_eq!(chain, original);
    }

    #[test]
    fn repair_advances_next_id_without_reusing_or_renumbering_ids() {
        let mut chain: AudioEffectChainConfig =
            serde_json::from_str(r#"{"slots":[{"id":7,"effect":{"type":"legacy_soft_limiter"}}]}"#)
                .unwrap();
        assert_eq!(chain.slots[0].id, AudioEffectId(7));
        chain.repair_next_id().unwrap();
        assert_eq!(
            chain.add(AudioEffectKind::Compressor).unwrap(),
            AudioEffectId(8)
        );
    }

    #[test]
    fn maximum_id_reports_overflow_without_mutation() {
        let mut chain: AudioEffectChainConfig = serde_json::from_str(&format!(
            r#"{{"slots":[{{"id":{},"effect":{{"type":"legacy_soft_limiter"}}}}]}}"#,
            u64::MAX
        ))
        .unwrap();
        let original = chain.clone();
        assert_eq!(chain.repair_next_id(), Err(AudioConfigError::IdOverflow));
        assert_eq!(chain, original);
        assert_eq!(chain.validate(), Err(AudioConfigError::IdOverflow));
    }

    #[test]
    fn adding_at_maximum_next_id_reports_overflow_without_mutation() {
        let mut chain: AudioEffectChainConfig =
            serde_json::from_str(&format!(r#"{{"slots":[],"next_id":{}}}"#, u64::MAX)).unwrap();
        let original = chain.clone();
        assert_eq!(
            chain.add(AudioEffectKind::Compressor),
            Err(AudioConfigError::IdOverflow)
        );
        assert_eq!(chain, original);
    }

    #[test]
    fn legacy_default_has_one_removable_compatibility_slot() {
        let mut chain = AudioEffectChainConfig::legacy_default_master();
        assert_eq!(chain.slots.len(), 1);
        assert_eq!(chain.slots[0].id, AudioEffectId(0));
        assert!(chain.slots[0].enabled);
        assert_eq!(chain.slots[0].effect, AudioEffectConfig::LegacySoftLimiter);
        chain.remove(AudioEffectId(0)).unwrap();
        assert_eq!(chain.add(AudioEffectKind::Delay).unwrap(), AudioEffectId(1));
    }

    #[test]
    fn serde_defaults_enabled_and_preserves_tagged_configuration() {
        let chain = AudioEffectChainConfig::legacy_default_master();
        let value = serde_json::to_value(&chain).unwrap();
        assert_eq!(value["slots"][0]["effect"]["type"], "legacy_soft_limiter");

        let slot: AudioEffectSlot = serde_json::from_str(
            r#"{"id":3,"effect":{"type":"compressor","params":{"detector":"rms","threshold_db":-18.0,"ratio":4.0,"knee_db":6.0,"attack_ms":10.0,"release_ms":100.0,"makeup_db":0.0}}}"#,
        )
        .unwrap();
        assert!(slot.enabled);
        assert!(matches!(slot.effect, AudioEffectConfig::Compressor(_)));
    }
}
