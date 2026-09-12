#[derive(Clone, Copy, Debug)]
pub struct OnePoleSmoother {
    current: f32,
    target: f32,
    coefficient: f32,
}

impl OnePoleSmoother {
    pub fn new(value: f32) -> Self {
        Self {
            current: value,
            target: value,
            coefficient: 0.0,
        }
    }

    pub fn set_target(&mut self, value: f32, milliseconds: f32, sample_rate: f32) {
        self.target = value;
        if milliseconds <= 0.0 || sample_rate <= 0.0 {
            self.current = value;
            self.coefficient = 0.0;
        } else {
            let time_samples = milliseconds * 0.001 * sample_rate;
            self.coefficient = (-1.0 / time_samples).exp();
        }
    }

    pub fn next(&mut self) -> f32 {
        if self.coefficient == 0.0 {
            self.current = self.target;
        } else {
            self.current = self.target + self.coefficient * (self.current - self.target);
            if (self.current - self.target).abs() < 1e-20 {
                self.current = self.target;
            }
        }
        self.current
    }

    pub fn reset(&mut self, value: f32) {
        self.current = value;
        self.target = value;
        self.coefficient = 0.0;
    }

    pub fn current(&self) -> f32 {
        self.current
    }

    pub fn target(&self) -> f32 {
        self.target
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EqualPowerTransition {
    total_frames: usize,
    current_frame: usize,
    start_enabled: bool,
    end_enabled: bool,
}

impl EqualPowerTransition {
    pub fn new(total_frames: usize) -> Self {
        Self {
            total_frames,
            current_frame: total_frames,
            start_enabled: false,
            end_enabled: false,
        }
    }

    pub fn start(&mut self, from: bool, to: bool) {
        self.start_enabled = from;
        self.end_enabled = to;
        self.current_frame = if from == to { self.total_frames } else { 0 };
    }

    pub fn next(&mut self) -> (f32, f32) {
        if !self.is_transitioning() {
            return enabled_gains(self.end_enabled);
        }
        if self.current_frame == 0 {
            self.current_frame += 1;
            return enabled_gains(self.start_enabled);
        }

        let progress = self.current_frame as f32 / self.total_frames as f32;
        let angle = progress * std::f32::consts::FRAC_PI_2;
        let (from_gain, to_gain) = (angle.cos(), angle.sin());
        self.current_frame += 1;

        if self.start_enabled {
            (to_gain, from_gain)
        } else {
            (from_gain, to_gain)
        }
    }

    pub fn reset(&mut self, enabled: bool) {
        self.start_enabled = enabled;
        self.end_enabled = enabled;
        self.current_frame = self.total_frames;
    }

    pub fn is_transitioning(&self) -> bool {
        self.current_frame < self.total_frames
    }
}

fn enabled_gains(enabled: bool) -> (f32, f32) {
    if enabled {
        (0.0, 1.0)
    } else {
        (1.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_power_transition_has_exact_duration_and_endpoints() {
        let mut transition = EqualPowerTransition::new(480);
        transition.start(false, true);
        assert_eq!(transition.next(), (1.0, 0.0));
        for _ in 1..480 {
            transition.next();
        }
        assert_eq!(transition.next(), (0.0, 1.0));
        assert!(!transition.is_transitioning());
    }

    #[test]
    fn equal_power_transition_uses_constant_power() {
        let mut transition = EqualPowerTransition::new(480);
        transition.start(false, true);
        for _ in 0..480 {
            let (dry, wet) = transition.next();
            assert!((dry * dry + wet * wet - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn transition_restart_and_reset_are_deterministic() {
        let mut transition = EqualPowerTransition::new(4);
        transition.start(false, true);
        assert_eq!(transition.next(), (1.0, 0.0));
        transition.next();
        transition.start(true, false);
        assert_eq!(transition.next(), (0.0, 1.0));
        for _ in 1..4 {
            transition.next();
        }
        assert_eq!(transition.next(), (1.0, 0.0));
        transition.reset(true);
        assert_eq!(transition.next(), (0.0, 1.0));
        assert!(!transition.is_transitioning());
    }

    #[test]
    fn transition_is_independent_of_call_partitioning() {
        fn render(parts: &[usize]) -> Vec<(f32, f32)> {
            let mut transition = EqualPowerTransition::new(12);
            transition.start(false, true);
            let mut values = Vec::new();
            for &part in parts {
                for _ in 0..part {
                    values.push(transition.next());
                }
            }
            values
        }

        assert_eq!(render(&[12]), render(&[1, 2, 3, 6]));
    }

    #[test]
    fn one_pole_smoother_targets_resets_and_changes_immediately() {
        let mut smoother = OnePoleSmoother::new(0.25);
        assert_eq!(smoother.next(), 0.25);
        smoother.set_target(1.0, 20.0, 48_000.0);
        let first = smoother.next();
        assert!(first > 0.25 && first < 1.0);
        smoother.reset(-0.5);
        assert_eq!(smoother.next(), -0.5);
        smoother.set_target(0.75, 0.0, 48_000.0);
        assert_eq!(smoother.next(), 0.75);
    }

    #[test]
    fn one_pole_reaches_one_time_constant_after_twenty_milliseconds() {
        let mut smoother = OnePoleSmoother::new(0.0);
        smoother.set_target(1.0, 20.0, 48_000.0);
        let mut value = 0.0;
        for _ in 0..960 {
            value = smoother.next();
        }
        assert!((value - (1.0 - (-1.0_f32).exp())).abs() < 1e-5);
    }

    #[test]
    fn one_pole_smoother_is_independent_of_call_partitioning() {
        fn render(parts: &[usize]) -> Vec<f32> {
            let mut smoother = OnePoleSmoother::new(0.0);
            smoother.set_target(1.0, 20.0, 48_000.0);
            let mut values = Vec::new();
            for &part in parts {
                for _ in 0..part {
                    values.push(smoother.next());
                }
            }
            values
        }

        assert_eq!(render(&[64]), render(&[1, 17, 5, 41]));
    }
}
