//! `#![no_std]` 50 Hz smoothed 6-foot contact estimator from real STS3215 currents & tracking error.

use crate::config::NUM_DOF;
use crate::sts3215::BusFeedback;

#[derive(Debug, Clone, Copy)]
pub struct FootContactEstimator {
    ema: [f32; 6],
    alpha: f32,
}

impl Default for FootContactEstimator {
    fn default() -> Self {
        Self::new(0.25)
    }
}

impl FootContactEstimator {
    pub const fn new(alpha: f32) -> Self {
        Self {
            ema: [1.0; 6],
            alpha,
        }
    }

    pub fn update(&mut self, fb: &BusFeedback, targets: &[f32; NUM_DOF]) -> [f32; 6] {
        for leg in 0..6 {
            let hip_idx = leg * 3 + 1;
            let knee_idx = leg * 3 + 2;
            let load_a = fb.currents_a[hip_idx].abs() + fb.currents_a[knee_idx].abs();
            let err_rad = (targets[hip_idx] - fb.joint_pos[hip_idx]).abs()
                + (targets[knee_idx] - fb.joint_pos[knee_idx]).abs();
            // Stance legs carry body weight (> 0.35 A combined or > 0.04 rad holding deflection)
            let raw_contact = if load_a > 0.35 || err_rad > 0.04 {
                1.0
            } else {
                0.0
            };
            self.ema[leg] = self.alpha * raw_contact + (1.0 - self.alpha) * self.ema[leg];
        }
        self.ema
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::DEFAULT_POSE_RAD;

    #[test]
    fn foot_contact_separates_stance_load_from_swing() {
        let mut est = FootContactEstimator::new(0.5);
        let mut fb = BusFeedback::default();
        fb.currents_a[1] = 0.45; // L1 stance load
        fb.currents_a[4] = 0.05; // R1 swing
        let out = est.update(&fb, &DEFAULT_POSE_RAD);
        assert!(out[0] > 0.8);
        assert!(out[1] < 0.6);
    }
}
