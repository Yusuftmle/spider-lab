//! `#![no_std]` per-joint slew-rate limiter to protect servo gears, cables, and battery from step jumps.

use crate::config::{DEFAULT_POSE_RAD, NUM_DOF};

#[derive(Debug, Clone, Copy)]
pub struct SlewRateLimiter {
    max_delta_rad: f32,
    prev_target: [f32; NUM_DOF],
}

impl Default for SlewRateLimiter {
    fn default() -> Self {
        Self::new(0.25)
    }
}

impl SlewRateLimiter {
    pub const fn new(max_delta_rad: f32) -> Self {
        Self {
            max_delta_rad,
            prev_target: DEFAULT_POSE_RAD,
        }
    }

    /// Synchronizes limiter anchor to the real measured pose (must be called on `Init` / `driving` rising edge).
    pub fn sync_to(&mut self, measured_pose: [f32; NUM_DOF]) {
        self.prev_target = measured_pose;
    }

    pub fn limit(&mut self, desired: &[f32; NUM_DOF]) -> [f32; NUM_DOF] {
        let mut out = [0.0f32; NUM_DOF];
        for i in 0..NUM_DOF {
            let delta = (desired[i] - self.prev_target[i]).clamp(-self.max_delta_rad, self.max_delta_rad);
            out[i] = self.prev_target[i] + delta;
            self.prev_target[i] = out[i];
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slew_clamps_step_jump_and_sync_to_prevents_stale_snap() {
        let mut slew = SlewRateLimiter::new(0.25);
        slew.sync_to([0.0; NUM_DOF]);
        let mut desired = [0.0; NUM_DOF];
        desired[0] = 1.5;
        let out = slew.limit(&desired);
        assert!((out[0] - 0.25).abs() < 1e-6);

        // Simulate hand-moved leg after Relax -> sync_to(0.9) prevents jump back to 0.25
        slew.sync_to([0.9; NUM_DOF]);
        desired[0] = 1.0;
        let out2 = slew.limit(&desired);
        assert!((out2[0] - 1.0).abs() < 1e-6);
    }
}
