//! Contract-driven `#![no_std]` observation builders + IMU staleness + ToF 8x8 -> 63D grid.

use core::f32::consts::TAU;

use crate::config::{DEFAULT_POSE_RAD, NUM_DOF};

#[derive(Debug, Clone, Copy)]
pub struct ObservationInput {
    pub base_ang_vel: [f32; 3],
    pub projected_gravity: [f32; 3],
    pub cmd_vel: [f32; 3],
    pub cmd_pose: [f32; 4],
    pub joint_pos: [f32; NUM_DOF],
    pub joint_vel: [f32; NUM_DOF],
    pub last_action: [f32; NUM_DOF],
    pub time_s: f32,
    pub elevation_grid: [f32; 63],
}

/// Builds 69D observation vector (without elevation_grid) matching `walk.json`.
pub fn build_obs_walk_69(input: &ObservationInput, out: &mut [f32; 69]) {
    let mut i = 0;
    out[i..i + 3].copy_from_slice(&input.base_ang_vel);
    i += 3;
    out[i..i + 3].copy_from_slice(&input.projected_gravity);
    i += 3;
    out[i..i + 3].copy_from_slice(&input.cmd_vel);
    i += 3;
    out[i..i + 4].copy_from_slice(&input.cmd_pose);
    i += 4;
    for j in 0..NUM_DOF {
        out[i + j] = input.joint_pos[j] - DEFAULT_POSE_RAD[j];
    }
    i += NUM_DOF;
    out[i..i + NUM_DOF].copy_from_slice(&input.joint_vel);
    i += NUM_DOF;
    out[i..i + NUM_DOF].copy_from_slice(&input.last_action);
    i += NUM_DOF;
    let mag = input.cmd_vel[0]
        .abs()
        .max(input.cmd_vel[1].abs())
        .max(input.cmd_vel[2].abs());
    if mag < 0.03 {
        out[i] = 0.0;
        out[i + 1] = 1.0;
    } else {
        let ph = TAU * 1.5 * input.time_s;
        out[i] = libm::sinf(ph);
        out[i + 1] = libm::cosf(ph);
    }
}

/// Builds 132D observation vector matching `apps/web_demo/public/assets/hexapod_cad/policy_walk.json`.
pub fn build_obs_walk_132(input: &ObservationInput, out: &mut [f32; 132]) {
    let mut head = [0.0f32; 69];
    build_obs_walk_69(input, &mut head);
    out[..69].copy_from_slice(&head);
    out[69..132].copy_from_slice(&input.elevation_grid);
}

#[derive(Debug, Clone, Copy)]
pub struct NavObsInput {
    pub elevation_grid_nav: [f32; 63],
    pub tof_side_ceil: [f32; 3],
    pub subgoal_polar: [f32; 3],
    pub real_feet_contact: [f32; 6],
    pub imu_posture_vel: [f32; 6],
    pub body_vel_and_prev_cmd: [f32; 6],
    pub odom_progress_stall: [f32; 3],
}

/// Builds 90D observation vector matching `apps/web_demo/public/assets/hexapod_cad/policy_nav_gru.json`.
pub fn build_obs_nav_90(input: &NavObsInput, out: &mut [f32; 90]) {
    out[0..63].copy_from_slice(&input.elevation_grid_nav);
    out[63..66].copy_from_slice(&input.tof_side_ceil);
    out[66..69].copy_from_slice(&input.subgoal_polar);
    out[69..75].copy_from_slice(&input.real_feet_contact);
    out[75..81].copy_from_slice(&input.imu_posture_vel);
    out[81..87].copy_from_slice(&input.body_vel_and_prev_cmd);
    out[87..90].copy_from_slice(&input.odom_progress_stall);
}

/// Projects VL53L5CX / VL53L8CX 8x8 forward depth readings (mm) into a 9x7 (63D)
/// local elevation offset map relative to nominal standing height.
pub fn tof_8x8_to_elevation_63(tof_mm: &[i16; 64], nominal_height_m: f32) -> [f32; 63] {
    let mut grid = [0.0f32; 63];
    for row in 0..7 {
        for col in 0..9 {
            let src_c = (col * 7) / 8;
            let raw_mm = tof_mm[row * 8 + src_c];
            if raw_mm <= 40 || raw_mm >= 3500 {
                grid[row * 9 + col] = 0.0;
            } else {
                let d_m = (raw_mm as f32) * 0.001;
                // Closer than nominal forward floor distance indicates a step/obstacle up
                let rel_h = (nominal_height_m - d_m * 0.35).clamp(-0.25, 0.35);
                grid[row * 9 + col] = rel_h;
            }
        }
    }
    grid
}

/// Detects frozen/stale IMU samples (bitwise-identical consecutive packets for >= threshold_ms).
#[derive(Debug, Clone, Copy)]
pub struct ImuStalenessTracker {
    last_gyro: [u32; 3],
    last_grav: [u32; 3],
    identical_ms: u32,
    threshold_ms: u32,
    has_sample: bool,
}

impl ImuStalenessTracker {
    pub const fn new(threshold_ms: u32) -> Self {
        Self {
            last_gyro: [0; 3],
            last_grav: [0; 3],
            identical_ms: 0,
            threshold_ms,
            has_sample: false,
        }
    }

    /// Returns `true` if IMU is considered stale.
    pub fn observe(&mut self, gyro: [f32; 3], grav: [f32; 3], dt_ms: u32) -> bool {
        let g_bits = [gyro[0].to_bits(), gyro[1].to_bits(), gyro[2].to_bits()];
        let p_bits = [grav[0].to_bits(), grav[1].to_bits(), grav[2].to_bits()];
        if !self.has_sample {
            self.last_gyro = g_bits;
            self.last_grav = p_bits;
            self.has_sample = true;
            return false;
        }
        if g_bits == self.last_gyro && p_bits == self.last_grav {
            self.identical_ms = self.identical_ms.saturating_add(dt_ms);
        } else {
            self.last_gyro = g_bits;
            self.last_grav = p_bits;
            self.identical_ms = 0;
        }
        self.identical_ms >= self.threshold_ms
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imu_staleness_flags_frozen_sensor_after_500ms() {
        let mut tracker = ImuStalenessTracker::new(500);
        assert!(!tracker.observe([0.01, 0.0, 0.0], [0.0, 0.0, -1.0], 20));
        for _ in 0..24 {
            assert!(!tracker.observe([0.01, 0.0, 0.0], [0.0, 0.0, -1.0], 20));
        }
        // 25 * 20ms = 500ms -> stale!
        assert!(tracker.observe([0.01, 0.0, 0.0], [0.0, 0.0, -1.0], 20));
        // Fresh sample clears staleness immediately
        assert!(!tracker.observe([0.02, 0.0, 0.0], [0.0, 0.0, -1.0], 20));
    }
}
