//! `#![no_std]` port of `apps/web_demo/src/sensor_filter.ts` + `docs/hardware_tof_calibration_notes.md`.
//!
//! Combines:
//! 1. 3-sample temporal Median-3 filter (rejects 1-frame multipath glitches).
//! 2. FK-aware leg-swing self-hit masking (`hip < -0.55 rad` + `< 0.14 m` + jump `> 0.09 m`).
//! 3. VL53L8CX `target_status` validation (only status `5` or `9` are valid ULD measurements)
//!    and 3D 8x8 front-leg occlusion mask (`-1.0` sentinel, never `0.0`).

use crate::config::NUM_DOF;

#[derive(Debug, Clone, Copy)]
pub struct RawToFReading {
    pub clear_left: f32,
    pub clear_right: f32,
    pub clear_ceil: f32,
    pub clear_ceil_ahead: Option<f32>,
}

#[derive(Debug, Clone, Copy)]
pub struct FilteredToFReading {
    pub clear_left: f32,
    pub clear_right: f32,
    pub clear_ceil: f32,
    pub clear_ceil_ahead: f32,
}

#[derive(Debug, Clone, Copy)]
struct Median3Ring {
    buf: [f32; 3],
    len: usize,
}

impl Default for Median3Ring {
    fn default() -> Self {
        Self {
            buf: [0.0; 3],
            len: 0,
        }
    }
}

impl Median3Ring {
    fn clear(&mut self) {
        self.len = 0;
    }

    fn push(&mut self, val: f32) -> f32 {
        if self.len < 3 {
            self.buf[self.len] = val;
            self.len += 1;
        } else {
            self.buf[0] = self.buf[1];
            self.buf[1] = self.buf[2];
            self.buf[2] = val;
        }
        match self.len {
            1 => self.buf[0],
            2 => 0.5 * (self.buf[0] + self.buf[1]),
            _ => {
                let (a, b, c) = (self.buf[0], self.buf[1], self.buf[2]);
                a + b + c - a.min(b).min(c) - a.max(b).max(c)
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ToFSensorFilter {
    hist_left: Median3Ring,
    hist_right: Median3Ring,
    hist_ceil: Median3Ring,
    hist_ceil_ahead: Median3Ring,
    last_valid_left: f32,
    last_valid_right: f32,
    last_unmasked_left: f32,
    last_unmasked_right: f32,
}

impl Default for ToFSensorFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl ToFSensorFilter {
    pub const fn new() -> Self {
        Self {
            hist_left: Median3Ring { buf: [0.0; 3], len: 0 },
            hist_right: Median3Ring { buf: [0.0; 3], len: 0 },
            hist_ceil: Median3Ring { buf: [0.0; 3], len: 0 },
            hist_ceil_ahead: Median3Ring { buf: [0.0; 3], len: 0 },
            last_valid_left: 1.0,
            last_valid_right: 1.0,
            last_unmasked_left: 1.0,
            last_unmasked_right: 1.0,
        }
    }

    pub fn reset(&mut self) {
        self.hist_left.clear();
        self.hist_right.clear();
        self.hist_ceil.clear();
        self.hist_ceil_ahead.clear();
        self.last_valid_left = 1.0;
        self.last_valid_right = 1.0;
        self.last_unmasked_left = 1.0;
        self.last_unmasked_right = 1.0;
    }

    fn mask_leg_self_hit(
        raw_dist: f32,
        prev_valid: f32,
        prev_anchor: f32,
        has_history: bool,
        leg_swing_inward: bool,
    ) -> (f32, f32) {
        if has_history && leg_swing_inward && raw_dist < 0.14 && (prev_anchor - raw_dist) > 0.09 {
            (prev_valid, prev_anchor)
        } else {
            (raw_dist, raw_dist)
        }
    }

    pub fn filter(&mut self, raw: RawToFReading, joint_pos: &[f32; NUM_DOF]) -> FilteredToFReading {
        // In model_cad_compact.xml, NEGATIVE hip angles (< -0.55 rad) lift the femur upward.
        let left_leg_raised = joint_pos[1] < -0.55 || joint_pos[7] < -0.55;
        let right_leg_raised = joint_pos[4] < -0.55 || joint_pos[10] < -0.55;

        let (l_filt, l_anchor) = Self::mask_leg_self_hit(
            raw.clear_left,
            self.last_valid_left,
            self.last_unmasked_left,
            self.hist_left.len > 0,
            left_leg_raised,
        );
        let (r_filt, r_anchor) = Self::mask_leg_self_hit(
            raw.clear_right,
            self.last_valid_right,
            self.last_unmasked_right,
            self.hist_right.len > 0,
            right_leg_raised,
        );
        self.last_unmasked_left = l_anchor;
        self.last_unmasked_right = r_anchor;

        let clear_left = self.hist_left.push(l_filt);
        let clear_right = self.hist_right.push(r_filt);
        self.last_valid_left = clear_left;
        self.last_valid_right = clear_right;

        let clear_ceil = self.hist_ceil.push(raw.clear_ceil);
        let clear_ceil_ahead = self
            .hist_ceil_ahead
            .push(raw.clear_ceil_ahead.unwrap_or(raw.clear_ceil));

        FilteredToFReading {
            clear_left,
            clear_right,
            clear_ceil,
            clear_ceil_ahead,
        }
    }
}

/// VL53L8CX 8x8 self-hit + `target_status` filter.
/// Only ST ULD `target_status` 5 (100% valid) or 9 (valid with minor wrap) are accepted.
/// Invalid or leg-occluded cells (`r < 0.14` when L1/R1 hip < -0.55 rad) are marked `-1.0` and `mask = 0`.
pub fn mask_front_leg_self_hits_3d(
    raw_ranges_m: &[f32; 64],
    target_status: &[u8; 64],
    joint_pos: &[f32; NUM_DOF],
) -> ([f32; 64], [u8; 64]) {
    let mut ranges = *raw_ranges_m;
    let mut valid_mask = [1u8; 64];

    let l1_raised = joint_pos[1] < -0.55;
    let r1_raised = joint_pos[4] < -0.55;

    for i in 0..64 {
        let r = ranges[i];
        let st = target_status[i];
        if !r.is_finite() || r < 0.0 || (st != 5 && st != 9) {
            ranges[i] = -1.0;
            valid_mask[i] = 0;
            continue;
        }
        let col = i % 8;
        if r < 0.14 && ((l1_raised && col < 3) || (r1_raised && col >= 5)) {
            ranges[i] = -1.0;
            valid_mask[i] = 0;
        }
    }
    (ranges, valid_mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raised_pose() -> [f32; NUM_DOF] {
        let mut q = [0.0f32; NUM_DOF];
        q[1] = -0.82;
        q[7] = -0.82;
        q
    }

    fn down_pose() -> [f32; NUM_DOF] {
        let mut q = [0.0f32; NUM_DOF];
        q[1] = -0.35;
        q[7] = -0.35;
        q
    }

    #[test]
    fn beat17_and_l2_self_hit_stay_locked() {
        let mut f = ToFSensorFilter::new();
        let qr = raised_pose();
        let qd = down_pose();
        let raw_seq = [0.23, 0.23, 0.23, 0.06, 0.06, 0.06, 0.23];
        for (i, &d) in raw_seq.iter().enumerate() {
            let q = if (3..=5).contains(&i) { &qr } else { &qd };
            let out = f.filter(
                RawToFReading {
                    clear_left: d,
                    clear_right: 1.0,
                    clear_ceil: 1.0,
                    clear_ceil_ahead: None,
                },
                q,
            );
            assert!((out.clear_left - 0.23).abs() < 1e-6);
        }
    }

    #[test]
    fn approaching_wall_and_doorway_pass_cleanly() {
        let mut f = ToFSensorFilter::new();
        let qr = raised_pose();
        for &d in &[0.35, 0.28, 0.21, 0.14, 0.08, 0.05] {
            let out = f.filter(
                RawToFReading {
                    clear_left: d,
                    clear_right: 1.0,
                    clear_ceil: 1.0,
                    clear_ceil_ahead: None,
                },
                &qr,
            );
            if d == 0.05 {
                assert!(out.clear_left <= 0.08 + 1e-6);
            }
        }

        let mut f2 = ToFSensorFilter::new();
        let mut last = 1.0;
        for &d in &[1.00, 1.00, 1.00, 0.20, 0.20, 0.20] {
            last = f2
                .filter(
                    RawToFReading {
                        clear_left: d,
                        clear_right: 1.0,
                        clear_ceil: 1.0,
                        clear_ceil_ahead: None,
                    },
                    &qr,
                )
                .clear_left;
        }
        assert!((last - 0.20).abs() < 1e-6);
    }

    #[test]
    fn multipath_glitch_blocked_by_median3_and_target_status_checked() {
        let mut f = ToFSensorFilter::new();
        let qd = down_pose();
        for &d in &[0.55, 0.55, 0.55, 0.16, 0.55] {
            let out = f.filter(
                RawToFReading {
                    clear_left: d,
                    clear_right: 1.0,
                    clear_ceil: 1.0,
                    clear_ceil_ahead: None,
                },
                &qd,
            );
            assert!((out.clear_left - 0.55).abs() < 1e-6);
        }

        let mut ranges = [0.50f32; 64];
        let mut status = [5u8; 64];
        ranges[0] = 0.08; // L1 raised occlusion on col 0
        ranges[10] = 0.18; // mixed-pixel with invalid target_status=0
        status[10] = 0;
        let (masked, valid) = mask_front_leg_self_hits_3d(&ranges, &status, &raised_pose());
        assert_eq!(masked[0], -1.0);
        assert_eq!(valid[0], 0);
        assert_eq!(masked[10], -1.0);
        assert_eq!(valid[10], 0);
        assert_eq!(valid[20], 1);
    }
}
