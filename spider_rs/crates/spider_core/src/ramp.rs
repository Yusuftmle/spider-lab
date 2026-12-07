//! Smooth pose interpolation (`PoseRamp`) so startup / `init` never snaps joints.

use crate::config::NUM_DOF;

#[derive(Debug, Clone, Copy)]
pub struct PoseRamp {
    active: bool,
    start_pose: [f32; NUM_DOF],
    target_pose: [f32; NUM_DOF],
    step_idx: u32,
    total_steps: u32,
}

impl Default for PoseRamp {
    fn default() -> Self {
        Self {
            active: false,
            start_pose: [0.0; NUM_DOF],
            target_pose: [0.0; NUM_DOF],
            step_idx: 0,
            total_steps: 50,
        }
    }
}

impl PoseRamp {
    pub fn start(&mut self, from: [f32; NUM_DOF], to: [f32; NUM_DOF], total_steps: u32) {
        self.start_pose = from;
        self.target_pose = to;
        self.step_idx = 0;
        self.total_steps = total_steps.max(1);
        self.active = true;
    }

    pub fn cancel(&mut self) {
        self.active = false;
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn next_pose(&mut self) -> Option<[f32; NUM_DOF]> {
        if !self.active {
            return None;
        }
        self.step_idx += 1;
        let alpha = (self.step_idx as f32 / self.total_steps as f32).clamp(0.0, 1.0);
        let mut out = [0.0f32; NUM_DOF];
        for i in 0..NUM_DOF {
            out[i] = self.start_pose[i] + alpha * (self.target_pose[i] - self.start_pose[i]);
        }
        if self.step_idx >= self.total_steps {
            self.active = false;
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ramp_interpolates_smoothly_and_completes() {
        let mut r = PoseRamp::default();
        let from = [0.0; NUM_DOF];
        let mut to = [0.0; NUM_DOF];
        to[0] = 1.0;
        r.start(from, to, 4);
        assert!((r.next_pose().unwrap()[0] - 0.25).abs() < 1e-6);
        assert!((r.next_pose().unwrap()[0] - 0.50).abs() < 1e-6);
        assert!((r.next_pose().unwrap()[0] - 0.75).abs() < 1e-6);
        assert!((r.next_pose().unwrap()[0] - 1.00).abs() < 1e-6);
        assert!(!r.is_active());
        assert!(r.next_pose().is_none());
    }
}
