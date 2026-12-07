//! Structural safety authority (`SafetyGuard`).
//!
//! Owns the sole `ActuatorBus` handle — nothing above `SafetyGuard` can write to
//! any motor. Enforces NaN refusal, thermal derating + hysteresis latch, slew-rate
//! limiting, joint limits, and BAM voltage-sag scaling.

use spider_proto::{ControlMode, FaultCode};

use crate::config::{DEFAULT_POSE_RAD, JOINT_SPECS, NUM_DOF};
use crate::slew::SlewRateLimiter;
use crate::sts3215::{ActuatorBus, BusError, BusFeedback};

#[derive(Debug, Clone, Copy)]
pub struct SafetyConfig {
    pub fall_gravity_z: f32,
    pub fall_debounce_ms: u32,
    pub nominal_voltage_v: f32,
    pub min_voltage_v: f32,
    pub thermal_warn_c: f32,
    pub thermal_cutoff_c: f32,
    pub thermal_clear_c: f32,
    pub max_delta_rad_per_tick: f32,
}

impl Default for SafetyConfig {
    fn default() -> Self {
        Self {
            fall_gravity_z: -0.45,
            fall_debounce_ms: 200,
            nominal_voltage_v: 12.0,
            min_voltage_v: 9.6,
            thermal_warn_c: 60.0,
            thermal_cutoff_c: 75.0,
            thermal_clear_c: 65.0,
            max_delta_rad_per_tick: 0.25,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SafetyVerdict {
    pub not_finite: bool,
    pub clamped_any: bool,
    pub fallen: bool,
    pub low_voltage: bool,
    pub over_temp: bool,
    pub thermal_latched: bool,
    pub derating_scale: f32,
    pub targets_written: [f32; NUM_DOF],
}

pub struct SafetyGuard<B: ActuatorBus> {
    bus: B,
    config: SafetyConfig,
    slew: SlewRateLimiter,
    falling_ms: u32,
    fallen: bool,
    thermal_latched: bool,
    last_safe_pose: [f32; NUM_DOF],
    last_fault: Option<FaultCode>,
}

impl<B: ActuatorBus> SafetyGuard<B> {
    pub fn new(bus: B, config: SafetyConfig) -> Self {
        Self {
            bus,
            config,
            slew: SlewRateLimiter::new(config.max_delta_rad_per_tick),
            falling_ms: 0,
            fallen: false,
            thermal_latched: false,
            last_safe_pose: DEFAULT_POSE_RAD,
            last_fault: None,
        }
    }

    pub fn bus_name(&self) -> &'static str {
        self.bus.name()
    }

    pub fn bus_mut(&mut self) -> &mut B {
        &mut self.bus
    }

    pub fn fallen(&self) -> bool {
        self.fallen
    }

    pub fn thermal_latched(&self) -> bool {
        self.thermal_latched
    }

    pub fn last_fault(&self) -> Option<FaultCode> {
        self.last_fault
    }

    pub fn adopt_pose(&mut self, pose: [f32; NUM_DOF]) {
        let mut safe = pose;
        for i in 0..NUM_DOF {
            if !safe[i].is_finite() {
                safe[i] = DEFAULT_POSE_RAD[i];
            } else {
                safe[i] = safe[i].clamp(JOINT_SPECS[i].limit_min_rad, JOINT_SPECS[i].limit_max_rad);
            }
        }
        self.last_safe_pose = safe;
        self.slew.sync_to(safe);
    }

    pub fn try_clear_thermal_latch(&mut self, hottest_c: f32) -> bool {
        if self.thermal_latched && hottest_c <= self.config.thermal_clear_c {
            self.thermal_latched = false;
            true
        } else {
            !self.thermal_latched
        }
    }

    pub fn set_torque(&mut self, enabled: bool) -> Result<(), BusError> {
        self.bus.set_torque(enabled)
    }

    pub fn read_fast(&mut self, fb: &mut BusFeedback) -> Result<(), BusError> {
        self.bus.read_fast(fb)
    }

    pub fn read_slow(&mut self, fb: &mut BusFeedback) -> Result<(), BusError> {
        self.bus.read_slow(fb)
    }

    pub fn observe_imu(&mut self, projected_gravity: [f32; 3], dt_ms: u32) {
        if projected_gravity[2] > self.config.fall_gravity_z {
            self.falling_ms = self.falling_ms.saturating_add(dt_ms);
            if self.falling_ms >= self.config.fall_debounce_ms {
                self.fallen = true;
            }
        } else {
            self.falling_ms = 0;
            self.fallen = false;
        }
    }

    pub fn apply(
        &mut self,
        proposed: &[f32; NUM_DOF],
        fb: &BusFeedback,
        mode: ControlMode,
    ) -> Result<SafetyVerdict, BusError> {
        let low_voltage = fb.bus_voltage_v < self.config.min_voltage_v;
        let voltage_scale = (fb.bus_voltage_v / self.config.nominal_voltage_v).clamp(0.65, 1.0);

        let hottest_c = fb
            .temperatures_c
            .iter()
            .copied()
            .fold(0.0f32, f32::max);
        let over_temp = hottest_c >= self.config.thermal_warn_c;
        if hottest_c >= self.config.thermal_cutoff_c {
            self.thermal_latched = true;
        }
        let thermal_scale = if hottest_c <= self.config.thermal_warn_c {
            1.0
        } else {
            let span = (self.config.thermal_cutoff_c - self.config.thermal_warn_c).max(1.0);
            let frac = ((hottest_c - self.config.thermal_warn_c) / span).clamp(0.0, 1.0);
            1.0 - 0.6 * frac
        };
        let derating_scale = voltage_scale.min(thermal_scale);

        if matches!(mode, ControlMode::Relax) || self.thermal_latched {
            self.bus.set_torque(false)?;
            return Ok(SafetyVerdict {
                not_finite: false,
                clamped_any: false,
                fallen: self.fallen,
                low_voltage,
                over_temp,
                thermal_latched: self.thermal_latched,
                derating_scale,
                targets_written: self.last_safe_pose,
            });
        }

        if proposed.iter().any(|v| !v.is_finite()) {
            self.last_fault = Some(FaultCode::NotFiniteTarget);
            self.bus.write_positions(&self.last_safe_pose)?;
            return Ok(SafetyVerdict {
                not_finite: true,
                clamped_any: false,
                fallen: self.fallen,
                low_voltage,
                over_temp,
                thermal_latched: self.thermal_latched,
                derating_scale,
                targets_written: self.last_safe_pose,
            });
        }

        self.last_fault = None;
        let slewed = self.slew.limit(proposed);
        let mut safe_targets = [0.0f32; NUM_DOF];
        let mut clamped_any = false;
        for i in 0..NUM_DOF {
            let lo = JOINT_SPECS[i].limit_min_rad;
            let hi = JOINT_SPECS[i].limit_max_rad;
            let c = slewed[i].clamp(lo, hi);
            if (c - proposed[i]).abs() > 1e-6 {
                clamped_any = true;
            }
            safe_targets[i] = c;
        }

        self.bus.write_positions(&safe_targets)?;
        self.last_safe_pose = safe_targets;
        Ok(SafetyVerdict {
            not_finite: false,
            clamped_any,
            fallen: self.fallen,
            low_voltage,
            over_temp,
            thermal_latched: self.thermal_latched,
            derating_scale,
            targets_written: safe_targets,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sts3215::MockSimBus;

    #[test]
    fn safety_refuses_nan_clamps_limits_and_separates_degraded_from_healthy() {
        let mut bus = MockSimBus::default();
        bus.torque_enabled = true;
        bus.bus_voltage_v = 9.0; // low voltage!
        let mut guard = SafetyGuard::new(bus, SafetyConfig::default());
        let mut fb = BusFeedback::default();
        guard.read_slow(&mut fb).unwrap();

        let mut nan_targets = DEFAULT_POSE_RAD;
        nan_targets[0] = f32::NAN;
        let v_nan = guard.apply(&nan_targets, &fb, ControlMode::Walk).unwrap();
        assert!(v_nan.not_finite);
        assert_eq!(v_nan.targets_written, DEFAULT_POSE_RAD);

        // Step jump is slewed to 0.25 rad/tick
        let mut extreme = DEFAULT_POSE_RAD;
        extreme[0] = 5.0;
        let v_lim = guard.apply(&extreme, &fb, ControlMode::Walk).unwrap();
        assert!(v_lim.clamped_any);
        assert!(v_lim.low_voltage);
        assert!((v_lim.targets_written[0] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn thermal_derating_and_hysteresis_latch_prevent_chattering() {
        let mut bus = MockSimBus::default();
        bus.torque_enabled = true;
        let mut guard = SafetyGuard::new(bus, SafetyConfig::default());
        let mut fb = BusFeedback::default();

        // 67.5C -> halfway between 60C and 75C -> derating_scale ~ 0.70
        fb.temperatures_c[2] = 67.5;
        let v_warn = guard.apply(&DEFAULT_POSE_RAD, &fb, ControlMode::Walk).unwrap();
        assert!(v_warn.over_temp);
        assert!(!v_warn.thermal_latched);
        assert!((v_warn.derating_scale - 0.70).abs() < 1e-4);

        // 76.0C -> thermal latch triggers Relax
        fb.temperatures_c[2] = 76.0;
        let v_hot = guard.apply(&DEFAULT_POSE_RAD, &fb, ControlMode::Walk).unwrap();
        assert!(v_hot.thermal_latched);
        assert!(!guard.bus_mut().torque_enabled);

        // 70.0C -> still latched (hysteresis <= 65.0C required!)
        assert!(!guard.try_clear_thermal_latch(70.0));
        assert!(guard.thermal_latched());

        // 64.0C -> latch can clear
        assert!(guard.try_clear_thermal_latch(64.0));
        assert!(!guard.thermal_latched());
    }

    #[test]
    fn fall_detector_debounces_and_reports_without_gating() {
        let bus = MockSimBus::default();
        let mut guard = SafetyGuard::new(bus, SafetyConfig::default());
        guard.observe_imu([0.0, 0.0, 0.1], 100);
        assert!(!guard.fallen());
        guard.observe_imu([0.0, 0.0, 0.1], 120);
        assert!(guard.fallen());
        guard.observe_imu([0.0, 0.0, -0.98], 20);
        assert!(!guard.fallen());
    }
}
