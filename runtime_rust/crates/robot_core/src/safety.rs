//! SafetyGuard: owns the sole write handle to ActuatorBus, enforcing NaN refusal,
//! joint limits, BAM voltage-sag torque scaling, fall detection, and deadman expiry.

use std::time::Duration;

use proto::{ControlMode, SetCommandParams};

use crate::bundle::RobotSpec;
use crate::bus::{ActuatorBus, BusError, BusFeedback};

#[derive(Debug, Clone)]
pub struct SafetyConfig {
    pub fall_gravity_z: f64,
    pub fall_debounce: Duration,
    pub deadman: Duration,
    pub nominal_voltage_v: f64,
    pub min_voltage_v: f64,
}

impl Default for SafetyConfig {
    fn default() -> Self {
        Self {
            fall_gravity_z: -0.45,
            fall_debounce: Duration::from_millis(200),
            deadman: Duration::from_millis(500),
            nominal_voltage_v: 12.0,
            min_voltage_v: 9.6,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SafetyVerdict {
    pub limits: Vec<String>,
    pub fallen: bool,
    pub voltage_scale: f64,
    pub targets_written: Vec<f64>,
}

pub struct SafetyGuard {
    bus: Box<dyn ActuatorBus>,
    robot_spec: RobotSpec,
    config: SafetyConfig,
    falling_for: Duration,
    fallen: bool,
    deadman_armed: bool,
    last_safe_pose: Vec<f64>,
}

impl SafetyGuard {
    pub fn new(bus: Box<dyn ActuatorBus>, robot_spec: RobotSpec, config: SafetyConfig) -> Self {
        let last_safe_pose = robot_spec.default_pose.clone();
        Self {
            bus,
            robot_spec,
            config,
            falling_for: Duration::ZERO,
            fallen: false,
            deadman_armed: false,
            last_safe_pose,
        }
    }

    pub fn bus_name(&self) -> &str {
        self.bus.name()
    }

    pub fn fallen(&self) -> bool {
        self.fallen
    }

    pub fn init_servos(&mut self) -> Result<(), BusError> {
        self.bus.init_servos(&self.robot_spec.default_pose)?;
        self.last_safe_pose = self.robot_spec.default_pose.clone();
        Ok(())
    }

    pub fn soft_relax(&mut self) -> Result<(), BusError> {
        self.bus.relax()
    }

    pub fn read_feedback(&mut self) -> Result<BusFeedback, BusError> {
        self.bus.sync_read()
    }

    pub fn observe_imu(&mut self, projected_gravity: [f64; 3], dt: Duration) {
        if projected_gravity[2] > self.config.fall_gravity_z {
            self.falling_for = self.falling_for.saturating_add(dt);
            if self.falling_for >= self.config.fall_debounce {
                self.fallen = true;
            }
        } else {
            self.falling_for = Duration::ZERO;
            self.fallen = false;
        }
    }

    pub fn gate_command(
        &mut self,
        cmd: SetCommandParams,
        intent_age: Duration,
    ) -> (SetCommandParams, Option<String>) {
        if intent_age <= self.config.deadman {
            self.deadman_armed = true;
            return (cmd, None);
        }
        let mut safe_cmd = cmd;
        safe_cmd.vx = 0.0;
        safe_cmd.vy = 0.0;
        safe_cmd.wz = 0.0;
        if self.deadman_armed {
            (safe_cmd, Some("deadman".to_owned()))
        } else {
            (safe_cmd, None)
        }
    }

    pub fn apply(
        &mut self,
        goal_positions: &[f64],
        bus_voltage_v: f64,
        mode: ControlMode,
    ) -> Result<SafetyVerdict, BusError> {
        let mut verdict = SafetyVerdict {
            fallen: self.fallen,
            voltage_scale: (bus_voltage_v / self.config.nominal_voltage_v).clamp(0.65, 1.0),
            ..Default::default()
        };

        if matches!(mode, ControlMode::Relax) {
            self.bus.relax()?;
            verdict.limits.push("relax".to_owned());
            verdict.targets_written = self.last_safe_pose.clone();
            return Ok(verdict);
        }

        if goal_positions.len() != self.robot_spec.num_dof() {
            return Err(BusError::JointCount {
                expected: self.robot_spec.num_dof(),
                got: goal_positions.len(),
            });
        }

        if goal_positions.iter().any(|v| !v.is_finite()) {
            verdict.limits.push("not_finite".to_owned());
            self.bus.sync_write(&self.last_safe_pose)?;
            verdict.targets_written = self.last_safe_pose.clone();
            return Ok(verdict);
        }

        if bus_voltage_v < self.config.min_voltage_v {
            verdict.limits.push("low_voltage".to_owned());
        }
        if self.fallen {
            verdict.limits.push("fallen".to_owned());
            self.bus.sync_write(&self.last_safe_pose)?;
            verdict.targets_written = self.last_safe_pose.clone();
            return Ok(verdict);
        }

        let mut safe_targets = Vec::with_capacity(self.robot_spec.num_dof());
        let mut clamped_any = false;
        for (i, &q) in goal_positions.iter().enumerate() {
            let [lo, hi] = self.robot_spec.joints[i].limit;
            let c = q.clamp(lo, hi);
            if (c - q).abs() > 1e-9 {
                clamped_any = true;
            }
            safe_targets.push(c);
        }
        if clamped_any {
            verdict.limits.push("joint_limit".to_owned());
        }

        self.bus.sync_write(&safe_targets)?;
        self.last_safe_pose = safe_targets.clone();
        verdict.targets_written = safe_targets;
        Ok(verdict)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::{ControlSpec, FrameSpec, JointSpec};
    use crate::bus::MockSimBus;

    fn dummy_spec() -> RobotSpec {
        RobotSpec {
            name: "test_2dof".into(),
            schema_version: 1,
            units: "SI".into(),
            frame: FrameSpec {
                up: "+Z".into(),
                forward: "+X".into(),
            },
            joints: vec![
                JointSpec {
                    name: "j0".into(),
                    limit: [-1.0, 1.0],
                    kp: 30.0,
                    kd: 1.5,
                    effort_max: 2.94,
                    bus: None,
                    actuator_model: None,
                    servo_id: Some(1),
                    zero_tick: Some(2048),
                    direction: 1,
                },
                JointSpec {
                    name: "j1".into(),
                    limit: [-2.0, 2.0],
                    kp: 30.0,
                    kd: 1.5,
                    effort_max: 2.94,
                    bus: None,
                    actuator_model: None,
                    servo_id: Some(2),
                    zero_tick: Some(2048),
                    direction: 1,
                },
            ],
            default_pose: vec![0.0, 0.5],
            feet: vec!["f0".into()],
            control: ControlSpec {
                physics_dt: 0.005,
                decimation: 4,
            },
        }
    }

    #[test]
    fn safety_refuses_nan_and_clamps_limits() {
        let spec = dummy_spec();
        let bus = Box::new(MockSimBus::from_robot_spec(&spec));
        let mut guard = SafetyGuard::new(bus, spec, SafetyConfig::default());
        guard.init_servos().unwrap();

        let v_nan = guard.apply(&[f64::NAN, 0.5], 12.0, ControlMode::Walk).unwrap();
        assert!(v_nan.limits.contains(&"not_finite".to_owned()));
        assert_eq!(v_nan.targets_written, vec![0.0, 0.5]);

        let v_lim = guard.apply(&[5.0, -5.0], 10.2, ControlMode::Walk).unwrap();
        assert!(v_lim.limits.contains(&"joint_limit".to_owned()));
        assert_eq!(v_lim.targets_written, vec![1.0, -2.0]);
        assert!(v_lim.voltage_scale < 0.9);
    }

    #[test]
    fn safety_holds_safe_pose_when_fallen() {
        let spec = dummy_spec();
        let bus = Box::new(MockSimBus::from_robot_spec(&spec));
        let mut guard = SafetyGuard::new(bus, spec, SafetyConfig::default());
        guard.init_servos().unwrap();

        guard.observe_imu([0.0, 0.0, 0.2], Duration::from_millis(250));
        assert!(guard.fallen());
        let v_fallen = guard.apply(&[0.9, -0.9], 12.0, ControlMode::Walk).unwrap();
        assert!(v_fallen.limits.contains(&"fallen".to_owned()));
        assert_eq!(v_fallen.targets_written, vec![0.0, 0.5]);
    }
}
