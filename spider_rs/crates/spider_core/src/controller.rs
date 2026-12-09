//! Deterministic 50 Hz `HexapodController` shared identically by `spider_sim` and `firmware_esp32s3`.

use spider_proto::{
    AuthoritySource, BlackboxSample, CommandIntent, ControlMode, EventKind, EventRecord,
    FaultCode, HealthReport, LogLevel, ResetReason, TelemetryFrame,
};

use crate::arbiter::CommandArbiter;
use crate::blackbox::{BlackboxRing, EventRing};
use crate::config::{DEFAULT_POSE_RAD, FOLD_POSE_RAD, JOINT_SPECS, NUM_DOF};
use crate::foot_contact::FootContactEstimator;
use crate::led::{LedState, compute_led_state};
use crate::obs::{
    ImuStalenessTracker, NavObsInput, ObservationInput, build_obs_nav_90, build_obs_walk_69,
    build_obs_walk_132,
};
use crate::policy::PolicyRunner;
use crate::policy_bank::{PolicyBank, SkillSlot};
use crate::ramp::PoseRamp;
use crate::safety::{SafetyConfig, SafetyGuard};
use crate::sts3215::{ActuatorBus, BusFeedback, radian_to_sts_tick};
use crate::tof_filter::{FilteredToFReading, RawToFReading, ToFSensorFilter};

#[derive(Debug, Clone, Copy)]
pub struct SensorSample {
    pub imu_quat: [f32; 4],
    pub gyro: [f32; 3],
    pub projected_gravity: [f32; 3],
    pub elevation_grid: [f32; 63],
    pub raw_tof: Option<RawToFReading>,
    pub valid: bool,
}

impl Default for SensorSample {
    fn default() -> Self {
        Self {
            imu_quat: [1.0, 0.0, 0.0, 0.0],
            gyro: [0.0, 0.0, 0.0],
            projected_gravity: [0.0, 0.0, -1.0],
            elevation_grid: [0.0; 63],
            raw_tof: None,
            valid: false,
        }
    }
}

pub struct HexapodController<'a, B: ActuatorBus> {
    safety: SafetyGuard<B>,
    policy_bank: PolicyBank<'a>,
    nav_policy: Option<PolicyRunner<'a>>,
    nav_enabled: bool,
    nav_tick_counter: u8,
    nav_subgoal: [f32; 3],
    prev_nav_cmd: [f32; 3],
    arbiter: CommandArbiter,
    ramp: PoseRamp,
    imu_tracker: ImuStalenessTracker,
    tof_filter: ToFSensorFilter,
    last_filtered_tof: Option<FilteredToFReading>,
    foot_est: FootContactEstimator,
    events: EventRing<64>,
    blackbox: BlackboxRing<250>,
    reset_reason: ResetReason,
    torque_on: bool,
    last_derating_scale: f32,
    feedback: BusFeedback,
    hold_pose: [f32; NUM_DOF],
    last_action: [f32; NUM_DOF],
    was_driving: bool,
    seq: u32,
    bus_errors: u32,
    last_bus_fault: Option<FaultCode>,
    last_policy_fault: Option<FaultCode>,
    slow_tick_counter: u32,
    over_temp_ticks: u16,
    thermal_auto_relaxed: bool,
    obs_buf: [f32; 132],
    act_buf: [f32; NUM_DOF],
    nav_obs_buf: [f32; 90],
    nav_act_buf: [f32; 6],
}

impl<'a, B: ActuatorBus> HexapodController<'a, B> {
    pub fn new(bus: B, safety_cfg: SafetyConfig, deadman_ms: u64) -> Self {
        Self::with_reset_reason(bus, safety_cfg, deadman_ms, ResetReason::PowerOn)
    }

    pub fn with_reset_reason(
        bus: B,
        safety_cfg: SafetyConfig,
        deadman_ms: u64,
        reset_reason: ResetReason,
    ) -> Self {
        let mut safety = SafetyGuard::new(bus, safety_cfg);
        let mut fb = BusFeedback::default();
        // Adopt current pose on startup — NEVER jump on boot (Microduck Invariant 2).
        let _ = safety.read_fast(&mut fb);
        let _ = safety.read_slow(&mut fb);
        safety.adopt_pose(fb.joint_pos);

        let mut events = EventRing::new(5000);
        let boot_lvl = if matches!(reset_reason, ResetReason::Brownout | ResetReason::Watchdog | ResetReason::Panic) {
            LogLevel::Warn
        } else {
            LogLevel::Info
        };
        events.record(0, boot_lvl, EventKind::Boot, reset_reason as u16);

        Self {
            safety,
            policy_bank: PolicyBank::new(),
            nav_policy: None,
            nav_enabled: false,
            nav_tick_counter: 0,
            nav_subgoal: [1.0, 0.0, 0.0],
            prev_nav_cmd: [0.0; 3],
            arbiter: CommandArbiter::new(deadman_ms),
            ramp: PoseRamp::default(),
            imu_tracker: ImuStalenessTracker::new(500),
            tof_filter: ToFSensorFilter::new(),
            last_filtered_tof: None,
            foot_est: FootContactEstimator::default(),
            events,
            blackbox: BlackboxRing::new(),
            reset_reason,
            torque_on: false,
            last_derating_scale: 1.0,
            feedback: fb,
            hold_pose: fb.joint_pos,
            last_action: [0.0; NUM_DOF],
            was_driving: false,
            seq: 0,
            bus_errors: 0,
            last_bus_fault: None,
            last_policy_fault: None,
            slow_tick_counter: 0,
            over_temp_ticks: 0,
            thermal_auto_relaxed: false,
            obs_buf: [0.0; 132],
            act_buf: [0.0; NUM_DOF],
            nav_obs_buf: [0.0; 90],
            nav_act_buf: [0.0; 6],
        }
    }

    pub fn set_policy(&mut self, runner: PolicyRunner<'a>) {
        self.register_skill(SkillSlot::Walk, runner);
    }

    pub fn register_skill(&mut self, slot: SkillSlot, runner: PolicyRunner<'a>) {
        self.policy_bank.register(slot, runner);
        self.last_policy_fault = None;
    }

    pub fn set_nav_policy(&mut self, mut runner: PolicyRunner<'a>) {
        runner.reset();
        self.nav_policy = Some(runner);
    }

    pub fn set_nav_enabled(&mut self, enabled: bool) {
        self.nav_enabled = enabled;
        if enabled {
            self.nav_tick_counter = 0;
            if let Some(np) = &mut self.nav_policy {
                np.reset();
            }
        }
    }

    pub fn led_state(&self, health: &HealthReport, mode: ControlMode) -> LedState {
        compute_led_state(health, mode, self.ramp.is_active())
    }

    pub fn submit_command(&mut self, intent: CommandIntent, now_ms: u64) -> bool {
        self.arbiter.submit(intent, now_ms)
    }

    /// Powers torque on and starts a smooth 1.0 s (50-tick) ramp to `DEFAULT_POSE_RAD`.
    pub fn init_servos(&mut self) -> Result<(), FaultCode> {
        if self.safety.read_fast(&mut self.feedback).is_err() {
            return Err(FaultCode::BusReadTimeout);
        }
        let _ = self.safety.read_slow(&mut self.feedback);
        let hottest_c = self.feedback.temperatures_c.iter().copied().fold(0.0f32, f32::max);
        if !self.safety.try_clear_thermal_latch(hottest_c) {
            return Err(FaultCode::BusWriteError);
        }
        if self.safety.set_torque(true).is_err() {
            return Err(FaultCode::BusWriteError);
        }
        self.torque_on = true;
        self.safety.adopt_pose(self.feedback.joint_pos);
        self.ramp.start(self.feedback.joint_pos, DEFAULT_POSE_RAD, 50);
        self.hold_pose = DEFAULT_POSE_RAD;
        Ok(())
    }

    pub fn relax(&mut self) -> Result<(), FaultCode> {
        self.ramp.cancel();
        self.was_driving = false;
        self.torque_on = false;
        self.safety
            .set_torque(false)
            .map_err(|_| FaultCode::BusWriteError)
    }

    /// Captures current servo positions as `zero_ticks` ONLY when `torque_on == false` (Relax),
    /// validating all 18 ticks lie within `[512..=3584]`.
    pub fn calib_zeros(&mut self, now_ms: u64) -> Result<[u16; NUM_DOF], FaultCode> {
        if self.torque_on {
            return Err(FaultCode::BusWriteError);
        }
        if self.safety.read_fast(&mut self.feedback).is_err() {
            return Err(FaultCode::BusReadTimeout);
        }
        let mut ticks = [0u16; NUM_DOF];
        for (i, j) in JOINT_SPECS.iter().enumerate() {
            let t = radian_to_sts_tick(self.feedback.joint_pos[i], j.zero_tick, j.direction);
            if !(512..=3584).contains(&t) {
                return Err(FaultCode::BusProtocolError);
            }
            ticks[i] = t;
        }
        self.events.record(now_ms, LogLevel::Info, EventKind::CalibSaved, 18);
        Ok(ticks)
    }

    pub fn copy_events(&self, out: &mut [EventRecord]) -> usize {
        self.events.copy_ordered(out)
    }

    pub fn copy_blackbox(&self, out: &mut [BlackboxSample]) -> usize {
        self.blackbox.copy_ordered(out)
    }

    pub fn last_filtered_tof(&self) -> Option<FilteredToFReading> {
        self.last_filtered_tof
    }

    pub fn bus_mut(&mut self) -> &mut B {
        self.safety.bus_mut()
    }

    pub fn step(&mut self, sensor: &SensorSample, now_ms: u64, loop_hz: f32) -> (TelemetryFrame, HealthReport) {
        self.seq = self.seq.wrapping_add(1);
        self.slow_tick_counter = self.slow_tick_counter.wrapping_add(1);

        let imu_frozen = if sensor.valid {
            self.imu_tracker
                .observe(sensor.gyro, sensor.projected_gravity, 20)
        } else {
            true
        };
        let sensor_stale = !sensor.valid || imu_frozen;
        let grav = if sensor_stale {
            [0.0, 0.0, -1.0]
        } else {
            sensor.projected_gravity
        };
        let gyro = if sensor_stale {
            [0.0, 0.0, 0.0]
        } else {
            sensor.gyro
        };
        self.safety.observe_imu(grav, 20);

        let mut read_ok = true;
        if let Err(_e) = self.safety.read_fast(&mut self.feedback) {
            self.bus_errors = self.bus_errors.saturating_add(1);
            self.last_bus_fault = Some(FaultCode::BusReadTimeout);
            read_ok = false;
        } else {
            self.last_bus_fault = None;
        }

        if self.slow_tick_counter >= 50 {
            self.slow_tick_counter = 0;
            let _ = self.safety.read_slow(&mut self.feedback);
        }

        // 10 Hz Autonomous Upper-Nav GRU (every 5th tick at 50 Hz)
        if self.nav_enabled && !sensor_stale {
            self.nav_tick_counter = self.nav_tick_counter.wrapping_add(1);
            if self.nav_tick_counter >= 5 {
                self.nav_tick_counter = 0;
                if let Some(np) = &mut self.nav_policy {
                    let tof_sc = if let Some(t) = self.last_filtered_tof {
                        [t.clear_left, t.clear_right, t.clear_ceil]
                    } else {
                        [1.0, 1.0, 1.0]
                    };
                    let fc = self.foot_est.update(&self.feedback, &self.hold_pose);
                    let nav_in = NavObsInput {
                        elevation_grid_nav: sensor.elevation_grid,
                        tof_side_ceil: tof_sc,
                        subgoal_polar: self.nav_subgoal,
                        real_feet_contact: fc,
                        imu_posture_vel: [grav[0], grav[1], grav[2], gyro[0], gyro[1], gyro[2]],
                        body_vel_and_prev_cmd: [
                            self.prev_nav_cmd[0],
                            self.prev_nav_cmd[1],
                            self.prev_nav_cmd[2],
                            self.prev_nav_cmd[0],
                            self.prev_nav_cmd[1],
                            self.prev_nav_cmd[2],
                        ],
                        odom_progress_stall: [0.0, 0.0, 0.0],
                    };
                    build_obs_nav_90(&nav_in, &mut self.nav_obs_buf);
                    if np.obs_dim() == 90
                        && np.action_dim() >= 3
                        && np.forward(&self.nav_obs_buf, &mut self.nav_act_buf[..np.action_dim()]).is_ok()
                    {
                        let vx = self.nav_act_buf[0].clamp(-0.5, 0.5);
                        let vy = self.nav_act_buf[1].clamp(-0.35, 0.35);
                        let wz = self.nav_act_buf[2].clamp(-0.8, 0.8);
                        self.prev_nav_cmd = [vx, vy, wz];
                        let _ = self.arbiter.submit(
                            CommandIntent {
                                vx,
                                vy,
                                wz,
                                mode: ControlMode::Walk,
                                source: AuthoritySource::AutonomousNav,
                            },
                            now_ms,
                        );
                    }
                }
            }
        }

        let (cmd, _deadman_tripped) = self.arbiter.evaluate(now_ms);
        let driving = read_ok
            && !sensor_stale
            && !self.ramp.is_active()
            && self.policy_bank.has_any()
            && !matches!(
                cmd.mode,
                ControlMode::Stand | ControlMode::Relax | ControlMode::Wave | ControlMode::Fold
            );

        if driving && !self.was_driving {
            self.policy_bank.reset_all();
            self.safety.adopt_pose(self.feedback.joint_pos);
            self.last_action = [0.0; NUM_DOF];
        } else if !driving && self.was_driving {
            self.hold_pose = self.feedback.joint_pos;
        }
        self.was_driving = driving;

        let mut goals = if let Some(ramp_pose) = self.ramp.next_pose() {
            ramp_pose
        } else if self.torque_on && !driving {
            let t_s = (now_ms as f32) * 0.001;
            match cmd.mode {
                ControlMode::Fold => FOLD_POSE_RAD,
                ControlMode::Wave => {
                    let mut p = DEFAULT_POSE_RAD;
                    // Lift front-right leg (R1: indices 3, 4, 5) and wave playfully
                    let wave = libm::sinf(t_s * 8.8);
                    p[3] = (0.25 + 0.35 * wave).clamp(JOINT_SPECS[3].limit_min_rad, JOINT_SPECS[3].limit_max_rad);
                    p[4] = (-1.15f32).clamp(JOINT_SPECS[4].limit_min_rad, JOINT_SPECS[4].limit_max_rad);
                    p[5] = (1.15 + 0.25 * wave).clamp(JOINT_SPECS[5].limit_min_rad, JOINT_SPECS[5].limit_max_rad);
                    p
                }
                ControlMode::Stand => {
                    let mut p = DEFAULT_POSE_RAD;
                    // Gentle 0.3 Hz idle breathing + ToF curiosity pitch lift on front legs
                    let breath = 0.025 * libm::sinf(t_s * 1.885);
                    let curious = self
                        .last_filtered_tof
                        .map(|t| t.clear_ceil_ahead < 0.25 || t.clear_left < 0.25 || t.clear_right < 0.25)
                        .unwrap_or(false);
                    for leg in 0..6 {
                        let hip = leg * 3 + 1;
                        let knee = leg * 3 + 2;
                        let pitch_curious = if curious && leg < 2 { -0.08 } else { 0.0 };
                        p[hip] = (p[hip] + breath + pitch_curious)
                            .clamp(JOINT_SPECS[hip].limit_min_rad, JOINT_SPECS[hip].limit_max_rad);
                        p[knee] = (p[knee] - breath)
                            .clamp(JOINT_SPECS[knee].limit_min_rad, JOINT_SPECS[knee].limit_max_rad);
                    }
                    p
                }
                _ => self.hold_pose,
            }
        } else {
            self.hold_pose
        };

        self.last_policy_fault = None;
        if driving {
            if let Some(p) = self.policy_bank.select_for_mode(cmd.mode) {
                let obs_in = ObservationInput {
                    base_ang_vel: gyro,
                    projected_gravity: grav,
                    cmd_vel: [cmd.vx, cmd.vy, cmd.wz],
                    cmd_pose: [0.0; 4],
                    joint_pos: self.feedback.joint_pos,
                    joint_vel: self.feedback.joint_vel,
                    last_action: self.last_action,
                    time_s: (now_ms as f32) * 0.001,
                    elevation_grid: sensor.elevation_grid,
                };
                let obs_dim = p.obs_dim();
                let res = match obs_dim {
                    69 => {
                        let mut o69 = [0.0f32; 69];
                        build_obs_walk_69(&obs_in, &mut o69);
                        p.forward(&o69, &mut self.act_buf)
                    }
                    132 => {
                        build_obs_walk_132(&obs_in, &mut self.obs_buf);
                        p.forward(&self.obs_buf, &mut self.act_buf)
                    }
                    _ => Err(crate::policy::PolicyError::InvalidDimension),
                };
                match res {
                    Ok(()) => {
                        let scale = p.action_scale() * self.last_derating_scale;
                        for i in 0..NUM_DOF {
                            let a = self.act_buf[i];
                            self.last_action[i] = a;
                            goals[i] = DEFAULT_POSE_RAD[i] + a * scale;
                        }
                    }
                    Err(e) => {
                        self.last_policy_fault = Some(match e {
                            crate::policy::PolicyError::NonFinite => FaultCode::PolicyNonFinite,
                            _ => FaultCode::PolicyDimensionMismatch,
                        });
                    }
                }
            }
        }

        let verdict = match self.safety.apply(&goals, &self.feedback, cmd.mode) {
            Ok(v) => v,
            Err(_) => {
                self.bus_errors = self.bus_errors.saturating_add(1);
                self.last_bus_fault = Some(FaultCode::BusWriteError);
                crate::safety::SafetyVerdict {
                    not_finite: false,
                    clamped_any: false,
                    fallen: self.safety.fallen(),
                    low_voltage: self.feedback.bus_voltage_v < 9.6,
                    over_temp: false,
                    thermal_latched: self.safety.thermal_latched(),
                    derating_scale: 1.0,
                    targets_written: self.hold_pose,
                }
            }
        };
        if verdict.thermal_latched {
            self.torque_on = false;
        }
        self.last_derating_scale = verdict.derating_scale;

        if verdict.over_temp {
            self.over_temp_ticks = self.over_temp_ticks.saturating_add(1);
            if self.over_temp_ticks >= 250 && driving && !self.thermal_auto_relaxed {
                self.thermal_auto_relaxed = true;
                let _ = self.arbiter.submit(
                    CommandIntent {
                        vx: 0.0,
                        vy: 0.0,
                        wz: 0.0,
                        mode: ControlMode::Relax,
                        source: AuthoritySource::OperatorCli,
                    },
                    now_ms,
                );
                self.events.record(now_ms, LogLevel::Warn, EventKind::ThermalDerate, 65);
            }
        } else {
            self.over_temp_ticks = 0;
            self.thermal_auto_relaxed = false;
        }

        if self.last_bus_fault.is_some() {
            self.events.record(now_ms, LogLevel::Error, EventKind::BusError, 1);
        }
        if verdict.thermal_latched {
            self.events.record(now_ms, LogLevel::Critical, EventKind::ThermalLatch, 75);
            self.blackbox.freeze();
        } else if verdict.over_temp {
            self.events.record(now_ms, LogLevel::Warn, EventKind::ThermalDerate, 60);
        }
        if verdict.low_voltage {
            self.events.record(now_ms, LogLevel::Warn, EventKind::LowVoltage, 96);
        }
        if verdict.not_finite {
            self.events.record(now_ms, LogLevel::Error, EventKind::NotFinite, 1);
            self.blackbox.freeze();
        }

        let loop_slow = loop_hz > 0.0 && loop_hz < 35.0;
        let reason = self
            .last_bus_fault
            .or(self.safety.last_fault())
            .or(self.last_policy_fault)
            .or(if loop_slow {
                Some(FaultCode::ControlLoopSlow)
            } else {
                None
            });

        // Microduck Invariant 5: environmental/board states NEVER mark healthy=false.
        let healthy = reason.is_none();
        let degraded = sensor_stale || verdict.fallen || verdict.low_voltage || verdict.over_temp;

        let mut hottest_c = 0.0f32;
        let mut hottest_id = 1u8;
        for (idx, &t) in self.feedback.temperatures_c.iter().enumerate() {
            if t > hottest_c {
                hottest_c = t;
                hottest_id = crate::config::JOINT_SPECS[idx].servo_id;
            }
        }

        let active_policy = self.policy_bank.active_name_bytes();

        let health = HealthReport {
            healthy,
            degraded,
            fallen: verdict.fallen,
            low_voltage: verdict.low_voltage,
            sensor_stale,
            thermal_latched: verdict.thermal_latched,
            derating_scale: verdict.derating_scale,
            last_reset_reason: self.reset_reason,
            dropped_logs: self.events.dropped(),
            bus_errors: self.bus_errors,
            loop_hz,
            bus_voltage_v: self.feedback.bus_voltage_v,
            hottest_servo_c: hottest_c,
            hottest_servo_id: hottest_id,
            active_policy,
            reason,
        };

        self.blackbox.push(BlackboxSample {
            seq: self.seq,
            t_ms: now_ms,
            bus_voltage_v: self.feedback.bus_voltage_v,
            hottest_servo_c: hottest_c,
            mode: cmd.mode,
            fallen: verdict.fallen,
            degraded,
            joint_pos: self.feedback.joint_pos,
            joint_targets: verdict.targets_written,
        });

        if let Some(raw_tof) = sensor.raw_tof {
            self.last_filtered_tof = Some(self.tof_filter.filter(raw_tof, &self.feedback.joint_pos));
        }
        let foot_contacts = self.foot_est.update(&self.feedback, &verdict.targets_written);

        let tel = TelemetryFrame {
            seq: self.seq,
            t_ms: now_ms,
            mode: cmd.mode,
            active_source: if driving {
                cmd.source
            } else {
                AuthoritySource::OperatorCli
            },
            healthy,
            degraded,
            fallen: verdict.fallen,
            low_voltage: verdict.low_voltage,
            sensor_stale,
            bus_voltage_v: self.feedback.bus_voltage_v,
            hottest_servo_c: hottest_c,
            loop_hz,
            imu_quat: sensor.imu_quat,
            foot_contacts,
            joint_pos: self.feedback.joint_pos,
            joint_targets: verdict.targets_written,
        };

        (tel, health)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sts3215::MockSimBus;

    #[test]
    fn calib_zeros_refuses_when_torque_on_or_out_of_range_and_succeeds_in_relax() {
        let mut ctrl = HexapodController::new(MockSimBus::default(), SafetyConfig::default(), 500);
        // Initially torque_on=false -> succeeds at default_pose
        let ticks = ctrl.calib_zeros(100).unwrap();
        assert_eq!(ticks[0], 2048);

        // Turn torque on -> calib_zeros must fail closed
        ctrl.init_servos().unwrap();
        assert!(ctrl.calib_zeros(120).is_err());

        // Relax -> out-of-range joint_pos (-3.1 rad -> ~27 ticks < 512) must fail
        ctrl.relax().unwrap();
        ctrl.bus_mut().pos[0] = -3.1;
        assert!(ctrl.calib_zeros(140).is_err());
    }

    #[test]
    fn thermal_derating_scales_down_policy_delta_on_next_tick() {
        let mut ctrl = HexapodController::new(MockSimBus::default(), SafetyConfig::default(), 500);
        ctrl.init_servos().unwrap();
        let sensor = SensorSample {
            valid: true,
            ..Default::default()
        };
        // Step 50 ticks (1 Hz slow_sensors cadence) at 67.5C -> derating_scale = 0.70
        ctrl.bus_mut().temperatures_c[0] = 67.5;
        let mut last_h = HealthReport::default();
        for t in 1..=50u64 {
            let (_tel, h) = ctrl.step(&sensor, t * 20, 50.0);
            last_h = h;
        }
        assert!((last_h.derating_scale - 0.70).abs() < 1e-4);
    }

    #[test]
    fn nav_gru_runs_at_10hz_and_operator_cli_preempts() {
        let nav_bytes = std::fs::read("../../policies/policy_nav_gru.spol").expect("policy_nav_gru.spol");
        let nav_runner = PolicyRunner::from_spol_bytes(&nav_bytes, None).unwrap();
        let mut ctrl = HexapodController::new(MockSimBus::default(), SafetyConfig::default(), 500);
        ctrl.init_servos().unwrap();
        ctrl.set_nav_policy(nav_runner);
        ctrl.set_nav_enabled(true);

        let sensor = SensorSample {
            valid: true,
            ..Default::default()
        };
        // Step 60 ticks so 1.0s init ramp completes and 10 Hz nav ticks fire
        let mut last_tel = None;
        for t in 1..=60u64 {
            let (tel, _) = ctrl.step(&sensor, t * 20, 50.0);
            last_tel = Some(tel);
        }
        assert_eq!(last_tel.unwrap().mode, ControlMode::Walk);

        // OperatorCli preempts AutonomousNav immediately
        assert!(ctrl.submit_command(
            CommandIntent {
                vx: 0.0,
                vy: 0.0,
                wz: 0.0,
                mode: ControlMode::Stand,
                source: AuthoritySource::OperatorCli,
            },
            1220,
        ));
        let (tel_cli, _) = ctrl.step(&sensor, 1220, 50.0);
        assert_eq!(tel_cli.mode, ControlMode::Stand);
    }

    #[test]
    fn wave_and_fold_modes_produce_valid_joint_targets() {
        let mut ctrl = HexapodController::new(MockSimBus::default(), SafetyConfig::default(), 2000);
        ctrl.init_servos().unwrap();
        let sensor = SensorSample {
            valid: true,
            ..Default::default()
        };
        for t in 1..=52u64 {
            let _ = ctrl.step(&sensor, t * 20, 50.0);
        }

        assert!(ctrl.submit_command(
            CommandIntent {
                vx: 0.0,
                vy: 0.0,
                wz: 0.0,
                mode: ControlMode::Wave,
                source: AuthoritySource::OperatorCli,
            },
            1060,
        ));
        let (tel_wave, _) = ctrl.step(&sensor, 1080, 50.0);
        assert_eq!(tel_wave.mode, ControlMode::Wave);
        for i in 0..NUM_DOF {
            assert!(tel_wave.joint_targets[i].is_finite());
            assert!(tel_wave.joint_targets[i] >= JOINT_SPECS[i].limit_min_rad);
            assert!(tel_wave.joint_targets[i] <= JOINT_SPECS[i].limit_max_rad);
        }

        assert!(ctrl.submit_command(
            CommandIntent {
                vx: 0.0,
                vy: 0.0,
                wz: 0.0,
                mode: ControlMode::Fold,
                source: AuthoritySource::OperatorCli,
            },
            1100,
        ));
        let (tel_fold, _) = ctrl.step(&sensor, 1120, 50.0);
        assert_eq!(tel_fold.mode, ControlMode::Fold);
        for i in 0..NUM_DOF {
            assert!(tel_fold.joint_targets[i].is_finite());
            assert!(tel_fold.joint_targets[i] >= JOINT_SPECS[i].limit_min_rad);
            assert!(tel_fold.joint_targets[i] <= JOINT_SPECS[i].limit_max_rad);
        }
    }

    #[test]
    fn stand_idle_breathing_and_tof_curiosity_modulate_pose() {
        let mut ctrl = HexapodController::new(MockSimBus::default(), SafetyConfig::default(), 2000);
        ctrl.init_servos().unwrap();
        let sensor_far = SensorSample {
            valid: true,
            ..Default::default()
        };
        for t in 1..=52u64 {
            let _ = ctrl.step(&sensor_far, t * 20, 50.0);
        }
        assert!(ctrl.submit_command(
            CommandIntent {
                vx: 0.0,
                vy: 0.0,
                wz: 0.0,
                mode: ControlMode::Stand,
                source: AuthoritySource::OperatorCli,
            },
            1060,
        ));
        let (tel_a, _) = ctrl.step(&sensor_far, 1080, 50.0);
        let (tel_b, _) = ctrl.step(&sensor_far, 1500, 50.0);
        assert!((tel_a.joint_targets[1] - tel_b.joint_targets[1]).abs() > 1e-4);

        let sensor_near = SensorSample {
            valid: true,
            raw_tof: Some(crate::tof_filter::RawToFReading {
                clear_left: 0.15,
                clear_right: 0.50,
                clear_ceil: 0.80,
                clear_ceil_ahead: Some(0.15),
            }),
            ..Default::default()
        };
        let _ = ctrl.step(&sensor_near, 1520, 50.0);
        let (tel_near, _) = ctrl.step(&sensor_near, 1540, 50.0);
        assert!(tel_near.joint_targets[1] < DEFAULT_POSE_RAD[1]);
    }

    #[test]
    fn sustained_over_temp_triggers_thermal_auto_relax() {
        let walk_bytes = std::fs::read("../../policies/policy_walk.spol").expect("policy_walk.spol");
        let runner = PolicyRunner::from_spol_bytes(&walk_bytes, None).unwrap();
        let mut ctrl = HexapodController::new(MockSimBus::default(), SafetyConfig::default(), 10000);
        ctrl.set_policy(runner);
        ctrl.init_servos().unwrap();
        let sensor = SensorSample {
            valid: true,
            ..Default::default()
        };
        for t in 1..=52u64 {
            let _ = ctrl.step(&sensor, t * 20, 50.0);
        }
        assert!(ctrl.submit_command(
            CommandIntent {
                vx: 0.2,
                vy: 0.0,
                wz: 0.0,
                mode: ControlMode::Walk,
                source: AuthoritySource::OperatorCli,
            },
            1060,
        ));
        ctrl.bus_mut().temperatures_c[0] = 65.0;
        let mut last_mode = ControlMode::Walk;
        for t in 54..=400u64 {
            let mut live_sensor = sensor;
            live_sensor.gyro[0] = ((t % 2) as f32) * 0.01;
            let (tel, _) = ctrl.step(&live_sensor, t * 20, 50.0);
            last_mode = tel.mode;
        }
        assert_eq!(last_mode, ControlMode::Relax);
    }
}
