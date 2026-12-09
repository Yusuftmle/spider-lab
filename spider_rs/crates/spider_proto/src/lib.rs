#![cfg_attr(not(feature = "std"), no_std)]
//! Wire protocol and shared contracts for `spider_rs` (ESP32-S3 + Windows Host).
//!
//! Core types (`AuthoritySource`, `ControlMode`, `CommandIntent`, `HealthReport`,
//! `TelemetryFrame`) are `#![no_std]` and fixed-size so the firmware and host
//! share one exact contract. Under the `std` feature, JSON-RPC 2.0 NDJSON
//! framing (`Request`, `Response`, `RpcError`) is enabled with strict
//! `#[serde(deny_unknown_fields)]` validation.

use serde::{Deserialize, Serialize};

pub const JSONRPC_VERSION: &str = "2.0";
pub const API_VERSION: u32 = 1;
pub const NUM_DOF: usize = 18;

/// Command authority ordered from lowest (0) to highest (3) priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum AuthoritySource {
    AutonomousNav = 0,
    RemoteWs = 1,
    #[default]
    OperatorCli = 2,
    LocalGamepad = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum ControlMode {
    #[default]
    Walk = 0,
    Prowl = 1,
    Threat = 2,
    Climb = 3,
    Stand = 4,
    Relax = 5,
    Wave = 6,
    Fold = 7,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum FaultCode {
    BootGateRefused = 1,
    BusReadTimeout = 2,
    BusWriteError = 3,
    BusProtocolError = 4,
    PolicyNotLoaded = 5,
    PolicyDimensionMismatch = 6,
    PolicyNonFinite = 7,
    ControlLoopSlow = 8,
    NotFiniteTarget = 9,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommandIntent {
    pub vx: f32,
    pub vy: f32,
    pub wz: f32,
    #[serde(default)]
    pub mode: ControlMode,
    #[serde(default)]
    pub source: AuthoritySource,
}

impl Default for CommandIntent {
    fn default() -> Self {
        Self {
            vx: 0.0,
            vy: 0.0,
            wz: 0.0,
            mode: ControlMode::Stand,
            source: AuthoritySource::OperatorCli,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum ResetReason {
    #[default]
    Unknown = 0,
    PowerOn = 1,
    Brownout = 2,
    Watchdog = 3,
    Panic = 4,
    Software = 5,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum LogLevel {
    Info = 0,
    Warn = 1,
    Error = 2,
    Critical = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum EventKind {
    Boot = 0,
    BusError = 1,
    ThermalDerate = 2,
    ThermalLatch = 3,
    ThermalCleared = 4,
    LowVoltage = 5,
    NotFinite = 6,
    Fallen = 7,
    SensorStale = 8,
    CalibSaved = 9,
    OtaConfirmed = 10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventRecord {
    pub seq: u32,
    pub t_ms: u64,
    pub level: LogLevel,
    pub kind: EventKind,
    pub detail_code: u16,
    pub suppressed: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlackboxSample {
    pub seq: u32,
    pub t_ms: u64,
    pub bus_voltage_v: f32,
    pub hottest_servo_c: f32,
    pub mode: ControlMode,
    pub fallen: bool,
    pub degraded: bool,
    pub joint_pos: [f32; NUM_DOF],
    pub joint_targets: [f32; NUM_DOF],
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HealthReport {
    /// True unless a software/release/bus-protocol/loop-rate fault occurred.
    /// Environmental/board states (fallen, low_voltage) set `degraded = true`, NOT `healthy = false`.
    pub healthy: bool,
    pub degraded: bool,
    pub fallen: bool,
    pub low_voltage: bool,
    pub sensor_stale: bool,
    pub thermal_latched: bool,
    pub derating_scale: f32,
    pub last_reset_reason: ResetReason,
    pub dropped_logs: u32,
    pub bus_errors: u32,
    pub loop_hz: f32,
    pub bus_voltage_v: f32,
    pub hottest_servo_c: f32,
    pub hottest_servo_id: u8,
    pub active_policy: [u8; 24],
    pub reason: Option<FaultCode>,
}

impl Default for HealthReport {
    fn default() -> Self {
        let mut active_policy = [0u8; 24];
        active_policy[..4].copy_from_slice(b"none");
        Self {
            healthy: true,
            degraded: false,
            fallen: false,
            low_voltage: false,
            sensor_stale: true,
            thermal_latched: false,
            derating_scale: 1.0,
            last_reset_reason: ResetReason::Unknown,
            dropped_logs: 0,
            bus_errors: 0,
            loop_hz: 0.0,
            bus_voltage_v: 0.0,
            hottest_servo_c: 0.0,
            hottest_servo_id: 0,
            active_policy,
            reason: None,
        }
    }
}

impl HealthReport {
    pub fn policy_name_str(&self) -> &str {
        let len = self
            .active_policy
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.active_policy.len());
        core::str::from_utf8(&self.active_policy[..len]).unwrap_or("invalid")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TelemetryFrame {
    pub seq: u32,
    pub t_ms: u64,
    pub mode: ControlMode,
    pub active_source: AuthoritySource,
    pub healthy: bool,
    pub degraded: bool,
    pub fallen: bool,
    pub low_voltage: bool,
    pub sensor_stale: bool,
    pub bus_voltage_v: f32,
    pub hottest_servo_c: f32,
    pub loop_hz: f32,
    pub imu_quat: [f32; 4],
    pub foot_contacts: [f32; 6],
    pub joint_pos: [f32; NUM_DOF],
    pub joint_targets: [f32; NUM_DOF],
}

#[cfg(feature = "std")]
pub mod rpc {
    extern crate std;
    use std::string::{String, ToString};

    use serde::{Deserialize, Serialize};
    use serde_json::Value;

    use super::{CommandIntent, HealthReport, JSONRPC_VERSION, TelemetryFrame};

    pub mod method {
        pub const ROBOT_HEALTH: &str = "robot.health";
        pub const ROBOT_STATE: &str = "robot.state";
        pub const ROBOT_SET_COMMAND: &str = "robot.set_command";
        pub const ROBOT_INIT: &str = "robot.init";
        pub const ROBOT_RELAX: &str = "robot.relax";
        pub const ROBOT_SUBSCRIBE: &str = "robot.subscribe";
        pub const ROBOT_SAFE_TO_RESTART: &str = "robot.safe_to_restart";
        pub const ROBOT_TELEMETRY: &str = "robot.telemetry";
        pub const ROBOT_LOGS: &str = "robot.logs";
        pub const ROBOT_BLACKBOX: &str = "robot.blackbox";
        pub const ROBOT_CALIB_ZEROS: &str = "robot.calib_zeros";
        pub const ROBOT_CALIB_TOF: &str = "robot.calib_tof";
    }

    pub mod code {
        pub const PARSE_ERROR: i32 = -32700;
        pub const INVALID_REQUEST: i32 = -32600;
        pub const METHOD_NOT_FOUND: i32 = -32601;
        pub const INVALID_PARAMS: i32 = -32602;
        pub const INTERNAL_ERROR: i32 = -32603;
    }

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(untagged)]
    pub enum Id {
        Number(i64),
        String(String),
    }

    #[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct EmptyParams {}

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct ActionResult {
        pub accepted: bool,
        pub message: String,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct SafeToRestartResult {
        pub safe: bool,
        pub reason: String,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct CalibZerosResult {
        pub accepted: bool,
        pub zero_ticks: [u16; super::NUM_DOF],
        pub message: String,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub enum Call {
        Health,
        State,
        SetCommand(CommandIntent),
        Init,
        Relax,
        Subscribe,
        SafeToRestart,
        Logs,
        Blackbox,
        CalibZeros,
        CalibTof,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub enum Notification {
        Telemetry(TelemetryFrame),
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct Request {
        pub jsonrpc: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub id: Option<Id>,
        pub method: String,
        #[serde(default)]
        pub params: Option<Value>,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct RpcError {
        pub code: i32,
        pub message: String,
    }

    impl RpcError {
        pub fn new(code: i32, message: impl Into<String>) -> Self {
            Self {
                code,
                message: message.into(),
            }
        }
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct Response {
        pub jsonrpc: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub id: Option<Id>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub result: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub error: Option<RpcError>,
    }

    impl Response {
        pub fn ok<T: Serialize>(id: Option<Id>, value: &T) -> Self {
            Self {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id,
                result: Some(serde_json::to_value(value).unwrap()),
                error: None,
            }
        }

        pub fn err(id: Option<Id>, error: RpcError) -> Self {
            Self {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id,
                result: None,
                error: Some(error),
            }
        }
    }

    impl Request {
        pub fn call(id: Id, call: &Call) -> Self {
            let (method, params) = match call {
                Call::Health => (method::ROBOT_HEALTH, None),
                Call::State => (method::ROBOT_STATE, None),
                Call::SetCommand(cmd) => {
                    (method::ROBOT_SET_COMMAND, Some(serde_json::to_value(cmd).unwrap()))
                }
                Call::Init => (method::ROBOT_INIT, None),
                Call::Relax => (method::ROBOT_RELAX, None),
                Call::Subscribe => (method::ROBOT_SUBSCRIBE, None),
                Call::SafeToRestart => (method::ROBOT_SAFE_TO_RESTART, None),
                Call::Logs => (method::ROBOT_LOGS, None),
                Call::Blackbox => (method::ROBOT_BLACKBOX, None),
                Call::CalibZeros => (method::ROBOT_CALIB_ZEROS, None),
                Call::CalibTof => (method::ROBOT_CALIB_TOF, None),
            };
            Self {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: Some(id),
                method: method.to_owned(),
                params,
            }
        }

        pub fn notify_call(call: &Call) -> Self {
            let mut req = Self::call(Id::Number(0), call);
            req.id = None;
            req
        }

        pub fn notify_telemetry(frame: &TelemetryFrame) -> Self {
            Self {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id: None,
                method: method::ROBOT_TELEMETRY.to_owned(),
                params: Some(serde_json::to_value(frame).unwrap()),
            }
        }

        pub fn as_call(&self) -> Result<Call, RpcError> {
            if self.jsonrpc != JSONRPC_VERSION {
                return Err(RpcError::new(
                    code::INVALID_REQUEST,
                    std::format!("unsupported jsonrpc version: {}", self.jsonrpc),
                ));
            }
            let val = self
                .params
                .clone()
                .unwrap_or_else(|| Value::Object(Default::default()));
            match self.method.as_str() {
                method::ROBOT_HEALTH => serde_json::from_value::<EmptyParams>(val)
                    .map(|_| Call::Health)
                    .map_err(|e| RpcError::new(code::INVALID_PARAMS, e.to_string())),
                method::ROBOT_STATE => serde_json::from_value::<EmptyParams>(val)
                    .map(|_| Call::State)
                    .map_err(|e| RpcError::new(code::INVALID_PARAMS, e.to_string())),
                method::ROBOT_SET_COMMAND => {
                    let cmd: CommandIntent = serde_json::from_value(val)
                        .map_err(|e| RpcError::new(code::INVALID_PARAMS, e.to_string()))?;
                    if !cmd.vx.is_finite() || !cmd.vy.is_finite() || !cmd.wz.is_finite() {
                        return Err(RpcError::new(
                            code::INVALID_PARAMS,
                            "non-finite velocity command",
                        ));
                    }
                    Ok(Call::SetCommand(cmd))
                }
                method::ROBOT_INIT => serde_json::from_value::<EmptyParams>(val)
                    .map(|_| Call::Init)
                    .map_err(|e| RpcError::new(code::INVALID_PARAMS, e.to_string())),
                method::ROBOT_RELAX => serde_json::from_value::<EmptyParams>(val)
                    .map(|_| Call::Relax)
                    .map_err(|e| RpcError::new(code::INVALID_PARAMS, e.to_string())),
                method::ROBOT_SUBSCRIBE => serde_json::from_value::<EmptyParams>(val)
                    .map(|_| Call::Subscribe)
                    .map_err(|e| RpcError::new(code::INVALID_PARAMS, e.to_string())),
                method::ROBOT_SAFE_TO_RESTART => serde_json::from_value::<EmptyParams>(val)
                    .map(|_| Call::SafeToRestart)
                    .map_err(|e| RpcError::new(code::INVALID_PARAMS, e.to_string())),
                method::ROBOT_LOGS => serde_json::from_value::<EmptyParams>(val)
                    .map(|_| Call::Logs)
                    .map_err(|e| RpcError::new(code::INVALID_PARAMS, e.to_string())),
                method::ROBOT_BLACKBOX => serde_json::from_value::<EmptyParams>(val)
                    .map(|_| Call::Blackbox)
                    .map_err(|e| RpcError::new(code::INVALID_PARAMS, e.to_string())),
                method::ROBOT_CALIB_ZEROS => serde_json::from_value::<EmptyParams>(val)
                    .map(|_| Call::CalibZeros)
                    .map_err(|e| RpcError::new(code::INVALID_PARAMS, e.to_string())),
                method::ROBOT_CALIB_TOF => serde_json::from_value::<EmptyParams>(val)
                    .map(|_| Call::CalibTof)
                    .map_err(|e| RpcError::new(code::INVALID_PARAMS, e.to_string())),
                other => Err(RpcError::new(
                    code::METHOD_NOT_FOUND,
                    std::format!("unknown method: {other}"),
                )),
            }
        }
    }

    pub fn health_result_round_trip(h: &HealthReport) -> Result<HealthReport, serde_json::Error> {
        let s = serde_json::to_string(h)?;
        serde_json::from_str(&s)
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use rpc::*;

    #[test]
    fn authority_priority_ordering() {
        assert!(AuthoritySource::LocalGamepad > AuthoritySource::OperatorCli);
        assert!(AuthoritySource::OperatorCli > AuthoritySource::RemoteWs);
        assert!(AuthoritySource::RemoteWs > AuthoritySource::AutonomousNav);
    }

    #[test]
    fn unknown_fields_fail_closed() {
        let raw = r#"{"jsonrpc":"2.0","id":1,"method":"robot.set_command","params":{"vx":0.2,"vy":0.0,"wz":0.0,"extra":1}}"#;
        let req: Request = serde_json::from_str(raw).unwrap();
        let err = req.as_call().unwrap_err();
        assert_eq!(err.code, code::INVALID_PARAMS);
    }

    #[test]
    fn non_finite_velocity_rejected() {
        let raw = r#"{"jsonrpc":"2.0","id":2,"method":"robot.set_command","params":{"vx":0.2,"vy":0.0,"wz":null}}"#;
        let req: Request = serde_json::from_str(raw).unwrap();
        assert_eq!(req.as_call().unwrap_err().code, code::INVALID_PARAMS);
    }
}
