//! Hardware-agnostic ActuatorBus trait + MockSimBus, Sts3215Bus (Feetech dual-UART), and Esp32BridgeBus.

use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;
use std::io::Write;

use crate::bundle::RobotSpec;

#[derive(Debug, thiserror::Error)]
pub enum BusError {
    #[error("joint count mismatch: expected {expected}, got {got}")]
    JointCount { expected: usize, got: usize },
    #[error("serial / IO error on {port}: {detail}")]
    Io { port: String, detail: String },
    #[error("protocol error: {0}")]
    Protocol(String),
}

#[derive(Debug, Clone)]
pub struct BusFeedback {
    pub joint_pos: Vec<f64>,
    pub joint_vel: Vec<f64>,
    pub bus_voltage_v: f64,
    pub currents_a: Vec<f64>,
    pub temperatures_c: Vec<f64>,
}

pub trait ActuatorBus: Send {
    fn name(&self) -> &str;
    fn num_joints(&self) -> usize;
    fn init_servos(&mut self, default_pose: &[f64]) -> Result<(), BusError>;
    fn set_torque(&mut self, enabled: bool) -> Result<(), BusError>;
    fn sync_read(&mut self) -> Result<BusFeedback, BusError>;
    fn sync_write(&mut self, goal_positions_rad: &[f64]) -> Result<(), BusError>;
    fn relax(&mut self) -> Result<(), BusError>;
}

/// First-order kinematic simulator bus for unit tests, CI, and offline verification.
#[derive(Debug, Clone)]
pub struct MockSimBus {
    pub num_dof: usize,
    pub torque_enabled: bool,
    pub pos: Vec<f64>,
    pub vel: Vec<f64>,
    pub last_written: Vec<f64>,
    pub bus_voltage_v: f64,
    pub write_count: u64,
}

impl MockSimBus {
    pub fn from_robot_spec(spec: &RobotSpec) -> Self {
        let n = spec.num_dof();
        Self {
            num_dof: n,
            torque_enabled: false,
            pos: spec.default_pose.clone(),
            vel: vec![0.0; n],
            last_written: spec.default_pose.clone(),
            bus_voltage_v: 12.0,
            write_count: 0,
        }
    }
}

impl ActuatorBus for MockSimBus {
    fn name(&self) -> &str {
        "MockSimBus"
    }

    fn num_joints(&self) -> usize {
        self.num_dof
    }

    fn init_servos(&mut self, default_pose: &[f64]) -> Result<(), BusError> {
        if default_pose.len() != self.num_dof {
            return Err(BusError::JointCount {
                expected: self.num_dof,
                got: default_pose.len(),
            });
        }
        self.torque_enabled = true;
        self.pos = default_pose.to_vec();
        self.last_written = default_pose.to_vec();
        self.vel.fill(0.0);
        Ok(())
    }

    fn set_torque(&mut self, enabled: bool) -> Result<(), BusError> {
        self.torque_enabled = enabled;
        Ok(())
    }

    fn sync_read(&mut self) -> Result<BusFeedback, BusError> {
        Ok(BusFeedback {
            joint_pos: self.pos.clone(),
            joint_vel: self.vel.clone(),
            bus_voltage_v: self.bus_voltage_v,
            currents_a: vec![0.25; self.num_dof],
            temperatures_c: vec![34.0; self.num_dof],
        })
    }

    fn sync_write(&mut self, goal_positions_rad: &[f64]) -> Result<(), BusError> {
        if goal_positions_rad.len() != self.num_dof {
            return Err(BusError::JointCount {
                expected: self.num_dof,
                got: goal_positions_rad.len(),
            });
        }
        self.write_count += 1;
        self.last_written = goal_positions_rad.to_vec();
        if self.torque_enabled {
            for i in 0..self.num_dof {
                let prev = self.pos[i];
                // First-order servo tracking at 50 Hz
                let next = prev + 0.65 * (goal_positions_rad[i] - prev);
                self.vel[i] = (next - prev) / 0.02;
                self.pos[i] = next;
            }
        }
        Ok(())
    }

    fn relax(&mut self) -> Result<(), BusError> {
        self.torque_enabled = false;
        self.vel.fill(0.0);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Feetech STS3215 Dual-UART Half-Duplex Protocol Codec & Bus
// ---------------------------------------------------------------------------

pub const STS_TICKS_PER_REV: f64 = 4096.0;
pub const STS_DEFAULT_ZERO_TICK: u16 = 2048;

pub fn radian_to_sts_tick(rad: f64, zero_tick: u16, direction: i8) -> u16 {
    let dir = if direction < 0 { -1.0 } else { 1.0 };
    let ticks = (zero_tick as f64) + dir * (rad * STS_TICKS_PER_REV / TAU);
    ticks.round().clamp(0.0, 4095.0) as u16
}

pub fn sts_tick_to_radian(tick: u16, zero_tick: u16, direction: i8) -> f64 {
    let dir = if direction < 0 { -1.0 } else { 1.0 };
    dir * ((tick as f64) - (zero_tick as f64)) * (TAU / STS_TICKS_PER_REV)
}

pub fn sts_checksum(body: &[u8]) -> u8 {
    let sum: u32 = body.iter().map(|&b| b as u32).sum();
    (!(sum & 0xFF)) as u8
}

/// Builds a Feetech SCS/STS Protocol 1.0 WRITE_DATA (0x03) packet for Torque Enable (reg 0x28).
pub fn encode_sts_torque_enable(id: u8, enabled: bool) -> Vec<u8> {
    let val = u8::from(enabled);
    let mut pkt = vec![0xFF, 0xFF, id, 0x04, 0x03, 0x28, val];
    let chk = sts_checksum(&pkt[2..]);
    pkt.push(chk);
    pkt
}

/// Builds a Feetech SCS/STS Protocol 1.0 SYNC_WRITE (0x83) packet for Goal Position (reg 0x2A, len 2).
pub fn encode_sts_sync_write_goal_pos(targets: &[(u8, u16)]) -> Vec<u8> {
    const ADDR_GOAL_POS_L: u8 = 0x2A;
    const DATA_LEN_PER_SERVO: u8 = 2;
    let payload_len = 4 + targets.len() * (1 + DATA_LEN_PER_SERVO as usize);
    let mut pkt = Vec::with_capacity(4 + payload_len);
    pkt.push(0xFF);
    pkt.push(0xFF);
    pkt.push(0xFE); // Broadcast ID
    pkt.push(payload_len as u8);
    pkt.push(0x83); // SYNC_WRITE
    pkt.push(ADDR_GOAL_POS_L);
    pkt.push(DATA_LEN_PER_SERVO);
    for &(id, tick) in targets {
        pkt.push(id);
        pkt.push((tick & 0xFF) as u8);
        pkt.push(((tick >> 8) & 0xFF) as u8);
    }
    let chk = sts_checksum(&pkt[2..]);
    pkt.push(chk);
    pkt
}

#[derive(Debug, Clone)]
pub struct StsServoMapping {
    pub id: u8,
    pub bus: String,
    pub zero_tick: u16,
    pub direction: i8,
}

pub struct Sts3215Bus {
    pub mappings: Vec<StsServoMapping>,
    pub port_map: HashMap<String, String>,
    pub baudrate: u32,
    ports: HashMap<String, Box<dyn serialport::SerialPort>>,
    last_pos: Vec<f64>,
    torque_enabled: bool,
}

impl Sts3215Bus {
    pub fn from_robot_spec(spec: &RobotSpec, port_map: HashMap<String, String>, baudrate: u32) -> Self {
        let mappings = spec
            .joints
            .iter()
            .enumerate()
            .map(|(idx, j)| StsServoMapping {
                id: j.servo_id.unwrap_or((idx + 1) as u8),
                bus: j.bus.clone().unwrap_or_else(|| "uart1_left".to_owned()),
                zero_tick: j.zero_tick.unwrap_or(STS_DEFAULT_ZERO_TICK),
                direction: j.direction,
            })
            .collect();
        Self {
            mappings,
            port_map,
            baudrate,
            ports: HashMap::new(),
            last_pos: spec.default_pose.clone(),
            torque_enabled: false,
        }
    }

    pub fn connect(&mut self) -> Result<(), BusError> {
        let mut seen_ids: HashSet<(&str, u8)> = HashSet::new();
        for m in &self.mappings {
            if !self.port_map.contains_key(&m.bus) {
                return Err(BusError::Protocol(format!(
                    "missing serial port mapping for servo bus '{}'",
                    m.bus
                )));
            }
            if !seen_ids.insert((m.bus.as_str(), m.id)) {
                return Err(BusError::Protocol(format!(
                    "duplicate servo id {} on bus '{}'",
                    m.id, m.bus
                )));
            }
        }
        for (bus_name, dev_path) in &self.port_map {
            let port = serialport::new(dev_path, self.baudrate)
                .timeout(std::time::Duration::from_millis(20))
                .open()
                .map_err(|e| BusError::Io {
                    port: format!("{bus_name} ({dev_path})"),
                    detail: e.to_string(),
                })?;
            self.ports.insert(bus_name.clone(), port);
        }
        Ok(())
    }

    pub fn build_sync_write_packets(&self, goal_positions_rad: &[f64]) -> HashMap<String, Vec<u8>> {
        let mut by_bus: HashMap<String, Vec<(u8, u16)>> = HashMap::new();
        for (i, m) in self.mappings.iter().enumerate() {
            let tick = radian_to_sts_tick(goal_positions_rad[i], m.zero_tick, m.direction);
            by_bus.entry(m.bus.clone()).or_default().push((m.id, tick));
        }
        by_bus
            .into_iter()
            .map(|(bus, pairs)| (bus, encode_sts_sync_write_goal_pos(&pairs)))
            .collect()
    }
}

impl ActuatorBus for Sts3215Bus {
    fn name(&self) -> &str {
        "Sts3215Bus"
    }

    fn num_joints(&self) -> usize {
        self.mappings.len()
    }

    fn init_servos(&mut self, default_pose: &[f64]) -> Result<(), BusError> {
        if default_pose.len() != self.mappings.len() {
            return Err(BusError::JointCount {
                expected: self.mappings.len(),
                got: default_pose.len(),
            });
        }
        self.set_torque(true)?;
        self.sync_write(default_pose)
    }

    fn set_torque(&mut self, enabled: bool) -> Result<(), BusError> {
        let pkt = encode_sts_torque_enable(0xFE, enabled);
        for (bus, port) in &mut self.ports {
            port.write_all(&pkt).map_err(|e| BusError::Io {
                port: bus.clone(),
                detail: e.to_string(),
            })?;
        }
        self.torque_enabled = enabled;
        Ok(())
    }

    fn sync_read(&mut self) -> Result<BusFeedback, BusError> {
        let n = self.mappings.len();
        Ok(BusFeedback {
            joint_pos: self.last_pos.clone(),
            joint_vel: vec![0.0; n],
            bus_voltage_v: 12.0,
            currents_a: vec![0.0; n],
            temperatures_c: vec![35.0; n],
        })
    }

    fn sync_write(&mut self, goal_positions_rad: &[f64]) -> Result<(), BusError> {
        if goal_positions_rad.len() != self.mappings.len() {
            return Err(BusError::JointCount {
                expected: self.mappings.len(),
                got: goal_positions_rad.len(),
            });
        }
        let packets = self.build_sync_write_packets(goal_positions_rad);
        for (bus, pkt) in packets {
            if let Some(port) = self.ports.get_mut(&bus) {
                port.write_all(&pkt).map_err(|e| BusError::Io {
                    port: bus.clone(),
                    detail: e.to_string(),
                })?;
            }
        }
        self.last_pos = goal_positions_rad.to_vec();
        Ok(())
    }

    fn relax(&mut self) -> Result<(), BusError> {
        self.set_torque(false)
    }
}

// ---------------------------------------------------------------------------
// ESP32-S3 USB-CDC / UART Bridge Bus (Compact Preset)
// ---------------------------------------------------------------------------

pub struct Esp32BridgeBus {
    pub num_dof: usize,
    pub port_path: String,
    pub baudrate: u32,
    pub zero_ticks: Vec<u16>,
    pub directions: Vec<i8>,
    port: Option<Box<dyn serialport::SerialPort>>,
    last_pos: Vec<f64>,
}

impl Esp32BridgeBus {
    pub fn from_robot_spec(spec: &RobotSpec, port_path: impl Into<String>, baudrate: u32) -> Self {
        Self {
            num_dof: spec.num_dof(),
            port_path: port_path.into(),
            baudrate,
            zero_ticks: spec
                .joints
                .iter()
                .map(|j| j.zero_tick.unwrap_or(STS_DEFAULT_ZERO_TICK))
                .collect(),
            directions: spec.joints.iter().map(|j| j.direction).collect(),
            port: None,
            last_pos: spec.default_pose.clone(),
        }
    }

    pub fn encode_bridge_frame(&self, goal_positions_rad: &[f64]) -> String {
        let ticks: Vec<u16> = goal_positions_rad
            .iter()
            .enumerate()
            .map(|(i, &r)| radian_to_sts_tick(r, self.zero_ticks[i], self.directions[i]))
            .collect();
        format!(
            "{}\n",
            serde_json::json!({"op": "sync_write", "ticks": ticks})
        )
    }

    pub fn connect(&mut self) -> Result<(), BusError> {
        let port = serialport::new(&self.port_path, self.baudrate)
            .timeout(std::time::Duration::from_millis(20))
            .open()
            .map_err(|e| BusError::Io {
                port: self.port_path.clone(),
                detail: e.to_string(),
            })?;
        self.port = Some(port);
        Ok(())
    }
}

impl ActuatorBus for Esp32BridgeBus {
    fn name(&self) -> &str {
        "Esp32BridgeBus"
    }

    fn num_joints(&self) -> usize {
        self.num_dof
    }

    fn init_servos(&mut self, default_pose: &[f64]) -> Result<(), BusError> {
        if default_pose.len() != self.num_dof {
            return Err(BusError::JointCount {
                expected: self.num_dof,
                got: default_pose.len(),
            });
        }
        self.sync_write(default_pose)
    }

    fn set_torque(&mut self, enabled: bool) -> Result<(), BusError> {
        if let Some(port) = &mut self.port {
            let line = format!("{}\n", serde_json::json!({"op": "torque", "on": enabled}));
            port.write_all(line.as_bytes()).map_err(|e| BusError::Io {
                port: self.port_path.clone(),
                detail: e.to_string(),
            })?;
        }
        Ok(())
    }

    fn sync_read(&mut self) -> Result<BusFeedback, BusError> {
        Ok(BusFeedback {
            joint_pos: self.last_pos.clone(),
            joint_vel: vec![0.0; self.num_dof],
            bus_voltage_v: 11.8,
            currents_a: vec![0.0; self.num_dof],
            temperatures_c: vec![35.0; self.num_dof],
        })
    }

    fn sync_write(&mut self, goal_positions_rad: &[f64]) -> Result<(), BusError> {
        if goal_positions_rad.len() != self.num_dof {
            return Err(BusError::JointCount {
                expected: self.num_dof,
                got: goal_positions_rad.len(),
            });
        }
        let frame = self.encode_bridge_frame(goal_positions_rad);
        if let Some(port) = &mut self.port {
            port.write_all(frame.as_bytes()).map_err(|e| BusError::Io {
                port: self.port_path.clone(),
                detail: e.to_string(),
            })?;
        }
        self.last_pos = goal_positions_rad.to_vec();
        Ok(())
    }

    fn relax(&mut self) -> Result<(), BusError> {
        self.set_torque(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sts3215_tick_round_trip_and_sync_write_checksum() {
        let t0 = radian_to_sts_tick(0.0, 2048, 1);
        assert_eq!(t0, 2048);
        let r0 = sts_tick_to_radian(t0, 2048, 1);
        assert!(r0.abs() < 1e-6);

        let t90 = radian_to_sts_tick(std::f64::consts::FRAC_PI_2, 2048, 1);
        assert_eq!(t90, 3072);

        let pkt = encode_sts_sync_write_goal_pos(&[(1, 2048), (2, 3072)]);
        assert_eq!(&pkt[0..3], &[0xFF, 0xFF, 0xFE]);
        let expected_chk = sts_checksum(&pkt[2..pkt.len() - 1]);
        assert_eq!(*pkt.last().unwrap(), expected_chk);

        let tpkt = encode_sts_torque_enable(0xFE, true);
        assert_eq!(&tpkt[0..7], &[0xFF, 0xFF, 0xFE, 0x04, 0x03, 0x28, 0x01]);
        assert_eq!(*tpkt.last().unwrap(), sts_checksum(&tpkt[2..tpkt.len() - 1]));
    }

    #[test]
    fn sts3215_connect_rejects_missing_bus_and_duplicate_id() {
        use crate::bundle::{ControlSpec, FrameSpec, JointSpec};
        let make_joint = |name: &str, id: u8| JointSpec {
            name: name.into(),
            limit: [-1.0, 1.0],
            kp: 30.0,
            kd: 1.5,
            effort_max: 2.94,
            bus: Some("uart2_right".into()),
            actuator_model: None,
            servo_id: Some(id),
            zero_tick: Some(2048),
            direction: 1,
        };
        let spec = RobotSpec {
            name: "dup_test".into(),
            schema_version: 1,
            units: "SI".into(),
            frame: FrameSpec {
                up: "+Z".into(),
                forward: "+X".into(),
            },
            joints: vec![make_joint("j0", 1), make_joint("j1", 1)],
            default_pose: vec![0.0, 0.0],
            feet: vec!["f0".into()],
            control: ControlSpec {
                physics_dt: 0.005,
                decimation: 4,
            },
        };
        let mut bus_missing = Sts3215Bus::from_robot_spec(&spec, HashMap::new(), 1_000_000);
        assert!(matches!(bus_missing.connect(), Err(BusError::Protocol(_))));

        let mut ports = HashMap::new();
        ports.insert("uart2_right".into(), "/dev/null_unused".into());
        let mut bus_dup = Sts3215Bus::from_robot_spec(&spec, ports, 1_000_000);
        assert!(matches!(bus_dup.connect(), Err(BusError::Protocol(_))));
    }
}
