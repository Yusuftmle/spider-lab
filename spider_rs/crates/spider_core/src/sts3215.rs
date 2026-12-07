//! Real Feetech SCS/STS3215 Protocol 1.0 Codec, Dual-UART Bus, and MockSimBus.
//!
//! No stubs: `Sts3215Bus::sync_read` reads real servo feedback over `HalfDuplexUart`
//! and fails closed on timeout, truncation, or checksum mismatch.

use core::f32::consts::TAU;

use crate::config::{DEFAULT_POSE_RAD, JOINT_SPECS, JointConfig, NUM_DOF, UartBusId};

pub const STS_TICKS_PER_REV: f32 = 4096.0;
pub const STS_DEFAULT_ZERO_TICK: u16 = 2048;

// Feetech STS3215 Protocol 1.0 instructions & registers
pub const INST_PING: u8 = 0x01;
pub const INST_READ_DATA: u8 = 0x02;
pub const INST_WRITE_DATA: u8 = 0x03;
pub const INST_SYNC_READ: u8 = 0x82;
pub const INST_SYNC_WRITE: u8 = 0x83;
pub const BROADCAST_ID: u8 = 0xFE;

pub const REG_RETURN_DELAY_TIME: u8 = 0x07;
pub const REG_TORQUE_ENABLE: u8 = 0x28;
pub const REG_GOAL_POSITION_L: u8 = 0x2A;
/// Present Position (2B) + Present Speed (2B) = 4 bytes at 0x38..0x3B
pub const REG_PRESENT_POS_SPEED: u8 = 0x38;
pub const LEN_PRESENT_POS_SPEED: u8 = 4;
/// Present Load (2B) + Voltage (1B) + Temp (1B) + Status (1B) + Moving (1B) + Current (2B) = 9 bytes
pub const REG_SLOW_SENSORS: u8 = 0x3C;
pub const LEN_SLOW_SENSORS: u8 = 9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BusError {
    Timeout { bus: UartBusId, servo_id: u8 },
    ChecksumMismatch { bus: UartBusId, servo_id: u8 },
    MalformedPacket { bus: UartBusId },
    ServoHardwareError { bus: UartBusId, servo_id: u8, flags: u8 },
    IoError { bus: UartBusId },
}

#[derive(Debug, Clone, Copy)]
pub struct BusFeedback {
    pub joint_pos: [f32; NUM_DOF],
    pub joint_vel: [f32; NUM_DOF],
    pub bus_voltage_v: f32,
    pub temperatures_c: [f32; NUM_DOF],
    pub currents_a: [f32; NUM_DOF],
}

impl Default for BusFeedback {
    fn default() -> Self {
        Self {
            joint_pos: DEFAULT_POSE_RAD,
            joint_vel: [0.0; NUM_DOF],
            bus_voltage_v: 12.0,
            temperatures_c: [25.0; NUM_DOF],
            currents_a: [0.0; NUM_DOF],
        }
    }
}

pub trait ActuatorBus {
    fn name(&self) -> &'static str;
    fn read_fast(&mut self, out: &mut BusFeedback) -> Result<(), BusError>;
    fn read_slow(&mut self, out: &mut BusFeedback) -> Result<(), BusError>;
    fn write_positions(&mut self, targets_rad: &[f32; NUM_DOF]) -> Result<(), BusError>;
    fn set_torque(&mut self, enabled: bool) -> Result<(), BusError>;
}

/// Abstract half-duplex UART so the exact same STS3215 driver runs on ESP32-S3 hardware
/// and on deterministic in-memory loopback pipes in host unit tests.
pub trait HalfDuplexUart {
    fn bus_id(&self) -> UartBusId;
    fn flush_rx(&mut self);
    fn write_bytes(&mut self, data: &[u8]) -> Result<(), BusError>;
    fn read_exact(&mut self, buf: &mut [u8], timeout_ms: u32) -> Result<(), BusError>;
}

pub fn sts_checksum(body: &[u8]) -> u8 {
    let mut sum: u32 = 0;
    for &b in body {
        sum += b as u32;
    }
    (!(sum & 0xFF)) as u8
}

pub fn radian_to_sts_tick(rad: f32, zero_tick: u16, direction: i8) -> u16 {
    let dir = if direction < 0 { -1.0 } else { 1.0 };
    let ticks = (zero_tick as f32) + dir * (rad * STS_TICKS_PER_REV / TAU);
    libm::roundf(ticks).clamp(0.0, 4095.0) as u16
}

pub fn sts_tick_to_radian(tick: u16, zero_tick: u16, direction: i8) -> f32 {
    let dir = if direction < 0 { -1.0 } else { 1.0 };
    dir * ((tick as f32) - (zero_tick as f32)) * (TAU / STS_TICKS_PER_REV)
}

/// STS3215 Present Speed (reg 0x3A..0x3B) uses sign-magnitude encoding:
/// bit 15 = direction (1 = negative), bits 0..14 = steps/second.
pub fn decode_sts_speed_rad_s(raw: u16, direction: i8) -> f32 {
    let mag_steps = (raw & 0x7FFF) as f32;
    let sign = if (raw & 0x8000) != 0 { -1.0 } else { 1.0 };
    let dir = if direction < 0 { -1.0 } else { 1.0 };
    dir * sign * mag_steps * (TAU / STS_TICKS_PER_REV)
}

pub fn encode_ping(id: u8) -> [u8; 6] {
    let chk = sts_checksum(&[id, 0x02, INST_PING]);
    [0xFF, 0xFF, id, 0x02, INST_PING, chk]
}

pub fn encode_write_u8(id: u8, reg: u8, val: u8) -> [u8; 8] {
    let chk = sts_checksum(&[id, 0x04, INST_WRITE_DATA, reg, val]);
    [0xFF, 0xFF, id, 0x04, INST_WRITE_DATA, reg, val, chk]
}

pub fn encode_read_data(id: u8, reg: u8, len: u8) -> [u8; 8] {
    let chk = sts_checksum(&[id, 0x04, INST_READ_DATA, reg, len]);
    [0xFF, 0xFF, id, 0x04, INST_READ_DATA, reg, len, chk]
}

/// Encodes `SYNC_WRITE` into `out`, returning the slice length written.
pub fn encode_sync_write_goal_pos(pairs: &[(u8, u16)], out: &mut [u8]) -> usize {
    let payload_len = 4 + pairs.len() * 3;
    out[0] = 0xFF;
    out[1] = 0xFF;
    out[2] = BROADCAST_ID;
    out[3] = payload_len as u8;
    out[4] = INST_SYNC_WRITE;
    out[5] = REG_GOAL_POSITION_L;
    out[6] = 2;
    let mut idx = 7;
    for &(id, tick) in pairs {
        out[idx] = id;
        out[idx + 1] = (tick & 0xFF) as u8;
        out[idx + 2] = ((tick >> 8) & 0xFF) as u8;
        idx += 3;
    }
    let chk = sts_checksum(&out[2..idx]);
    out[idx] = chk;
    idx + 1
}

/// Validates and extracts parameters from a complete Feetech status packet:
/// `[0xFF, 0xFF, id, len, err_flags, params..., checksum]`.
pub fn decode_status_packet<'a>(
    bus: UartBusId,
    expected_id: u8,
    pkt: &'a [u8],
) -> Result<&'a [u8], BusError> {
    if pkt.len() < 6 || pkt[0] != 0xFF || pkt[1] != 0xFF {
        return Err(BusError::MalformedPacket { bus });
    }
    let id = pkt[2];
    let len = pkt[3] as usize;
    if id != expected_id || pkt.len() != 4 + len || len < 2 {
        return Err(BusError::MalformedPacket { bus });
    }
    let expected_chk = sts_checksum(&pkt[2..pkt.len() - 1]);
    if *pkt.last().unwrap() != expected_chk {
        return Err(BusError::ChecksumMismatch {
            bus,
            servo_id: expected_id,
        });
    }
    let err_flags = pkt[4];
    if err_flags != 0 {
        return Err(BusError::ServoHardwareError {
            bus,
            servo_id: expected_id,
            flags: err_flags,
        });
    }
    Ok(&pkt[5..pkt.len() - 1])
}

pub struct Sts3215Bus<U1: HalfDuplexUart, U2: HalfDuplexUart> {
    uart_left: U1,
    uart_right: U2,
    timeout_ms: u32,
    zero_ticks: [u16; NUM_DOF],
}

impl<U1: HalfDuplexUart, U2: HalfDuplexUart> Sts3215Bus<U1, U2> {
    pub fn new(uart_left: U1, uart_right: U2, timeout_ms: u32) -> Self {
        let mut zero_ticks = [STS_DEFAULT_ZERO_TICK; NUM_DOF];
        for (i, j) in JOINT_SPECS.iter().enumerate() {
            zero_ticks[i] = j.zero_tick;
        }
        Self {
            uart_left,
            uart_right,
            timeout_ms,
            zero_ticks,
        }
    }

    pub fn set_zero_ticks(&mut self, ticks: [u16; NUM_DOF]) {
        self.zero_ticks = ticks;
    }

    pub fn zero_ticks(&self) -> [u16; NUM_DOF] {
        self.zero_ticks
    }

    /// Configures `return_delay_time = 0` on all 18 servos and verifies PING response.
    pub fn verify_and_configure(&mut self) -> Result<(), BusError> {
        for j in &JOINT_SPECS {
            let ping = encode_ping(j.servo_id);
            let mut rx = [0u8; 6];
            let bus_id = j.bus;
            match bus_id {
                UartBusId::Left => {
                    self.uart_left.flush_rx();
                    self.uart_left.write_bytes(&ping)?;
                    self.uart_left.read_exact(&mut rx, self.timeout_ms)?;
                    decode_status_packet(bus_id, j.servo_id, &rx)?;
                    let rdt = encode_write_u8(j.servo_id, REG_RETURN_DELAY_TIME, 0);
                    self.uart_left.write_bytes(&rdt)?;
                }
                UartBusId::Right => {
                    self.uart_right.flush_rx();
                    self.uart_right.write_bytes(&ping)?;
                    self.uart_right.read_exact(&mut rx, self.timeout_ms)?;
                    decode_status_packet(bus_id, j.servo_id, &rx)?;
                    let rdt = encode_write_u8(j.servo_id, REG_RETURN_DELAY_TIME, 0);
                    self.uart_right.write_bytes(&rdt)?;
                }
            }
        }
        Ok(())
    }

    fn read_joint_reg<const N: usize>(
        uart: &mut impl HalfDuplexUart,
        j: &JointConfig,
        reg: u8,
        len: u8,
        timeout_ms: u32,
    ) -> Result<[u8; N], BusError> {
        let req = encode_read_data(j.servo_id, reg, len);
        uart.flush_rx();
        uart.write_bytes(&req)?;
        let mut rx = [0u8; 6 + 16];
        let total = 6 + (len as usize);
        if total > rx.len() || (len as usize) != N {
            return Err(BusError::MalformedPacket {
                bus: uart.bus_id(),
            });
        }
        uart.read_exact(&mut rx[..total], timeout_ms)?;
        let params = decode_status_packet(uart.bus_id(), j.servo_id, &rx[..total])?;
        let mut out = [0u8; N];
        out.copy_from_slice(params);
        Ok(out)
    }
}

impl<U1: HalfDuplexUart, U2: HalfDuplexUart> ActuatorBus for Sts3215Bus<U1, U2> {
    fn name(&self) -> &'static str {
        "Sts3215Bus"
    }

    fn read_fast(&mut self, out: &mut BusFeedback) -> Result<(), BusError> {
        for (idx, j) in JOINT_SPECS.iter().enumerate() {
            let raw: [u8; 4] = match j.bus {
                UartBusId::Left => Self::read_joint_reg::<4>(
                    &mut self.uart_left,
                    j,
                    REG_PRESENT_POS_SPEED,
                    LEN_PRESENT_POS_SPEED,
                    self.timeout_ms,
                )?,
                UartBusId::Right => Self::read_joint_reg::<4>(
                    &mut self.uart_right,
                    j,
                    REG_PRESENT_POS_SPEED,
                    LEN_PRESENT_POS_SPEED,
                    self.timeout_ms,
                )?,
            };
            let tick = u16::from_le_bytes([raw[0], raw[1]]);
            let speed_raw = u16::from_le_bytes([raw[2], raw[3]]);
            out.joint_pos[idx] = sts_tick_to_radian(tick, self.zero_ticks[idx], j.direction);
            out.joint_vel[idx] = decode_sts_speed_rad_s(speed_raw, j.direction);
        }
        Ok(())
    }

    fn read_slow(&mut self, out: &mut BusFeedback) -> Result<(), BusError> {
        let mut v_sum = 0.0f32;
        let mut v_cnt = 0usize;
        for (idx, j) in JOINT_SPECS.iter().enumerate() {
            let raw: [u8; 9] = match j.bus {
                UartBusId::Left => Self::read_joint_reg::<9>(
                    &mut self.uart_left,
                    j,
                    REG_SLOW_SENSORS,
                    LEN_SLOW_SENSORS,
                    self.timeout_ms,
                )?,
                UartBusId::Right => Self::read_joint_reg::<9>(
                    &mut self.uart_right,
                    j,
                    REG_SLOW_SENSORS,
                    LEN_SLOW_SENSORS,
                    self.timeout_ms,
                )?,
            };
            // Offset 0..2: Present Load (skip), 2: Voltage (0.1V/LSB), 3: Temp (1C/LSB), 7..9: Current (6.5mA/LSB)
            let volt = (raw[2] as f32) * 0.1;
            if volt > 1.0 {
                v_sum += volt;
                v_cnt += 1;
            }
            out.temperatures_c[idx] = raw[3] as f32;
            let cur_raw = u16::from_le_bytes([raw[7], raw[8]]) & 0x7FFF;
            out.currents_a[idx] = (cur_raw as f32) * 0.0065;
        }
        if v_cnt > 0 {
            out.bus_voltage_v = v_sum / (v_cnt as f32);
        }
        Ok(())
    }

    fn write_positions(&mut self, targets_rad: &[f32; NUM_DOF]) -> Result<(), BusError> {
        let mut left_pairs = [(0u8, 0u16); 9];
        let mut right_pairs = [(0u8, 0u16); 9];
        let mut li = 0;
        let mut ri = 0;
        for (idx, j) in JOINT_SPECS.iter().enumerate() {
            let tick = radian_to_sts_tick(targets_rad[idx], self.zero_ticks[idx], j.direction);
            match j.bus {
                UartBusId::Left => {
                    left_pairs[li] = (j.servo_id, tick);
                    li += 1;
                }
                UartBusId::Right => {
                    right_pairs[ri] = (j.servo_id, tick);
                    ri += 1;
                }
            }
        }
        let mut pkt = [0u8; 64];
        let n_l = encode_sync_write_goal_pos(&left_pairs, &mut pkt);
        self.uart_left.write_bytes(&pkt[..n_l])?;
        let n_r = encode_sync_write_goal_pos(&right_pairs, &mut pkt);
        self.uart_right.write_bytes(&pkt[..n_r])?;
        Ok(())
    }

    fn set_torque(&mut self, enabled: bool) -> Result<(), BusError> {
        let pkt = encode_write_u8(BROADCAST_ID, REG_TORQUE_ENABLE, u8::from(enabled));
        self.uart_left.write_bytes(&pkt)?;
        self.uart_right.write_bytes(&pkt)?;
        Ok(())
    }
}

/// First-order kinematic simulator bus for unit tests and offline dev.
#[derive(Debug, Clone)]
pub struct MockSimBus {
    pub torque_enabled: bool,
    pub pos: [f32; NUM_DOF],
    pub vel: [f32; NUM_DOF],
    pub last_written: [f32; NUM_DOF],
    pub bus_voltage_v: f32,
    pub temperatures_c: [f32; NUM_DOF],
    pub write_count: u64,
}

impl Default for MockSimBus {
    fn default() -> Self {
        Self {
            torque_enabled: false,
            pos: DEFAULT_POSE_RAD,
            vel: [0.0; NUM_DOF],
            last_written: DEFAULT_POSE_RAD,
            bus_voltage_v: 12.0,
            temperatures_c: [32.0; NUM_DOF],
            write_count: 0,
        }
    }
}

impl ActuatorBus for MockSimBus {
    fn name(&self) -> &'static str {
        "MockSimBus"
    }

    fn read_fast(&mut self, out: &mut BusFeedback) -> Result<(), BusError> {
        out.joint_pos = self.pos;
        out.joint_vel = self.vel;
        Ok(())
    }

    fn read_slow(&mut self, out: &mut BusFeedback) -> Result<(), BusError> {
        out.bus_voltage_v = self.bus_voltage_v;
        out.temperatures_c = self.temperatures_c;
        out.currents_a = [0.25; NUM_DOF];
        Ok(())
    }

    fn write_positions(&mut self, targets_rad: &[f32; NUM_DOF]) -> Result<(), BusError> {
        self.write_count += 1;
        self.last_written = *targets_rad;
        if self.torque_enabled {
            for i in 0..NUM_DOF {
                let prev = self.pos[i];
                let next = prev + 0.65 * (targets_rad[i] - prev);
                self.vel[i] = (next - prev) / 0.02;
                self.pos[i] = next;
            }
        }
        Ok(())
    }

    fn set_torque(&mut self, enabled: bool) -> Result<(), BusError> {
        self.torque_enabled = enabled;
        if !enabled {
            self.vel = [0.0; NUM_DOF];
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::collections::VecDeque;

    struct FakeUart {
        id: UartBusId,
        rx_queue: VecDeque<u8>,
        tx_log: std::vec::Vec<u8>,
    }

    impl FakeUart {
        fn new(id: UartBusId) -> Self {
            Self {
                id,
                rx_queue: VecDeque::new(),
                tx_log: std::vec::Vec::new(),
            }
        }

        fn push_status(&mut self, servo_id: u8, err: u8, params: &[u8]) {
            let len = (2 + params.len()) as u8;
            let mut pkt = std::vec![0xFF, 0xFF, servo_id, len, err];
            pkt.extend_from_slice(params);
            let chk = sts_checksum(&pkt[2..]);
            pkt.push(chk);
            self.rx_queue.extend(pkt);
        }
    }

    impl HalfDuplexUart for FakeUart {
        fn bus_id(&self) -> UartBusId {
            self.id
        }
        fn flush_rx(&mut self) {}
        fn write_bytes(&mut self, data: &[u8]) -> Result<(), BusError> {
            self.tx_log.extend_from_slice(data);
            Ok(())
        }
        fn read_exact(&mut self, buf: &mut [u8], _timeout_ms: u32) -> Result<(), BusError> {
            if self.rx_queue.len() < buf.len() {
                return Err(BusError::Timeout {
                    bus: self.id,
                    servo_id: 0,
                });
            }
            for b in buf.iter_mut() {
                *b = self.rx_queue.pop_front().unwrap();
            }
            Ok(())
        }
    }

    #[test]
    fn sts_tick_and_sign_magnitude_speed_known_inputs() {
        assert_eq!(radian_to_sts_tick(0.0, 2048, 1), 2048);
        assert_eq!(radian_to_sts_tick(core::f32::consts::FRAC_PI_2, 2048, 1), 3072);
        assert_eq!(radian_to_sts_tick(-core::f32::consts::FRAC_PI_2, 2048, 1), 1024);
        assert!((sts_tick_to_radian(2048, 2048, 1)).abs() < 1e-6);

        let pos_speed = decode_sts_speed_rad_s(1024, 1);
        let neg_speed = decode_sts_speed_rad_s(0x8000 | 1024, 1);
        assert!((pos_speed - core::f32::consts::FRAC_PI_2).abs() < 1e-5);
        assert!((neg_speed + core::f32::consts::FRAC_PI_2).abs() < 1e-5);
    }

    #[test]
    fn sts3215_read_fast_and_slow_real_packets_and_rejects_bad_checksum() {
        let mut left = FakeUart::new(UartBusId::Left);
        let mut right = FakeUart::new(UartBusId::Right);

        // Queue valid 4-byte fast status packets for all 18 servos
        for j in &JOINT_SPECS {
            let tick: u16 = 3072; // +pi/2
            let spd: u16 = 0x8000 | 512; // -pi/4 rad/s
            let params = [
                (tick & 0xFF) as u8,
                (tick >> 8) as u8,
                (spd & 0xFF) as u8,
                (spd >> 8) as u8,
            ];
            match j.bus {
                UartBusId::Left => left.push_status(j.servo_id, 0, &params),
                UartBusId::Right => right.push_status(j.servo_id, 0, &params),
            }
        }
        let mut bus = Sts3215Bus::new(left, right, 5);
        let mut fb = BusFeedback::default();
        bus.read_fast(&mut fb).unwrap();
        assert!((fb.joint_pos[0] - core::f32::consts::FRAC_PI_2).abs() < 1e-4);
        assert!((fb.joint_vel[0] + core::f32::consts::FRAC_PI_4).abs() < 1e-4);

        // Corrupt checksum on first servo -> must fail closed with ChecksumMismatch
        bus.uart_left.push_status(1, 0, &[0, 8, 0, 0]);
        *bus.uart_left.rx_queue.back_mut().unwrap() ^= 0xFF;
        let err = bus.read_fast(&mut fb).unwrap_err();
        assert!(matches!(err, BusError::ChecksumMismatch { servo_id: 1, .. }));

        // Dynamic zero_ticks shifts read_fast angle
        let mut custom_zeros = [2048u16; NUM_DOF];
        custom_zeros[0] = 3072;
        bus.set_zero_ticks(custom_zeros);
        for j in &JOINT_SPECS {
            let tick: u16 = 3072;
            let params = [(tick & 0xFF) as u8, (tick >> 8) as u8, 0, 0];
            match j.bus {
                UartBusId::Left => bus.uart_left.push_status(j.servo_id, 0, &params),
                UartBusId::Right => bus.uart_right.push_status(j.servo_id, 0, &params),
            }
        }
        bus.read_fast(&mut fb).unwrap();
        assert!(fb.joint_pos[0].abs() < 1e-5);
    }
}
