//! Single source of truth for `hexapod_compact` 18-DOF geometry, bus mapping, and limits.
//! Matches `robots/bundles/hexapod_compact/release/physics/robot.yaml`.

pub const NUM_DOF: usize = 18;
pub const PHYSICS_DT_S: f32 = 0.005;
pub const DECIMATION: usize = 4;
pub const POLICY_DT_S: f32 = PHYSICS_DT_S * (DECIMATION as f32); // 0.02s (50 Hz)
pub const POLICY_HZ: f32 = 1.0 / POLICY_DT_S;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UartBusId {
    Left = 0,
    Right = 1,
}

#[derive(Debug, Clone, Copy)]
pub struct JointConfig {
    pub name: &'static str,
    pub bus: UartBusId,
    pub servo_id: u8,
    pub limit_min_rad: f32,
    pub limit_max_rad: f32,
    pub default_rad: f32,
    pub zero_tick: u16,
    pub direction: i8,
}

const YAW_LIMIT: [f32; 2] = [-0.78, 0.78];
const HIP_LIMIT: [f32; 2] = [-1.75, 1.75];
const KNEE_LIMIT: [f32; 2] = [-2.25, 2.45];

const DEFAULT_YAW: f32 = 0.0;
const DEFAULT_HIP: f32 = -0.558505;
const DEFAULT_KNEE: f32 = 1.745329;

pub const DEFAULT_POSE_RAD: [f32; NUM_DOF] = [
    DEFAULT_YAW, DEFAULT_HIP, DEFAULT_KNEE, // L1
    DEFAULT_YAW, DEFAULT_HIP, DEFAULT_KNEE, // R1
    DEFAULT_YAW, DEFAULT_HIP, DEFAULT_KNEE, // L2
    DEFAULT_YAW, DEFAULT_HIP, DEFAULT_KNEE, // R2
    DEFAULT_YAW, DEFAULT_HIP, DEFAULT_KNEE, // L3
    DEFAULT_YAW, DEFAULT_HIP, DEFAULT_KNEE, // R3
];

pub const FOLD_POSE_RAD: [f32; NUM_DOF] = [
    0.0, -0.85, 1.55, // L1
    0.0, -0.85, 1.55, // R1
    0.0, -0.85, 1.55, // L2
    0.0, -0.85, 1.55, // R2
    0.0, -0.85, 1.55, // L3
    0.0, -0.85, 1.55, // R3
];

const fn j(
    name: &'static str,
    bus: UartBusId,
    servo_id: u8,
    limit: [f32; 2],
    default_rad: f32,
) -> JointConfig {
    JointConfig {
        name,
        bus,
        servo_id,
        limit_min_rad: limit[0],
        limit_max_rad: limit[1],
        default_rad,
        zero_tick: 2048,
        direction: 1,
    }
}

pub const JOINT_SPECS: [JointConfig; NUM_DOF] = [
    j("L1_yaw", UartBusId::Left, 1, YAW_LIMIT, DEFAULT_YAW),
    j("L1_hip", UartBusId::Left, 2, HIP_LIMIT, DEFAULT_HIP),
    j("L1_knee", UartBusId::Left, 3, KNEE_LIMIT, DEFAULT_KNEE),
    j("R1_yaw", UartBusId::Right, 4, YAW_LIMIT, DEFAULT_YAW),
    j("R1_hip", UartBusId::Right, 5, HIP_LIMIT, DEFAULT_HIP),
    j("R1_knee", UartBusId::Right, 6, KNEE_LIMIT, DEFAULT_KNEE),
    j("L2_yaw", UartBusId::Left, 7, YAW_LIMIT, DEFAULT_YAW),
    j("L2_hip", UartBusId::Left, 8, HIP_LIMIT, DEFAULT_HIP),
    j("L2_knee", UartBusId::Left, 9, KNEE_LIMIT, DEFAULT_KNEE),
    j("R2_yaw", UartBusId::Right, 10, YAW_LIMIT, DEFAULT_YAW),
    j("R2_hip", UartBusId::Right, 11, HIP_LIMIT, DEFAULT_HIP),
    j("R2_knee", UartBusId::Right, 12, KNEE_LIMIT, DEFAULT_KNEE),
    j("L3_yaw", UartBusId::Left, 13, YAW_LIMIT, DEFAULT_YAW),
    j("L3_hip", UartBusId::Left, 14, HIP_LIMIT, DEFAULT_HIP),
    j("L3_knee", UartBusId::Left, 15, KNEE_LIMIT, DEFAULT_KNEE),
    j("R3_yaw", UartBusId::Right, 16, YAW_LIMIT, DEFAULT_YAW),
    j("R3_hip", UartBusId::Right, 17, HIP_LIMIT, DEFAULT_HIP),
    j("R3_knee", UartBusId::Right, 18, KNEE_LIMIT, DEFAULT_KNEE),
];
