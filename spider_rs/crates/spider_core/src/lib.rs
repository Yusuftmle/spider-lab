#![cfg_attr(not(feature = "std"), no_std)]
//! Pure `#![no_std]` real-time control core for the 18-DOF Hexapod (`hexapod_compact`).
//!
//! Zero heap allocation on the 50 Hz hot path. Compiled and tested identically on
//! Windows Host (simulation/parity) and ESP32-S3 (hardware).

pub mod arbiter;
pub mod blackbox;
pub mod config;
pub mod controller;
pub mod foot_contact;
pub mod imu_filter;
pub mod led;
pub mod obs;
pub mod policy;
pub mod policy_bank;
pub mod ramp;
pub mod safety;
pub mod slew;
pub mod sts3215;
pub mod tof_filter;

pub use arbiter::CommandArbiter;
pub use blackbox::{BlackboxRing, EventRing};
pub use config::{
    DEFAULT_POSE_RAD, JOINT_SPECS, JointConfig, NUM_DOF, POLICY_DT_S, POLICY_HZ, UartBusId,
};
pub use controller::HexapodController;
pub use foot_contact::FootContactEstimator;
pub use imu_filter::ImuFilter;
pub use led::{
    LedColor, LedPattern, LedState, VISOR_EYE_LEDS, VISOR_TOTAL_LEDS, VisorEyePattern,
    compute_led_state, compute_visor_pattern, encode_visor_ws2812_grb, led_output_at_ms,
    render_visor_eyes_at_ms,
};
pub use obs::{
    ImuStalenessTracker, NavObsInput, ObservationInput, build_obs_nav_90, build_obs_walk_69,
    build_obs_walk_132, tof_8x8_to_elevation_63,
};
pub use policy::{PolicyError, PolicyRunner};
pub use policy_bank::{PolicyBank, SkillSlot};
pub use ramp::PoseRamp;
pub use safety::{SafetyConfig, SafetyGuard, SafetyVerdict};
pub use slew::SlewRateLimiter;
pub use sts3215::{
    ActuatorBus, BusError, BusFeedback, HalfDuplexUart, MockSimBus, Sts3215Bus,
    decode_sts_speed_rad_s, radian_to_sts_tick, sts_tick_to_radian,
};
pub use tof_filter::{
    FilteredToFReading, RawToFReading, ToFSensorFilter, mask_front_leg_self_hits_3d,
};
