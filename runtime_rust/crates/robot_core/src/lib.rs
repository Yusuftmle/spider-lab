//! Robot control core: sealed bundle boot gate, policy inference, actuator bus, observations, and safety.

pub mod bundle;
pub mod bus;
pub mod obs;
pub mod policy;
pub mod safety;

pub use bundle::{BootGateError, JointSpec, RobotSpec, SealedBundle};
pub use bus::{ActuatorBus, BusError, BusFeedback, Esp32BridgeBus, MockSimBus, Sts3215Bus};
pub use obs::{ObservationInput, build_observation_vector};
pub use policy::{JsonMlpRunner, PolicyArtifact, PolicyError, PolicyRunner};
pub use safety::{SafetyConfig, SafetyGuard, SafetyVerdict};
