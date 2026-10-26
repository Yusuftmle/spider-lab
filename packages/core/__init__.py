"""
Spider Robot Core - Ports, Protocols, Registry, and Contracts
"""

from .types import (
    RobotSpec,
    JointSpec,
    ControlSpec,
    State,
    StepContext,
    SimSnapshot,
    Command,
    ObsTermSpec,
    ActionSpec,
    PolicyManifest,
    PolicyArtifact,
)
from .protocols import (
    PhysicsBackend,
    Term,
    ObsTerm,
    RewardTerm,
    TerminationTerm,
    EventTerm,
    PolicyRunner,
)
from .registry import Registry, REWARDS, OBSERVATIONS, TERMINATIONS, EVENTS, BACKENDS
from .validator import compute_file_sha256, validate_robot_spec, validate_policy_artifact

__all__ = [
    "RobotSpec",
    "JointSpec",
    "ControlSpec",
    "State",
    "StepContext",
    "SimSnapshot",
    "Command",
    "ObsTermSpec",
    "ActionSpec",
    "PolicyManifest",
    "PolicyArtifact",
    "PhysicsBackend",
    "Term",
    "ObsTerm",
    "RewardTerm",
    "TerminationTerm",
    "EventTerm",
    "PolicyRunner",
    "Registry",
    "REWARDS",
    "OBSERVATIONS",
    "TERMINATIONS",
    "EVENTS",
    "BACKENDS",
    "compute_file_sha256",
    "validate_robot_spec",
    "validate_policy_artifact",
]
