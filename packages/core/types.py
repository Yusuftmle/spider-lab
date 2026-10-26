"""
Çekirdek Veri Tipleri (Dataclasses)
Harici ağır kütüphanelere bağımlı değildir.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

# Sayısal dizi tipi (numpy / jax array veya ham float listeleri ile uyumlu)
Array = Any


@dataclass(frozen=True)
class JointSpec:
    name: str
    limit: Tuple[float, float]
    kp: float
    kd: float
    effort_max: float


@dataclass(frozen=True)
class ControlSpec:
    physics_dt: float
    decimation: int

    @property
    def policy_dt(self) -> float:
        return self.physics_dt * self.decimation

    @property
    def policy_hz(self) -> float:
        return 1.0 / self.policy_dt


@dataclass(frozen=True)
class RobotSpec:
    name: str
    schema_version: int
    units: str
    frame: Dict[str, str]
    joints: List[JointSpec]
    default_pose: List[float]
    feet: List[str]
    control: ControlSpec

    @property
    def num_dof(self) -> int:
        return len(self.joints)

    @property
    def joint_names(self) -> List[str]:
        return [j.name for j in self.joints]


@dataclass
class State:
    """Fizik motorundan dönen simülasyon anlık durumu"""
    step_count: int
    time: float
    base_pos: Array            # (x, y, z)
    base_quat: Array           # (w, x, y, z)
    base_lin_vel: Array        # (vx, vy, vz)
    base_ang_vel: Array        # (wx, wy, wz)
    projected_gravity: Array   # (gx, gy, gz)
    joint_pos: Array           # (N_dof,)
    joint_vel: Array           # (N_dof,)
    feet_contact: Array        # (N_feet,) bool/float
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Command:
    """Kullanıcı veya planner'dan gelen hareket komutları"""
    lin_vel_x: float = 0.0  # ileri/geri (m/s)
    lin_vel_y: float = 0.0  # sol/sağ strafe (m/s)
    ang_vel_yaw: float = 0.0 # dönüş (rad/s)


@dataclass
class StepContext:
    """Obs/Reward/Termination terimlerine aktarılan bağlam"""
    state: State
    prev_state: Optional[State]
    command: Command
    action: Array
    prev_action: Optional[Array]
    robot_spec: RobotSpec
    dt: float
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SimSnapshot:
    """Web ve görselleştiriciye gönderilen hafif durum anlık görüntüsü"""
    time: float
    base_pos: List[float]
    base_quat: List[float]  # [w, x, y, z]
    joint_pos: List[float]
    feet_contact: List[bool]


@dataclass(frozen=True)
class ObsTermSpec:
    term: str
    dim: int
    scale: Optional[float] = None
    clip: Optional[float] = None
    real_sensor: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class ActionSpec:
    type: str  # "pd_target_offset" veya "torque"
    scale: float
    clip: float
    dim: int


@dataclass(frozen=True)
class PolicyManifest:
    schema_version: int
    robot: str
    robot_hash: str
    obs_spec: List[ObsTermSpec]
    action_spec: ActionSpec
    normalizer: Dict[str, Any]
    control: ControlSpec
    network: Dict[str, Any]
    weights_sha256: str


@dataclass
class PolicyArtifact:
    manifest: PolicyManifest
    weights: Dict[str, Any]
