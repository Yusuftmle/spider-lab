"""
CPU Reference Physics Backend (Deterministik Test ve Sim2Sim için)
Harici ağır fizik kütüphanesi gerektirmez.
"""

from __future__ import annotations
import math
from typing import Optional, List, Dict, Any
from packages.core.types import State, RobotSpec, Array
from packages.core.protocols import PhysicsBackend
from packages.core.registry import BACKENDS


@BACKENDS.register("cpu_reference")
class CpuReferenceBackend:
    """Saf Python ile yazılmış deterministik referans fizik simülatörü."""

    def __init__(self, num_envs: int = 1) -> None:
        self._num_envs = num_envs
        self._robot_spec: Optional[RobotSpec] = None
        self._step_count = 0
        self._time = 0.0
        self._joint_pos: List[float] = []
        self._joint_vel: List[float] = []
        self._base_pos = [0.0, 0.0, 0.35]
        self._base_quat = [1.0, 0.0, 0.0, 0.0]  # [w, x, y, z]
        self._base_lin_vel = [0.0, 0.0, 0.0]
        self._base_ang_vel = [0.0, 0.0, 0.0]

    @property
    def num_envs(self) -> int:
        return self._num_envs

    def init_robot(self, robot_spec: RobotSpec) -> None:
        self._robot_spec = robot_spec
        self.reset()

    def reset(self, env_ids: Optional[Array] = None, seed: Optional[int] = None) -> State:
        self._step_count = 0
        self._time = 0.0
        if self._robot_spec:
            self._joint_pos = list(self._robot_spec.default_pose)
            self._joint_vel = [0.0] * self._robot_spec.num_dof
        else:
            self._joint_pos = [0.0] * 8
            self._joint_vel = [0.0] * 8

        self._base_pos = [0.0, 0.0, 0.35]
        self._base_quat = [1.0, 0.0, 0.0, 0.0]
        self._base_lin_vel = [0.0, 0.0, 0.0]
        self._base_ang_vel = [0.0, 0.0, 0.0]

        return self._build_state()

    def step(self, pd_targets: Array) -> State:
        """
        PD kontrolcü dinamiğini entegre eder:
        tau = kp * (target - pos) - kd * vel
        """
        if not self._robot_spec:
            raise RuntimeError("Backend not initialized with robot_spec. Call init_robot first.")

        dt = self._robot_spec.control.physics_dt
        decimation = self._robot_spec.control.decimation

        for _ in range(decimation):
            for i, joint in enumerate(self._robot_spec.joints):
                target = pd_targets[i]
                current_p = self._joint_pos[i]
                current_v = self._joint_vel[i]

                # PD kontrol torku
                torque = joint.kp * (target - current_p) - joint.kd * current_v
                # Limit effort
                torque = max(-joint.effort_max, min(joint.effort_max, torque))

                # Basit kütle eylemsizliği (I = 0.05 kg*m^2)
                acc = torque / 0.05
                self._joint_vel[i] += acc * dt
                self._joint_pos[i] += self._joint_vel[i] * dt

                # Eklem sınırları
                self._joint_pos[i] = max(joint.limit[0], min(joint.limit[1], self._joint_pos[i]))

            self._time += dt
            self._step_count += 1

        return self._build_state()

    def apply_external_force(self, body_name: str, force: Array, duration_s: float) -> None:
        # İtme perturbasyonu simülasyonu
        self._base_lin_vel[0] += force[0] * 0.1
        self._base_lin_vel[1] += force[1] * 0.1

    def _build_state(self) -> State:
        num_feet = len(self._robot_spec.feet) if self._robot_spec else 4
        return State(
            step_count=self._step_count,
            time=self._time,
            base_pos=list(self._base_pos),
            base_quat=list(self._base_quat),
            base_lin_vel=list(self._base_lin_vel),
            base_ang_vel=list(self._base_ang_vel),
            projected_gravity=[0.0, 0.0, -1.0],
            joint_pos=list(self._joint_pos),
            joint_vel=list(self._joint_vel),
            feet_contact=[True] * num_feet,
        )
