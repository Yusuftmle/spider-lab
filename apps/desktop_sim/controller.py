"""
Masaüstü Simülatörü İçin Yüksek Performanslı Beyin & Aktüatör Kontrolcüsü
- Saf PPO Sinir Ağı Yürütücüsü (Zero PyTorch Dependency, Saf C-Seviyesi Hız)
- Multi-Skill Canlı Beyin Değişimi (Walk, Prowl, Climb, Crouch, Threat, Righting)
- BAM M6 Elektromekanik Aktüatör Dinamiği (Voltaj Çökmesi, Back-EMF, Stribeck Sürtünmesi)
"""

from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from packages.export.python_mlp import PythonMlpRunner
from packages.core.types import StepContext, Command, ObsTermSpec, State
from packages.envs.observations.builder import build_observation_vector
from packages.core.validator import load_robot_spec, RobotSpec


class DesktopRobotBrain:
    def __init__(self, workspace_root: Path, robot_name: str = "hexapod_6leg") -> None:
        self.workspace_root = workspace_root
        self.robot_name = robot_name

        robot_yaml = workspace_root / "robots" / robot_name / "robot.yaml"
        self.robot_spec: RobotSpec = load_robot_spec(robot_yaml)
        self.default_pose = np.array(self.robot_spec.default_pose, dtype=np.float32)
        self.num_dof = self.robot_spec.num_dof

        # Politika kütüphanesi
        self.policies: Dict[str, PythonMlpRunner] = {}
        self.policy_artifacts: Dict[str, Dict[str, Any]] = {}
        self.current_skill = "walk"
        self.control_mode = "POLICY"  # "POLICY" veya "SCRIPTED"

        self.last_action = np.zeros(self.num_dof, dtype=np.float32)
        self.blended_action = np.zeros(self.num_dof, dtype=np.float32)

        # BAM Aktüatör Parametreleri
        self.vin_nom = 12.0
        self.vin_min = 9.6
        self.vin_drop_gain = 0.012
        self.kt = 1.65
        self.R = 1.05
        self.ke = 0.72
        self.nom_stall = (self.vin_nom * self.kt) / self.R

        self._load_all_policies()

    def _load_all_policies(self) -> None:
        policy_dir = self.workspace_root / "artifacts" / "policies"
        skill_files = {
            "walk": "policy_hexapod_walk.json",
            "prowl": "policy_hexapod_prowl.json",
            "climb": "policy_hexapod_climb.json",
            "crouch": "policy_hexapod_crouch.json",
            "threat": "policy_hexapod_threat.json",
            "righting": "policy_hexapod_righting.json",
        }

        for skill, fname in skill_files.items():
            path = policy_dir / fname
            if path.exists():
                try:
                    art = json.loads(path.read_text(encoding="utf-8"))
                    self.policies[skill] = PythonMlpRunner(art)
                    self.policy_artifacts[skill] = art
                except Exception as e:
                    print(f"[Warning] Failed to load {skill}: {e}")

    def set_skill(self, skill_name: str) -> bool:
        if skill_name in self.policies:
            self.current_skill = skill_name
            return True
        return False

    def toggle_control_mode(self) -> str:
        self.control_mode = "SCRIPTED" if self.control_mode == "POLICY" else "POLICY"
        return self.control_mode

    def get_obs_vector(
        self,
        base_pos: np.ndarray,
        base_quat: np.ndarray,
        base_lin_vel: np.ndarray,
        base_ang_vel: np.ndarray,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        sim_time: float,
        cmd_vx: float,
        cmd_vy: float,
        cmd_wz: float,
        elevation_grid: Optional[np.ndarray] = None,
    ) -> List[float]:
        # Quaternion'dan Yerçekimi Projeksiyonu
        w, x, y, z = base_quat
        gx = 2.0 * (x * z - w * y)
        gy = 2.0 * (y * z + w * x)
        gz = 1.0 - 2.0 * (x * x + y * y)
        proj_gravity = np.array([-gx, -gy, -gz], dtype=np.float32)

        grid_list = list(elevation_grid) if elevation_grid is not None else [0.0] * 63

        robot_state = State(
            step_count=0,
            time=sim_time,
            base_pos=base_pos,
            base_quat=base_quat,
            base_lin_vel=base_lin_vel,
            base_ang_vel=base_ang_vel,
            projected_gravity=proj_gravity,
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            feet_contact=np.zeros(len(self.robot_spec.feet), dtype=bool),
            extras={"elevation_grid": grid_list},
        )

        cmd = Command(lin_vel_x=cmd_vx, lin_vel_y=cmd_vy, ang_vel_yaw=cmd_wz)
        ctx = StepContext(
            state=robot_state,
            prev_state=None,
            command=cmd,
            action=tuple(self.last_action),
            prev_action=tuple(self.last_action),
            robot_spec=self.robot_spec,
            dt=0.02,
        )

        runner = self.policies.get(self.current_skill)
        if not runner:
            return [0.0] * 69

        obs_spec = [
            ObsTermSpec(
                term=s["term"],
                dim=s["dim"],
                scale=s.get("scale"),
                clip=s.get("clip"),
            )
            for s in runner.manifest["obs_spec"]
        ]
        return build_observation_vector(obs_spec, ctx)

    def compute_action(
        self,
        obs: List[float],
        dt: float = 0.02,
    ) -> np.ndarray:
        runner = self.policies.get(self.current_skill)
        if not runner or self.control_mode == "SCRIPTED":
            return self.default_pose.copy()

        action_list, _ = runner.forward(obs)
        raw_action = np.array(action_list[: self.num_dof], dtype=np.float32)
        self.last_action = raw_action.copy()

        # 60ms LERP Blending
        alpha = 1.0 - math.exp(-dt / 0.060)
        self.blended_action = (1.0 - alpha) * self.blended_action + alpha * raw_action

        action_scale = runner.manifest.get("action_spec", {}).get("scale", 0.50)
        pd_targets = self.default_pose + self.blended_action * action_scale
        return pd_targets

    def apply_bam_actuator_step(
        self,
        model: Any,
        data: Any,
        pd_targets: np.ndarray,
        qpos_offset: int = 7,
        qvel_offset: int = 6,
    ) -> float:
        """Tam BAM M6 Batarya ve Motor Dinamiği ile tork hesaplar."""
        # Toplam yük ve voltaj çökmesi
        total_load = float(np.sum(np.abs(data.ctrl[: self.num_dof])))
        v_eff = max(self.vin_min, self.vin_nom - self.vin_drop_gain * total_load)

        for i in range(self.num_dof):
            q = data.qpos[qpos_offset + i]
            qvel = data.qvel[qvel_offset + i]
            target = pd_targets[i]

            joint = self.robot_spec.joints[i]
            kp = joint.kp
            kd = joint.kd * 0.45
            effort_max = joint.effort_max

            # PWM Duty Cycle [-1.0, 1.0]
            raw_duty = (kp * (target - q) - kd * qvel) / effort_max
            duty = max(-1.0, min(1.0, raw_duty))

            # Motor Denklemi
            v_motor = duty * v_eff
            gear_scale = effort_max / self.nom_stall
            tau = gear_scale * (self.kt / self.R) * (v_motor - self.ke * qvel)
            stall_limit = gear_scale * ((v_eff * self.kt) / self.R)
            tau = max(-stall_limit, min(stall_limit, tau))

            data.ctrl[i] = tau

            # BAM Stribeck Dişli Sürtünmesi
            v_ratio = abs(qvel) / 0.15
            stribeck = 0.035 + 0.025 * math.exp(-(v_ratio * v_ratio))
            gear_loss = 0.04 * abs(tau)
            if model.dof_frictionloss is not None:
                model.dof_frictionloss[qvel_offset + i] = stribeck + gear_loss

        return v_eff
