"""
Spider Multi-Skill Motion Trainer
Microduck taklit ve damıtma mimarisine dayalı çoklu-yetenek eğitici ve dışa aktarıcı.
Her yetenek için (walk, prowl, threat, self_righting) ayrı bir hafif JSON-MLP modeli üretir.
Tüm modeller sözleşmeye ve 'policy_artifact.schema.json' şemasına %100 uyar.
"""

from __future__ import annotations
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from packages.core.types import RobotSpec, State, Command, StepContext, ObsTermSpec
from packages.backends.cpu_reference.backend import CpuReferenceBackend
from packages.envs.observations.builder import build_observation_vector
from packages.algos.ppo.ppo import RunningMeanStd
from packages.export.exporter import create_policy_artifact, save_policy_artifact
from packages.algos.motion_engine.expert import SpiderMotionExpert


class SkillStudentNetwork(nn.Module):
    """Web JSON-MLP ile %100 uyumlu 2 katmanlı ELU sinir ağı."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.act1 = nn.ELU()
        self.fc2 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.fc1(x))
        return self.fc2(h)


class MultiSkillTrainer:
    """Spider Robot için tüm yetenekleri eğiten ve paketleyen ana motor."""

    def __init__(
        self,
        robot_spec: RobotSpec,
        model_xml: Path,
        obs_spec: List[ObsTermSpec],
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> None:
        self.robot_spec = robot_spec
        self.model_xml = model_xml
        self.obs_spec = obs_spec
        self.device = torch.device(device)

        self.num_dof = robot_spec.num_dof
        self.obs_dim = sum(t.dim for t in obs_spec)
        self.expert = SpiderMotionExpert(robot_spec)

    def train_skill(
        self,
        mode: str,
        kind: str,
        duration_s: Optional[float] = None,
        description: Optional[str] = None,
        num_epochs: int = 15,
        steps: int = 600,
        lr: float = 3e-3,
    ) -> Tuple[SkillStudentNetwork, RunningMeanStd]:
        """Belirtilen yetenek için uzman hareketlerden öğrenci model eğitir."""
        student = SkillStudentNetwork(self.obs_dim, self.num_dof).to(self.device)
        optimizer = optim.Adam(student.parameters(), lr=lr)
        criterion = nn.MSELoss()
        normalizer = RunningMeanStd(shape=(self.obs_dim,))

        backend = CpuReferenceBackend()
        backend.init_robot(self.robot_spec, xml_path=self.model_xml)

        dataset_obs: List[np.ndarray] = []
        dataset_act: List[np.ndarray] = []

        # DAgger Multi-Rollout Veri Toplama
        num_episodes = 36 if mode == "walk" else 4
        steps_per_ep = 400 if mode == "walk" else max(300, steps // num_episodes)
        rng = np.random.RandomState(42)

        def sample_walk_command() -> Command:
            p = rng.rand()
            if p < 0.20:
                # %20 Tam duruş
                return Command(lin_vel_x=0.0, lin_vel_y=0.0, ang_vel_yaw=0.0, posture_mode=0.0)
            elif p < 0.55:
                # %35 Tek eksen (İleri, Geri, Yerinde Dönüş, Yanal)
                axis = rng.randint(0, 4)
                if axis == 0:
                    return Command(lin_vel_x=float(rng.uniform(0.20, 0.48)), lin_vel_y=0.0, ang_vel_yaw=0.0, posture_mode=0.0)
                elif axis == 1:
                    return Command(lin_vel_x=float(rng.uniform(-0.28, -0.12)), lin_vel_y=0.0, ang_vel_yaw=0.0, posture_mode=0.0)
                elif axis == 2:
                    yaw_sign = 1.0 if rng.rand() < 0.5 else -1.0
                    return Command(lin_vel_x=0.0, lin_vel_y=0.0, ang_vel_yaw=float(yaw_sign * rng.uniform(0.35, 0.65)), posture_mode=0.0)
                else:
                    strafe_sign = 1.0 if rng.rand() < 0.5 else -1.0
                    return Command(lin_vel_x=0.0, lin_vel_y=float(strafe_sign * rng.uniform(0.15, 0.25)), ang_vel_yaw=0.0, posture_mode=0.0)
            else:
                # %45 Karışık (İleri+Dönüş, Geri+Dönüş, Çapraz Yanal, Tam Omni)
                mix_type = rng.randint(0, 3)
                if mix_type == 0:
                    vx = float(rng.uniform(-0.20, 0.45))
                    yaw = float(rng.uniform(-0.55, 0.55))
                    return Command(lin_vel_x=vx, lin_vel_y=0.0, ang_vel_yaw=yaw, posture_mode=0.0)
                elif mix_type == 1:
                    vx = float(rng.uniform(-0.20, 0.40))
                    vy = float(rng.uniform(-0.20, 0.20))
                    return Command(lin_vel_x=vx, lin_vel_y=vy, ang_vel_yaw=0.0, posture_mode=0.0)
                else:
                    vx = float(rng.uniform(-0.18, 0.38))
                    vy = float(rng.uniform(-0.18, 0.18))
                    yaw = float(rng.uniform(-0.45, 0.45))
                    return Command(lin_vel_x=vx, lin_vel_y=vy, ang_vel_yaw=yaw, posture_mode=0.0)

        for ep in range(num_episodes):
            state = backend.reset(seed=42 + ep)
            prev_act = np.zeros(self.num_dof, dtype=np.float32)
            sim_time = 0.0
            beta = max(0.15, 0.88 ** ep)

            if mode == "walk":
                cmd = sample_walk_command()
            elif mode == "prowl":
                cmd = Command(lin_vel_x=0.25 + 0.05 * (ep % 2), body_height=-0.12, posture_mode=1.0)
            elif mode == "threat":
                cmd = Command(posture_mode=2.0)
            elif mode == "self_righting":
                cmd = Command(posture_mode=3.0)
            else:
                cmd = Command()

            for step in range(steps_per_ep):
                # Episode ortasında komut değişimi (%50 aşamasında ani komut geçişi)
                if mode == "walk" and step == (steps_per_ep // 2):
                    cmd = sample_walk_command()

                ctx = StepContext(
                    state=state,
                    prev_state=None,
                    command=cmd,
                    action=prev_act,
                    prev_action=prev_act,
                    robot_spec=self.robot_spec,
                    dt=0.02,
                )
                raw_obs = np.array(build_observation_vector(self.obs_spec, ctx), dtype=np.float32)
                normalizer.update(raw_obs[None, :])
                norm_obs = np.clip((raw_obs - normalizer.mean) / np.sqrt(normalizer.var + 1e-8), -5.0, 5.0)

                expert_act = self.expert.get_action_for_mode(
                    mode=mode,
                    state=state,
                    cmd=cmd,
                    sim_time=sim_time,
                    skill_time=sim_time,
                )

                dataset_obs.append(raw_obs)
                dataset_act.append(expert_act)

                # DAgger öğrenci karıştırma
                with torch.no_grad():
                    obs_t = torch.tensor(norm_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                    student_act = student(obs_t).squeeze(0).cpu().numpy()

                if np.random.rand() < beta:
                    exec_act = expert_act
                else:
                    exec_act = student_act

                pd_targets = self.robot_spec.default_pose + exec_act * 0.5
                state = backend.step(pd_targets)
                prev_act = exec_act
                sim_time += 0.02

        # Supervised Training
        obs_arr = np.array(dataset_obs, dtype=np.float32)
        act_arr = np.array(dataset_act, dtype=np.float32)

        mean = normalizer.mean
        var = normalizer.var
        norm_obs = np.clip((obs_arr - mean) / np.sqrt(var + 1e-8), -5.0, 5.0)

        x_t = torch.tensor(norm_obs, dtype=torch.float32, device=self.device)
        y_t = torch.tensor(act_arr, dtype=torch.float32, device=self.device)

        batch_size = 128
        n_samples = len(x_t)

        for _ in range(num_epochs):
            indices = torch.randperm(n_samples)
            for start in range(0, n_samples, batch_size):
                b_idx = indices[start:start + batch_size]
                pred = student(x_t[b_idx])
                loss = criterion(pred, y_t[b_idx])

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        return student, normalizer

    def export_skill_artifact(
        self,
        student: SkillStudentNetwork,
        normalizer: RunningMeanStd,
        robot_yaml_path: Path,
        output_json_path: Path,
        mode: str,
        kind: str,
        duration_s: Optional[float] = None,
        description: Optional[str] = None,
    ) -> None:
        """Sözleşmeye uygun Schema-2 policy artifact üretir."""
        w0 = student.fc1.weight.detach().cpu().numpy().tolist()
        b0 = student.fc1.bias.detach().cpu().numpy().tolist()
        w1 = student.fc2.weight.detach().cpu().numpy().tolist()
        b1 = student.fc2.bias.detach().cpu().numpy().tolist()

        weights = {
            "layer_0_w": w0,
            "layer_0_b": b0,
            "layer_1_w": w1,
            "layer_1_b": b1,
        }

        network_layers = [
            {"type": "dense", "units": len(b0), "act": "elu"},
            {"type": "dense", "units": self.num_dof, "act": "linear"},
        ]

        obs_spec_dicts = []
        for t in self.obs_spec:
            entry: Dict[str, Any] = {"term": t.term, "dim": t.dim}
            if t.scale is not None:
                entry["scale"] = t.scale
            if t.clip is not None:
                entry["clip"] = t.clip
            if t.real_sensor is not None:
                entry["real_sensor"] = t.real_sensor
            obs_spec_dicts.append(entry)

        action_spec = {
            "type": "pd_target_offset",
            "scale": 0.5,
            "clip": 1.0,
            "dim": self.num_dof,
        }

        normalizer_dict = {
            "mean": normalizer.mean.tolist(),
            "var": normalizer.var.tolist(),
            "eps": 1e-8,
        }

        artifact = create_policy_artifact(
            robot_yaml_path=robot_yaml_path,
            weights=weights,
            network_layers=network_layers,
            obs_spec=obs_spec_dicts,
            action_spec=action_spec,
            normalizer=normalizer_dict,
            kind=kind,
            slot=mode,
            duration_s=duration_s,
            description=description,
        )

        save_policy_artifact(artifact, output_json_path)
