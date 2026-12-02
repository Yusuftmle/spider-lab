"""
DAgger (Dataset Aggregation) Eğitici Modülü
Biyolojik kinematiğe sahip uzman (Expert Teacher) ile
Web Runner uyumlu sinir ağı (Student Policy) arasında imitasyon damıtması yapar.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import List, Tuple, Dict, Any
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from packages.core.types import RobotSpec, State, Command, StepContext, ObsTermSpec
from packages.backends.cpu_reference.backend import CpuReferenceBackend
from packages.envs.observations.builder import build_observation_vector
from packages.algos.dagger.spider_expert import SpiderKinematicExpert
from packages.algos.ppo.ppo import RunningMeanStd
from packages.export.exporter import create_policy_artifact, save_policy_artifact


class StudentPolicyNetwork(nn.Module):
    """Web JSON-MLP ile %100 uyumlu 2 katmanlı ELU sinir ağı."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.act1 = nn.ELU()
        self.fc2 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.fc1(x))
        out = self.fc2(h)
        return torch.clamp(out, -1.0, 1.0)


class DAggerTrainer:
    """
    Örümcek robot için DAgger (Dataset Aggregation) algoritması.
    """

    def __init__(
        self,
        robot_spec: RobotSpec,
        model_xml: Path,
        obs_spec: List[ObsTermSpec],
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        hidden_dim: int = 64,
        lr: float = 3e-3,
    ) -> None:
        self.robot_spec = robot_spec
        self.model_xml = model_xml
        self.obs_spec = obs_spec
        self.device = torch.device(device)

        self.num_dof = robot_spec.num_dof
        self.obs_dim = 9 + 3 * self.num_dof + 2
        self.action_dim = self.num_dof

        self.student = StudentPolicyNetwork(self.obs_dim, self.action_dim, hidden_dim).to(self.device)
        self.optimizer = optim.Adam(self.student.parameters(), lr=lr, weight_decay=1e-5)
        self.loss_fn = nn.MSELoss()

        self.normalizer = RunningMeanStd(shape=(self.obs_dim,))
        self.expert = SpiderKinematicExpert(robot_spec, frequency_hz=2.2)

        # Veri Kümesi: list of (obs, expert_action)
        self.dataset_obs: List[np.ndarray] = []
        self.dataset_act: List[np.ndarray] = []

    def collect_rollout(
        self,
        backend: CpuReferenceBackend,
        steps: int = 500,
        beta: float = 1.0,  # 1.0 = full expert, 0.0 = full student
        cmd_vel_x: float = 0.45,
    ) -> Tuple[float, float]:
        """Simülasyonda rollout çalıştırır ve DAgger çiftlerini toplar."""
        st = backend.reset()
        cmd = Command(lin_vel_x=cmd_vel_x, lin_vel_y=0.0, ang_vel_yaw=0.0)
        prev_act = np.zeros(self.num_dof, dtype=np.float32)

        x_start = st.base_pos[0]

        for step in range(steps):
            sim_time = step * 0.02
            ctx = StepContext(st, None, cmd, prev_act, prev_act, self.robot_spec, 0.02)
            raw_obs = np.array(build_observation_vector(self.obs_spec, ctx), dtype=np.float32)

            # Normalizer güncelle
            self.normalizer.update(raw_obs[None, :])
            norm_obs = np.clip((raw_obs - self.normalizer.mean) / np.sqrt(self.normalizer.var + 1e-8), -5.0, 5.0)

            # Uzman cevabı (Ground Truth)
            expert_act = self.expert.get_expert_action(st, cmd, sim_time)

            # Veri havuzuna ekle
            self.dataset_obs.append(raw_obs)
            self.dataset_act.append(expert_act)

            # Öğrenci cevabı
            with torch.no_grad():
                obs_t = torch.tensor(norm_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                student_act = self.student(obs_t).squeeze(0).cpu().numpy()

            # Eylem seçimi (Beta olasılıkla uzman, 1-Beta olasılıkla öğrenci)
            if np.random.rand() < beta:
                executed_act = expert_act
            else:
                executed_act = student_act

            pd_target = np.array(self.robot_spec.default_pose, dtype=np.float32) + executed_act * 0.5
            st = backend.step(pd_target.tolist())
            prev_act = executed_act

        dist = st.base_pos[0] - x_start
        avg_vx = dist / (steps * 0.02)
        return dist, avg_vx

    def train_epoch(self, batch_size: int = 128, epochs: int = 10) -> float:
        """Toplanan veri kümesi üzerinde Student ağını eğitir."""
        if len(self.dataset_obs) == 0:
            return 0.0

        all_raw_obs = np.array(self.dataset_obs, dtype=np.float32)
        all_acts = np.array(self.dataset_act, dtype=np.float32)

        # Normalize observations
        all_norm_obs = np.clip(
            (all_raw_obs - self.normalizer.mean) / np.sqrt(self.normalizer.var + 1e-8),
            -5.0,
            5.0
        )

        dataset = torch.utils.data.TensorDataset(
            torch.tensor(all_norm_obs, dtype=torch.float32),
            torch.tensor(all_acts, dtype=torch.float32),
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.student.train()
        total_loss = 0.0
        batches = 0

        for _ in range(epochs):
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                self.optimizer.zero_grad()
                pred_y = self.student(batch_x)
                loss = self.loss_fn(pred_y, batch_y)
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()
                batches += 1

        return total_loss / max(1, batches)

    def evaluate_student(self, backend: CpuReferenceBackend, duration_s: float = 6.0) -> Tuple[float, float]:
        """Öğrenci ağının saf deterministik performansını ölçer."""
        st = backend.reset()
        cmd = Command(lin_vel_x=0.45, lin_vel_y=0.0, ang_vel_yaw=0.0)
        prev_act = np.zeros(self.num_dof, dtype=np.float32)
        steps = int(duration_s / 0.02)

        x_start = st.base_pos[0]
        self.student.eval()

        for step in range(steps):
            sim_time = step * 0.02
            ctx = StepContext(st, None, cmd, prev_act, prev_act, self.robot_spec, 0.02)
            raw_obs = np.array(build_observation_vector(self.obs_spec, ctx), dtype=np.float32)
            norm_obs = np.clip((raw_obs - self.normalizer.mean) / np.sqrt(self.normalizer.var + 1e-8), -5.0, 5.0)

            with torch.no_grad():
                obs_t = torch.tensor(norm_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                student_act = self.student(obs_t).squeeze(0).cpu().numpy()

            pd_target = np.array(self.robot_spec.default_pose, dtype=np.float32) + student_act * 0.5
            st = backend.step(pd_target.tolist())
            prev_act = student_act

        dist = st.base_pos[0] - x_start
        avg_vx = dist / duration_s
        return dist, avg_vx

    def export_web_artifact(self, robot_yaml_path: Path, output_json_path: Path) -> None:
        """Web Runner ile %100 uyumlu JSON-MLP artifact oluşturur."""
        w0 = self.student.fc1.weight.detach().cpu().numpy().tolist()
        b0 = self.student.fc1.bias.detach().cpu().numpy().tolist()
        w1 = self.student.fc2.weight.detach().cpu().numpy().tolist()
        b1 = self.student.fc2.bias.detach().cpu().numpy().tolist()

        weights = {
            "layer_0_w": w0,
            "layer_0_b": b0,
            "layer_1_w": w1,
            "layer_1_b": b1,
        }

        network_layers = [
            {"type": "dense", "units": len(b0), "act": "elu"},
            {"type": "dense", "units": self.action_dim, "act": "linear"},
        ]

        obs_spec_dicts = []
        for t in self.obs_spec:
            entry = {"term": t.term, "dim": t.dim}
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
            "dim": self.action_dim,
        }

        normalizer = {
            "mean": self.normalizer.mean.tolist(),
            "var": self.normalizer.var.tolist(),
            "eps": 1e-8,
        }

        artifact = create_policy_artifact(
            robot_yaml_path=robot_yaml_path,
            weights=weights,
            network_layers=network_layers,
            obs_spec=obs_spec_dicts,
            action_spec=action_spec,
            normalizer=normalizer,
        )

        save_policy_artifact(artifact, output_json_path)
        print(f"[DAgger] Web Politika Artifacti Kaydedildi: {output_json_path}")
