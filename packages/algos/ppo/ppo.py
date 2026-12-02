"""
PPO Eğitmeni (Proximal Policy Optimization Trainer)
Online gözlem normalizasyonu, GAE, klip kayıp fonksiyonu, checkpoint ve artifact export içerir.
"""

from __future__ import annotations
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Sequence
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .model import ActorCritic
from .storage import RolloutBuffer
from packages.envs.vector_env import SpiderVectorEnv
from packages.export.exporter import create_policy_artifact, save_policy_artifact


class RunningMeanStd:
    """Welford algoritması ile online çalışan ortalama ve varyans takipçisi."""

    def __init__(self, shape: Tuple[int, ...], eps: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, x: np.ndarray) -> None:
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        self.mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.var = m_2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        norm = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(norm, -5.0, 5.0).astype(np.float32)


class RewardNormalizer:
    """Discounted return varyansına göre ödülleri ölçekleyen online normalizer (CleanRL / SB3 standardı)."""

    def __init__(self, num_envs: int, gamma: float = 0.99, eps: float = 1e-8) -> None:
        self.return_rms = RunningMeanStd(shape=())
        self.returns = np.zeros(num_envs, dtype=np.float64)
        self.gamma = gamma
        self.eps = eps

    def normalize(self, rewards: np.ndarray, dones: np.ndarray) -> np.ndarray:
        self.returns = self.returns * self.gamma + rewards
        self.return_rms.update(self.returns)
        norm_rewards = rewards / np.sqrt(self.return_rms.var + self.eps)
        self.returns[dones.astype(bool)] = 0.0
        return np.clip(norm_rewards, -10.0, 10.0).astype(np.float32)


class PPOTrainer:
    def __init__(
        self,
        env: SpiderVectorEnv,
        hidden_units: int | Sequence[int] = (128, 128),
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        num_steps: int = 128,
        minibatch_size: int = 64,
        update_epochs: int = 4,
        reward_scale: float = 1.0,
        normalize_rewards: bool = True,
        device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> None:
        self.env = env
        self.device = torch.device(device)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.num_steps = num_steps
        self.minibatch_size = minibatch_size
        self.update_epochs = update_epochs
        self.reward_scale = reward_scale
        self.normalize_rewards = normalize_rewards

        # Model ve Optimizer
        self.model = ActorCritic(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            hidden_units=hidden_units,
        ).to(self.device)

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)

        # Buffer
        self.buffer = RolloutBuffer(
            num_steps=num_steps,
            num_envs=env.num_envs,
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            device=self.device,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )

        # Gözlem normalizasyonu
        self.obs_normalizer = RunningMeanStd(shape=(env.obs_dim,))

        # Ödül normalizasyonu
        self.reward_normalizer = RewardNormalizer(num_envs=env.num_envs, gamma=gamma) if normalize_rewards else None

        # Son durum
        self.current_raw_obs = env.reset()

    def train_iteration(self) -> Dict[str, float]:
        """Bir rollout toplar ve PPO güncellemesini yapar."""
        episode_returns: List[float] = []
        episode_lens: List[int] = []

        # 1. Rollout Toplama
        for _ in range(self.num_steps):
            # Normalizasyon güncelle ve uygula
            self.obs_normalizer.update(self.current_raw_obs)
            norm_obs = self.obs_normalizer.normalize(self.current_raw_obs)

            obs_t = torch.tensor(norm_obs, dtype=torch.float32, device=self.device)

            with torch.no_grad():
                action_t, log_prob_t, _, value_t = self.model.get_action_and_value(obs_t)

            action_np = action_t.cpu().numpy()
            next_raw_obs, rewards, dones, infos = self.env.step(action_np)

            # Ham istatistik topla (kullanıcıya gerçek puanı gösterir)
            for info in infos:
                if "episode" in info:
                    episode_returns.append(info["episode"]["return"])
                    episode_lens.append(info["episode"]["len"])

            # Ödül normalizasyonu ve ölçekleme
            if self.reward_normalizer is not None:
                scaled_rewards = self.reward_normalizer.normalize(rewards, dones) * self.reward_scale
            else:
                scaled_rewards = rewards * self.reward_scale

            # Hafızaya ekle
            self.buffer.add(
                obs=obs_t,
                action=action_t,
                reward=torch.tensor(scaled_rewards, dtype=torch.float32, device=self.device),
                done=torch.tensor(dones, dtype=torch.float32, device=self.device),
                value=value_t,
                log_prob=log_prob_t,
            )

            self.current_raw_obs = next_raw_obs

        # Son değer tahmini
        norm_final_obs = self.obs_normalizer.normalize(self.current_raw_obs)
        final_obs_t = torch.tensor(norm_final_obs, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            last_value = self.model.forward_critic(final_obs_t)
            last_done = torch.zeros(self.env.num_envs, dtype=torch.float32, device=self.device)

        self.buffer.compute_returns_and_advantages(last_value, last_done)

        # 2. PPO Güncellemesi (Epochs)
        total_pg_loss = 0.0
        total_vf_loss = 0.0
        total_entropy = 0.0
        n_updates = 0

        for _ in range(self.update_epochs):
            for mb_obs, mb_act, mb_log_prob, mb_adv, mb_ret, mb_val in self.buffer.get_minibatches(self.minibatch_size):
                _, new_log_prob, entropy, new_value = self.model.get_action_and_value(mb_obs, mb_act)

                # Policy Loss
                log_ratio = new_log_prob - mb_log_prob
                ratio = log_ratio.exp()

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value Loss (Clipped)
                v_clipped = mb_val + torch.clamp(new_value - mb_val, -self.clip_coef, self.clip_coef)
                vf_loss1 = (new_value - mb_ret) ** 2
                vf_loss2 = (v_clipped - mb_ret) ** 2
                vf_loss = 0.5 * torch.max(vf_loss1, vf_loss2).mean()

                # Entropy Loss
                entropy_loss = entropy.mean()

                loss = pg_loss + self.vf_coef * vf_loss - self.ent_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_pg_loss += float(pg_loss.item())
                total_vf_loss += float(vf_loss.item())
                total_entropy += float(entropy_loss.item())
                n_updates += 1

        current_std = float(torch.clamp(self.model.log_std, -2.5, -0.7).exp().mean().item())

        return {
            "policy_loss": total_pg_loss / max(1, n_updates),
            "value_loss": total_vf_loss / max(1, n_updates),
            "entropy": total_entropy / max(1, n_updates),
            "action_std": current_std,
            "mean_episode_return": float(np.mean(episode_returns)) if episode_returns else 0.0,
            "mean_episode_len": float(np.mean(episode_lens)) if episode_lens else 0.0,
            "episodes_completed": len(episode_returns),
        }

    def save_checkpoint(self, path: str | Path) -> None:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_data = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "normalizer_mean": self.obs_normalizer.mean.tolist(),
            "normalizer_var": self.obs_normalizer.var.tolist(),
            "normalizer_count": float(self.obs_normalizer.count),
        }
        if self.reward_normalizer is not None:
            ckpt_data["reward_normalizer_var"] = float(self.reward_normalizer.return_rms.var)
            ckpt_data["reward_normalizer_mean"] = float(self.reward_normalizer.return_rms.mean)
            ckpt_data["reward_normalizer_count"] = float(self.reward_normalizer.return_rms.count)
        torch.save(ckpt_data, ckpt_path)

    def load_checkpoint(self, path: str | Path) -> None:
        data = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(data["model_state_dict"])
        self.optimizer.load_state_dict(data["optimizer_state_dict"])
        self.obs_normalizer.mean = np.array(data["normalizer_mean"], dtype=np.float64)
        self.obs_normalizer.var = np.array(data["normalizer_var"], dtype=np.float64)
        self.obs_normalizer.count = float(data["normalizer_count"])
        if self.reward_normalizer is not None and "reward_normalizer_var" in data:
            self.reward_normalizer.return_rms.var = float(data["reward_normalizer_var"])
            self.reward_normalizer.return_rms.mean = float(data["reward_normalizer_mean"])
            self.reward_normalizer.return_rms.count = float(data["reward_normalizer_count"])

    def load_pretrained_dagger(self, artifact_or_path: str | Path | dict) -> None:
        """
        DAgger tarafından eğitilmiş aktör ağırlıklarını ve gözlem normalizasyonu
        istatistiklerini (mean, var) PPO eğitmenine aktararak 'Warm-Start' başlatır.
        """
        if isinstance(artifact_or_path, (str, Path)):
            p = Path(artifact_or_path)
            if not p.exists():
                raise FileNotFoundError(f"DAgger artifact dosyası bulunamadı: {p}")
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        elif isinstance(artifact_or_path, dict):
            data = artifact_or_path
        else:
            raise TypeError(f"Desteklenmeyen tip: {type(artifact_or_path)}")

        # 1. Aktör sinir ağı ağırlıklarını aktar
        self.model.load_pretrained_dagger(data)

        # 2. Gözlem normalizer parametrelerini aktar (eğer artifact içinde varsa)
        if "normalizer" in data and isinstance(data["normalizer"], dict):
            norm_dict = data["normalizer"]
            if "mean" in norm_dict and "var" in norm_dict:
                self.obs_normalizer.mean = np.array(norm_dict["mean"], dtype=np.float64)
                self.obs_normalizer.var = np.array(norm_dict["var"], dtype=np.float64)
                self.obs_normalizer.count = float(norm_dict.get("count", 10000.0))

    def export_web_artifact(
        self,
        robot_yaml_path: str | Path,
        output_json_path: str | Path,
        *,
        kind: str = "perpetual",
        slot: str = "walk",
        duration_s: Optional[float] = None,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Eğitilen modeli manifest, hash'ler ve normalizer ile web için paketler."""
        weights = self.model.export_actor_weights()
        network_layers = self.model.get_network_layers_spec()

        obs_spec_dicts = [
            {
                "term": s.term,
                "dim": s.dim,
                **({"scale": s.scale} if s.scale is not None else {}),
                **({"clip": s.clip} if s.clip is not None else {}),
                **({"real_sensor": s.real_sensor} if getattr(s, "real_sensor", None) is not None else {}),
            }
            for s in self.env.obs_spec
        ]

        action_spec_dict = {
            "type": "pd_target_offset",
            "scale": self.env.action_scale,
            "clip": 1.0,
            "dim": self.env.action_dim,
        }

        normalizer_dict = {
            "mean": self.obs_normalizer.mean.tolist(),
            "var": self.obs_normalizer.var.tolist(),
            "eps": 1e-8,
        }

        artifact = create_policy_artifact(
            robot_yaml_path=robot_yaml_path,
            weights=weights,
            network_layers=network_layers,
            obs_spec=obs_spec_dicts,
            action_spec=action_spec_dict,
            normalizer=normalizer_dict,
            kind=kind,
            slot=slot,
            duration_s=duration_s,
            description=description,
        )

        save_policy_artifact(artifact, output_json_path)
        return artifact
