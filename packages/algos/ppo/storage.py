"""
Rollout Veri Deposu ve GAE (Generalized Advantage Estimation)
"""

from __future__ import annotations
from typing import Generator
import torch


class RolloutBuffer:
    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        obs_dim: int,
        action_dim: int,
        device: torch.device,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda

        # Tensör havuzu
        self.observations = torch.zeros((num_steps, num_envs, obs_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((num_steps, num_envs, action_dim), dtype=torch.float32, device=device)
        self.log_probs = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.dones = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.values = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)

        # Avantaj ve getiri
        self.advantages = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.returns = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)

        self.step = 0

    def add(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        value: torch.Tensor,
        log_prob: torch.Tensor,
    ) -> None:
        self.observations[self.step] = obs
        self.actions[self.step] = action
        self.rewards[self.step] = reward
        self.dones[self.step] = done
        self.values[self.step] = value
        self.log_probs[self.step] = log_prob
        self.step += 1

    def compute_returns_and_advantages(self, last_value: torch.Tensor, last_done: torch.Tensor) -> None:
        """GAE-Lambda algoritması ile avantajları ve hedeflenen getirileri geriye doğru hesaplar."""
        last_gae_lam = 0.0
        for t in reversed(range(self.num_steps)):
            if t == self.num_steps - 1:
                next_non_terminal = 1.0 - last_done.float()
                next_values = last_value
            else:
                next_non_terminal = 1.0 - self.dones[t + 1]
                next_values = self.values[t + 1]

            delta = self.rewards[t] + self.gamma * next_values * next_non_terminal - self.values[t]
            last_gae_lam = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[t] = last_gae_lam

        self.returns = self.advantages + self.values
        self.step = 0

    def get_minibatches(
        self,
        batch_size: int
    ) -> Generator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None, None]:
        total_samples = self.num_steps * self.num_envs
        indices = torch.randperm(total_samples, device=self.device)

        # Düzleştir
        b_obs = self.observations.reshape(-1, self.obs_dim)
        b_act = self.actions.reshape(-1, self.action_dim)
        b_log_prob = self.log_probs.reshape(-1)
        b_adv = self.advantages.reshape(-1)
        b_ret = self.returns.reshape(-1)
        b_val = self.values.reshape(-1)

        # Avantaj normalizasyonu
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        for start in range(0, total_samples, batch_size):
            end = start + batch_size
            mb_idx = indices[start:end]
            yield (
                b_obs[mb_idx],
                b_act[mb_idx],
                b_log_prob[mb_idx],
                b_adv[mb_idx],
                b_ret[mb_idx],
                b_val[mb_idx],
            )
