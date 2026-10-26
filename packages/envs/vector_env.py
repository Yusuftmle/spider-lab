"""
Vektörize Ortam Sarmalayıcısı (SpiderVectorEnv)
num_envs >= 1 desteği ile hem tekli CPU hem paralel MJX/Warp backend'lerine şeffaf bağlanır.
Otomatik reset (auto-reset), eylem gecikmesi (action delay) ve bölüm istatistiklerini yönetir.
"""

from __future__ import annotations
import collections
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from packages.core.types import RobotSpec, ObsTermSpec, State, StepContext, Command, Array
from packages.core.protocols import PhysicsBackend, RewardTerm, TerminationTerm
from packages.envs.observations.builder import build_observation_vector
from packages.envs.commands.sampler import UniformCommandSampler


@dataclass
class EnvStateRecord:
    state: State
    prev_state: Optional[State]
    command: Command
    prev_action: Optional[np.ndarray]
    step_count: int
    episode_return: float
    episode_len: int
    action_buffer: collections.deque


class SpiderVectorEnv:
    """Sözleşmeye tam uyumlu, sim2real gecikme ve gürültü modellemeli vektörize RL ortamı."""

    def __init__(
        self,
        robot_spec: RobotSpec,
        obs_spec: List[ObsTermSpec],
        reward_terms: List[RewardTerm],
        termination_terms: List[TerminationTerm],
        backends: List[PhysicsBackend],
        action_scale: float = 0.5,
        action_delay_steps: int = 1,
        obs_noise_std: float = 0.005,
        max_episode_steps: int = 1000,
        termination_penalty: float = 10.0,
    ) -> None:
        self.robot_spec = robot_spec
        self.obs_spec = obs_spec
        self.reward_terms = reward_terms
        self.termination_terms = termination_terms
        self.backends = backends
        self.num_envs = len(backends)
        self.action_scale = action_scale
        self.action_delay_steps = action_delay_steps
        self.obs_noise_std = obs_noise_std
        self.max_episode_steps = max_episode_steps
        self.termination_penalty = termination_penalty

        # Boyutlar
        self.action_dim = robot_spec.num_dof
        self.obs_dim = sum(spec.dim for spec in obs_spec)

        self.samplers = [UniformCommandSampler(dt=robot_spec.control.policy_dt) for _ in range(self.num_envs)]
        self.records: List[EnvStateRecord] = []

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Tüm ortamları sıfırlar ve ilk gözlem batch'ini döner."""
        self.records = []
        obs_batch = np.zeros((self.num_envs, self.obs_dim), dtype=np.float32)

        for i, backend in enumerate(self.backends):
            env_seed = seed + i if seed is not None else None
            state = backend.reset(seed=env_seed)
            cmd = self.samplers[i].sample()

            # Eylem gecikmesi kuyruğu (sıfır aksiyon ile başlat)
            act_buf = collections.deque(
                [np.zeros(self.action_dim, dtype=np.float32) for _ in range(self.action_delay_steps + 1)],
                maxlen=self.action_delay_steps + 1
            )

            rec = EnvStateRecord(
                state=state,
                prev_state=None,
                command=cmd,
                prev_action=None,
                step_count=0,
                episode_return=0.0,
                episode_len=0,
                action_buffer=act_buf,
            )
            self.records.append(rec)

            ctx = StepContext(
                state=state,
                prev_state=None,
                command=cmd,
                action=np.zeros(self.action_dim),
                prev_action=None,
                robot_spec=self.robot_spec,
                dt=self.robot_spec.control.policy_dt,
            )
            obs = build_observation_vector(self.obs_spec, ctx)
            obs_batch[i] = np.array(obs, dtype=np.float32)

        return obs_batch

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """
        Batch aksiyonları uygular, fizik motorunu ilerletir ve otomatik reset uygular.
        actions: shape [num_envs, action_dim]
        """
        next_obs_batch = np.zeros((self.num_envs, self.obs_dim), dtype=np.float32)
        rewards_batch = np.zeros(self.num_envs, dtype=np.float32)
        dones_batch = np.zeros(self.num_envs, dtype=bool)
        infos: List[Dict[str, Any]] = []

        default_pose = np.array(self.robot_spec.default_pose, dtype=np.float32)

        for i in range(self.num_envs):
            rec = self.records[i]
            raw_act = actions[i]
            backend = self.backends[i]

            # Gecikme kuyruğuna ekle ve gecikmiş eylemi çek
            rec.action_buffer.append(raw_act)
            delayed_act = rec.action_buffer[0]

            # PD hedefi: q_default + action * scale
            pd_targets = default_pose + delayed_act * self.action_scale

            # Fizik adımı
            new_state = backend.step(pd_targets)
            cmd = self.samplers[i].step()

            # StepContext hazırla
            ctx = StepContext(
                state=new_state,
                prev_state=rec.state,
                command=rec.command,
                action=delayed_act,
                prev_action=rec.prev_action,
                robot_spec=self.robot_spec,
                dt=self.robot_spec.control.policy_dt,
            )

            # Ödülleri hesapla
            total_reward = sum(term(ctx) for term in self.reward_terms)

            terminated = any(term(ctx) for term in self.termination_terms)
            truncated = rec.episode_len >= self.max_episode_steps
            done = terminated or truncated

            if terminated:
                total_reward -= self.termination_penalty

            rec.step_count += 1
            rec.episode_len += 1
            rec.episode_return += total_reward

            info: Dict[str, Any] = {"terminated": terminated, "truncated": truncated}
            if done:
                info["episode"] = {"return": rec.episode_return, "len": rec.episode_len}

            rewards_batch[i] = total_reward
            dones_batch[i] = done
            infos.append(info)

            if done:
                # Otomatik reset
                reset_state = backend.reset()
                reset_cmd = self.samplers[i].sample()
                rec.action_buffer = collections.deque(
                    [np.zeros(self.action_dim, dtype=np.float32) for _ in range(self.action_delay_steps + 1)],
                    maxlen=self.action_delay_steps + 1
                )
                rec.state = reset_state
                rec.prev_state = None
                rec.command = reset_cmd
                rec.prev_action = None
                rec.step_count = 0
                rec.episode_return = 0.0
                rec.episode_len = 0

                reset_ctx = StepContext(
                    state=reset_state,
                    prev_state=None,
                    command=reset_cmd,
                    action=np.zeros(self.action_dim),
                    prev_action=None,
                    robot_spec=self.robot_spec,
                    dt=self.robot_spec.control.policy_dt,
                )
                obs = build_observation_vector(self.obs_spec, reset_ctx)
            else:
                rec.prev_state = rec.state
                rec.state = new_state
                rec.prev_action = delayed_act
                rec.command = cmd

                obs = build_observation_vector(self.obs_spec, ctx)

            # Gözlem gürültüsü (sim-to-real dayanıklılığı)
            obs_arr = np.array(obs, dtype=np.float32)
            if self.obs_noise_std > 0:
                obs_arr += np.random.normal(0, self.obs_noise_std, size=obs_arr.shape).astype(np.float32)

            next_obs_batch[i] = obs_arr

        return next_obs_batch, rewards_batch, dones_batch, infos
