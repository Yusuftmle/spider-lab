"""
Komut Örnekleyici (Command Sampler)
Kullanıcı veya curriculum komutlarını (lin_vel_x, lin_vel_y, ang_vel_yaw) belirli aralıklarla üretir.
"""

from __future__ import annotations
import random
from typing import Tuple
from packages.core.types import Command


class UniformCommandSampler:
    def __init__(
        self,
        lin_vel_x_range: Tuple[float, float] = (-0.5, 1.0),
        lin_vel_y_range: Tuple[float, float] = (-0.4, 0.4),
        ang_vel_yaw_range: Tuple[float, float] = (-1.0, 1.0),
        resample_interval_s: float = 6.0,
        dt: float = 0.02,
    ) -> None:
        self.lin_vel_x_range = lin_vel_x_range
        self.lin_vel_y_range = lin_vel_y_range
        self.ang_vel_yaw_range = ang_vel_yaw_range
        self.resample_interval_steps = int(resample_interval_s / dt)
        self._current_cmd = Command(lin_vel_x=0.5, lin_vel_y=0.0, ang_vel_yaw=0.0)
        self._step_counter = 0

    def sample(self) -> Command:
        self._current_cmd = Command(
            lin_vel_x=random.uniform(self.lin_vel_x_range[0], self.lin_vel_x_range[1]),
            lin_vel_y=random.uniform(self.lin_vel_y_range[0], self.lin_vel_y_range[1]),
            ang_vel_yaw=random.uniform(self.ang_vel_yaw_range[0], self.ang_vel_yaw_range[1]),
        )
        return self._current_cmd

    def step(self) -> Command:
        self._step_counter += 1
        if self._step_counter % self.resample_interval_steps == 0:
            return self.sample()
        return self._current_cmd
