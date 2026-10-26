"""
Doğrusal Hız Takip Ödülü (Track Linear Velocity)
"""

from __future__ import annotations
import math
from packages.core.types import StepContext
from packages.core.registry import REWARDS


@REWARDS.register("track_lin_vel")
class TrackLinVel:
    def __init__(self, weight: float = 1.5, sigma: float = 0.25) -> None:
        self.name = "track_lin_vel"
        self.weight = weight
        self.sigma = sigma

    def __call__(self, ctx: StepContext) -> float:
        cmd_vx = ctx.command.lin_vel_x
        cmd_vy = ctx.command.lin_vel_y
        actual_vx = ctx.state.base_lin_vel[0]
        actual_vy = ctx.state.base_lin_vel[1]

        err_sq = (cmd_vx - actual_vx) ** 2 + (cmd_vy - actual_vy) ** 2
        reward = math.exp(-err_sq / (self.sigma ** 2))
        return self.weight * reward
