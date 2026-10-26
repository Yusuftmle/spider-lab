"""
Standart Sonlandırma Terimleri (Terminations)
"""

from __future__ import annotations
import math
from packages.core.types import StepContext
from packages.core.registry import TERMINATIONS


@TERMINATIONS.register("fell_over")
class FellOver:
    def __init__(self, min_z: float = 0.15) -> None:
        self.name = "fell_over"
        self.min_z = min_z

    def __call__(self, ctx: StepContext) -> bool:
        return ctx.state.base_pos[2] < self.min_z


@TERMINATIONS.register("nan_state")
class NanState:
    def __init__(self) -> None:
        self.name = "nan_state"

    def __call__(self, ctx: StepContext) -> bool:
        for p in ctx.state.joint_pos:
            if math.isnan(p) or math.isinf(p):
                return True
        for v in ctx.state.joint_vel:
            if math.isnan(v) or math.isinf(v):
                return True
        return False


@TERMINATIONS.register("out_of_bounds")
class OutOfBounds:
    def __init__(self, max_dist: float = 10.0) -> None:
        self.name = "out_of_bounds"
        self.max_dist = max_dist

    def __call__(self, ctx: StepContext) -> bool:
        x, y = ctx.state.base_pos[0], ctx.state.base_pos[1]
        return (x ** 2 + y ** 2) > (self.max_dist ** 2)
