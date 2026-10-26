"""
Çekirdek Protokoller (Protocols & Interfaces)
Python 3.8+ typing.Protocol kullanılarak Ports & Adapters tasarımını destekler.
"""

from __future__ import annotations
from typing import Protocol, runtime_checkable, Any, Dict, List, Optional
from .types import State, StepContext, RobotSpec, Command, Array


@runtime_checkable
class PhysicsBackend(Protocol):
    """Fizik motoru portu (MuJoCo MJX, Warp, CPU Reference, vb.)"""
    @property
    def num_envs(self) -> int: ...

    def init_robot(self, robot_spec: RobotSpec) -> None: ...

    def reset(self, env_ids: Optional[Array] = None, seed: Optional[int] = None) -> State: ...

    def step(self, pd_targets: Array) -> State: ...

    def apply_external_force(self, body_name: str, force: Array, duration_s: float) -> None: ...


@runtime_checkable
class Term(Protocol):
    """Obs, Reward, Termination, Event bileşenlerinin ortak tabanı"""
    name: str

    def __call__(self, ctx: StepContext) -> Any: ...


@runtime_checkable
class ObsTerm(Term, Protocol):
    """Gözlem vektörü terimi (örn. base_ang_vel, projected_gravity)"""
    dim: int

    def __call__(self, ctx: StepContext) -> Array: ...


@runtime_checkable
class RewardTerm(Term, Protocol):
    """Ödül fonksiyonu terimi (örn. track_lin_vel, energy)"""
    weight: float

    def __call__(self, ctx: StepContext) -> float: ...


@runtime_checkable
class TerminationTerm(Term, Protocol):
    """Bölüm sonlandırma terimi (örn. fell_over, nan_state)"""
    def __call__(self, ctx: StepContext) -> bool: ...


@runtime_checkable
class EventTerm(Term, Protocol):
    """Perturbasyon ve randomizasyon terimi (örn. push, mass_randomization)"""
    def apply(self, backend: PhysicsBackend, step_count: int) -> None: ...


@runtime_checkable
class PolicyRunner(Protocol):
    """Politika çıkarım (inference) motoru portu"""
    def act(self, obs: Array) -> Array: ...
    def reset(self) -> None: ...
