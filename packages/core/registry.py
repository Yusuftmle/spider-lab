"""
Eklenti Kayıt Defteri (Registry Pattern)
Ödül, gözlem, sonlandırma ve backend bileşenlerini dinamik kaydeder.
"""

from __future__ import annotations
from typing import Generic, TypeVar, Dict, Type, Callable, Optional, List, Any

T = TypeVar("T")


class Registry(Generic[T]):
    """Tip güvenli ve genişletilebilir eklenti kayıt defteri."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._registry: Dict[str, Type[T] | Callable[..., T]] = {}

    def register(self, key: str) -> Callable[[Type[T] | Callable[..., T]], Type[T] | Callable[..., T]]:
        """Dekoratör olarak eklenti kaydeder."""
        def decorator(target: Type[T] | Callable[..., T]) -> Type[T] | Callable[..., T]:
            if key in self._registry:
                raise KeyError(f"Registry '{self.name}' already has an entry registered for key: '{key}'")
            self._registry[key] = target
            return target
        return decorator

    def get(self, key: str) -> Type[T] | Callable[..., T]:
        """Kayıtlı sınıfı/fonksiyonu döner."""
        if key not in self._registry:
            available = ", ".join(self.list_keys())
            raise KeyError(
                f"Key '{key}' is not registered in '{self.name}'. Available keys: [{available}]"
            )
        return self._registry[key]

    def build(self, key: str, *args: Any, **kwargs: Any) -> T:
        """Kayıtlı nesneyi verilen argümanlarla örnekler."""
        factory = self.get(key)
        return factory(*args, **kwargs)  # type: ignore

    def contains(self, key: str) -> bool:
        return key in self._registry

    def list_keys(self) -> List[str]:
        return sorted(list(self._registry.keys()))

    def __contains__(self, key: str) -> bool:
        return self.contains(key)

    def __repr__(self) -> str:
        return f"Registry(name='{self.name}', items={self.list_keys()})"


# Önceden tanımlanmış küresel registry'ler
REWARDS = Registry[Any]("rewards")
OBSERVATIONS = Registry[Any]("observations")
TERMINATIONS = Registry[Any]("terminations")
EVENTS = Registry[Any]("events")
BACKENDS = Registry[Any]("backends")
