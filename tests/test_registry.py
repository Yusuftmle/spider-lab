"""
Registry ve Plugin Mimarisi Birim Testleri
"""

import pytest
from packages.core.registry import Registry, REWARDS, BACKENDS
from packages.backends.cpu_reference import CpuReferenceBackend
import packages.envs.rewards.track_lin_vel  # Decorator tetikleme


def test_registry_registration_and_get():
    test_reg = Registry[str]("test_registry")

    @test_reg.register("item_a")
    class ItemA:
        def __init__(self, val: str = "ok"):
            self.val = val

    assert test_reg.contains("item_a")
    assert "item_a" in test_reg.list_keys()

    instance = test_reg.build("item_a", val="custom")
    assert instance.val == "custom"


def test_registry_duplicate_key_error():
    test_reg = Registry[str]("test_dup")

    @test_reg.register("key1")
    class First:
        pass

    with pytest.raises(KeyError):
        @test_reg.register("key1")
        class Second:
            pass


def test_global_registries():
    # track_lin_vel ve cpu_reference kayıtlı olmalı
    assert REWARDS.contains("track_lin_vel")
    assert BACKENDS.contains("cpu_reference")

    reward = REWARDS.build("track_lin_vel", weight=2.0)
    assert reward.weight == 2.0
