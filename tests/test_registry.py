"""
Registry ve Plugin Mimarisi Birim Testleri
"""

import pytest
from packages.core.registry import Registry, REWARDS, BACKENDS
from packages.backends.cpu_reference import CpuReferenceBackend
import packages.envs.rewards  # Tüm ödül dekoratörlerini tetikle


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
    # track_lin_vel, feet_air_time, gait_contact ve cpu_reference kayıtlı olmalı
    assert REWARDS.contains("track_lin_vel")
    assert REWARDS.contains("feet_air_time")
    assert REWARDS.contains("gait_contact")
    assert BACKENDS.contains("cpu_reference")

    reward = REWARDS.build("track_lin_vel", weight=2.0)
    assert reward.weight == 2.0

    air_time = REWARDS.build("feet_air_time", weight=1.5, min_air_time_s=0.15)
    assert air_time.weight == 1.5
    assert air_time.min_air_time_s == 0.15
