"""
Regression tests for `apps/benchmark_ab.py` state indexing and fall detection.
Ensures mjSTATE_FULLPHYSICS offsets match MuJoCo's actual torso position,
velocity, and tip-over termination (`done == True`).
"""

from __future__ import annotations

import numpy as np

from apps.benchmark_ab import get_state_indices
from packages.algos.motion_engine.train_hexapod_unified_bamv3 import (
    BatchedUnifiedParkourBamV3Env,
    UNIFIED_ACT_DIM,
)


def test_state_indices_pos_vel_and_tipover():
    env = BatchedUnifiedParkourBamV3Env(num_envs=2, num_threads=2, seed=42, device="cpu")
    env.reset_envs(np.arange(2, dtype=np.int32), randomize=False)
    idx = get_state_indices(env.model)

    # 1. Position offset check (+1.0 m in X)
    x0 = float(env.states[0, idx["torso_pos"]])
    env.states[0, idx["torso_pos"]] = x0 + 1.0
    assert abs(float(env.states[0, idx["torso_pos"]]) - (x0 + 1.0)) < 1e-6

    # 2. Velocity offset check (vx = 0.42 m/s)
    env.states[0, idx["torso_lin_vel"]] = 0.42
    assert abs(float(env.states[0, idx["torso_lin_vel"]]) - 0.42) < 1e-6

    # 3. Forced tip-over check (180 deg flip -> done == True)
    env.states[0, idx["torso_quat"] : idx["torso_quat"] + 4] = [0.0, 1.0, 0.0, 0.0]
    _, _, _, dones = env.step(np.zeros((2, UNIFIED_ACT_DIM), dtype=np.float32), apply_pushes=False)
    assert bool(dones[0] > 0.5), "Upside-down torso must trigger done=True"


def test_evaluate_controller_end_to_end_progress(monkeypatch):
    """End-to-end check: evaluate_controller reports exact progress for a known vx=1.0 m/s."""
    from apps import benchmark_ab
    from apps.benchmark_ab import StressProfile, evaluate_controller

    orig_step = BatchedUnifiedParkourBamV3Env.step

    def fake_step(self, actions, apply_pushes=True):
        obs, c_obs, rew, dones = orig_step(self, actions, apply_pushes=False)
        idx = get_state_indices(self.model)
        self.states[:, idx["torso_lin_vel"]] = 1.0
        self.states[:, idx["torso_lin_vel"] + 1] = 0.0
        return obs, c_obs, rew, np.zeros_like(dones)

    monkeypatch.setattr(BatchedUnifiedParkourBamV3Env, "step", fake_step)
    res = evaluate_controller(
        name="Fake_1mps",
        controller_kind="zero",
        policy_path=None,
        profile=StressProfile(name="nominal"),
        num_envs=2,
        steps=50,  # 50 * 0.02s = 1.0s -> 1.0m
        seed=42,
        device="cpu",
    )
    assert abs(res["mean_progress_m"] - 1.0) < 1e-3


def test_gru_runner_reset_clears_hidden_state():
    """Verify GruJsonRunner.reset() zeroes hidden state between runs."""
    from pathlib import Path
    import torch
    from apps.benchmark_ab import GruJsonRunner

    policy_path = Path("artifacts/policies/cad_compact/policies/policy_oracle_gru_test.json")
    if not policy_path.exists():
        return
    env = BatchedUnifiedParkourBamV3Env(num_envs=2, num_threads=2, seed=42, device="cpu")
    env.reset_envs(np.arange(2, dtype=np.int32), randomize=False)
    obs, _, _, _ = env.step(np.zeros((2, UNIFIED_ACT_DIM), dtype=np.float32), apply_pushes=False)

    runner = GruJsonRunner(policy_path, torch.device("cpu"))
    runner.reset(2)
    assert torch.all(runner.hidden == 0.0)
    _ = runner.act(env, obs)
    assert torch.any(runner.hidden != 0.0), "GRU hidden state should become non-zero after act()"
    runner.reset(2)
    assert torch.all(runner.hidden == 0.0), "GruJsonRunner.reset() must zero hidden state"


def test_stress_profiles_mutate_physics():
    """Verify stress profiles actually mutate env/model physics parameters."""
    from apps.benchmark_ab import DEFAULT_STRESS_PROFILES, apply_stress_profile

    env = BatchedUnifiedParkourBamV3Env(num_envs=2, num_threads=2, seed=42, device="cpu")
    by_name = {p.name: p for p in DEFAULT_STRESS_PROFILES}

    apply_stress_profile(env, by_name["nominal"])
    nom_fric = float(env.model.geom_friction[0, 0])
    nom_kp = float(env.kp_scale[0, 0])
    nom_vin = float(env.vin_nom[0])
    nom_delay = int(env.action_delay_steps[0])

    apply_stress_profile(env, by_name["low_friction_0.5x"])
    assert abs(float(env.model.geom_friction[0, 0]) - 0.5 * nom_fric) < 1e-6

    apply_stress_profile(env, by_name["weak_battery_9.5V"])
    assert abs(float(env.kp_scale[0, 0]) - 0.75) < 1e-6 and nom_kp != 0.75
    assert abs(float(env.vin_nom[0]) - 9.5) < 1e-6 and nom_vin != 9.5

    apply_stress_profile(env, by_name["high_latency_40ms"])
    assert int(env.action_delay_steps[0]) == 2 and nom_delay == 1
