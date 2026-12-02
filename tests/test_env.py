"""
Aşama 2: Ortam, Ödül ve Gözlem Bileşenleri Birim Testleri
"""

import math
from pathlib import Path
import numpy as np
import pytest

from packages.core.types import State, StepContext, Command, ObsTermSpec
from packages.core.validator import load_robot_spec
from packages.envs.rewards import TrackLinVel, Upright, ActionRate, Energy, AliveReward
from packages.envs.terminations import FellOver, NanState, OutOfBounds
from packages.envs.observations.builder import build_observation_vector
from packages.envs.vector_env import SpiderVectorEnv
from packages.backends.cpu_reference import CpuReferenceBackend

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


def make_dummy_context(spec, base_pos=(0, 0, 0.25), proj_grav=(0, 0, -1.0), lin_vel=(0.5, 0, 0), cmd_vel=(0.5, 0, 0)):
    state = State(
        step_count=1,
        time=0.02,
        base_pos=list(base_pos),
        base_quat=[1.0, 0, 0, 0],
        base_lin_vel=list(lin_vel),
        base_ang_vel=[0, 0, 0],
        projected_gravity=list(proj_grav),
        joint_pos=list(spec.default_pose),
        joint_vel=[0.0] * spec.num_dof,
        feet_contact=[True] * 4,
    )
    cmd = Command(lin_vel_x=cmd_vel[0], lin_vel_y=cmd_vel[1], ang_vel_yaw=cmd_vel[2] if len(cmd_vel) > 2 else 0.0)
    return StepContext(
        state=state,
        prev_state=None,
        command=cmd,
        action=np.zeros(spec.num_dof),
        prev_action=np.zeros(spec.num_dof),
        robot_spec=spec,
        dt=0.02,
    )


def test_reward_terms():
    robot_yaml = WORKSPACE_ROOT / "robots" / "quadruped_8dof" / "robot.yaml"
    spec = load_robot_spec(robot_yaml)

    # 1. TrackLinVel: mükemmel takip -> gaussian (2.0) + linear bonus (2.0 * 0.6 = 1.2) = 3.2
    ctx_perfect = make_dummy_context(spec, lin_vel=(0.6, 0.0, 0), cmd_vel=(0.6, 0.0, 0))
    r_track = TrackLinVel(weight=2.0, linear_weight=2.0)
    assert abs(r_track(ctx_perfect) - 3.2) < 1e-4

    # Yanlış takip -> düşük ödül
    ctx_bad = make_dummy_context(spec, lin_vel=(0.0, 0.0, 0), cmd_vel=(0.8, 0.0, 0))
    assert r_track(ctx_bad) < 0.2

    # 2. Upright: dik gövde (gz = -1) -> tam ödül
    ctx_upright = make_dummy_context(spec, proj_grav=(0, 0, -1.0))
    r_upright = Upright(weight=1.0)
    assert abs(r_upright(ctx_upright) - 1.0) < 1e-4

    # Devrik gövde (gz = 0 veya pozitif) -> 0 ödül
    ctx_fallen = make_dummy_context(spec, proj_grav=(0, 0, 0.5))
    assert r_upright(ctx_fallen) == 0.0

    # 3. ActionRate: fark yoksa 0 ceza, büyük farkta negatif ceza
    r_action = ActionRate(weight=-0.05)
    ctx_smooth = make_dummy_context(spec)
    assert r_action(ctx_smooth) == 0.0

    ctx_jerky = make_dummy_context(spec)
    ctx_jerky.action = np.ones(8)
    ctx_jerky.prev_action = -np.ones(8)  # Fark = 2, kare = 4, 8 eklem = 32
    assert abs(r_action(ctx_jerky) - (-0.05 * 32)) < 1e-4

    # 4. Energy: tork karesi cezası
    r_energy = Energy(weight=-0.01)
    assert r_energy(ctx_smooth) == 0.0


def test_termination_terms():
    robot_yaml = WORKSPACE_ROOT / "robots" / "quadruped_8dof" / "robot.yaml"
    spec = load_robot_spec(robot_yaml)

    term_fell = FellOver(min_z=0.15)
    term_nan = NanState()
    term_oob = OutOfBounds(max_dist=5.0)

    # Normal durum
    ctx_normal = make_dummy_context(spec, base_pos=(0, 0, 0.25))
    assert not term_fell(ctx_normal)
    assert not term_nan(ctx_normal)
    assert not term_oob(ctx_normal)

    # Devrilme
    ctx_low = make_dummy_context(spec, base_pos=(0, 0, 0.10))
    assert term_fell(ctx_low)

    # Sınır dışı
    ctx_far = make_dummy_context(spec, base_pos=(6.0, 0, 0.25))
    assert term_oob(ctx_far)

    # NaN
    ctx_nan = make_dummy_context(spec)
    ctx_nan.state.joint_pos[0] = float("nan")
    assert term_nan(ctx_nan)


def test_vector_env_execution():
    robot_yaml = WORKSPACE_ROOT / "robots" / "quadruped_8dof" / "robot.yaml"
    model_xml = WORKSPACE_ROOT / "robots" / "quadruped_8dof" / "model.xml"
    spec = load_robot_spec(robot_yaml)

    obs_spec = [
        ObsTermSpec("base_ang_vel", 3, scale=0.25, clip=5.0),
        ObsTermSpec("projected_gravity", 3),
        ObsTermSpec("command_vel", 3),
        ObsTermSpec("joint_pos_rel", 8),
        ObsTermSpec("joint_vel", 8, scale=0.05),
        ObsTermSpec("last_action", 8),
    ]

    rewards = [TrackLinVel(1.5), Upright(0.5), ActionRate(-0.01), Energy(-0.001), AliveReward(0.2)]
    terminations = [FellOver(0.12), NanState(), OutOfBounds(10.0)]

    # 2 Paralel ortam
    num_envs = 2
    backends = []
    for _ in range(num_envs):
        b = CpuReferenceBackend()
        b.init_robot(spec, xml_path=model_xml)
        backends.append(b)

    env = SpiderVectorEnv(
        robot_spec=spec,
        obs_spec=obs_spec,
        reward_terms=rewards,
        termination_terms=terminations,
        backends=backends,
        action_scale=0.5,
        action_delay_steps=1,
    )

    obs = env.reset(seed=123)
    assert obs.shape == (num_envs, 33)
    assert obs.dtype == np.float32

    # 10 Adım koştur
    for _ in range(10):
        actions = np.random.uniform(-1.0, 1.0, size=(num_envs, 8)).astype(np.float32)
        next_obs, rew, done, infos = env.step(actions)

        assert next_obs.shape == (num_envs, 33)
        assert rew.shape == (num_envs,)
        assert done.shape == (num_envs,)
        assert len(infos) == num_envs


def test_gait_phase_frequency_from_obs_spec():
    robot_yaml = WORKSPACE_ROOT / "robots" / "quadruped_8dof" / "robot.yaml"
    spec = load_robot_spec(robot_yaml)
    ctx = make_dummy_context(spec, cmd_vel=(0.0, 0.0, 0.8))
    ctx.state.time = 0.25

    obs_default = build_observation_vector([ObsTermSpec("gait_phase", 2)], ctx)
    obs_185 = build_observation_vector(
        [ObsTermSpec("gait_phase", 2, real_sensor={"type": "software_clock", "frequency_hz": 1.85})],
        ctx,
    )
    assert math.isclose(obs_default[0], math.sin(2.0 * math.pi * 1.5 * 0.25), rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(obs_default[1], math.cos(2.0 * math.pi * 1.5 * 0.25), rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(obs_185[0], math.sin(2.0 * math.pi * 1.85 * 0.25), rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(obs_185[1], math.cos(2.0 * math.pi * 1.85 * 0.25), rel_tol=1e-6, abs_tol=1e-6)

    ctx_idle = make_dummy_context(spec, cmd_vel=(0.0, 0.0, 0.0))
    ctx_idle.state.time = 0.25
    obs_idle = build_observation_vector(
        [ObsTermSpec("gait_phase", 2, real_sensor={"type": "software_clock", "frequency_hz": 1.85})],
        ctx_idle,
    )
    assert obs_idle == [0.0, 1.0]

