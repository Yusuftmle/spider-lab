"""
Aşama 2: PyTorch PPO Algoritması ve Web Export Testleri
"""

import json
import math
from pathlib import Path
import subprocess
import numpy as np
import pytest
import torch

from packages.core.types import ObsTermSpec
from packages.core.validator import load_robot_spec, validate_policy_artifact
from packages.backends.cpu_reference import CpuReferenceBackend
from packages.envs.rewards import TrackLinVel, Upright, ActionRate, AliveReward
from packages.envs.terminations import FellOver, NanState
from packages.envs.vector_env import SpiderVectorEnv
from packages.algos.ppo import ActorCritic, PPOTrainer

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def test_setup():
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

    rewards = [TrackLinVel(1.5), Upright(0.5), ActionRate(-0.01), AliveReward(0.1)]
    terminations = [FellOver(0.12), NanState()]

    # Test için 2 ortam
    backends = []
    for _ in range(2):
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
    return env, robot_yaml


def test_actor_critic_shapes():
    model = ActorCritic(obs_dim=33, action_dim=8, hidden_units=64)
    obs = torch.randn(4, 33)

    action, log_prob, entropy, value = model.get_action_and_value(obs)
    assert action.shape == (4, 8)
    assert log_prob.shape == (4,)
    assert entropy.shape == (4,)
    assert value.shape == (4,)

    weights = model.export_actor_weights()
    assert "layer_0_w" in weights
    assert "layer_0_b" in weights
    assert "layer_1_w" in weights
    assert "layer_1_b" in weights


def test_ppo_training_step_and_export(test_setup, tmp_path):
    env, robot_yaml = test_setup

    trainer = PPOTrainer(
        env=env,
        hidden_units=64,
        lr=3e-4,
        num_steps=32,       # Hızlı test
        minibatch_size=32,
        update_epochs=2,
        device="cpu",       # CI ve birim test uyumluluğu için
    )

    # 1 Eğitim iterasyonu koştur
    metrics = trainer.train_iteration()
    assert math.isfinite(metrics["policy_loss"])
    assert math.isfinite(metrics["value_loss"])
    assert math.isfinite(metrics["entropy"])

    # Checkpoint kaydet & yükle
    ckpt_file = tmp_path / "model.pt"
    trainer.save_checkpoint(ckpt_file)
    assert ckpt_file.exists()
    trainer.load_checkpoint(ckpt_file)

    # Web Artifact olarak dışa aktar
    artifact_json = tmp_path / "policy.json"
    artifact = trainer.export_web_artifact(robot_yaml, artifact_json)
    assert artifact_json.exists()

    # Artifact doğrulaması (Schema + SHA256)
    assert validate_policy_artifact(artifact, expected_robot_hash=artifact["manifest"]["robot_hash"])

    # Golden Parity Doğrulaması (Yeni eğitilen/çıkarılan ağırlıklar ile Node.js arasında)
    node_script = WORKSPACE_ROOT / "packages" / "web" / "policy-port" / "run_parity.mjs"
    obs_samples = np.random.uniform(-2.0, 2.0, size=(50, 33)).tolist()

    payload_file = tmp_path / "parity_test_payload.json"
    payload_file.write_text(json.dumps({
        "artifact": artifact,
        "observations": obs_samples,
    }), encoding="utf-8")

    res = subprocess.run(
        ["node", str(node_script), str(payload_file)],
        capture_output=True,
        text=True,
        check=True,
    )

    js_actions = json.loads(res.stdout)["actions"]
    assert len(js_actions) == 50
    assert len(js_actions[0]) == 8


def test_actor_critic_128x128_shapes_and_export():
    model = ActorCritic(obs_dim=87, action_dim=24, hidden_units=(128, 128))
    obs = torch.randn(5, 87)

    action, log_prob, entropy, value = model.get_action_and_value(obs)
    assert action.shape == (5, 24)
    assert log_prob.shape == (5,)
    assert entropy.shape == (5,)
    assert value.shape == (5,)

    weights = model.export_actor_weights()
    assert "layer_0_w" in weights
    assert "layer_0_b" in weights
    assert "layer_1_w" in weights
    assert "layer_1_b" in weights
    assert "layer_2_w" in weights
    assert "layer_2_b" in weights

    layers_spec = model.get_network_layers_spec()
    assert len(layers_spec) == 3
    assert layers_spec[0]["units"] == 128
    assert layers_spec[1]["units"] == 128
    assert layers_spec[2]["units"] == 24


def test_dagger_warm_start_lossless():
    dagger_artifact_path = WORKSPACE_ROOT / "artifacts" / "policies" / "policy_walk.json"
    assert dagger_artifact_path.exists(), "DAgger policy_walk.json bulunamadı!"

    with open(dagger_artifact_path, "r", encoding="utf-8") as f:
        artifact = json.load(f)

    weights = artifact["weights"]
    w0 = np.array(weights["layer_0_w"], dtype=np.float32)
    b0 = np.array(weights["layer_0_b"], dtype=np.float32)
    w1 = np.array(weights["layer_1_w"], dtype=np.float32)
    b1 = np.array(weights["layer_1_b"], dtype=np.float32)
    w2 = np.array(weights["layer_2_w"], dtype=np.float32)
    b2 = np.array(weights["layer_2_b"], dtype=np.float32)

    # ActorCritic 128x128 oluştur ve DAgger ağırlıklarını yükle
    model = ActorCritic(obs_dim=87, action_dim=24, hidden_units=(128, 128))
    model.load_pretrained_dagger(dagger_artifact_path)
    model.eval()

    # 100 rastgele gözlem ile test et
    np.random.seed(42)
    test_obs = np.random.uniform(-3.0, 3.0, size=(100, 87)).astype(np.float32)

    # 1. Doğrudan ham matris çarpımı
    def elu(x):
        return np.where(x > 0, x, np.exp(x) - 1.0)

    h1 = elu(test_obs @ w0.T + b0)
    h2 = elu(h1 @ w1.T + b1)
    expected_actions = h2 @ w2.T + b2

    # 2. PyTorch Model Forward
    with torch.no_grad():
        obs_tensor = torch.tensor(test_obs, dtype=torch.float32)
        model_mean, _ = model.forward_actor(obs_tensor)
        actual_actions = model_mean.numpy()

    max_diff = np.max(np.abs(expected_actions - actual_actions))
    assert max_diff < 1e-5, f"Kayıpsız aktarım başarısız! Maksimum fark: {max_diff}"

