"""
Spider Robot PPO Eğitim CLI Uygulaması
configs/experiments/<name>.yaml dosyasını okur, ortamı kurar ve PPO eğitimi başlatır.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import sys
import time

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import yaml
import torch

from packages.core.types import ObsTermSpec, RobotSpec
from packages.core.validator import load_robot_spec
from packages.backends.cpu_reference import CpuReferenceBackend
from packages.envs.rewards import TrackLinVel, Upright, ActionRate, Energy, AliveReward
from packages.envs.terminations import FellOver, NanState, OutOfBounds
from packages.envs.vector_env import SpiderVectorEnv
from packages.algos.ppo import PPOTrainer

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent


def parse_args():
    parser = argparse.ArgumentParser(description="Spider Robot PPO Trainer CLI")
    parser.add_argument("--config", type=str, default="configs/experiments/flat_walk_v1.yaml", help="Deney YAML yolu")
    parser.add_argument("--num-envs", type=int, default=4, help="Paralel ortam sayısı")
    parser.add_argument("--iterations", type=int, default=10, help="Eğitim iterasyon sayısı")
    parser.add_argument("--num-steps", type=int, default=128, help="Rollout adım sayısı")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Hesaplama cihazı (cuda/cpu)")
    parser.add_argument("--output-dir", type=str, default="artifacts/runs", help="Çıktı klasörü")
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = WORKSPACE_ROOT / args.config
    print(f"\n==========================================")
    print(f"  [SPIDER LAB] SPIDER ROBOT RL TRAINER (v2)")
    print(f"==========================================")
    print(f"Deney Konfigürasyonu: {config_path.name}")
    print(f"Hesaplama Cihazı:     {args.device.upper()}")
    print(f"Paralel Ortam Sayısı: {args.num_envs}")
    print(f"İterasyon Sayısı:     {args.iterations} (Rollout: {args.num_steps} adim)")

    with config_path.open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)

    robot_name = exp_cfg.get("robot", "quadruped_8dof")
    robot_dir = WORKSPACE_ROOT / "robots" / robot_name
    robot_yaml = robot_dir / "robot.yaml"
    model_xml = robot_dir / "model.xml"

    robot_spec: RobotSpec = load_robot_spec(robot_yaml)

    # Gözlem spesifikasyonu (Sözleşmeye uygun 33 boyut)
    obs_spec = [
        ObsTermSpec("base_ang_vel", 3, scale=0.25, clip=5.0),
        ObsTermSpec("projected_gravity", 3),
        ObsTermSpec("command_vel", 3),
        ObsTermSpec("joint_pos_rel", 8),
        ObsTermSpec("joint_vel", 8, scale=0.05),
        ObsTermSpec("last_action", 8),
    ]

    # Ödül terimleri
    rewards = [
        TrackLinVel(weight=exp_cfg["rewards"].get("track_lin_vel", {}).get("weight", 1.5)),
        Upright(weight=exp_cfg["rewards"].get("upright", {}).get("weight", 0.5)),
        ActionRate(weight=exp_cfg["rewards"].get("action_rate", {}).get("weight", -0.01)),
        Energy(weight=exp_cfg["rewards"].get("energy", {}).get("weight", -0.001)),
        AliveReward(weight=0.2),
    ]

    # Sonlandırma terimleri
    terminations = [
        FellOver(min_z=0.12),
        NanState(),
        OutOfBounds(max_dist=10.0),
    ]

    # Paralel fizik backend havuzu
    backends = []
    print(f"\nFizik motorları ilklendiriliyor ({args.num_envs} adet MuJoCo ortamı)...")
    for i in range(args.num_envs):
        b = CpuReferenceBackend()
        b.init_robot(robot_spec, xml_path=model_xml)
        backends.append(b)

    # Vektörize ortam
    env = SpiderVectorEnv(
        robot_spec=robot_spec,
        obs_spec=obs_spec,
        reward_terms=rewards,
        termination_terms=terminations,
        backends=backends,
        action_scale=0.5,
        action_delay_steps=1,
    )

    trainer = PPOTrainer(
        env=env,
        hidden_units=64,
        lr=3e-4,
        num_steps=args.num_steps,
        minibatch_size=64,
        update_epochs=4,
        device=args.device,
    )

    print("\nEğitim Başlıyor...")
    start_time = time.time()

    for it in range(1, args.iterations + 1):
        it_start = time.time()
        metrics = trainer.train_iteration()
        it_duration = time.time() - it_start
        fps = int((args.num_steps * args.num_envs) / it_duration)

        print(
            f"İterasyon [{it:03d}/{args.iterations:03d}] | "
            f"FPS: {fps:4d} | "
            f"Policy Loss: {metrics['policy_loss']:.4f} | "
            f"Value Loss: {metrics['value_loss']:.4f} | "
            f"Entropy: {metrics['entropy']:.4f} | "
            f"Avg Return: {metrics['mean_episode_return']:.2f}"
        )

    total_time = time.time() - start_time
    print(f"\nEğitim Tamamlandı! Toplam Süre: {total_time:.2f} s")

    # Çıktıları kaydet
    out_dir = WORKSPACE_ROOT / args.output_dir / exp_cfg.get("experiment", "default")
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_file = out_dir / "checkpoint.pt"
    trainer.save_checkpoint(ckpt_file)
    print(f"Checkpoint kaydedildi: {ckpt_file}")

    artifact_file = out_dir / "policy.json"
    trainer.export_web_artifact(robot_yaml, artifact_file)
    print(f"Web Politika Artifact kaydedildi: {artifact_file}")
    print("==========================================\n")


if __name__ == "__main__":
    main()
