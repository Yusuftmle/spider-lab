"""
Spider Robot PPO Eğitim CLI Uygulaması (Aşama 2.5)
- Çoklu ortam (16 paralel MuJoCo ortamı)
- CUDA GPU hızlandırmalı PyTorch PPO
- Canlı metrikler ve otomatik eğitim eğrisi grafiği (training_curve.png)
- Eğitim sonu otomatik MuJoCo 3D video ve GIF render
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import matplotlib
matplotlib.use("Agg")  # Headless backend
import matplotlib.pyplot as plt
import numpy as np
import yaml
import torch

from packages.core.types import ObsTermSpec, RobotSpec
from packages.core.validator import load_robot_spec
from packages.backends.cpu_reference import CpuReferenceBackend
from packages.envs.rewards import TrackLinVel, Upright, ActionRate, Energy, AliveReward
from packages.envs.terminations import FellOver, NanState, OutOfBounds
from packages.envs.vector_env import SpiderVectorEnv
from packages.algos.ppo import PPOTrainer
from apps.eval_render import render_policy_video


def parse_args():
    parser = argparse.ArgumentParser(description="Spider Robot PPO Trainer CLI")
    parser.add_argument("--config", type=str, default="configs/experiments/flat_walk_v1.yaml", help="Deney YAML yolu")
    parser.add_argument("--num-envs", type=int, default=16, help="Paralel ortam sayısı (12 çekirdek için 16 ideal)")
    parser.add_argument("--iterations", type=int, default=100, help="Eğitim iterasyon sayısı")
    parser.add_argument("--num-steps", type=int, default=256, help="Rollout adım sayısı")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Hesaplama cihazı (cuda/cpu)")
    parser.add_argument("--ent-coef", type=float, default=0.0, help="PPO Entropi katsayisi (Surekli kontrolde 0.0)")
    parser.add_argument("--output-dir", type=str, default="artifacts/runs", help="Çıktı klasörü")
    parser.add_argument("--render-video", action="store_true", default=True, help="Eğitim sonu video render et")
    return parser.parse_args()


def plot_training_curves(history: dict, output_path: Path):
    """Eğitim metriklerini görselleştirip PNG grafiği olarak kaydeder."""
    iters = history["iteration"]
    if not iters:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Spider Robot PPO Training Curves (Aşama 2.5)", fontsize=16, fontweight="bold")

    # 1. Episode Return
    ax_ret = axes[0, 0]
    returns = history["return"]
    ax_ret.plot(iters, returns, label="Avg Return", color="#2563eb", alpha=0.5)
    # Hareketli ortalama (10 iterasyon)
    if len(returns) >= 5:
        window = min(10, len(returns))
        ma = np.convolve(returns, np.ones(window)/window, mode='valid')
        ax_ret.plot(iters[window-1:], ma, label=f"MA ({window})", color="#1d4ed8", linewidth=2.5)
    ax_ret.set_title("Ortalama Bölüm Getirisi (Episode Return)")
    ax_ret.set_xlabel("İterasyon")
    ax_ret.set_ylabel("Skor")
    ax_ret.grid(True, linestyle="--", alpha=0.6)
    ax_ret.legend()

    # 2. Episode Length / Hayatta Kalma
    ax_len = axes[0, 1]
    lengths = history["ep_len"]
    ax_len.plot(iters, lengths, color="#16a34a", linewidth=2)
    ax_len.set_title("Ortalama Hayatta Kalma Süresi (Adım)")
    ax_len.set_xlabel("İterasyon")
    ax_len.set_ylabel("Adım Sayısı")
    ax_len.grid(True, linestyle="--", alpha=0.6)

    # 3. Kayıplar (Policy & Value Loss)
    ax_loss = axes[1, 0]
    ax_loss.plot(iters, history["policy_loss"], label="Policy Loss", color="#ea580c")
    ax_loss.plot(iters, history["value_loss"], label="Value Loss", color="#9333ea")
    ax_loss.set_title("Kayıp Fonksiyonları (Losses)")
    ax_loss.set_xlabel("İterasyon")
    ax_loss.set_ylabel("Kayıp")
    ax_loss.set_yscale("log")
    ax_loss.grid(True, linestyle="--", alpha=0.6)
    ax_loss.legend()

    # 4. Entropi ve FPS
    ax_ent = axes[1, 1]
    color_ent = "#0d9488"
    ax_ent.set_xlabel("İterasyon")
    ax_ent.set_ylabel("Politika Entropisi", color=color_ent)
    ax_ent.plot(iters, history["entropy"], color=color_ent, linewidth=2)
    ax_ent.tick_params(axis="y", labelcolor=color_ent)
    ax_ent.grid(True, linestyle="--", alpha=0.6)

    ax_fps = ax_ent.twinx()
    color_fps = "#e11d48"
    ax_fps.set_ylabel("Eğitim Hızı (FPS)", color=color_fps)
    ax_fps.plot(iters, history["fps"], color=color_fps, linestyle=":", alpha=0.7)
    ax_fps.tick_params(axis="y", labelcolor=color_fps)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Eğitim eğrileri grafiği kaydedildi: {output_path}")


def main():
    args = parse_args()
    config_path = WORKSPACE_ROOT / args.config
    print(f"\n==========================================")
    print(f"  [SPIDER LAB] SPIDER ROBOT RL TRAINER (v2.5)")
    print(f"==========================================")
    print(f"Deney Konfigürasyonu: {config_path.name}")
    print(f"Hesaplama Cihazı:     {args.device.upper()} (GPU)")
    print(f"Paralel Ortam Sayısı: {args.num_envs} MuJoCo Env")
    print(f"İterasyon Sayısı:     {args.iterations} (Rollout: {args.num_steps} adim)")
    total_steps_target = args.iterations * args.num_steps * args.num_envs
    print(f"Toplam Hedef Adım:    {total_steps_target:,} simülasyon adımı")

    with config_path.open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)

    robot_name = exp_cfg.get("robot", "quadruped_8dof")
    robot_dir = WORKSPACE_ROOT / "robots" / robot_name
    robot_yaml = robot_dir / "robot.yaml"
    model_xml = robot_dir / "model.xml"

    robot_spec: RobotSpec = load_robot_spec(robot_yaml)

    # Gözlem spesifikasyonu (Sözleşmeye uygun 35 boyut)
    obs_spec = [
        ObsTermSpec("base_ang_vel", 3, scale=0.25, clip=5.0),
        ObsTermSpec("projected_gravity", 3),
        ObsTermSpec("command_vel", 3),
        ObsTermSpec("joint_pos_rel", 8),
        ObsTermSpec("joint_vel", 8, scale=0.05),
        ObsTermSpec("last_action", 8),
        ObsTermSpec("gait_phase", 2, real_sensor={"type": "software_clock", "frequency_hz": 1.5}),
    ]

    # Ödül terimleri
    track_cfg = exp_cfg.get("rewards", {}).get("track_lin_vel", {})
    rewards = [
        TrackLinVel(
            weight=track_cfg.get("weight", 2.0),
            sigma=track_cfg.get("sigma", 0.25),
            linear_weight=track_cfg.get("linear_weight", 2.0),
        ),
        Upright(weight=exp_cfg.get("rewards", {}).get("upright", {}).get("weight", 0.25)),
        AliveReward(weight=exp_cfg.get("rewards", {}).get("alive", {}).get("weight", 0.05)),
        ActionRate(weight=exp_cfg.get("rewards", {}).get("action_rate", {}).get("weight", -0.01)),
        Energy(weight=exp_cfg.get("rewards", {}).get("energy", {}).get("weight", -0.001)),
    ]

    # Sonlandırma terimleri (min_z = 0.12m)
    terminations = [
        FellOver(min_z=0.12),
        NanState(),
        OutOfBounds(max_dist=15.0),
    ]

    # 16 Paralel fizik backend havuzu
    print(f"\nFizik motorları ilklendiriliyor ({args.num_envs} paralel MuJoCo ortamı)...")
    backends = []
    for _ in range(args.num_envs):
        b = CpuReferenceBackend()
        b.init_robot(robot_spec, xml_path=model_xml)
        backends.append(b)

    # Vektörize ortam
    term_penalty = float(exp_cfg.get("termination_penalty", 10.0))
    env = SpiderVectorEnv(
        robot_spec=robot_spec,
        obs_spec=obs_spec,
        reward_terms=rewards,
        termination_terms=terminations,
        backends=backends,
        action_scale=0.5,
        action_delay_steps=1,
        termination_penalty=term_penalty,
    )

    trainer = PPOTrainer(
        env=env,
        hidden_units=64,
        lr=3e-4,
        num_steps=args.num_steps,
        minibatch_size=64,
        update_epochs=4,
        ent_coef=args.ent_coef,
        device=args.device,
    )

    print("\nEğitim Başlıyor...")
    start_time = time.time()

    history = {
        "iteration": [],
        "return": [],
        "ep_len": [],
        "policy_loss": [],
        "value_loss": [],
        "entropy": [],
        "fps": [],
    }

    recent_returns = []
    best_return = -float("inf")

    for it in range(1, args.iterations + 1):
        it_start = time.time()
        metrics = trainer.train_iteration()
        it_duration = time.time() - it_start
        fps = int((args.num_steps * args.num_envs) / max(1e-4, it_duration))

        avg_ret = metrics["mean_episode_return"]
        if metrics["episodes_completed"] > 0:
            recent_returns.append(avg_ret)
        running_ret = np.mean(recent_returns[-20:]) if recent_returns else 0.0

        history["iteration"].append(it)
        history["return"].append(running_ret)
        history["ep_len"].append(metrics.get("mean_episode_len", 0.0))
        history["policy_loss"].append(metrics["policy_loss"])
        history["value_loss"].append(metrics["value_loss"])
        history["entropy"].append(metrics["entropy"])
        history["fps"].append(fps)

        if it % 5 == 0 or it == 1 or it == args.iterations:
            print(
                f"İterasyon [{it:03d}/{args.iterations:03d}] | "
                f"FPS: {fps:4d} | "
                f"Policy Loss: {metrics['policy_loss']:+.4f} | "
                f"Value Loss: {metrics['value_loss']:6.2f} | "
                f"Entropy: {metrics['entropy']:.3f} | "
                f"Avg Return: {running_ret:6.2f}"
            )

    total_time = time.time() - start_time
    print(f"\nEğitim Tamamlandı! Toplam Süre: {total_time:.2f} s ({total_steps_target/total_time:.0f} Ort. FPS)")

    # Çıktı yolları
    exp_name = exp_cfg.get("experiment", "flat_walk_v1")
    out_dir = WORKSPACE_ROOT / args.output_dir / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Checkpoint
    ckpt_file = out_dir / "checkpoint.pt"
    trainer.save_checkpoint(ckpt_file)
    print(f"Checkpoint kaydedildi: {ckpt_file}")

    # 2. Web Politika Artifact (JSON)
    artifact_file = out_dir / "policy.json"
    trainer.export_web_artifact(robot_yaml, artifact_file)
    print(f"Web Politika Artifact kaydedildi: {artifact_file}")

    # 3. Eğitim Grafiği
    plot_file = out_dir / "training_curves.png"
    plot_training_curves(history, plot_file)

    # 4. Otomatik Video & GIF Render
    if args.render_video:
        video_mp4 = WORKSPACE_ROOT / "artifacts" / "videos" / f"{exp_name}_walk.mp4"
        video_gif = WORKSPACE_ROOT / "artifacts" / "videos" / f"{exp_name}_walk.gif"
        print(f"\nRobot yürüyüşü 3D render ediliyor...")
        render_policy_video(artifact_file, video_mp4, duration_s=6.0, cmd_x=0.5)
        render_policy_video(artifact_file, video_gif, duration_s=4.0, cmd_x=0.5)

    # 5. Kinematik ve Ayak Temas Analizi (Diagnostic)
    print("\nKinematik ve Ayak Temas Analizi (6.0s / 300 adim)...")
    from packages.export.python_mlp import PythonMlpRunner
    from packages.envs.observations.builder import build_observation_vector
    from packages.core.types import StepContext, Command

    eval_art = json.loads(artifact_file.read_text(encoding="utf-8"))
    eval_runner = PythonMlpRunner(eval_art)
    eval_backend = CpuReferenceBackend(str(model_xml))
    eval_backend.init_robot(robot_spec, xml_path=model_xml)
    eval_st = eval_backend.reset(seed=42)

    eval_cmd = Command(lin_vel_x=0.5, lin_vel_y=0.0, ang_vel_yaw=0.0)
    x_pos, z_pos, vx_list, contacts_list = [], [], [], []
    eval_prev_act = None

    for _ in range(300):
        ctx = StepContext(eval_st, None, eval_cmd, eval_prev_act if eval_prev_act is not None else np.zeros(8), eval_prev_act, robot_spec, 0.02)
        r_obs = build_observation_vector(obs_spec, ctx)
        act, _ = eval_runner.forward(r_obs)
        pd = np.array(robot_spec.default_pose) + np.array(act) * 0.5
        eval_st = eval_backend.step(pd)
        eval_prev_act = np.array(act)
        x_pos.append(eval_st.base_pos[0])
        z_pos.append(eval_st.base_pos[2])
        vx_list.append(eval_st.base_lin_vel[0])
        contacts_list.append(eval_st.feet_contact)

    duty_cycles = [round(float(c), 3) for c in np.mean(np.array(contacts_list), axis=0)]
    print(f"Toplam X Mesafesi:        {x_pos[-1] - x_pos[0]:.3f} m (6 saniyede)")
    print(f"Ortalama Ileri Hiz (Vx):  {np.mean(vx_list):.3f} m/s (Hedef: 0.500 m/s)")
    print(f"Gövde Yuksekligi:         {np.mean(z_pos):.3f} m (Min: {min(z_pos):.3f}m, Max: {max(z_pos):.3f}m)")
    print(f"Ayak Temas Oranlari (FL, FR, RL, RR): {duty_cycles}")

    print("==========================================\n")


if __name__ == "__main__":
    main()
