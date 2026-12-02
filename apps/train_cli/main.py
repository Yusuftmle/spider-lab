"""
Spider Robot PPO Eğitim CLI Uygulaması (Aşama 2.6 - Üretim Koşusu)
- 14 paralel MuJoCo ortamı (CPU çekirdeklerini rahatlatır)
- CUDA GPU hızlandırmalı PyTorch PPO
- Ödül / Değer ölçeklemesi (Value Loss istikrarı)
- Her 250k adımda deterministik değerlendirme (Mean action, Vx, mesafe, ayak temasları)
- Her 1M adımda periyodik checkpoint ve deterministik video kaydı
- Otomatik eğitim eğrisi grafiği (|Policy Loss|, Value Loss, Entropi, Action Std, FPS)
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
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
import torch

from packages.core.types import ObsTermSpec, RobotSpec, StepContext, Command
from packages.core.validator import load_robot_spec
from packages.backends.cpu_reference import CpuReferenceBackend
from packages.envs.rewards import TrackLinVel, Upright, ActionRate, Energy, AliveReward, FeetAirTime, GaitContactReward
from packages.envs.terminations import FellOver, NanState, OutOfBounds
from packages.envs.vector_env import SpiderVectorEnv
from packages.algos.ppo import PPOTrainer
from packages.envs.observations.builder import build_observation_vector
from apps.eval_render import render_policy_video


def parse_args():
    parser = argparse.ArgumentParser(description="Spider Robot PPO Production Trainer")
    parser.add_argument("--config", type=str, default="configs/experiments/flat_walk_v1.yaml", help="Deney YAML yolu")
    parser.add_argument("--num-envs", type=int, default=14, help="Paralel ortam sayısı (Geliştirme için 14 ideal)")
    parser.add_argument("--total-steps", type=int, default=10_000_000, help="Toplam hedef adım sayısı")
    parser.add_argument("--num-steps", type=int, default=256, help="Rollout adım sayısı")
    parser.add_argument("--ent-coef", type=float, default=0.0, help="PPO Entropi katsayisi")
    parser.add_argument("--reward-scale", type=float, default=1.0, help="Ödül ölçekleme katsayısı")
    parser.add_argument("--normalize-rewards", action="store_true", default=True, help="CleanRL stili running return bazlı ödül normalizasyonu (Value loss stabilizasyonu)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Hesaplama cihazı (cuda/cpu)")
    parser.add_argument("--output-dir", type=str, default="artifacts/runs", help="Çıktı klasörü")
    parser.add_argument("--eval-interval-steps", type=int, default=250_000, help="Deterministik eval aralığı (adım)")
    parser.add_argument("--save-interval-steps", type=int, default=1_000_000, help="Checkpoint/video aralığı (adım)")
    return parser.parse_args()


def evaluate_policy_deterministic(model, normalizer, robot_spec, model_xml, obs_spec, duration_s=6.0):
    """Saf deterministik modda (ortalama eylemlerle) robotun gerçek ilerlemesini ölçer."""
    eval_backend = CpuReferenceBackend(str(model_xml))
    eval_backend.init_robot(robot_spec, xml_path=model_xml)
    st = eval_backend.reset(seed=42)

    cmd = Command(lin_vel_x=0.45, lin_vel_y=0.0, ang_vel_yaw=0.0)
    steps = int(duration_s * robot_spec.control.policy_hz)

    x_list, vx_list, contacts_list = [], [], []
    prev_act = None

    mean_norm = normalizer.mean
    var_norm = normalizer.var

    for _ in range(steps):
        ctx = StepContext(st, None, cmd, prev_act if prev_act is not None else np.zeros(robot_spec.num_dof), prev_act, robot_spec, 0.02)
        r_obs = build_observation_vector(obs_spec, ctx)
        n_obs = np.clip((np.array(r_obs) - mean_norm) / np.sqrt(var_norm + 1e-8), -5.0, 5.0)

        with torch.no_grad():
            obs_t = torch.tensor(n_obs, dtype=torch.float32, device=next(model.parameters()).device).unsqueeze(0)
            mean_act, _ = model.forward_actor(obs_t)
            act = mean_act.squeeze(0).cpu().numpy()

        pd = np.array(robot_spec.default_pose) + act * 0.5
        st = eval_backend.step(pd)
        prev_act = act

        x_list.append(st.base_pos[0])
        vx_list.append(st.base_lin_vel[0])
        contacts_list.append(st.feet_contact)

    total_dist = x_list[-1] - x_list[0]
    avg_vx = float(np.mean(vx_list))
    duty_cycles = [round(float(c), 3) for c in np.mean(np.array(contacts_list), axis=0)]

    return total_dist, avg_vx, duty_cycles


def plot_training_curves(history: dict, eval_history: dict, output_path: Path):
    """Eğitim ve deterministik değerlendirme metriklerini kaydeder."""
    iters = history["iteration"]
    if not iters:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Spider Robot PPO Production Training Curves", fontsize=16, fontweight="bold")

    # 1. Episode Return & Deterministik Hız
    ax_ret = axes[0, 0]
    ax_ret.plot(iters, history["return"], label="Training Return", color="#2563eb", alpha=0.4)
    if len(history["return"]) >= 5:
        window = min(10, len(history["return"]))
        ma = np.convolve(history["return"], np.ones(window)/window, mode='valid')
        ax_ret.plot(iters[window-1:], ma, label=f"Return MA({window})", color="#1d4ed8", linewidth=2.0)
    ax_ret.set_title("Bölüm Getirisi & Deterministik Hız")
    ax_ret.set_xlabel("İterasyon")
    ax_ret.set_ylabel("Skor", color="#1d4ed8")
    ax_ret.grid(True, linestyle="--", alpha=0.5)

    if eval_history["iteration"]:
        ax_ev = ax_ret.twinx()
        ax_ev.plot(eval_history["iteration"], eval_history["vx"], label="Eval Vx (m/s)", color="#16a34a", marker="o", linewidth=2.5)
        ax_ev.set_ylabel("Deterministik İleri Hız (m/s)", color="#16a34a")
        ax_ev.tick_params(axis="y", labelcolor="#16a34a")

    # 2. Episode Length / Hayatta Kalma
    ax_len = axes[0, 1]
    ax_len.plot(iters, history["ep_len"], color="#16a34a", linewidth=2)
    ax_len.set_title("Hayatta Kalma Süresi (Adım)")
    ax_len.set_xlabel("İterasyon")
    ax_len.set_ylabel("Adım Sayısı")
    ax_len.grid(True, linestyle="--", alpha=0.5)

    # 3. Kayıplar (|Policy Loss| ve Value Loss)
    ax_loss = axes[1, 0]
    ax_loss.plot(iters, np.abs(history["policy_loss"]), label="|Policy Loss|", color="#ea580c")
    ax_loss.plot(iters, history["value_loss"], label="Value Loss", color="#9333ea")
    ax_loss.set_title("Kayıp Fonksiyonları (|Policy| & Value Loss)")
    ax_loss.set_xlabel("İterasyon")
    ax_loss.set_ylabel("Kayıp (Log)")
    ax_loss.set_yscale("log")
    ax_loss.grid(True, linestyle="--", alpha=0.5)
    ax_loss.legend()

    # 4. Entropi ve Aksiyon Std
    ax_ent = axes[1, 1]
    ax_ent.plot(iters, history["entropy"], color="#0d9488", label="Entropi", linewidth=2)
    ax_ent.set_xlabel("İterasyon")
    ax_ent.set_ylabel("Entropi", color="#0d9488")
    ax_ent.tick_params(axis="y", labelcolor="#0d9488")
    ax_ent.grid(True, linestyle="--", alpha=0.5)

    ax_std = ax_ent.twinx()
    ax_std.plot(iters, history["action_std"], color="#f59e0b", linestyle="--", label="Action Std", linewidth=2)
    ax_std.set_ylabel("Aksiyon Std (Gürültü Genliği)", color="#f59e0b")
    ax_std.tick_params(axis="y", labelcolor="#f59e0b")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    args = parse_args()
    config_path = WORKSPACE_ROOT / args.config

    with config_path.open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)

    # Adım ve iterasyon hesabı
    steps_per_iter = args.num_envs * args.num_steps
    total_iterations = int(np.ceil(args.total_steps / steps_per_iter))

    print(f"\n==========================================")
    print(f"  [SPIDER LAB] 10M PRODUCTION RL TRAINER")
    print(f"==========================================")
    print(f"Deney:                {config_path.name}")
    print(f"Hesaplama Cihazı:     {args.device.upper()} (GPU)")
    print(f"Paralel Ortam:        {args.num_envs} MuJoCo Env (CPU)")
    print(f"Toplam Hedef Adım:    {args.total_steps:,} ({total_iterations} iterasyon)")
    print(f"Ödül Ölçekleme:       {args.reward_scale}")
    print(f"Eval Aralığı:         Her {args.eval_interval_steps:,} adımda (Deterministik)")
    print(f"Checkpoint Aralığı:   Her {args.save_interval_steps:,} adımda")

    robot_name = exp_cfg.get("robot", "quadruped_8dof")
    robot_dir = WORKSPACE_ROOT / "robots" / robot_name
    robot_yaml = robot_dir / "robot.yaml"
    model_xml = robot_dir / "model.xml"

    robot_spec: RobotSpec = load_robot_spec(robot_yaml)

    num_dof = robot_spec.num_dof
    obs_spec = [
        ObsTermSpec("base_ang_vel", 3, scale=0.25, clip=5.0),
        ObsTermSpec("projected_gravity", 3),
        ObsTermSpec("command_vel", 3),
        ObsTermSpec("command_pose", 4),
        ObsTermSpec("joint_pos_rel", num_dof),
        ObsTermSpec("joint_vel", num_dof, scale=0.05),
        ObsTermSpec("last_action", num_dof),
        ObsTermSpec("gait_phase", 2, real_sensor={"type": "software_clock", "frequency_hz": 1.5}),
    ]

    # Ödül Terimleri
    track_cfg = exp_cfg.get("rewards", {}).get("track_lin_vel", {})
    air_cfg = exp_cfg.get("rewards", {}).get("feet_air_time", {})
    gait_cfg = exp_cfg.get("rewards", {}).get("gait_contact", {})

    rewards = [
        TrackLinVel(
            weight=track_cfg.get("weight", 2.0),
            sigma=track_cfg.get("sigma", 0.25),
            linear_weight=track_cfg.get("linear_weight", 2.0),
        ),
        Upright(weight=exp_cfg.get("rewards", {}).get("upright", {}).get("weight", 0.25)),
        AliveReward(weight=exp_cfg.get("rewards", {}).get("alive", {}).get("weight", 0.05)),
        FeetAirTime(
            weight=air_cfg.get("weight", 0.5),
            min_air_time_s=air_cfg.get("min_air_time_s", 0.10),
        ),
        GaitContactReward(
            weight=gait_cfg.get("weight", 1.5),
            frequency_hz=gait_cfg.get("frequency_hz", 1.5),
        ),
        ActionRate(weight=exp_cfg.get("rewards", {}).get("action_rate", {}).get("weight", -0.01)),
        Energy(weight=exp_cfg.get("rewards", {}).get("energy", {}).get("weight", -0.001)),
    ]

    min_fell_over_z = 0.07 if robot_name == "octopod_8leg" else 0.12
    terminations = [
        FellOver(min_z=min_fell_over_z),
        NanState(),
        OutOfBounds(max_dist=20.0),
    ]

    backends = []
    print(f"\n{args.num_envs} paralel fizik motoru ilklendiriliyor...")
    for _ in range(args.num_envs):
        b = CpuReferenceBackend()
        b.init_robot(robot_spec, xml_path=model_xml)
        backends.append(b)

    term_penalty = float(exp_cfg.get("termination_penalty", 10.0))
    action_scale = float(exp_cfg.get("action_scale", 0.35))
    env = SpiderVectorEnv(
        robot_spec=robot_spec,
        obs_spec=obs_spec,
        reward_terms=rewards,
        termination_terms=terminations,
        backends=backends,
        action_scale=action_scale,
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
        reward_scale=args.reward_scale,
        normalize_rewards=args.normalize_rewards,
        device=args.device,
    )

    exp_name = exp_cfg.get("experiment", "flat_walk_v1")
    out_dir = WORKSPACE_ROOT / args.output_dir / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    video_dir = WORKSPACE_ROOT / "artifacts" / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    history = {
        "iteration": [], "return": [], "ep_len": [],
        "policy_loss": [], "value_loss": [], "entropy": [],
        "action_std": [], "fps": []
    }
    eval_history = {"iteration": [], "vx": [], "dist": []}

    print("\n10M Adımlık Üretim Eğitimi Başlıyor...")
    start_time = time.time()
    total_steps_done = 0
    next_eval_step = args.eval_interval_steps
    next_save_step = args.save_interval_steps

    recent_returns = []

    for it in range(1, total_iterations + 1):
        it_start = time.time()
        metrics = trainer.train_iteration()
        it_dur = time.time() - it_start
        fps = int(steps_per_iter / max(1e-4, it_dur))
        total_steps_done += steps_per_iter

        if metrics["episodes_completed"] > 0:
            recent_returns.append(metrics["mean_episode_return"])
        running_ret = np.mean(recent_returns[-20:]) if recent_returns else 0.0

        history["iteration"].append(it)
        history["return"].append(running_ret)
        history["ep_len"].append(metrics["mean_episode_len"])
        history["policy_loss"].append(metrics["policy_loss"])
        history["value_loss"].append(metrics["value_loss"])
        history["entropy"].append(metrics["entropy"])
        history["action_std"].append(metrics["action_std"])
        history["fps"].append(fps)

        if it % 5 == 0 or it == 1:
            print(
                f"[{it:04d}/{total_iterations}] | {total_steps_done:,} adim | "
                f"FPS: {fps:4d} | "
                f"|PiLoss|: {abs(metrics['policy_loss']):.4f} | "
                f"ValLoss: {metrics['value_loss']:6.3f} | "
                f"Std: {metrics['action_std']:.3f} | "
                f"Train Ret: {running_ret:6.1f}",
                flush=True
            )

        # 1. Deterministik Değerlendirme (Her 250k adımda)
        if total_steps_done >= next_eval_step:
            e_dist, e_vx, e_duty = evaluate_policy_deterministic(
                trainer.model, trainer.obs_normalizer, robot_spec, model_xml, obs_spec
            )
            eval_history["iteration"].append(it)
            eval_history["vx"].append(e_vx)
            eval_history["dist"].append(e_dist)

            print(
                f"\n>>> [DETERMINISTIK EVAL @ {total_steps_done:,} adim] <<<\n"
                f"    Mesafe (6s): {e_dist:.3f} m | Hiz (Vx): {e_vx:.3f} m/s | "
                f"Ayak Temaslari: {e_duty}\n",
                flush=True
            )
            next_eval_step += args.eval_interval_steps

            # Grafikleri güncelle
            plot_training_curves(history, eval_history, out_dir / "training_curves.png")

        # 2. Checkpoint & Deterministik Video (Her 1M adımda)
        if total_steps_done >= next_save_step or it == total_iterations:
            million_idx = total_steps_done // 1_000_000
            step_ckpt = out_dir / f"checkpoint_{million_idx}M.pt"
            trainer.save_checkpoint(step_ckpt)
            trainer.save_checkpoint(out_dir / "checkpoint.pt")

            # Model JSON artifact export
            step_art = out_dir / "policy.json"
            trainer.export_web_artifact(robot_yaml, step_art)

            if robot_name == "octopod_8leg":
                web_policies_dir = WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "policies"
                web_policies_dir.mkdir(parents=True, exist_ok=True)
                art_policies_dir = WORKSPACE_ROOT / "artifacts" / "policies"
                art_policies_dir.mkdir(parents=True, exist_ok=True)

                trainer.export_web_artifact(robot_yaml, art_policies_dir / "policy_walk.json")
                trainer.export_web_artifact(robot_yaml, web_policies_dir / "policy_walk.json")
                trainer.export_web_artifact(robot_yaml, WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "policy.json")

            # Deterministik video render
            step_vid = video_dir / f"{exp_name}_{million_idx}M_determ.mp4"
            print(f"Deterministik video render ediliyor: {step_vid.name}...")
            render_policy_video(step_art, step_vid, duration_s=6.0, cmd_x=0.45, stochastic=False)

            next_save_step += args.save_interval_steps

    total_time = time.time() - start_time
    print(f"\n==========================================")
    print(f"Eğitim Tamamlandı! Toplam Süre: {total_time/60:.1f} dakika ({total_steps_done/total_time:.0f} Ort. FPS)")
    print(f"Nihai Artifact: {out_dir / 'policy.json'}")
    print("==========================================\n")


if __name__ == "__main__":
    main()
