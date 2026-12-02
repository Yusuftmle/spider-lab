"""
Spider Robot Politika Değerlendirme ve Video Kaydedici
Eğitilen politikayı MuJoCo headless renderer ile koşturur ve MP4 / GIF video üretir.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import imageio
import mujoco
import numpy as np

from packages.core.validator import load_robot_spec
from packages.backends.cpu_reference import CpuReferenceBackend
from packages.export.python_mlp import PythonMlpRunner
from packages.envs.observations.builder import build_observation_vector
from packages.core.types import StepContext, Command, ObsTermSpec

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate and render trained spider robot policy")
    parser.add_argument("--artifact", type=str, default="artifacts/runs/flat_walk_v1/policy.json", help="Politika JSON artifact yolu")
    parser.add_argument("--seconds", type=float, default=6.0, help="Simülasyon süresi (saniye)")
    parser.add_argument("--cmd-vel-x", type=float, default=0.5, help="İleri hız komutu (m/s)")
    parser.add_argument("--output", type=str, default="artifacts/videos/walk_demo.mp4", help="Video çıktı yolu (.mp4 veya .gif)")
    parser.add_argument("--width", type=int, default=640, help="Render genişliği")
    parser.add_argument("--height", type=int, default=480, help="Render yüksekliği")
    parser.add_argument("--stochastic", action="store_true", help="Orneklenmis (stochastic) eylemlerle render et")
    parser.add_argument("--noise-std", type=float, default=0.15, help="Stochastic render icin gurultu std")
    return parser.parse_args()


def render_policy_video(
    artifact_path: Path,
    output_path: Path,
    duration_s: float = 6.0,
    cmd_x: float = 0.5,
    width: int = 640,
    height: int = 480,
    stochastic: bool = False,
    noise_std: float = 0.15,
) -> Path:
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    manifest = artifact["manifest"]
    robot_name = manifest["robot"]

    robot_yaml = WORKSPACE_ROOT / "robots" / robot_name / "robot.yaml"
    model_xml = WORKSPACE_ROOT / "robots" / robot_name / "model.xml"

    robot_spec = load_robot_spec(robot_yaml)
    policy_runner = PythonMlpRunner(artifact)

    backend = CpuReferenceBackend(str(model_xml))
    backend.init_robot(robot_spec, xml_path=model_xml)
    state = backend.reset(seed=42)

    # Renderer hazırla
    renderer = mujoco.Renderer(backend.model, height=height, width=width)

    # Kamera ayarı (Gövdeyi takip eden izometrik açı)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    torso_body_id = mujoco.mj_name2id(backend.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    camera.trackbodyid = torso_body_id
    camera.distance = 1.6
    camera.elevation = -25.0
    camera.azimuth = 135.0

    scene_option = mujoco.MjvOption()

    obs_spec = [
        ObsTermSpec(
            term=s["term"],
            dim=s["dim"],
            scale=s.get("scale"),
            clip=s.get("clip"),
        )
        for s in manifest["obs_spec"]
    ]

    action_scale = manifest["action_spec"]["scale"]
    default_pose = np.array(robot_spec.default_pose, dtype=np.float32)

    command = Command(lin_vel_x=cmd_x, lin_vel_y=0.0, ang_vel_yaw=0.0)
    prev_action = None

    steps = int(duration_s * robot_spec.control.policy_hz)
    frames = []

    print(f"\n[Evaluator] Rendering {steps} steps ({duration_s}s) @ {robot_spec.control.policy_hz} Hz...")

    for step_i in range(steps):
        # 1. Gözlem kur
        ctx = StepContext(
            state=state,
            prev_state=None,
            command=command,
            action=prev_action if prev_action is not None else np.zeros(robot_spec.num_dof),
            prev_action=prev_action,
            robot_spec=robot_spec,
            dt=robot_spec.control.policy_dt,
        )
        raw_obs = build_observation_vector(obs_spec, ctx)

        # 2. Politika çıkarımı
        action_out, _ = policy_runner.forward(raw_obs)
        action_arr = np.array(action_out, dtype=np.float32)
        if stochastic:
            action_arr = np.clip(action_arr + np.random.normal(0, noise_std, size=action_arr.shape).astype(np.float32), -1.0, 1.0)

        # 3. PD hedefi ve fizik adımı
        pd_targets = default_pose + action_arr * action_scale
        state = backend.step(pd_targets)
        prev_action = action_arr

        # 4. Kareyi render et
        renderer.update_scene(backend.data, camera=camera, scene_option=scene_option)
        pixels = renderer.render()
        frames.append(pixels)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fps = int(robot_spec.control.policy_hz)

    if output_path.suffix.lower() == ".gif":
        imageio.mimsave(output_path, frames, fps=fps, loop=0)
    else:
        imageio.mimwrite(output_path, frames, fps=fps, quality=8)

    print(f"[Evaluator] Video başarıyla kaydedildi: {output_path} ({len(frames)} kare, {fps} fps)")
    return output_path


def main():
    args = parse_args()
    artifact_path = WORKSPACE_ROOT / args.artifact
    output_path = WORKSPACE_ROOT / args.output
    render_policy_video(
        artifact_path=artifact_path,
        output_path=output_path,
        duration_s=args.seconds,
        cmd_x=args.cmd_vel_x,
        width=args.width,
        height=args.height,
        stochastic=args.stochastic,
        noise_std=args.noise_std,
    )


if __name__ == "__main__":
    main()
