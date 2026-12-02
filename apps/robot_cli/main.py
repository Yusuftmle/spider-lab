"""
Birleşik Robot Platformu CLI (`apps.robot_cli`)
Kullanım:
  python -m apps.robot_cli scaffold --name my_quadruped --archetype quadruped
  uv run --with build123d --with trimesh --with vtk --with mujoco --with pyyaml --with jsonschema --with numpy --no-project python -m apps.robot_cli build --robot my_quadruped
  python -m apps.robot_cli verify --robot my_quadruped
  python -m apps.robot_cli train --robot my_quadruped --total-steps 50000
  python -m apps.robot_cli run-rust --robot my_quadruped --bus sim
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from packages.core.contract_errors import PlatformContractError
from packages.core.validator import validate_blueprint
from packages.platform.bundle_builder import (
    BUNDLES_ROOT,
    build_robot_bundle,
    reseal_bundle,
    resolve_robot_bundle_dir,
    verify_robot_bundle,
)


def _scaffold_template(name: str, archetype: str) -> Dict[str, Any]:
    if archetype == "hexapod":
        hip_q = round(-math.radians(32.0), 6)
        knee_q = round(-math.radians(-100.0), 6)
        return {
            "id": name,
            "schema_version": 1,
            "archetype": "hexapod",
            "preset": "compact",
            "description": f"{name} — 18-DOF STS3215 Modüler Hexapod Blueprint",
            "hardware": {
                "controller": "esp32_s3_devkitc_1",
                "battery": "lipo_3s_1500mah_xt60",
                "bus_adapter": "waveshare_bus_adapter_a",
                "servos": [
                    {"model": "STS3215_12V", "count": 18, "bus": "dual_uart_ch1_ch2", "min_torque_nm": 2.94}
                ],
                "sensors": [
                    {"model": "vl53l8cx_tof", "count": 2, "bus": "i2c_mux"},
                    {"model": "mpu6050_gy521", "count": 1, "bus": "i2c_main"},
                    {"model": "mlx90640_thermal", "count": 1, "bus": "i2c_mux"},
                    {"model": "ov2640_cam", "count": 1, "bus": "dvp"},
                    {"model": "tca9548a_mux", "count": 1, "bus": "i2c_main"},
                    {"model": "ubec_5v_3a", "count": 1, "bus": "power"},
                ],
            },
            "cad": {
                "chassis_mm": {
                    "length": 180.0,
                    "width": 128.0,
                    "height": 40.8,
                    "bay_length": 98.0,
                    "bay_width": 54.0,
                    "bay_inner_height": 48.0,
                    "canopy_extra_z": 19.0,
                },
                "link_lengths_mm": {"coxa": 54.0, "femur": 70.0, "tibia": 92.0, "foot_radius": 10.5},
                "nozzle_mm": 0.40,
                "wall_mm": 2.40,
                "print_bed_max_xy_mm": 180.0,
                "allow_diagonal_plate_warning": False,
                "material_assignments": {
                    "structural": "PETG",
                    "rf_lid": "PETG",
                    "flexible": "TPU 95A",
                    "test_coupon": "PETG",
                },
            },
            "dfam_requirements": {
                "require_m3_nut_pockets": True,
                "m3_nut_flat_mm": 5.80,
                "require_passive_horns": True,
                "passive_horn_pocket_d_mm": 20.50,
                "require_external_power_switch": True,
                "require_usbc_access": True,
                "require_wire_channels": True,
                "require_calibration_coupon": True,
                "min_electronics_gap_mm": 1.5,
                "min_wiring_corridor_mm": 20.0,
            },
            "physics_gates": {
                "max_static_tilt_deg": 2.5,
                "torque_limit_nm": 2.94,
                "step_height_mm": 22.0,
                "self_collision_poses": 200,
                "enable_voltage_sag": True,
                "voltage_nominal_v": 12.0,
                "voltage_sag_test_v": 10.2,
            },
            "rl_contract": {
                "control_hz": 50.0,
                "physics_dt": 0.005,
                "default_pose": [0.0, hip_q, knee_q] * 6,
                "action_scale": 0.35,
                "observation_profile": "tactical_hexapod_18dof_v1",
            },
        }
    elif archetype == "quadruped":
        return {
            "id": name,
            "schema_version": 1,
            "archetype": "quadruped",
            "preset": "standard",
            "description": f"{name} — 8-DOF STS3215 Modüler Quadruped Blueprint",
            "hardware": {
                "controller": "esp32_s3_devkitc_1",
                "battery": "lipo_3s_1500mah_xt60",
                "bus_adapter": "waveshare_bus_adapter_a",
                "servos": [
                    {"model": "STS3215_12V", "count": 8, "bus": "dual_uart_ch1_ch2", "min_torque_nm": 2.94}
                ],
                "sensors": [
                    {"model": "vl53l8cx_tof", "count": 1, "bus": "i2c_main"},
                    {"model": "mpu6050_gy521", "count": 1, "bus": "i2c_main"},
                    {"model": "ubec_5v_3a", "count": 1, "bus": "power"},
                ],
            },
            "cad": {
                "chassis_mm": {"length": 176.0, "width": 96.0, "height": 50.0},
                "link_lengths_mm": {"thigh": 62.0, "shin": 72.0, "foot_radius": 10.0},
                "nozzle_mm": 0.40,
                "wall_mm": 2.40,
                "print_bed_max_xy_mm": 180.0,
                "allow_diagonal_plate_warning": False,
                "material_assignments": {
                    "structural": "PETG",
                    "rf_lid": "PETG",
                    "flexible": "TPU 95A",
                    "test_coupon": "PETG",
                },
            },
            "dfam_requirements": {
                "require_m3_nut_pockets": True,
                "m3_nut_flat_mm": 5.80,
                "require_passive_horns": True,
                "passive_horn_pocket_d_mm": 20.50,
                "require_external_power_switch": True,
                "require_usbc_access": True,
                "require_wire_channels": True,
                "require_calibration_coupon": True,
                "min_electronics_gap_mm": 1.5,
                "min_wiring_corridor_mm": 20.0,
            },
            "physics_gates": {
                "max_static_tilt_deg": 3.5,
                "torque_limit_nm": 2.94,
                "step_height_mm": 20.0,
                "self_collision_poses": 200,
                "enable_voltage_sag": True,
                "voltage_nominal_v": 12.0,
                "voltage_sag_test_v": 10.2,
            },
            "rl_contract": {
                "control_hz": 50.0,
                "physics_dt": 0.005,
                "default_pose": [0.32, -0.68] * 4,
                "action_scale": 0.35,
                "observation_profile": "quadruped_8dof_v1",
            },
        }
    else:
        raise SystemExit(f"Şablon üretimi şu an 'hexapod' ve 'quadruped' destekliyor (gelen: {archetype}).")


def cmd_scaffold(args: argparse.Namespace) -> int:
    target_dir = BUNDLES_ROOT / args.name
    bp_path = target_dir / "blueprint.yaml"
    if bp_path.exists() and not args.force:
        print(f"[HATA] Blueprint zaten mevcut: {bp_path} (üzerine yazmak için --force kullanın)", file=sys.stderr)
        return 1
    data = _scaffold_template(args.name, args.archetype)
    validate_blueprint(data)
    target_dir.mkdir(parents=True, exist_ok=True)
    bp_path.write_text(yaml.dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"[OK] Yeni blueprint oluşturuldu ve Kapı-1 doğrulandı: {bp_path}")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    try:
        seal_path = build_robot_bundle(
            args.robot,
            render_images=not args.no_render,
            skip_cad=args.skip_cad,
            strict=True,
        )
        print(f"[PASS] Tüm 5 Sözleşme Kapısı geçildi! Mühür: {seal_path}")
        return 0
    except PlatformContractError as exc:
        print(f"[BLOCKED] {exc}", file=sys.stderr)
        return 2


def cmd_verify(args: argparse.Namespace) -> int:
    target = args.bundle or args.robot
    if not target:
        print("[HATA] --robot <id> veya --bundle <path> belirtmelisiniz.", file=sys.stderr)
        return 1
    if args.bundle:
        p = Path(args.bundle)
        target_arg: Path | str = p.parent if p.name == "release" else p
    else:
        target_arg = target
    try:
        res = verify_robot_bundle(target_arg)
        for gate_name, status in res["gates"].items():
            print(f"[{status}] {gate_name}")
        print(f"Robot: {res['robot_id']} ({res['archetype']}) | Parça: {res['parts_verified']} | Tabla: {res['plates_verified']} | Politika: {res['policies_verified']}")
        print(f"Bundle SHA-256: {res['bundle_sha256']}")
        return 0
    except PlatformContractError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 2


def cmd_train(args: argparse.Namespace) -> int:
    import numpy as np
    from packages.algos.ppo import PPOTrainer
    from packages.backends.cpu_reference import CpuReferenceBackend
    from packages.core.types import ObsTermSpec
    from packages.core.validator import load_robot_spec
    from packages.envs.rewards import ActionRate, AliveReward, Energy, FeetAirTime, GaitContactReward, TrackLinVel, Upright
    from packages.envs.terminations import FellOver, NanState, OutOfBounds
    from packages.envs.vector_env import SpiderVectorEnv

    bundle_dir = resolve_robot_bundle_dir(args.robot)
    rel_dir = bundle_dir / "release"
    robot_yaml = rel_dir / "physics" / "robot.yaml"
    model_xml = rel_dir / "physics" / "model.xml"
    if not robot_yaml.exists() or not model_xml.exists():
        print(f"[HATA] Önce `build --robot {args.robot}` çalıştırarak physics/ üretin.", file=sys.stderr)
        return 1

    robot_spec = load_robot_spec(robot_yaml)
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
    backends = []
    for _ in range(args.num_envs):
        b = CpuReferenceBackend()
        b.init_robot(robot_spec, xml_path=model_xml)
        backends.append(b)

    blueprint = validate_blueprint(bundle_dir / "blueprint.yaml")
    action_scale = float(blueprint["rl_contract"]["action_scale"])
    env = SpiderVectorEnv(
        robot_spec=robot_spec,
        obs_spec=obs_spec,
        reward_terms=[
            TrackLinVel(weight=2.0, sigma=0.25, linear_weight=2.0),
            Upright(weight=0.25),
            AliveReward(weight=0.05),
            FeetAirTime(weight=0.5, min_air_time_s=0.10),
            GaitContactReward(weight=1.5, frequency_hz=1.5),
            ActionRate(weight=-0.01),
            Energy(weight=-0.001),
        ],
        termination_terms=[FellOver(min_z=0.035), NanState(), OutOfBounds(max_dist=20.0)],
        backends=backends,
        action_scale=action_scale,
    )
    trainer = PPOTrainer(env=env, hidden_units=64, num_steps=args.num_steps, minibatch_size=64, device=args.device)
    iters = max(1, int(np.ceil(args.total_steps / (args.num_envs * args.num_steps))))
    for it in range(1, iters + 1):
        m = trainer.train_iteration()
        print(f"[train {it}/{iters}] ret={m['mean_episode_return']:.2f} len={m['mean_episode_len']:.1f}")

    ckpt_path = rel_dir / "policies" / "walk.pt"
    trainer.save_checkpoint(ckpt_path)
    walk_json = rel_dir / "policies" / "walk.json"
    trainer.export_web_artifact(robot_yaml, walk_json)
    seal_path = reseal_bundle(args.robot)
    print(f"[OK] Politika eğitildi, parity doğrulandı ve mühürlendi: {seal_path}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    import torch
    from packages.algos.ppo import PPOTrainer
    from packages.backends.cpu_reference import CpuReferenceBackend
    from packages.core.types import ObsTermSpec
    from packages.core.validator import load_robot_spec, validate_blueprint
    from packages.envs.rewards import AliveReward
    from packages.envs.terminations import NanState
    from packages.envs.vector_env import SpiderVectorEnv

    bundle_dir = resolve_robot_bundle_dir(args.robot)
    blueprint = validate_blueprint(bundle_dir / "blueprint.yaml")
    rel_dir = bundle_dir / "release"
    robot_yaml = rel_dir / "physics" / "robot.yaml"
    model_xml = rel_dir / "physics" / "model.xml"
    robot_spec = load_robot_spec(robot_yaml)
    num_dof = robot_spec.num_dof
    action_scale = float(blueprint["rl_contract"]["action_scale"])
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
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    sd = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else {}
    actor_w = sorted(
        (k for k in sd if k.startswith("actor.") and k.endswith(".weight")),
        key=lambda k: int(k.split(".")[1]),
    )
    if len(actor_w) >= 2:
        dims = [int(sd[k].shape[0]) for k in actor_w[:-1]]
        hidden_units: Any = dims[0] if len(dims) == 1 else tuple(dims)
    else:
        hidden_units = 64
    b = CpuReferenceBackend()
    b.init_robot(robot_spec, xml_path=model_xml)
    env = SpiderVectorEnv(
        robot_spec=robot_spec,
        obs_spec=obs_spec,
        reward_terms=[AliveReward(0.1)],
        termination_terms=[NanState()],
        backends=[b],
        action_scale=action_scale,
    )
    trainer = PPOTrainer(env=env, hidden_units=hidden_units, num_steps=32, minibatch_size=16, device="cpu")
    trainer.load_checkpoint(args.checkpoint)
    out_json = rel_dir / "policies" / f"{args.slot}.json"
    trainer.export_web_artifact(
        robot_yaml,
        out_json,
        kind=args.kind,
        slot=args.slot,
        duration_s=args.duration_s,
    )
    seal_path = reseal_bundle(args.robot)
    print(f"[OK] Checkpoint export edildi ve mühürlendi: {seal_path}")
    return 0


def cmd_run_rust(args: argparse.Namespace) -> int:
    res = verify_robot_bundle(args.robot)
    rel_dir = Path(res["release_dir"])
    rust_dir = WORKSPACE_ROOT / "runtime_rust"
    cargo_bin = shutil.which("cargo")
    if cargo_bin is None:
        print(
            "[BİLGİ] Doğrulama geçti, ancak bu makinede `cargo` / `rustc` kurulu değil.\n"
            "Rust 3'lü servislerini çalıştırmak için Rust 1.89+ kurduktan sonra şu komutu çalıştırın:\n"
            f"  cd {rust_dir}\n"
            f"  cargo run --bin robotctl -- verify --bundle {rel_dir}\n"
            f"  cargo run --bin sensord -- --fake --listen 127.0.0.1:9102\n"
            f"  cargo run --bin robotd -- --bundle {rel_dir} --bus {args.bus} --sensor-addr 127.0.0.1:9102 --listen 127.0.0.1:9101\n"
            f"  cargo run --bin linkd -- --robot-addr 127.0.0.1:9101 --ws-listen 127.0.0.1:9103"
        )
        return 0

    proc = subprocess.run(
        [cargo_bin, "run", "--bin", "robotctl", "--", "verify", "--bundle", str(rel_dir)],
        cwd=str(rust_dir),
    )
    return proc.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="Spider-Lab Birleşik Robot Platformu CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sc = sub.add_parser("scaffold", help="Yeni robot blueprint.yaml şablonu oluştur")
    p_sc.add_argument("--name", required=True)
    p_sc.add_argument("--archetype", choices=["hexapod", "quadruped"], required=True)
    p_sc.add_argument("--force", action="store_true")

    p_b = sub.add_parser("build", help="Blueprint -> CAD -> Fizik -> Kitapçık -> Parity -> Seal")
    p_b.add_argument("--robot", required=True)
    p_b.add_argument("--skip-cad", action="store_true")
    p_b.add_argument("--no-render", action="store_true")

    p_v = sub.add_parser("verify", help="5 Sözleşme Kapısını offline doğrula")
    p_v.add_argument("--robot")
    p_v.add_argument("--bundle")

    p_t = sub.add_parser("train", help="1:1 CAD fiziği üzerinde RL eğit ve yeniden mühürle")
    p_t.add_argument("--robot", required=True)
    p_t.add_argument("--num-envs", type=int, default=4)
    p_t.add_argument("--num-steps", type=int, default=128)
    p_t.add_argument("--total-steps", type=int, default=10_000)
    p_t.add_argument("--device", default="cpu")

    p_e = sub.add_parser("export", help="Eğitilmiş checkpoint'i export edip mühürle")
    p_e.add_argument("--robot", required=True)
    p_e.add_argument("--checkpoint", required=True)
    p_e.add_argument("--slot", default="walk")
    p_e.add_argument("--kind", choices=["perpetual", "episodic"], default="perpetual")
    p_e.add_argument("--duration-s", type=float, default=None)

    p_r = sub.add_parser("run-rust", help="Mühürlü paketi doğrulayıp Rust 3'lü kontrol çekirdeğini başlat")
    p_r.add_argument("--robot", required=True)
    p_r.add_argument("--bus", choices=["sim", "sts3215", "esp32"], default="sim")

    args = parser.parse_args()
    handlers = {
        "scaffold": cmd_scaffold,
        "build": cmd_build,
        "verify": cmd_verify,
        "train": cmd_train,
        "export": cmd_export,
        "run-rust": cmd_run_rust,
    }
    sys.exit(handlers[args.command](args))


if __name__ == "__main__":
    main()
