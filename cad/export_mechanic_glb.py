"""
Interactive Car-Mechanic-Sim style 3D Teardown & Assembly GLB exporter.
Exports every physical part of the compact hexapod as an individually clickable
node in `hexapod_mechanic_parts.glb` plus `hexapod_mechanic_manifest.json`
containing removal vectors and physical disassembly dependency rules (`blockedBy`).
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import build123d as bd
import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial

from .build_hexapod import PALETTE, assemble_hexapod
from .components import load_normalized_sts3215
from .parts import build_chassis_parts, get_leg_specs

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "apps" / "web_demo" / "public" / "assets" / "hexapod_cad"

# CAD (X fwd, Y left, Z up, mm) -> Three.js (x=-Y, y=+Z, z=+X, scaled 0.01 = 10mm->0.1m for crisp orbit)
SCALE = 0.01
CAD_TO_THREE = np.array(
    [
        [0.0, -SCALE, 0.0, 0.0],
        [0.0, 0.0, SCALE, 0.0],
        [SCALE, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def _shape_to_trimesh(shape: bd.Shape, mat_key: str, tmp_stl: Path) -> trimesh.Trimesh:
    tol = 0.14 if (mat_key.startswith("wire_") or mat_key in ("gold", "brass", "stainless")) else 0.08
    ang_tol = 0.45 if mat_key.startswith("wire_") else 0.25
    bd.export_stl(shape, str(tmp_stl), tolerance=tol, angular_tolerance=ang_tol)
    mesh = trimesh.load(str(tmp_stl), force="mesh")
    mesh.apply_transform(CAD_TO_THREE)
    mesh.fix_normals()
    rgb, metal, rough = PALETTE.get(mat_key, ((0.5, 0.5, 0.5), 0.1, 0.5))
    rgba = [int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255), 255]
    mesh.visual = trimesh.visual.TextureVisuals(
        material=PBRMaterial(
            baseColorFactor=rgba,
            metallicFactor=float(metal),
            roughnessFactor=float(rough),
        )
    )
    return mesh


def _group_logical_parts(groups: List[Tuple[str, bd.Shape, str]]) -> Dict[str, List[Tuple[bd.Shape, str]]]:
    buckets: Dict[str, List[Tuple[bd.Shape, str]]] = {}

    def add(key: str, sh: bd.Shape, mat: str) -> None:
        buckets.setdefault(key, []).append((sh, mat))

    for name, sh, mat in groups:
        if name in ("chassis_lower", "gold_lower_trim", "tpu_seals", "smoked_lower_optics", "brass_inserts_lower"):
            add("chassis_lower", sh, mat)
        elif name in ("chassis_top", "titanium_lid_trim", "gold_lid_trim", "cyan_lid_optics", "smoked_lid_optics") or "mlx90640" in name or "tof_side" in name or "tof_top" in name:
            add("chassis_top", sh, mat)
        elif name in ("visor_pod", "titanium_lower_trim", "gold_visor_trim", "chrome_lower_trim", "cyan_lower_optics", "amber_optics", "brass_inserts_visor") or name.startswith("elec_tof_") or name.startswith("elec_cam_"):
            add("visor_pod", sh, mat)
        elif name in ("dark_optics", "visor_leds"):
            continue
        elif name == "chrome_lid_fasteners":
            add("chrome_lid_fasteners", sh, mat)
        elif name in ("lipo_door", "rear_usbc_door"):
            add(name, sh, mat)
        elif name.startswith("elec_kcd1_"):
            add("rear_kcd1_switch", sh, mat)
        elif name == "skid_rails":
            add("skid_rails", sh, mat)
        elif name in ("brain_tray", "brass_inserts_tray", "fasteners_tray"):
            add("brain_tray", sh, mat)
        elif name in ("bus_bridge", "brass_inserts_shelf", "fasteners_shelf"):
            add("bus_bridge", sh, mat)
        elif name == "lipo_3s" or name.startswith("elec_lipo_"):
            add("lipo_3s", sh, mat)
        elif name == "brain_pcb" or name.startswith("elec_esp") or name in ("elec_brain_step", "elec_usbc_extension"):
            add("elec_brain_pcb", sh, mat)
        elif name.startswith("elec_ubec_"):
            add("elec_ubec_5v", sh, mat)
        elif name.startswith("elec_imu_"):
            add("elec_imu_mpu6050", sh, mat)
        elif name.startswith("elec_mux_"):
            add("elec_tca9548a_mux", sh, mat)
        elif name.startswith("elec_bus_"):
            add("elec_waveshare_bus", sh, mat)
        elif name.startswith("wire_"):
            add("wires_harness", sh, mat)
        elif name in ("servos_yaw", "servos_hip", "servos_knee", "passive_horns"):
            add(name, sh, mat)
        else:
            # Per-leg parts: L1_coxa_bot, L1_coxa_top, L1_femur_l, etc.
            parts = name.split("_", 1)
            if len(parts) == 2 and parts[0] in ("L1", "R1", "L2", "R2", "L3", "R3"):
                leg, sub = parts
                if sub in ("coxa_bot",):
                    add(f"{leg}_coxa_bot", sh, mat)
                elif sub in ("coxa_top", "coxa_gold", "coxa_chrome"):
                    add(f"{leg}_coxa_top", sh, mat)
                elif sub in ("femur_l", "femur_gold", "femur_chrome"):
                    add(f"{leg}_femur_l", sh, mat)
                elif sub in ("femur_r",):
                    add(f"{leg}_femur_r", sh, mat)
                elif sub in ("femur_spine", "femur_cyan"):
                    add(f"{leg}_femur_spine", sh, mat)
                elif sub in ("tibia_l", "tibia_gold", "tibia_chrome", "tibia_cyan", "tibia_ti"):
                    add(f"{leg}_tibia_l", sh, mat)
                elif sub == "tibia_r":
                    add(f"{leg}_tibia_r", sh, mat)
                elif sub == "tpu_foot":
                    add(f"{leg}_tpu_foot", sh, mat)
                else:
                    add(name, sh, mat)
            else:
                add(name, sh, mat)
    return buckets


def _build_manifest(keys: List[str]) -> Dict[str, dict]:
    meta: Dict[str, dict] = {
        "chrome_lid_fasteners": {"label": "Üst Kapak 4× M3 Vidaları", "cat": "Vida & Kapak", "vec": [0.0, 0.55, 0.0], "blockedBy": []},
        "chassis_top": {"label": "04_CH_TOP_LID (Üst Kubbe)", "cat": "Gövde", "vec": [0.0, 0.85, 0.0], "blockedBy": ["chrome_lid_fasteners"]},
        "visor_pod": {"label": "02_VISOR_POD (Ön Sensör Vizörü)", "cat": "Gövde", "vec": [0.0, 0.75, 0.0], "blockedBy": ["chassis_top"]},
        "lipo_door": {"label": "14_LIPO_SNAP_DOOR (Pil Kapağı)", "cat": "Vida & Kapak", "vec": [0.0, -0.55, 0.0], "blockedBy": []},
        "rear_usbc_door": {"label": "USB-C Toz Kapağı (Açılır/Kapanır)", "cat": "Vida & Kapak", "vec": [-0.35, 0.0, 0.12], "blockedBy": []},
        "rear_kcd1_switch": {"label": "KCD1-101 Ana Güç Şalteri", "cat": "Pil & Güç", "vec": [-0.45, 0.0, 0.0], "blockedBy": []},
        "lipo_3s": {"label": "3S LiPo Batarya + XT60", "cat": "Pil & Güç", "vec": [0.0, -0.75, 0.0], "blockedBy": ["lipo_door"]},
        "skid_rails": {"label": "05_SKID_RAILS (TPU Kızaklar)", "cat": "Gövde", "vec": [0.0, -0.50, 0.0], "blockedBy": []},
        "wires_harness": {"label": "Kablo Demeti (UART/I2C/Güç)", "cat": "Kablo", "vec": [0.0, 0.65, 0.0], "blockedBy": ["chassis_top"]},
        "elec_waveshare_bus": {"label": "Waveshare Bus Servo Adapter", "cat": "Elektronik", "vec": [0.0, 0.65, 0.0], "blockedBy": ["chassis_top"]},
        "bus_bridge": {"label": "03B_BUS_SHELF (Bus Rafı)", "cat": "Elektronik", "vec": [0.0, 0.65, 0.0], "blockedBy": ["chassis_top", "elec_waveshare_bus"]},
        "elec_brain_pcb": {"label": "ESP32-S3 Ana Kart", "cat": "Elektronik", "vec": [0.0, 0.60, 0.0], "blockedBy": ["chassis_top"]},
        "elec_ubec_5v": {"label": "5V 3A UBEC Regülatör", "cat": "Elektronik", "vec": [0.0, 0.60, 0.0], "blockedBy": ["chassis_top"]},
        "elec_imu_mpu6050": {"label": "MPU6050 6-Eksen IMU", "cat": "Elektronik", "vec": [0.0, 0.60, 0.0], "blockedBy": ["chassis_top"]},
        "elec_tca9548a_mux": {"label": "TCA9548A I2C Mux", "cat": "Elektronik", "vec": [0.0, 0.60, 0.0], "blockedBy": ["chassis_top"]},
        "brain_tray": {
            "label": "03_BRAIN_SLED (Elektronik Kızağı)",
            "cat": "Elektronik",
            "vec": [0.0, 0.70, 0.0],
            "blockedBy": ["chassis_top", "elec_brain_pcb", "elec_ubec_5v", "elec_imu_mpu6050", "elec_tca9548a_mux", "bus_bridge"],
        },
        "servos_yaw": {
            "label": "6× Yaw STS3215 Servoları",
            "cat": "Servolar",
            "vec": [0.0, 0.55, 0.0],
            "blockedBy": ["chassis_top", *[f"{l}_{s}" for l in ("L1", "R1", "L2", "R2", "L3", "R3") for s in ("coxa_top", "coxa_bot")]],
        },
        "servos_hip": {
            "label": "6× Hip STS3215 Servoları",
            "cat": "Servolar",
            "vec": [0.0, 0.45, 0.0],
            "blockedBy": [f"{l}_{s}" for l in ("L1", "R1", "L2", "R2", "L3", "R3") for s in ("femur_l", "femur_r")],
        },
        "servos_knee": {
            "label": "6× Knee STS3215 Servoları",
            "cat": "Servolar",
            "vec": [0.0, 0.45, 0.0],
            "blockedBy": [f"{l}_{s}" for l in ("L1", "R1", "L2", "R2", "L3", "R3") for s in ("tibia_l", "tibia_r")],
        },
        "passive_horns": {"label": "Pasif Servo Hornları", "cat": "Servolar", "vec": [0.0, -0.35, 0.0], "blockedBy": []},
        "chassis_lower": {"label": "01_CH_LOWER (Ana Gövde Teknesi)", "cat": "Gövde (Ana Şase)", "vec": [0.0, 0.0, 0.0], "blockedBy": [], "fixed": True},
    }
    for leg in ("L1", "R1", "L2", "R2", "L3", "R3"):
        sx = -0.45 if leg.startswith("L") else 0.45
        meta[f"{leg}_hip_servo"] = {"label": f"{leg} Hip STS3215 Servosu", "cat": f"Bacak {leg}", "vec": [0.0, 0.45, 0.0], "blockedBy": [f"{leg}_femur_l", f"{leg}_femur_r"]}
        meta[f"{leg}_knee_servo"] = {"label": f"{leg} Knee STS3215 Servosu", "cat": f"Bacak {leg}", "vec": [0.0, 0.45, 0.0], "blockedBy": [f"{leg}_tibia_l", f"{leg}_tibia_r"]}
        meta[f"{leg}_tpu_foot"] = {"label": f"{leg} TPU Ayak Pençesi", "cat": f"Bacak {leg}", "vec": [sx * 0.6, -0.45, 0.0], "blockedBy": []}
        meta[f"{leg}_tibia_l"] = {"label": f"{leg} Tibia Sol Yarı", "cat": f"Bacak {leg}", "vec": [sx * 0.7, 0.0, 0.35], "blockedBy": [f"{leg}_tpu_foot"]}
        meta[f"{leg}_tibia_r"] = {"label": f"{leg} Tibia Sağ Yarı", "cat": f"Bacak {leg}", "vec": [sx * 0.7, 0.0, -0.35], "blockedBy": [f"{leg}_tpu_foot"]}
        meta[f"{leg}_femur_spine"] = {"label": f"{leg} Femur Kablo Kapağı", "cat": f"Bacak {leg}", "vec": [0.0, 0.40, 0.0], "blockedBy": []}
        meta[f"{leg}_femur_l"] = {"label": f"{leg} Femur Sol Kol", "cat": f"Bacak {leg}", "vec": [sx * 0.5, 0.25, 0.25], "blockedBy": [f"{leg}_femur_spine", f"{leg}_tibia_l", f"{leg}_tibia_r"]}
        meta[f"{leg}_femur_r"] = {"label": f"{leg} Femur Sağ Kol", "cat": f"Bacak {leg}", "vec": [sx * 0.5, 0.25, -0.25], "blockedBy": [f"{leg}_femur_spine", f"{leg}_tibia_l", f"{leg}_tibia_r"]}
        meta[f"{leg}_coxa_top"] = {"label": f"{leg} Coxa Üst Kabuk", "cat": f"Bacak {leg}", "vec": [0.0, 0.45, 0.0], "blockedBy": []}
        meta[f"{leg}_coxa_bot"] = {"label": f"{leg} Coxa Alt Kabuk", "cat": f"Bacak {leg}", "vec": [sx * 0.5, -0.30, 0.0], "blockedBy": [f"{leg}_coxa_top", f"{leg}_femur_l", f"{leg}_femur_r"]}
    order_rules: Dict[str, Tuple[int, int, str]] = {
        "chassis_lower": (1, 1, "1. Alt Şase & Pil"),
        "skid_rails": (1, 2, "1. Alt Şase & Pil"),
        "lipo_3s": (1, 3, "1. Alt Şase & Pil"),
        "lipo_door": (1, 4, "1. Alt Şase & Pil"),
        "rear_usbc_door": (1, 5, "1. Alt Şase & Pil"),
        "rear_kcd1_switch": (1, 6, "1. Alt Şase & Pil"),
        "servos_yaw": (2, 10, "2. Gövde Servoları & Vizör"),
        "passive_horns": (2, 11, "2. Gövde Servoları & Vizör"),
        "visor_pod": (2, 12, "2. Gövde Servoları & Vizör"),
        "brain_tray": (3, 20, "3. İç Elektronik & Kablolar"),
        "elec_brain_pcb": (3, 21, "3. İç Elektronik & Kablolar"),
        "elec_ubec_5v": (3, 22, "3. İç Elektronik & Kablolar"),
        "elec_imu_mpu6050": (3, 23, "3. İç Elektronik & Kablolar"),
        "elec_tca9548a_mux": (3, 24, "3. İç Elektronik & Kablolar"),
        "bus_bridge": (3, 25, "3. İç Elektronik & Kablolar"),
        "elec_waveshare_bus": (3, 26, "3. İç Elektronik & Kablolar"),
        "wires_harness": (3, 27, "3. İç Elektronik & Kablolar"),
        "servos_hip": (4, 30, "4. Bacak Servoları"),
        "servos_knee": (4, 31, "4. Bacak Servoları"),
        "chassis_top": (6, 90, "6. Üst Kapak & Vidalar"),
        "chrome_lid_fasteners": (6, 91, "6. Üst Kapak & Vidalar"),
    }
    for li, leg in enumerate(("L1", "R1", "L2", "R2", "L3", "R3")):
        for so, sub in enumerate(("coxa_bot", "coxa_top", "hip_servo", "femur_l", "femur_r", "femur_spine", "knee_servo", "tibia_l", "tibia_r", "tpu_foot")):
            order_rules[f"{leg}_{sub}"] = (5, 40 + li * 10 + so, f"5. Bacak Montajı ({leg})")
    out: Dict[str, dict] = {}
    for k in keys:
        if k in meta:
            entry = dict(meta[k])
            step, order, group = order_rules.get(k, (9, 999, "Diğer"))
            entry["step"] = step
            entry["order"] = order
            entry["group"] = group
            out[k] = entry
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = assemble_hexapod("compact", explode_top_z=0.0, include_wires=True)
    buckets = _group_logical_parts(bundle.groups)
    # Split servos_hip and servos_knee per leg so each servo moves with its parent link!
    buckets.pop("servos_hip", None)
    buckets.pop("servos_knee", None)
    sts_norm = load_normalized_sts3215()
    cfg = bundle.cfg
    stand_z = bundle.torso_z_mm
    hip_rad = math.radians(cfg.hip_pitch_deg)
    hip_world_rot_y = -cfg.hip_pitch_deg
    for sp in get_leg_specs(cfg):
        def _place(sh: bd.Shape, px: float = 0.0, pz: float = 0.0, ry: float = 0.0) -> bd.Shape:
            return sh.rotate(bd.Axis.Y, ry).translate((px, 0.0, pz)).rotate(bd.Axis.Z, sp.base_yaw_deg).translate((sp.yaw_x, sp.yaw_y, stand_z))
        buckets[f"{sp.name}_hip_servo"] = [(_place(sts_norm.rotate(bd.Axis.X, -90.0), px=cfg.coxa_len_mm), "servo_dark")]
        knee_local = sts_norm.rotate(bd.Axis.X, -90.0).translate((cfg.femur_len_mm, 0.0, 0.0))
        buckets[f"{sp.name}_knee_servo"] = [(_place(knee_local, px=cfg.coxa_len_mm, pz=0.0, ry=hip_world_rot_y), "servo_dark")]

    scene = trimesh.Scene()
    with tempfile.TemporaryDirectory() as td:
        tmp_stl = Path(td) / "part.stl"
        for key, items in buckets.items():
            sub_meshes = [_shape_to_trimesh(sh, mat, tmp_stl) for sh, mat in items]
            combined = sub_meshes[0] if len(sub_meshes) == 1 else trimesh.util.concatenate(sub_meshes)
            scene.add_geometry(combined, node_name=key, geom_name=key)

        # F1 cam (dark_optics) + 18 adet adreslenebilir WS2812B LED goz pikseli visor_pod cocugu olarak eklenir
        for gname, gsh, gmat in bundle.groups:
            if gname == "dark_optics":
                glass_mesh = _shape_to_trimesh(gsh, gmat, tmp_stl)
                scene.add_geometry(glass_mesh, node_name="visor_pod_glass", geom_name="visor_pod_glass", parent_node_name="visor_pod")
                break
        chassis_parts = build_chassis_parts(cfg)
        for lk, lsh in chassis_parts.items():
            if lk.startswith("visor_led_"):
                led_mesh = _shape_to_trimesh(lsh.translate((0.0, 0.0, stand_z)), "cyan", tmp_stl)
                scene.add_geometry(led_mesh, node_name=lk, geom_name=lk, parent_node_name="visor_pod")
            elif lk.startswith("diag_led_"):
                d_mat = "amber" if lk == "diag_led_warn" else "cyan"
                d_mesh = _shape_to_trimesh(lsh.translate((0.0, 0.0, stand_z)), d_mat, tmp_stl)
                scene.add_geometry(d_mesh, node_name=lk, geom_name=lk, parent_node_name="chassis_top")

    glb_path = OUT_DIR / "hexapod_mechanic_parts.glb"
    glb_path.write_bytes(scene.export(file_type="glb"))

    manifest = _build_manifest(list(buckets.keys()))
    cfg = bundle.cfg
    stand_z = bundle.torso_z_mm
    hip_rad = math.radians(cfg.hip_pitch_deg)
    knee_x_in_yaw = cfg.coxa_len_mm + cfg.femur_len_mm * math.cos(hip_rad)
    knee_z_in_yaw = cfg.femur_len_mm * math.sin(hip_rad)

    def cad_to_three(cx: float, cy: float, cz: float) -> List[float]:
        return [round(-cy * SCALE, 6), round(cz * SCALE, 6), round(cx * SCALE, 6)]

    kin: Dict[str, dict] = {}
    for sp in get_leg_specs(cfg):
        yr = math.radians(sp.base_yaw_deg)
        cy_v, sy_v = math.cos(yr), math.sin(yr)
        hip_cad = (sp.yaw_x + cfg.coxa_len_mm * cy_v, sp.yaw_y + cfg.coxa_len_mm * sy_v, stand_z)
        knee_cad = (sp.yaw_x + knee_x_in_yaw * cy_v, sp.yaw_y + knee_x_in_yaw * sy_v, stand_z + knee_z_in_yaw)
        # +pitch in build_hexapod is rotation around -localY -> CAD (+sin(yr), -cos(yr), 0) -> Three.js (cos(yr), 0, sin(yr))
        pitch_axis_three = [round(cy_v, 6), 0.0, round(sy_v, 6)]
        kin[sp.name] = {
            "yawPivot": cad_to_three(sp.yaw_x, sp.yaw_y, stand_z),
            "yawAxis": [0.0, 1.0, 0.0],
            "hipPivot": cad_to_three(*hip_cad),
            "pitchAxis": pitch_axis_three,
            "kneePivot": cad_to_three(*knee_cad),
            "defaultHipDeg": cfg.hip_pitch_deg,
            "defaultKneeDeg": cfg.knee_pitch_deg,
            "sideSign": sp.side_sign,
        }
    manifest["_kinematics"] = kin  # type: ignore[assignment]
    man_path = OUT_DIR / "hexapod_mechanic_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported {len(buckets)} interactive parts -> {glb_path} ({glb_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
