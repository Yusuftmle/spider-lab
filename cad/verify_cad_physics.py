"""
1:1 CAD Fizik, Gercek ST3215 (2.94 Nm + BAM Voltaj) Tork, Darbe & Dinamik Self-Collision Dogrulama Paketi
----------------------------------------------------------------------------------------------------------
Kullanim:
  uv run --with mujoco --with trimesh --with numpy --no-project python -m cad.verify_cad_physics --preset compact
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import mujoco
import numpy as np
import trimesh

from packages.core.actuator_bam import BAMActuatorConfig, HexapodBAMActuatorGroup

from .config import PRESETS, BrainPresetName
from .export_web_skin import generate_full_cad_mjcf
from .parts import get_leg_specs


EXPORTS_DIR = Path(__file__).resolve().parent / "exports"


def _quat_to_euler_deg(quat: np.ndarray) -> Tuple[float, float, float]:
    qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.asin(sinp)
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def _solve_leg_ik(px: float, py: float, pz: float, coxa: float, femur: float, tibia: float) -> Tuple[float, float, float]:
    yaw = max(-0.76, min(0.76, math.atan2(py, max(0.02, px))))
    r_horiz = max(0.015, math.hypot(px, py) - coxa)
    min_r = abs(tibia - femur) + 0.008
    max_r = femur + tibia - 0.006
    d = max(min_r, min(max_r, math.hypot(r_horiz, pz)))
    alpha = math.atan2(pz, r_horiz)
    cos_phi = max(-1.0, min(1.0, (femur * femur + d * d - tibia * tibia) / (2.0 * femur * d)))
    phi = math.acos(cos_phi)
    hip = max(-1.72, min(1.72, -(alpha + phi)))
    cos_psi = max(-1.0, min(1.0, (femur * femur + tibia * tibia - d * d) / (2.0 * femur * tibia)))
    psi = math.acos(cos_psi)
    knee = max(-2.20, min(2.42, math.pi - psi))
    return yaw, hip, knee


def _compute_tripod_targets(
    cfg_preset: BrainPresetName,
    phase: float,
    vx: float,
    vy: float,
    wz: float,
    step_height_m: float = 0.040,
    freq_hz: float = 1.65,
) -> np.ndarray:
    cfg = PRESETS[cfg_preset]
    specs = get_leg_specs(cfg)
    coxa = cfg.coxa_len_mm / 1000.0
    femur = cfg.femur_len_mm / 1000.0
    tibia = cfg.tibia_len_mm / 1000.0
    foot_r = cfg.foot_max_radius_mm / 1000.0

    hip_rad = math.radians(cfg.hip_pitch_deg)
    tw_rad = math.radians(cfg.hip_pitch_deg + cfg.knee_pitch_deg)
    r_nom = coxa + femur * math.cos(hip_rad) + tibia * math.cos(tw_rad)
    stand_z = abs(femur * math.sin(hip_rad) + tibia * math.sin(tw_rad)) + foot_r
    stride_half_dur = 0.25 / max(0.5, freq_hz)
    moving = (math.hypot(vx, vy) + abs(wz) * 0.14) > 0.015

    targets = np.zeros(18, dtype=np.float32)
    for i, sp in enumerate(specs):
        by_rad = math.radians(sp.base_yaw_deg)
        yx, yy = sp.yaw_x / 1000.0, sp.yaw_y / 1000.0
        nom_x = yx + r_nom * math.cos(by_rad)
        nom_y = yy + r_nom * math.sin(by_rad)
        is_b = i in (1, 2, 5)
        lphase = (phase + (0.5 if is_b else 0.0)) % 1.0

        stride_alpha, lift_z = 0.0, 0.0
        if moving:
            if lphase < 0.5:
                u = lphase / 0.5
                stride_alpha = -1.0 + 2.0 * u
                lift_z = -0.002 * math.sin(u * math.pi)
            else:
                u = (lphase - 0.5) / 0.5
                stride_alpha = math.cos(u * math.pi)
                lift_z = step_height_m * math.sin(u * math.pi)

        v_fx = vx - wz * nom_y
        v_fy = vy + wz * nom_x
        fx = nom_x - stride_alpha * v_fx * stride_half_dur
        fy = nom_y - stride_alpha * v_fy * stride_half_dur
        fz_center = -stand_z + lift_z + foot_r

        dx, dy = fx - yx, fy - yy
        cb, sb = math.cos(by_rad), math.sin(by_rad)
        px = dx * cb + dy * sb
        py = -dx * sb + dy * cb
        y_a, h_a, k_a = _solve_leg_ik(px, py, fz_center, coxa, femur, tibia)
        targets[i * 3 + 0] = y_a
        targets[i * 3 + 1] = h_a
        targets[i * 3 + 2] = k_a
    return targets


def _bam_sts3215_cfg(voltage: float = 12.0) -> BAMActuatorConfig:
    return BAMActuatorConfig(
        nominal_voltage=voltage,
        voltage_sag_gain=0.012,
        kt=1.35,
        ke=0.68,
        r_wind=1.10,
        pwm_duty=0.92,
        friction_coulomb=0.030,
        friction_stribeck=0.020,
        stribeck_vel=0.15,
        gear_loss_factor=0.04,
        backlash_half_rad=0.012,
        effort_max=2.94,  # Gercek Feetech/Waveshare ST3215 30 kg.cm stall torku!
        voltage_floor_ratio=0.72,
    )


def _pd_gains() -> Tuple[np.ndarray, np.ndarray]:
    kps = np.tile(np.array([32.0, 42.0, 36.0], dtype=np.float32), 6)
    kds = np.tile(np.array([1.8, 2.2, 2.0], dtype=np.float32), 6)
    return kps, kds


def _init_stand_state(model: mujoco.MjModel, data: mujoco.MjData, preset: BrainPresetName) -> None:
    mujoco.mj_resetData(model, data)
    nom = _compute_tripod_targets(preset, 0.0, 0.0, 0.0, 0.0)
    data.qpos[7:25] = nom
    mujoco.mj_forward(model, data)


def run_test_1_static_balance(preset: BrainPresetName, xml_str: str) -> Dict[str, object]:
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)
    _init_stand_state(model, data, preset)

    bam = HexapodBAMActuatorGroup(18, _bam_sts3215_cfg(12.0))
    bam.reset(data.qpos[7:25])
    kps, kds = _pd_gains()
    nom = _compute_tripod_targets(preset, 0.0, 0.0, 0.0, 0.0)
    dt = float(model.opt.timestep)

    max_tilt = 0.0
    max_tau = 0.0
    for _ in range(int(2.0 / dt)):
        tau = bam.compute_control_torques(nom, data.qpos[7:25], data.qvel[6:24], kps, kds, dt=dt)
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        r, p, _ = _quat_to_euler_deg(data.qpos[3:7])
        max_tilt = max(max_tilt, abs(r), abs(p))
        max_tau = max(max_tau, float(np.max(np.abs(tau))))

    cfg = PRESETS[preset]
    hip_rad = math.radians(cfg.hip_pitch_deg)
    tw_rad = math.radians(cfg.hip_pitch_deg + cfg.knee_pitch_deg)
    expected_z = (abs(cfg.femur_len_mm * math.sin(hip_rad) + cfg.tibia_len_mm * math.sin(tw_rad)) + cfg.foot_max_radius_mm) / 1000.0
    final_z = float(data.qpos[2])
    total_mass_kg = float(np.sum(model.body_mass))
    passed = max_tilt < 2.5 and abs(final_z - expected_z) < 0.005 and max_tau < 1.2
    return {
        "passed": passed,
        "total_mass_kg": round(total_mass_kg, 3),
        "stand_z_m": round(final_z, 4),
        "expected_z_m": round(expected_z, 4),
        "max_tilt_deg": round(max_tilt, 2),
        "static_peak_torque_nm": round(max_tau, 3),
    }


def run_test_2_sts3215_torque_walk_step(preset: BrainPresetName, xml_str: str) -> Dict[str, object]:
    # Sahneye x=0.35..1.40 m arasinda 22 mm beton basamak ekle
    step_xml = xml_str.replace(
        '<geom name="floor"',
        '<geom name="test_step_22mm" type="box" pos="0.88 0 0.011" size="0.52 0.45 0.011" friction="1.25 0.02 0.005" rgba="0.85 0.45 0.12 1"/>\n    <geom name="floor"',
    )
    model = mujoco.MjModel.from_xml_string(step_xml)
    data = mujoco.MjData(model)
    _init_stand_state(model, data, preset)

    bam = HexapodBAMActuatorGroup(18, _bam_sts3215_cfg(12.0))
    bam.reset(data.qpos[7:25])
    kps, kds = _pd_gains()
    dt = float(model.opt.timestep)
    phase = 0.0

    max_tilt = 0.0
    max_tau = 0.0
    min_veff = 12.0

    # Faz A (1.8 s): Duz hizli yuruyus (12V, 2.94 Nm tavan)
    x0 = float(data.qpos[0])
    z0 = float(data.qpos[2])
    for _ in range(int(1.8 / dt)):
        phase = (phase + dt * 1.65) % 1.0
        tgt = _compute_tripod_targets(preset, phase, 0.28, 0.0, 0.0, step_height_m=0.042, freq_hz=1.65)
        tau = bam.compute_control_torques(tgt, data.qpos[7:25], data.qvel[6:24], kps, kds, dt=dt)
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        r, p, _ = _quat_to_euler_deg(data.qpos[3:7])
        max_tilt = max(max_tilt, abs(r), abs(p))
        max_tau = max(max_tau, float(np.max(np.abs(tau))))
        min_veff = min(min_veff, bam.last_effective_voltage)
    dx_flat = float(data.qpos[0]) - x0

    # Faz B (1.4 s): Yerinde pivot donus
    _, _, yaw0 = _quat_to_euler_deg(data.qpos[3:7])
    for _ in range(int(1.4 / dt)):
        phase = (phase + dt * 1.65) % 1.0
        tgt = _compute_tripod_targets(preset, phase, 0.0, 0.0, 0.95, step_height_m=0.040, freq_hz=1.65)
        tau = bam.compute_control_torques(tgt, data.qpos[7:25], data.qvel[6:24], kps, kds, dt=dt)
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        r, p, _ = _quat_to_euler_deg(data.qpos[3:7])
        max_tilt = max(max_tilt, abs(r), abs(p))
        max_tau = max(max_tau, float(np.max(np.abs(tau))))
        min_veff = min(min_veff, bam.last_effective_voltage)
    _, _, yaw1 = _quat_to_euler_deg(data.qpos[3:7])
    dyaw_deg = (yaw1 - yaw0 + 180.0) % 360.0 - 180.0

    # Faz C (2.8 s, Zayif Pil 10.2V Stres Testi!): Basamaga geri hizalanip tirman
    _init_stand_state(model, data, preset)
    data.qpos[0] = 0.08
    mujoco.mj_forward(model, data)
    bam_low = HexapodBAMActuatorGroup(18, _bam_sts3215_cfg(10.2))
    bam_low.reset(data.qpos[7:25])
    phase = 0.0
    max_z_climb = z0
    for _ in range(int(2.8 / dt)):
        phase = (phase + dt * 1.55) % 1.0
        tgt = _compute_tripod_targets(preset, phase, 0.25, 0.0, 0.0, step_height_m=0.056, freq_hz=1.55)
        tau = bam_low.compute_control_torques(tgt, data.qpos[7:25], data.qvel[6:24], kps, kds, dt=dt)
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        r, p, _ = _quat_to_euler_deg(data.qpos[3:7])
        max_tilt = max(max_tilt, abs(r), abs(p))
        max_tau = max(max_tau, float(np.max(np.abs(tau))))
        min_veff = min(min_veff, bam_low.last_effective_voltage)
        max_z_climb = max(max_z_climb, float(data.qpos[2]))

    climb_z_gain = max_z_climb - z0
    passed = dx_flat >= 0.35 and abs(dyaw_deg) >= 35.0 and max_tilt < 14.0 and climb_z_gain >= 0.012 and max_tau <= 2.95
    return {
        "passed": passed,
        "dx_flat_1_8s_m": round(dx_flat, 3),
        "turn_deg_1_4s": round(dyaw_deg, 1),
        "climb_22mm_step_z_gain_m": round(climb_z_gain, 4),
        "max_tilt_deg": round(max_tilt, 2),
        "peak_torque_nm": round(max_tau, 3),
        "torque_limit_nm": 2.94,
        "min_effective_voltage_v": round(min_veff, 2),
    }


def run_test_3_friction_drop_and_push(preset: BrainPresetName, xml_str: str) -> Dict[str, object]:
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)
    _init_stand_state(model, data, preset)
    # 60 mm yuksekten birakma + sonra 0.90 m/s yanal top darbesi
    data.qpos[2] += 0.060
    mujoco.mj_forward(model, data)

    bam = HexapodBAMActuatorGroup(18, _bam_sts3215_cfg(12.0))
    bam.reset(data.qpos[7:25])
    kps, kds = _pd_gains()
    nom = _compute_tripod_targets(preset, 0.0, 0.0, 0.0, 0.0)
    dt = float(model.opt.timestep)

    max_drop_tilt = 0.0
    for _ in range(int(1.2 / dt)):
        tau = bam.compute_control_torques(nom, data.qpos[7:25], data.qvel[6:24], kps, kds, dt=dt)
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        r, p, _ = _quat_to_euler_deg(data.qpos[3:7])
        max_drop_tilt = max(max_drop_tilt, abs(r), abs(p))

    # Yanal darbe (+0.90 m/s anlik hiz darbesi)
    y_before = float(data.qpos[1])
    data.qvel[1] += 0.90
    max_push_tilt = 0.0
    for _ in range(int(1.5 / dt)):
        tau = bam.compute_control_torques(nom, data.qpos[7:25], data.qvel[6:24], kps, kds, dt=dt)
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        r, p, _ = _quat_to_euler_deg(data.qpos[3:7])
        max_push_tilt = max(max_push_tilt, abs(r), abs(p))
    r_end, p_end, _ = _quat_to_euler_deg(data.qpos[3:7])
    end_tilt = max(abs(r_end), abs(p_end))
    lateral_slip_m = abs(float(data.qpos[1]) - y_before)
    passed = max_drop_tilt < 15.0 and max_push_tilt < 24.0 and end_tilt < 4.0 and lateral_slip_m < 0.25
    return {
        "passed": passed,
        "drop_60mm_max_tilt_deg": round(max_drop_tilt, 2),
        "lateral_push_max_tilt_deg": round(max_push_tilt, 2),
        "recovered_tilt_deg": round(end_tilt, 2),
        "lateral_slip_m": round(lateral_slip_m, 3),
    }


def run_test_4_dynamic_self_collision(preset: BrainPresetName, xml_str: str) -> Dict[str, object]:
    """
    Komsu bacak dislamalarini (L1-L2, L2-L3 vb.) kaldirip bacak yaricaplarini gercek 3B kabuk
    kalinligina (coxa/femur r=21mm, tibia r=16mm) sisirerek tam menzil carpismasini MuJoCo'da tarar.
    """
    root = ET.fromstring(xml_str)
    opt = root.find("option")
    if opt is not None:
        opt.set("gravity", "0 0 0")
    torso = root.find(".//body[@name='torso']")
    if torso is not None:
        fj = torso.find("freejoint")
        if fj is not None:
            torso.remove(fj)
        torso.set("pos", "0 0 0.50")

    # Komsu bacak-bacak carpisma dislamalarini sil; sadece ayni bacak ici komsu mafsallari muaf tut
    contact_el = root.find("contact")
    if contact_el is not None:
        for ex in list(contact_el.findall("exclude")):
            b1 = ex.attrib.get("body1", "")
            b2 = ex.attrib.get("body2", "")
            if b1[:2] != b2[:2] and b1 != "torso":
                contact_el.remove(ex)

    # Gercek CAD genisligi kadar kapsul yaricapi ver (plastik zirh zarfi)
    for g in root.findall(".//geom"):
        nm = g.attrib.get("name", "")
        if nm.endswith("_coxa_col") or nm.endswith("_femur_col"):
            g.set("size", "0.021")
        elif nm.endswith("_tibia_col"):
            g.set("size", "0.016")

    scan_xml = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(scan_xml)
    data = mujoco.MjData(model)

    collisions: List[str] = []
    cfg = PRESETS[preset]
    h0 = -math.radians(cfg.hip_pitch_deg)
    k0 = -math.radians(cfg.knee_pitch_deg)

    # Calisma menzili: +-32 deg yaw, +-30 deg hip, +-35 deg knee (hem eszamanli hem zit tripod faz)
    for step_idx in range(200):
        t = step_idx / 199.0 * math.pi * 4.0
        for leg in range(6):
            alt = 1.0 if (leg % 2 == 0) else -1.0
            data.qpos[leg * 3 + 0] = 0.54 * math.sin(t + leg * 0.7) * alt   # +-31 deg yaw
            data.qpos[leg * 3 + 1] = h0 + 0.52 * math.cos(t * 0.8 + leg)    # +-30 deg hip
            data.qpos[leg * 3 + 2] = k0 + 0.60 * math.sin(t * 1.2)          # +-34 deg knee
        mujoco.mj_forward(model, data)
        for ci in range(data.ncon):
            con = data.contact[ci]
            g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1)
            g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2)
            if "floor" in (g1, g2):
                continue
            pair = " <-> ".join(sorted([g1 or "", g2 or ""]))
            if pair not in collisions:
                collisions.append(pair)

    return {
        "passed": len(collisions) == 0,
        "swept_poses": 200,
        "self_collision_pairs": collisions,
    }


def verify_preset(preset: BrainPresetName, *, out_report_path: Path | None = None) -> Dict[str, object]:
    from packages.core.validator import compute_bytes_sha256

    xml_str = generate_full_cad_mjcf(preset)
    xml_sha = compute_bytes_sha256(xml_str.encode("utf-8"))
    report = {
        "preset": preset,
        "model_xml_sha256": xml_sha,
        "test_1_static_balance": run_test_1_static_balance(preset, xml_str),
        "test_2_sts3215_torque_and_step": run_test_2_sts3215_torque_walk_step(preset, xml_str),
        "test_3_friction_drop_and_push": run_test_3_friction_drop_and_push(preset, xml_str),
        "test_4_dynamic_self_collision": run_test_4_dynamic_self_collision(preset, xml_str),
    }
    report["all_passed"] = all(
        report[k]["passed"]
        for k in (
            "test_1_static_balance",
            "test_2_sts3215_torque_and_step",
            "test_3_friction_drop_and_push",
            "test_4_dynamic_self_collision",
        )
    )
    out_path = out_report_path or (EXPORTS_DIR / preset / "PHYSICS_REPORT.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify 1:1 CAD physics in MuJoCo C++ + BAM STS3215")
    parser.add_argument("--preset", choices=["compact", "pi5", "all"], default="compact")
    args = parser.parse_args()

    targets: List[BrainPresetName] = ["compact", "pi5"] if args.preset == "all" else [args.preset]  # type: ignore
    for preset in targets:
        rep = verify_preset(preset)
        print(f"\n=== 1:1 CAD Fizik Dogrulama [{preset}] ===")
        print(json.dumps(rep, indent=2))
        assert rep["all_passed"], f"CAD physics check failed for {preset}!"


if __name__ == "__main__":
    main()
