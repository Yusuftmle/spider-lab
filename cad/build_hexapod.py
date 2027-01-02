"""
Parametrik Hexapod CAD Montaj, BRep Carpisma Kontrolu, Ayri Z=0 Baski Zemini, 180x180 Tablalar ve VTK Studio Render
-----------------------------------------------------------------------------------------------------------------
Kullanim (uv build123d Python 3.12 ortamiyla):
  python -m cad.build_hexapod --preset compact
  python -m cad.build_hexapod --preset all
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import build123d as bd
import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from .components import (
    PRINT_FIT,
    SERVO,
    build_electronics_proxies,
    build_wire_tube,
    build_wiring_harness_tubes,
    load_normalized_sts3215,
    load_passive_horn,
)
from .config import PRESETS, BrainPresetName, HexapodCadConfig
from .parts import (
    build_chassis_parts,
    build_coxa_modular,
    build_femur_modular,
    build_modular_print_parts,
    build_tibia_modular,
    get_leg_specs,
)


CAD_ROOT = Path(__file__).resolve().parent
EXPORTS_DIR = CAD_ROOT / "exports"
RENDERS_DIR = CAD_ROOT / "renders"

# Endustriyel PBR Materyal Paleti (Gercek Mat PETG + Anodize/Paslanmaz Donanim)
PALETTE: Dict[str, Tuple[Tuple[float, float, float], float, float]] = {
    "carbon": ((0.09, 0.10, 0.12), 0.06, 0.72),
    "titanium": ((0.50, 0.55, 0.62), 0.65, 0.30),
    "chrome": ((0.86, 0.89, 0.93), 0.85, 0.20),
    "stainless": ((0.80, 0.83, 0.87), 0.88, 0.24),
    "brass": ((0.88, 0.66, 0.22), 0.84, 0.36),
    "gold": ((0.133, 0.153, 0.188), 0.58, 0.38),
    "servo_dark": ((0.10, 0.11, 0.13), 0.08, 0.50),
    "tpu": ((0.06, 0.065, 0.075), 0.02, 0.88),
    "heatshrink_black": ((0.05, 0.055, 0.065), 0.02, 0.58),
    "cyan": ((0.06, 0.70, 0.84), 0.12, 0.18),
    "amber": ((0.98, 0.56, 0.06), 0.25, 0.15),
    "dark_glass": ((0.015, 0.02, 0.03), 0.08, 0.05),
    "smoked_glass": ((0.065, 0.085, 0.115), 0.38, 0.06),
    "lipo_blue": ((0.14, 0.32, 0.62), 0.14, 0.42),
    "pcb_green": ((0.09, 0.44, 0.24), 0.20, 0.38),
    "pcb_blue": ((0.08, 0.24, 0.54), 0.18, 0.36),
    "term_green": ((0.12, 0.60, 0.26), 0.04, 0.42),
    "pcb_black": ((0.08, 0.10, 0.11), 0.16, 0.42),
    "pcb_purple": ((0.38, 0.16, 0.54), 0.18, 0.36),
    "pcb_red": ((0.68, 0.12, 0.14), 0.18, 0.36),
    "metal_alu": ((0.76, 0.78, 0.82), 0.85, 0.22),
    "xt60_yellow": ((0.95, 0.72, 0.06), 0.06, 0.40),
    "jst_white": ((0.92, 0.92, 0.90), 0.04, 0.45),
    "wire_blue": ((0.10, 0.65, 1.00), 0.05, 0.35),
    "wire_gold": ((1.00, 0.78, 0.10), 0.05, 0.35),
    "wire_red": ((0.95, 0.18, 0.16), 0.05, 0.35),
    "wire_black": ((0.08, 0.09, 0.10), 0.04, 0.50),
    "wire_green": ((0.16, 0.86, 0.42), 0.05, 0.35),
    "wire_uart": ((0.72, 0.35, 0.96), 0.05, 0.35),
    "bed_grid": ((0.22, 0.26, 0.32), 0.08, 0.72),
}


@dataclass
class AssemblyBundle:
    preset: BrainPresetName
    cfg: HexapodCadConfig
    torso_z_mm: float
    groups: List[Tuple[str, bd.Shape, str]]
    printable_parts: Dict[str, bd.Shape]
    checks: Dict[str, float]
    l2_servos: List[bd.Shape]


def _compute_stand_height_mm(cfg: HexapodCadConfig) -> float:
    hip_rad = math.radians(cfg.hip_pitch_deg)
    tibia_world_rad = math.radians(cfg.hip_pitch_deg + cfg.knee_pitch_deg)
    dz_femur = cfg.femur_len_mm * math.sin(hip_rad)
    dz_tibia = cfg.tibia_len_mm * math.sin(tibia_world_rad)
    return abs(dz_femur + dz_tibia) + cfg.foot_max_radius_mm


def assemble_hexapod(
    preset: BrainPresetName,
    explode_top_z: float = 0.0,
    include_wires: bool = True,
) -> AssemblyBundle:
    cfg = PRESETS[preset]
    sts_norm = load_normalized_sts3215()
    passive_horn = load_passive_horn()
    stand_z = _compute_stand_height_mm(cfg)

    chassis = build_chassis_parts(cfg)
    coxa_parts = build_coxa_modular(cfg)
    femur_parts = build_femur_modular(cfg)
    tibia_parts = build_tibia_modular(cfg)
    electronics = build_electronics_proxies(cfg)
    wires = build_wiring_harness_tubes(cfg) if include_wires else {}

    groups: List[Tuple[str, bd.Shape, str]] = []

    def add_torso(name: str, shape: bd.Shape, mat: str, extra_z: float = 0.0, extra_x: float = 0.0) -> None:
        groups.append((name, shape.translate((extra_x, 0.0, stand_z + extra_z)), mat))

    bolt_lift = explode_top_z + (16.0 if explode_top_z > 0.0 else 0.0)
    shelf_lift = explode_top_z * 0.56
    tray_lift = explode_top_z * 0.34
    pcb_lift = explode_top_z * 0.42
    pod_lift_x = explode_top_z * 0.32 if explode_top_z > 0.0 else 0.0

    # 1. Govde Modulleri
    add_torso("chassis_lower", chassis["chassis_lower"], "carbon")
    add_torso("visor_pod", chassis["visor_pod"], "carbon", extra_x=pod_lift_x)
    add_torso("chassis_top", chassis["chassis_top"], "carbon", extra_z=explode_top_z)
    add_torso("skid_rails", chassis["skid_rails"], "tpu", extra_z=-explode_top_z * 0.25)
    if "lipo_door" in chassis:
        add_torso("lipo_door", chassis["lipo_door"], "titanium", extra_z=-explode_top_z * 0.16)
    if "tpu_seals" in chassis:
        add_torso("tpu_seals", chassis["tpu_seals"], "tpu", extra_x=-pod_lift_x * 0.8)
    if "rear_usbc_door" in chassis:
        add_torso("rear_usbc_door", chassis["rear_usbc_door"], "tpu", extra_x=-pod_lift_x * 0.9)
    add_torso("titanium_lower_trim", chassis["titanium_lower_trim"], "titanium", extra_x=pod_lift_x)
    add_torso("titanium_lid_trim", chassis["titanium_lid_trim"], "titanium", extra_z=explode_top_z)
    add_torso("chrome_lower_trim", chassis["chrome_lower_trim"], "chrome", extra_x=pod_lift_x)
    add_torso("chrome_lid_fasteners", chassis["chrome_lid_fasteners"], "stainless", extra_z=bolt_lift)
    if "brass_inserts_lower" in chassis:
        add_torso("brass_inserts_lower", chassis["brass_inserts_lower"], "brass")
    if "brass_inserts_visor" in chassis:
        add_torso("brass_inserts_visor", chassis["brass_inserts_visor"], "brass", extra_x=pod_lift_x)
    if "brass_inserts_tray" in chassis:
        add_torso("brass_inserts_tray", chassis["brass_inserts_tray"], "brass", extra_z=tray_lift)
    if "brass_inserts_shelf" in chassis:
        add_torso("brass_inserts_shelf", chassis["brass_inserts_shelf"], "brass", extra_z=shelf_lift)
    if "fasteners_tray" in chassis:
        add_torso("fasteners_tray", chassis["fasteners_tray"], "stainless", extra_z=tray_lift + (6.0 if explode_top_z > 0.0 else 0.0))
    if "fasteners_shelf" in chassis:
        add_torso("fasteners_shelf", chassis["fasteners_shelf"], "stainless", extra_z=shelf_lift + (6.0 if explode_top_z > 0.0 else 0.0))
    add_torso("gold_lower_trim", chassis["gold_lower_trim"], "gold")
    if "gold_visor_trim" in chassis:
        add_torso("gold_visor_trim", chassis["gold_visor_trim"], "gold", extra_x=pod_lift_x)
    add_torso("gold_lid_trim", chassis["gold_lid_trim"], "gold", extra_z=explode_top_z)
    add_torso("cyan_lower_optics", chassis["cyan_lower_optics"], "cyan", extra_x=pod_lift_x)
    add_torso("cyan_lid_optics", chassis["cyan_lid_optics"], "cyan", extra_z=explode_top_z)
    if "diag_led_sys" in chassis:
        add_torso("diag_led_sys", chassis["diag_led_sys"], "cyan", extra_z=explode_top_z)
    if "diag_led_warn" in chassis:
        add_torso("diag_led_warn", chassis["diag_led_warn"], "amber", extra_z=explode_top_z)
    add_torso("amber_optics", chassis["amber_optics"], "amber", extra_x=pod_lift_x)
    add_torso("dark_optics", chassis["dark_optics"], "dark_glass", extra_x=pod_lift_x)
    if "smoked_lid_optics" in chassis:
        add_torso("smoked_lid_optics", chassis["smoked_lid_optics"], "smoked_glass", extra_z=explode_top_z)
    if "smoked_lower_optics" in chassis:
        add_torso("smoked_lower_optics", chassis["smoked_lower_optics"], "smoked_glass", extra_x=pod_lift_x * 0.2)
    visor_leds = [sh for k, sh in chassis.items() if k.startswith("visor_led_")]
    if visor_leds:
        add_torso("visor_leds", bd.Compound(visor_leds), "cyan", extra_x=pod_lift_x)
    add_torso("brain_tray", chassis["brain_tray"], "titanium", extra_z=tray_lift)
    add_torso("bus_bridge", chassis["bus_bridge"], "titanium", extra_z=shelf_lift)

    # 2. Ic Elektronik (Gercek Datasheet / STEP + Detayli BRep Modelleri)
    vis_layers = electronics.get("_visual_layers")
    if vis_layers:
        lift_map = {
            "lipo": (0.0, 0.0),
            "pcb": (pcb_lift, 0.0),
            "shelf": (shelf_lift + (2.0 if explode_top_z > 0.0 else 0.0), 0.0),
            "visor": (0.0, pod_lift_x),
            "lid": (explode_top_z, 0.0),
            "lower": (0.0, 0.0),
        }
        for vname, vsh, vmat, lgrp in vis_layers:  # type: ignore[misc]
            ez, ex = lift_map.get(lgrp, (pcb_lift, 0.0))
            add_torso(vname, vsh, vmat, extra_z=ez, extra_x=ex)
    else:
        add_torso("lipo_3s", electronics["lipo_3s"], "lipo_blue")
        add_torso("brain_pcb", electronics["brain_pcb"], "pcb_green", extra_z=pcb_lift)

    for k, sh in electronics.items():
        if k in ("lipo_3s", "brain_pcb", "_visual_layers"):
            continue
        if vis_layers and k in (
            "ubec_5v", "imu_mpu6050", "tca9548a_mux", "waveshare_bus_adapter",
            "tof_front_l", "tof_front_r", "cam_ov2640", "cam_rgb_wide", "cam_mlx90640",
            "tof_side_l", "tof_side_r",
        ):
            continue
        if "bus_adapter" in k:
            mat, ez, ex = "pcb_green", shelf_lift + (2.0 if explode_top_z > 0.0 else 0.0), 0.0
        elif "cooler" in k:
            mat, ez, ex = "chrome", pcb_lift, 0.0
        elif "ubec" in k:
            mat, ez, ex = "pcb_red", pcb_lift, 0.0
        elif "mux" in k or "imu" in k:
            mat, ez, ex = "pcb_purple", pcb_lift, 0.0
        else:
            mat, ez, ex = "titanium", 0.0, pod_lift_x
        add_torso(f"elec_{k}", sh, mat, extra_z=ez, extra_x=ex)

    if include_wires:
        add_torso("wire_ch1_left", wires["wire_ch1_left"], "wire_blue", extra_z=0.0)
        add_torso("wire_ch2_right", wires["wire_ch2_right"], "wire_gold", extra_z=0.0)
        add_torso("wire_power", wires["wire_power"], "wire_red", extra_z=explode_top_z * 0.12)
        if "wire_gnd" in wires:
            add_torso("wire_gnd", wires["wire_gnd"], "wire_black", extra_z=explode_top_z * 0.12)
        add_torso("wire_i2c", wires["wire_i2c"], "wire_green", extra_z=explode_top_z * 0.10)
        if "wire_uart" in wires:
            add_torso("wire_uart", wires["wire_uart"], "wire_uart", extra_z=explode_top_z * 0.14)

    # 3. 6 Bacak + 18 Gercek STS3215 Servo + Passive_Horn_01
    specs = get_leg_specs(cfg)
    hip_world_rot_y = -cfg.hip_pitch_deg
    knee_world_rot_y = -(cfg.hip_pitch_deg + cfg.knee_pitch_deg)
    hip_rad = math.radians(cfg.hip_pitch_deg)

    knee_x_in_yaw = cfg.coxa_len_mm + cfg.femur_len_mm * math.cos(hip_rad)
    knee_z_in_yaw = cfg.femur_len_mm * math.sin(hip_rad)

    yaw_servos: List[bd.Shape] = []
    hip_servos: List[bd.Shape] = []
    knee_servos: List[bd.Shape] = []
    l2_servos: List[bd.Shape] = []
    passive_horns: List[bd.Shape] = []

    for sp in specs:
        y_srv = sts_norm.rotate(bd.Axis.Z, sp.servo_orient_deg).translate((sp.yaw_x, sp.yaw_y, stand_z))
        yaw_servos.append(y_srv)
        # Yaw alt yuzeyinde Passive_Horn_01 (-18.2 mm)
        ph_yaw = passive_horn.rotate(bd.Axis.X, 180.0).translate((sp.yaw_x, sp.yaw_y, stand_z - SERVO.horn_face_half_span_mm))
        passive_horns.append(ph_yaw)

        def place_yaw_frame(sh: bd.Shape, px: float = 0.0, pz: float = 0.0, ry: float = 0.0) -> bd.Shape:
            return (
                sh.rotate(bd.Axis.Y, ry)
                .translate((px, 0.0, pz))
                .rotate(bd.Axis.Z, sp.base_yaw_deg)
                .translate((sp.yaw_x, sp.yaw_y, stand_z))
            )

        # Coxa Clamshell + Hip STS3215
        groups.append((f"{sp.name}_coxa_bot", place_yaw_frame(coxa_parts["coxa_bot"]), "carbon"))
        groups.append((f"{sp.name}_coxa_top", place_yaw_frame(coxa_parts["coxa_top"]), "carbon"))
        groups.append((f"{sp.name}_coxa_gold", place_yaw_frame(coxa_parts["coxa_gold"]), "gold"))
        groups.append((f"{sp.name}_coxa_chrome", place_yaw_frame(coxa_parts["coxa_chrome"]), "chrome"))
        hip_srv_placed = place_yaw_frame(sts_norm.rotate(bd.Axis.X, -90.0), px=cfg.coxa_len_mm)
        hip_servos.append(hip_srv_placed)

        # Femur L/R + Citcit Kapak + Knee STS3215
        groups.append((f"{sp.name}_femur_l", place_yaw_frame(femur_parts["femur_l"], cfg.coxa_len_mm, 0.0, hip_world_rot_y), "carbon"))
        groups.append((f"{sp.name}_femur_r", place_yaw_frame(femur_parts["femur_r"], cfg.coxa_len_mm, 0.0, hip_world_rot_y), "carbon"))
        groups.append((f"{sp.name}_femur_spine", place_yaw_frame(femur_parts["femur_spine"], cfg.coxa_len_mm, 0.0, hip_world_rot_y), "carbon"))
        groups.append((f"{sp.name}_femur_gold", place_yaw_frame(femur_parts["femur_standoffs"], cfg.coxa_len_mm, 0.0, hip_world_rot_y), "gold"))
        groups.append((f"{sp.name}_femur_chrome", place_yaw_frame(femur_parts["femur_chrome"], cfg.coxa_len_mm, 0.0, hip_world_rot_y), "chrome"))
        groups.append((f"{sp.name}_femur_cyan", place_yaw_frame(femur_parts["femur_cyan"], cfg.coxa_len_mm, 0.0, hip_world_rot_y), "titanium"))

        knee_srv_in_femur = sts_norm.rotate(bd.Axis.X, -90.0).translate((cfg.femur_len_mm, 0.0, 0.0))
        knee_srv_placed = place_yaw_frame(knee_srv_in_femur, cfg.coxa_len_mm, 0.0, hip_world_rot_y)
        knee_servos.append(knee_srv_placed)

        # Knee Passive_Horn_01 (-Y tarafinda, tibia ile birlikte doner)
        ph_knee_local = passive_horn.rotate(bd.Axis.X, 90.0).translate((0.0, -SERVO.horn_face_half_span_mm, 0.0))

        if sp.name == "L2":
            l2_servos.extend([y_srv, hip_srv_placed, knee_srv_placed])

        # Tibia L/R + TPU Claw Boot
        groups.append((f"{sp.name}_tibia_l", place_yaw_frame(tibia_parts["tibia_l"], knee_x_in_yaw, knee_z_in_yaw, knee_world_rot_y), "carbon"))
        groups.append((f"{sp.name}_tibia_r", place_yaw_frame(tibia_parts["tibia_r"], knee_x_in_yaw, knee_z_in_yaw, knee_world_rot_y), "carbon"))
        groups.append((f"{sp.name}_tibia_ti", place_yaw_frame(tibia_parts["tibia_titanium"], knee_x_in_yaw, knee_z_in_yaw, knee_world_rot_y), "titanium"))
        groups.append((f"{sp.name}_tibia_gold", place_yaw_frame(tibia_parts["tibia_gold"], knee_x_in_yaw, knee_z_in_yaw, knee_world_rot_y), "gold"))
        groups.append((f"{sp.name}_tibia_chrome", place_yaw_frame(tibia_parts["tibia_chrome"] + ph_knee_local, knee_x_in_yaw, knee_z_in_yaw, knee_world_rot_y), "chrome"))
        groups.append((f"{sp.name}_tibia_cyan", place_yaw_frame(tibia_parts["tibia_cyan"], knee_x_in_yaw, knee_z_in_yaw, knee_world_rot_y), "titanium"))
        groups.append((f"{sp.name}_tpu_foot", place_yaw_frame(tibia_parts["tpu_foot"], knee_x_in_yaw, knee_z_in_yaw, knee_world_rot_y), "tpu"))

    groups.append(("servos_yaw", bd.Compound(yaw_servos), "servo_dark"))
    groups.append(("servos_hip", bd.Compound(hip_servos), "servo_dark"))
    groups.append(("servos_knee", bd.Compound(knee_servos), "servo_dark"))
    groups.append(("passive_horns", bd.Compound(passive_horns), "chrome"))

    # 4. Kapsamli BRep Mesafe / Carpisma Kontrolleri (Datasheet + Kablo Koridorlari)
    l1_srv, r1_srv, l2_srv, l3_srv, r3_srv = yaw_servos[0], yaw_servos[1], yaw_servos[2], yaw_servos[4], yaw_servos[5]
    bus_shape = electronics["waveshare_bus_adapter"]
    top_elec_shape = electronics.get("pi5_cooler") or bus_shape

    # Yardimci PCB ikili minimum mesafe hesabi
    elec_keys = [k for k in ("brain_pcb", "ubec_5v", "imu_mpu6050", "tca9548a_mux", "waveshare_bus_adapter") if k in electronics]
    min_pcb_gap = min(
        electronics[elec_keys[i]].distance_to(electronics[elec_keys[j]])
        for i in range(len(elec_keys))
        for j in range(i + 1, len(elec_keys))
    )
    front_sensors = bd.Compound([electronics["tof_front_l"], electronics["tof_front_r"], electronics["cam_mlx90640"]])
    checks = {
        "yaw_L1_L2_clearance_mm": round(l1_srv.distance_to(l2_srv), 2),
        "yaw_L2_L3_clearance_mm": round(l2_srv.distance_to(l3_srv), 2),
        "yaw_L1_R1_wiring_corridor_mm": round(l1_srv.distance_to(r1_srv), 2),
        "yaw_L3_R3_wiring_corridor_mm": round(l3_srv.distance_to(r3_srv), 2),
        "yaw_L1_to_lipo_mm": round(l1_srv.distance_to(electronics["lipo_3s"].translate((0, 0, stand_z))), 2),
        "yaw_L2_to_brain_mm": round(l2_srv.distance_to(electronics["brain_pcb"].translate((0, 0, stand_z))), 2),
        "hip_to_knee_servo_bridge_mm": round(hip_servos[0].distance_to(knee_servos[0]), 2),
        "hip_servo_to_yaw_servo_mm": round(hip_servos[0].distance_to(l1_srv), 2),
        "lipo_to_brain_tray_mm": round(electronics["lipo_3s"].distance_to(chassis["brain_tray"]), 2),
        "electronics_pairwise_min_gap_mm": round(min_pcb_gap, 2),
        "bus_adapter_to_yaw_servos_mm": round(bus_shape.translate((0, 0, stand_z)).distance_to(bd.Compound(yaw_servos)), 2),
        "brain_to_lid_clearance_mm": round(top_elec_shape.distance_to(chassis["chassis_top"]), 2),
        "front_sensor_to_yaw_L1_mm": round(front_sensors.translate((0, 0, stand_z)).distance_to(l1_srv), 2),
        "stand_belly_height_mm": round(stand_z - (cfg.wing_body_height_mm / 2.0 + cfg.skid_rail_thickness_mm), 2),
    }

    printable = build_modular_print_parts(cfg)

    return AssemblyBundle(
        preset=preset,
        cfg=cfg,
        torso_z_mm=stand_z,
        groups=groups,
        printable_parts=printable,
        checks=checks,
        l2_servos=l2_servos,
    )


def _pack_shapes_180mm(
    items: List[Tuple[str, bd.Shape, int]],
    max_xy: float = PRINT_FIT.plate_max_xy_mm,
    gap: float = 6.0,
) -> List[Tuple[str, bd.Shape, List[str], Tuple[float, float, float]]]:
    """Parcalari Z=0 uzerinde en fazla max_xy x max_xy (180x180 mm) tablalar halinde otomatik dizer."""
    expanded: List[Tuple[str, bd.Shape]] = []
    for name, sh, count in items:
        for k in range(count):
            tag = name if count == 1 else f"{name}#{k + 1}"
            expanded.append((tag, sh))

    plates: List[List[Tuple[str, bd.Shape, bd.BoundBox]]] = []
    cur: List[Tuple[str, bd.Shape, bd.BoundBox]] = []
    cur_x = 0.0
    cur_y = 0.0
    row_h = 0.0

    for name, sh in expanded:
        bb = sh.bounding_box()
        sx, sy = bb.size.X, bb.size.Y
        # Gerekirse 90 deg dondurup 180mm icine sigdir
        if sx > max_xy - 2.0 and sy <= max_xy - 2.0:
            sh = sh.rotate(bd.Axis.Z, 90.0)
            bb = sh.bounding_box()
            sx, sy = bb.size.X, bb.size.Y

        if cur and (cur_x + sx > max_xy - 4.0):
            cur_x = 0.0
            cur_y += row_h + gap
            row_h = 0.0

        if cur and (cur_y + sy > max_xy - 4.0):
            plates.append(cur)
            cur = []
            cur_x, cur_y, row_h = 0.0, 0.0, 0.0

        placed = sh.translate((cur_x - bb.min.X, cur_y - bb.min.Y, -bb.min.Z))
        cur.append((name, placed, placed.bounding_box()))
        cur_x += sx + gap
        row_h = max(row_h, sy)

    if cur:
        plates.append(cur)

    packed: List[Tuple[str, bd.Shape, List[str], Tuple[float, float, float]]] = []
    for idx, grp in enumerate(plates):
        comp = bd.Compound([s for _, s, _ in grp])
        bb = comp.bounding_box()
        centered = comp.translate((-(bb.min.X + bb.max.X) / 2.0, -(bb.min.Y + bb.max.Y) / 2.0, -bb.min.Z))
        bb2 = centered.bounding_box()
        packed.append(
            (
                f"plate_{idx}",
                centered,
                [n for n, _, _ in grp],
                (round(bb2.size.X, 1), round(bb2.size.Y, 1), round(bb2.size.Z, 1)),
            )
        )
    return packed


def export_bundle(bundle: AssemblyBundle) -> Dict[str, object]:
    out_dir = EXPORTS_DIR / bundle.preset
    asm_dir = out_dir / "assembly"
    print_dir = out_dir / "print_parts"
    plates_dir = out_dir / "print_plates"
    legacy_parts_dir = out_dir / "parts"

    for d in (asm_dir, print_dir, plates_dir, legacy_parts_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Eski kalinti dosyalar temizlenir (ozellikle eski tek-parca ve tpu_claw_foot kalintilari!)
    for d in (print_dir, plates_dir, legacy_parts_dir):
        for old_f in d.glob("*.st*"):
            old_f.unlink()

    # 1. Her parca ayri Z=0 duz zemininde STL + STEP ihraci + su gecirmezlik (watertight) testi
    mults = {
        "00_TEST_COUPON": 0,
        "01_CH_LOWER": 1, "02_VISOR_POD": 1, "03_BRAIN_SLED": 1, "03B_BUS_SHELF": 1,
        "04_CH_TOP_LID": 1, "05_SKID_RAILS": 1, "14_LIPO_SNAP_DOOR": 1,
        "06_COXA_BOT": 6, "07_COXA_TOP": 6,
        "08_FEMUR_L": 6, "09_FEMUR_R": 6, "10_FEMUR_SPINE_SNAP": 6,
        "11_TIBIA_L": 6, "12_TIBIA_R": 6, "13_FOOT_TPU_CLAW": 6,
    }
    printed_mass_g = 0.0
    parts_meta: Dict[str, Dict[str, object]] = {}
    for pname, pshape in bundle.printable_parts.items():
        stl_path = print_dir / f"{pname}.stl"
        step_path = print_dir / f"{pname}.step"
        bd.export_stl(pshape, str(stl_path))
        bd.export_step(pshape, str(step_path))
        # Geriye uyumlu parts/ klasorune de kopyala
        (legacy_parts_dir / f"{pname}.stl").write_bytes(stl_path.read_bytes())

        bb = pshape.bounding_box()
        assert abs(bb.min.Z) < 0.05, f"{pname} baski zeminine (Z=0) oturmamis: min.Z={bb.min.Z}"
        tm = trimesh.load_mesh(str(stl_path))
        vol_cm3 = abs(float(pshape.volume)) / 1000.0
        printed_mass_g += vol_cm3 * 1.25 * mults.get(pname, 0)
        parts_meta[pname] = {
            "qty": mults.get(pname, 1),
            "bbox_mm": [round(bb.size.X, 2), round(bb.size.Y, 2), round(bb.size.Z, 2)],
            "min_z_mm": round(bb.min.Z, 3),
            "watertight": bool(tm.is_watertight),
            "mass_solid_1pc_g": round(vol_cm3 * 1.25, 1),
        }

    # 2. 180 x 180 mm Evrensel Yazici Tablalari (print_plates/)
    pp = bundle.printable_parts
    plate_specs = [
        ("Plate_00_Test_Kuponu", [("00_TEST_COUPON", pp["00_TEST_COUPON"], 1)], 1),
        ("Plate_01_Govde_AnaTekne", [("01_CH_LOWER", pp["01_CH_LOWER"], 1)], 1),
        ("Plate_02_Kapak_Vizor_Kizak", [
            ("04_CH_TOP_LID", pp["04_CH_TOP_LID"], 1),
            ("02_VISOR_POD", pp["02_VISOR_POD"], 1),
            ("03_BRAIN_SLED", pp["03_BRAIN_SLED"], 1),
            ("03B_BUS_SHELF", pp["03B_BUS_SHELF"], 1),
            ("14_LIPO_SNAP_DOOR", pp["14_LIPO_SNAP_DOOR"], 1),
        ], 1),
        ("Plate_03_1x_Bacak_Seti", [
            ("06_COXA_BOT", pp["06_COXA_BOT"], 1),
            ("07_COXA_TOP", pp["07_COXA_TOP"], 1),
            ("08_FEMUR_L", pp["08_FEMUR_L"], 1),
            ("09_FEMUR_R", pp["09_FEMUR_R"], 1),
            ("10_FEMUR_SPINE_SNAP", pp["10_FEMUR_SPINE_SNAP"], 1),
            ("11_TIBIA_L", pp["11_TIBIA_L"], 1),
            ("12_TIBIA_R", pp["12_TIBIA_R"], 1),
        ], 6),
        ("Plate_04_TPU_Ayak_ve_Kizak", [
            ("05_SKID_RAILS", pp["05_SKID_RAILS"], 1),
            ("13_FOOT_TPU_CLAW", pp["13_FOOT_TPU_CLAW"], 6),
        ], 1),
    ]
    plates_meta: Dict[str, Dict[str, object]] = {}
    for base_name, item_list, repeat_count in plate_specs:
        packed_list = _pack_shapes_180mm(item_list, max_xy=PRINT_FIT.plate_max_xy_mm, gap=5.5)
        for sub_idx, (_, comp_sh, item_names, size_xyz) in enumerate(packed_list):
            pname = base_name if len(packed_list) == 1 else f"{base_name}_{chr(65 + sub_idx)}"
            out_stl = plates_dir / f"{pname}.stl"
            bd.export_stl(comp_sh, str(out_stl))
            if size_xyz[0] > PRINT_FIT.plate_max_xy_mm + 2.5 or size_xyz[1] > PRINT_FIT.plate_max_xy_mm + 2.5:
                print(f"[UYARI] {pname} ({size_xyz[0]}x{size_xyz[1]}mm) 180mm tablada capraz yerlestirilmeli (pi5 preset)!")
            plates_meta[pname] = {
                "print_repeats": repeat_count,
                "bbox_mm": list(size_xyz),
                "parts": item_names,
                "material": "TPU 95A" if "TPU" in pname else "Duz PETG (Karbonsuz!)",
            }

    # 3. Tam Montaj STEP ve Renkli GLB (assembly/ + ust dizin kopyasi)
    all_shapes = [sh for _, sh, _ in bundle.groups]
    asm_step = asm_dir / f"hexapod_{bundle.preset}_assembly.step"
    bd.export_step(bd.Compound(all_shapes), str(asm_step))
    (out_dir / f"hexapod_{bundle.preset}_assembly.step").write_bytes(asm_step.read_bytes())

    scene = trimesh.Scene()
    tmp_stl = out_dir / "_tmp_export.stl"
    pbr_cache: Dict[str, PBRMaterial] = {}
    for idx, (gname, sh, mat_key) in enumerate(bundle.groups):
        tol = 0.14 if (gname.startswith("wire_") or mat_key in ("gold", "brass", "stainless")) else 0.08
        ang_tol = 0.45 if gname.startswith("wire_") else 0.25
        bd.export_stl(sh, str(tmp_stl), tolerance=tol, angular_tolerance=ang_tol)
        rd = vtk.vtkSTLReader()
        rd.SetFileName(str(tmp_stl))
        nm = vtk.vtkPolyDataNormals()
        nm.SetInputConnection(rd.GetOutputPort())
        nm.SetFeatureAngle(35.0)
        nm.SplittingOn()
        nm.ConsistencyOn()
        nm.ComputePointNormalsOn()
        nm.ComputeCellNormalsOff()
        nm.Update()
        pd = nm.GetOutput()

        pts = vtk_to_numpy(pd.GetPoints().GetData()).astype(np.float64)
        nrm = vtk_to_numpy(pd.GetPointData().GetNormals()).astype(np.float64)
        n_len = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.divide(nrm, np.maximum(n_len, 1e-8))
        polys = vtk_to_numpy(pd.GetPolys().GetConnectivityArray()).reshape(-1, 3)

        if mat_key not in pbr_cache:
            rgb, metal, rough = PALETTE[mat_key]
            lin_rgb = [round(max(0.0, min(1.0, c)) ** 2.2, 5) for c in rgb]
            pbr_cache[mat_key] = PBRMaterial(
                name=mat_key,
                baseColorFactor=lin_rgb + [1.0],
                metallicFactor=float(metal),
                roughnessFactor=float(rough),
                emissiveFactor=[round(c * 0.25, 4) for c in lin_rgb] if mat_key in ("cyan", "amber") else [0.0, 0.0, 0.0],
                doubleSided=False,
            )

        tm = trimesh.Trimesh(vertices=pts, faces=polys, vertex_normals=nrm, process=False)
        tm.visual = trimesh.visual.TextureVisuals(material=pbr_cache[mat_key])
        scene.add_geometry(tm, node_name=f"{idx:02d}_{gname}")
    if tmp_stl.exists():
        tmp_stl.unlink()
    asm_glb = asm_dir / f"hexapod_{bundle.preset}_assembly.glb"
    scene.export(str(asm_glb))
    (out_dir / f"hexapod_{bundle.preset}_assembly.glb").write_bytes(asm_glb.read_bytes())

    servo_mass_g = 18 * 55.0
    lipo_mass_g = 126.0 if bundle.preset == "compact" else 190.0
    elec_mass_g = 85.0 if bundle.preset == "compact" else 185.0
    fasteners_g = 90.0 if bundle.preset == "compact" else 95.0
    realistic_print_g = (printed_mass_g / 1.25) * 0.85
    total_mass_g = realistic_print_g + servo_mass_g + lipo_mass_g + elec_mass_g + fasteners_g

    bb_all = bd.Compound(all_shapes).bounding_box()
    stats = {
        "solid_100_parts_mass_g": round(printed_mass_g, 1),
        "realistic_print_35pct_mass_g": round(realistic_print_g, 1),
        "total_estimated_mass_g": round(total_mass_g, 1),
        "overall_bbox_mm": (round(bb_all.size.X, 1), round(bb_all.size.Y, 1), round(bb_all.size.Z, 1)),
    }
    manifest = {"preset": bundle.preset, "checks": bundle.checks, "stats": stats, "parts": parts_meta, "plates": plates_meta}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return stats


def _render_vtk_scene(
    groups: List[Tuple[str, bd.Shape, str]],
    out_png: Path,
    cam_pos: Tuple[float, float, float],
    focal: Tuple[float, float, float],
    size: Tuple[int, int] = (1600, 1000),
    show_floor: bool = True,
    floor_half: float = 480.0,
) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(*size)
    rw.SetMultiSamples(4)

    ren = vtk.vtkRenderer()
    ren.SetBackground(0.08, 0.095, 0.12)
    ren.SetBackground2(0.18, 0.21, 0.27)
    ren.GradientBackgroundOn()
    ren.AutomaticLightCreationOff()
    ren.UseFXAAOn()
    rw.AddRenderer(ren)

    lights = [
        ((380, -320, 480), (1.0, 0.98, 0.94), 2.1),
        ((-360, 320, 320), (0.72, 0.88, 1.0), 1.4),
        ((0, -350, -60), (0.95, 0.78, 0.56), 0.75),
        ((0, 0, 560), (0.92, 0.95, 1.0), 0.95),
    ]
    for lpos, lcol, lint in lights:
        lt = vtk.vtkLight()
        lt.SetPosition(*lpos)
        lt.SetFocalPoint(*focal)
        lt.SetColor(*lcol)
        lt.SetIntensity(lint)
        ren.AddLight(lt)

    if show_floor:
        pl = vtk.vtkPlaneSource()
        pl.SetOrigin(-floor_half, -floor_half, -0.4)
        pl.SetPoint1(floor_half, -floor_half, -0.4)
        pl.SetPoint2(-floor_half, floor_half, -0.4)
        res = max(18, int(round(floor_half / 20.0)))
        pl.SetXResolution(res)
        pl.SetYResolution(res)
        pm = vtk.vtkPolyDataMapper()
        pm.SetInputConnection(pl.GetOutputPort())
        pa = vtk.vtkActor()
        pa.SetMapper(pm)
        pa.GetProperty().SetColor(0.14, 0.16, 0.19)
        pa.GetProperty().SetEdgeVisibility(True)
        pa.GetProperty().SetEdgeColor(0.22, 0.25, 0.30)
        pa.GetProperty().SetOpacity(0.95)
        ren.AddActor(pa)

    tmp_stl = out_png.parent / "_tmp_vtk.stl"
    for gname, sh, mat_key in groups:
        tol = 0.14 if (gname.startswith("wire_") or mat_key in ("gold", "brass", "stainless")) else 0.08
        ang_tol = 0.45 if gname.startswith("wire_") else 0.25
        bd.export_stl(sh, str(tmp_stl), tolerance=tol, angular_tolerance=ang_tol)
        rd = vtk.vtkSTLReader()
        rd.SetFileName(str(tmp_stl))
        rd.Update()
        pd = vtk.vtkPolyData()
        pd.DeepCopy(rd.GetOutput())
        nm = vtk.vtkPolyDataNormals()
        nm.SetInputData(pd)
        nm.SetFeatureAngle(35.0)
        nm.SplittingOn()
        mp = vtk.vtkPolyDataMapper()
        mp.SetInputConnection(nm.GetOutputPort())
        ac = vtk.vtkActor()
        ac.SetMapper(mp)
        rgb, metal, rough = PALETTE[mat_key]
        prop = ac.GetProperty()
        prop.SetColor(*rgb)
        prop.SetInterpolationToPBR()
        prop.SetMetallic(metal)
        prop.SetRoughness(rough)
        if mat_key in ("cyan", "amber"):
            prop.SetEmissiveFactor(*rgb)
        if gname.startswith("ghost_"):
            prop.SetOpacity(0.24)
        ren.AddActor(ac)

    if tmp_stl.exists():
        tmp_stl.unlink()

    cam = ren.GetActiveCamera()
    cam.SetViewAngle(32.0)
    cam.SetPosition(*cam_pos)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(0, 0, 1)
    ren.ResetCameraClippingRange()
    rw.Render()

    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.Update()
    pw = vtk.vtkPNGWriter()
    pw.SetFileName(str(out_png))
    pw.SetInputConnection(w2i.GetOutputPort())
    pw.Write()


def render_leg_wiring_xray(preset: BrainPresetName, bundle: Optional[AssemblyBundle] = None) -> Path:
    """Tek bacakta (Yaw -> Hip -> Knee) kablo kanallarini ve 3 renkli ara kabloyu X-Ray olarak render eder."""
    if bundle is None:
        bundle = assemble_hexapod(preset, explode_top_z=0.0)
    leg_l2_groups = [item for item in bundle.groups if item[0].startswith("L2_")] + [
        (f"L2_srv_{i}", s, "servo_dark") for i, s in enumerate(bundle.l2_servos)
    ]
    cfg = PRESETS[preset]
    l2_spec = next(sp for sp in get_leg_specs(cfg) if sp.name == "L2")
    hip_rot_y = -cfg.hip_pitch_deg
    yaw_bb = bundle.l2_servos[0].bounding_box()
    l2_stand_z = (yaw_bb.min.Z + yaw_bb.max.Z) / 2.0 + 0.5
    hip_bb = bundle.l2_servos[1].bounding_box()
    l2_hip_z = (hip_bb.min.Z + hip_bb.max.Z) / 2.0

    def _l2_femur_pt(fx: float, fy: float, fz: float) -> Tuple[float, float, float]:
        pt = bd.Vertex(fx, fy, fz).rotate(bd.Axis.Y, hip_rot_y).translate((cfg.coxa_len_mm, 0.0, 0.0)).rotate(bd.Axis.Z, l2_spec.base_yaw_deg).translate((l2_spec.yaw_x, l2_spec.yaw_y, l2_hip_z))
        return (pt.X, pt.Y, pt.Z)

    # Kablo 1 (Mavi): Govdeden Yaw arka soketine
    w1_pts = [
        (-24.0, l2_spec.yaw_y - 16.0, l2_stand_z + 18.0),
        (-36.0, l2_spec.yaw_y - 8.0, l2_stand_z + 6.0),
        (-37.0, l2_spec.yaw_y - 3.5, l2_stand_z - 4.0),
        (-34.0, l2_spec.yaw_y - 3.5, l2_stand_z - 4.0),
    ]
    # Kablo 2 (Altin): Yaw arka 2. soketten -> Coxa icinden -> Hip arka soketine
    w2_pts = [
        (-34.0, l2_spec.yaw_y + 3.5, l2_stand_z - 4.0),
        (-37.5, l2_spec.yaw_y + 5.5, l2_stand_z - 4.0),
        (-22.0, l2_spec.yaw_y + 12.0, l2_hip_z + 4.0),
        (-5.0, l2_spec.yaw_y + 16.0, l2_hip_z + 3.0),
        (+4.0, l2_spec.yaw_y + 18.5, l2_hip_z - 1.5),
    ]
    # Kablo 3 (Yesil): Hip arka 2. soketten -> Femur ust olugu (10_FEMUR_SPINE_SNAP) -> Knee arka soketine
    w3_pts = [
        _l2_femur_pt(-35.5, +4.0, 0.0),
        _l2_femur_pt(-28.0, +4.0, +10.0),
        _l2_femur_pt(+14.0, 0.0, +14.8),
        _l2_femur_pt(+34.5, 0.0, +14.8),
        _l2_femur_pt(+46.0, 0.0, +13.5),
        _l2_femur_pt(+36.5, -4.0, +6.0),
        _l2_femur_pt(+34.5, -4.0, 0.0),
    ]
    xray_groups: List[Tuple[str, bd.Shape, str]] = []
    for gname, gsh, gmat in leg_l2_groups:
        if gname in ("L2_coxa_top", "L2_femur_l"):
            xray_groups.append((f"ghost_{gname}", gsh, gmat))
        elif gname == "L2_femur_spine":
            xray_groups.append((f"ghost_{gname}", gsh.translate((0.0, 0.0, 12.0)), gmat))
        else:
            xray_groups.append((gname, gsh, gmat))
    xray_groups.extend([
        ("xray_wire_1_body_to_yaw", build_wire_tube(w1_pts, radius=1.55), "wire_blue"),
        ("xray_wire_2_yaw_to_hip", build_wire_tube(w2_pts, radius=1.55), "wire_gold"),
        ("xray_wire_3_hip_to_knee", build_wire_tube(w3_pts, radius=1.55), "wire_green"),
    ])
    out_path = RENDERS_DIR / f"{preset}_leg_wiring_xray.png"
    _render_vtk_scene(
        xray_groups, out_path,
        cam_pos=(-175.0, 215.0, 185.0), focal=(-5.0, 110.0, 48.0),
    )
    _render_vtk_scene(
        xray_groups, RENDERS_DIR / f"{preset}_leg_wiring_xray_top.png",
        cam_pos=(15.0, 165.0, 310.0), focal=(-5.0, 115.0, 48.0),
    )
    _render_vtk_scene(
        xray_groups, RENDERS_DIR / f"{preset}_leg_wiring_xray_front.png",
        cam_pos=(215.0, 145.0, 145.0), focal=(-5.0, 115.0, 48.0),
    )
    return out_path


def render_showcase(preset: BrainPresetName, bundle: Optional[AssemblyBundle] = None) -> None:
    if bundle is None:
        bundle = assemble_hexapod(preset, explode_top_z=0.0)

    _render_vtk_scene(
        bundle.groups, RENDERS_DIR / f"{preset}_hero_3_4.png",
        cam_pos=(500.0, -455.0, 290.0), focal=(8.0, 0.0, 48.0),
    )
    _render_vtk_scene(
        bundle.groups, RENDERS_DIR / f"{preset}_front_visor.png",
        cam_pos=(460.0, 75.0, 125.0), focal=(25.0, 0.0, 56.0),
    )
    exploded = assemble_hexapod(preset, explode_top_z=92.0)
    _render_vtk_scene(
        exploded.groups, RENDERS_DIR / f"{preset}_exploded_internals.png",
        cam_pos=(475.0, -430.0, 395.0), focal=(0.0, 0.0, 86.0),
    )
    leg_l2_groups = [item for item in bundle.groups if item[0].startswith("L2_")] + [
        (f"L2_srv_{i}", s, "servo_dark") for i, s in enumerate(bundle.l2_servos)
    ]
    _render_vtk_scene(
        leg_l2_groups, RENDERS_DIR / f"{preset}_leg_detail.png",
        cam_pos=(205.0, 285.0, 120.0), focal=(0.0, 145.0, 48.0),
    )
    render_leg_wiring_xray(preset, bundle)


def render_comparison(compact_bundle: AssemblyBundle, pi5_bundle: AssemblyBundle) -> None:
    shift = 275.0
    combined: List[Tuple[str, bd.Shape, str]] = []
    for name, sh, mat in compact_bundle.groups:
        combined.append((f"c_{name}", bd.Pos(0, +shift, 0) * sh, mat))
    for name, sh, mat in pi5_bundle.groups:
        combined.append((f"p_{name}", bd.Pos(0, -shift, 0) * sh, mat))
    _render_vtk_scene(
        combined, RENDERS_DIR / "comparison_compact_vs_pi5.png",
        cam_pos=(860.0, -560.0, 660.0), focal=(0.0, 0.0, 48.0), size=(1800, 1050), floor_half=720.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify parametric LEGO Hexapod CAD")
    parser.add_argument("--preset", choices=["compact", "pi5", "all"], default="all")
    args = parser.parse_args()

    targets: List[BrainPresetName] = ["compact", "pi5"] if args.preset == "all" else [args.preset]  # type: ignore
    built: Dict[BrainPresetName, AssemblyBundle] = {}
    for preset in targets:
        print(f"\n=== Building LEGO Hexapod CAD [{preset}] ===")
        bundle = assemble_hexapod(preset)
        stats = export_bundle(bundle)
        print("Checks:", bundle.checks)
        print("Stats :", stats)
        assert bundle.checks["yaw_L1_L2_clearance_mm"] > 5.0, "L1-L2 Yaw servos intersect!"
        assert bundle.checks["yaw_L2_L3_clearance_mm"] > 5.0, "L2-L3 Yaw servos intersect!"
        assert bundle.checks["yaw_L1_R1_wiring_corridor_mm"] >= 22.0, "L1-R1 rear plug corridor too narrow!"
        assert bundle.checks["yaw_L3_R3_wiring_corridor_mm"] >= 22.0, "L3-R3 rear plug corridor too narrow!"
        assert bundle.checks["yaw_L1_to_lipo_mm"] > 2.0, "Yaw servo hits LiPo bay!"
        assert bundle.checks["hip_to_knee_servo_bridge_mm"] > 20.0, "Hip/Knee servos intersect!"
        assert bundle.checks["hip_servo_to_yaw_servo_mm"] > 5.0, "Hip/Yaw servos intersect!"
        assert bundle.checks["lipo_to_brain_tray_mm"] > 0.8, "LiPo hits brain tray!"
        assert bundle.checks["electronics_pairwise_min_gap_mm"] > 1.5, "Internal PCBs overlap!"
        assert bundle.checks["bus_adapter_to_yaw_servos_mm"] > 1.0, "Bus adapter hits Yaw servos!"
        assert bundle.checks["brain_to_lid_clearance_mm"] >= 1.5, "Top electronics hit canopy lid!"
        assert bundle.checks["front_sensor_to_yaw_L1_mm"] > 4.0, "Front sensors collide with L1 Yaw!"
        render_showcase(preset, bundle=bundle)
        built[preset] = bundle
        print(f"Exports & renders saved for {preset}.")

    if "compact" in built and "pi5" in built:
        render_comparison(built["compact"], built["pi5"])
        print("Comparison render saved to comparison_compact_vs_pi5.png")


if __name__ == "__main__":
    main()
