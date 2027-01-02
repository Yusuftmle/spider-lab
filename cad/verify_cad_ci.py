"""Automated Mechanical CI verification suite (Topology, Fastener Normals, Static Interference, Kinematic Sweep, DFM)."""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import build123d as bd
import trimesh

from .components import (
    SERVO,
    build_electronics_proxies,
    load_mlx90640_layers,
    load_normalized_sts3215,
    sts3215_cable_keepout,
)
from .config import PRINT_FIT, PRESETS
from .parts import (
    build_chassis_parts,
    build_coxa_modular,
    build_femur_modular,
    build_modular_print_parts,
    build_tibia_modular,
    get_leg_specs,
)


def _intersect_vol(a: bd.Shape, b: bd.Shape) -> float:
    inter = a.intersect(b)
    if not inter:
        return 0.0
    return float(sum(s.volume for s in inter))


def gate_1_topology_and_bed(print_parts: Dict[str, bd.Shape]) -> List[str]:
    print("\n[GATE 1] Topology, Watertightness & 180mm Print-Bed Bounds")
    failures: List[str] = []
    with tempfile.TemporaryDirectory(prefix="cad_ci_") as td:
        for name, shp in print_parts.items():
            solids = len(shp.solids()) if hasattr(shp, "solids") else 0
            expected_solids = 2 if name == "05_SKID_RAILS" else 1
            bb = shp.bounding_box()
            sx, sy = bb.max.X - bb.min.X, bb.max.Y - bb.min.Y
            tol = 0.02 if name == "13_FOOT_TPU_CLAW" else 0.08
            stl_p = Path(td) / f"{name}.stl"
            bd.export_stl(shp, str(stl_p), tolerance=tol, angular_tolerance=0.15)
            mesh = trimesh.load(str(stl_p), force="mesh")
            wt = bool(mesh.is_watertight)
            ok = (solids == expected_solids) and wt and abs(bb.min.Z) < 0.05 and sx <= 180.5 and sy <= 180.5
            status = "PASS" if ok else "FAIL"
            print(f"  {status} {name:22s} solids={solids}/{expected_solids} wt={wt} xy=({sx:.1f}x{sy:.1f}) zmin={bb.min.Z:.2f}")
            if not ok:
                failures.append(f"Gate1:{name}")
    return failures


def gate_2_fastener_perpendicularity(cfg) -> List[str]:
    print("\n[GATE 2] Fastener Axis Perpendicularity & Wall Engagement")
    failures: List[str] = []
    ch = build_chassis_parts(cfg)
    coxa = build_coxa_modular(cfg)
    femur = build_femur_modular(cfg)
    tibia = build_tibia_modular(cfg)

    canopy_outer_z = cfg.wing_body_height_mm / 2.0 + cfg.canopy_dome_extra_z_mm
    bay_floor_z = -(cfg.wing_body_height_mm / 2.0 - cfg.deck_plate_mm)
    sled_bot_z = bay_floor_z + cfg.lipo_size_mm[2] + 1.5
    nose_x = cfg.chassis_total_length_mm / 2.0

    # Probe rings around each fastener axis: if entry/exit face is perpendicular, full ring intersects cleanly
    probes: List[Tuple[str, bd.Shape, Tuple[float, float, float], Tuple[float, float, float]]] = [
        ("lid_m3_corner", ch["chassis_top"], (cfg.bay_length_mm * 0.43, 36.5, canopy_outer_z - 5.5), (0, 0, 1)),
        ("sled_m25_corner", ch["brain_tray"], (42.0, 18.0, sled_bot_z + 1.2), (0, 0, 1)),
        ("bus_shelf_foot", ch["bus_bridge"], (45.2, 10.5, sled_bot_z + 3.5), (0, 0, 1)),
        ("bus_shelf_rear", ch["bus_bridge"], (29.5, -14.0, sled_bot_z + 3.5), (0, 0, 1)),
        ("sled_bus_mount", ch["brain_tray"], (45.2, 10.5, sled_bot_z + 1.2), (0, 0, 1)),
        ("visor_lock", ch["visor_pod"], (nose_x - 3.8, 24.0, -16.5), (0, 0, 1)),
        ("visor_lock_ch", ch["chassis_lower"], (nose_x - 3.8, 24.0, -19.1), (0, 0, 1)),
        ("coxa_m3", coxa["coxa_top"], (16.0, 13.5, 19.5), (0, 0, 1)),
        ("femur_m3", femur["femur_l"], (14.5, 19.95, 13.4), (0, 1, 0)),
        ("tibia_m3_top", tibia["tibia_l"], (34.0, 11.1, 0.0), (0, 1, 0)),
        ("tibia_m3_bot", tibia["tibia_l"], (48.5, 11.1, 0.0), (0, 1, 0)),
    ]
    for label, part, pt, axis in probes:
        # Check solid ring around hole (r_in=1.85, r_out=3.0) has >= 90% wall engagement per Gate 2 DFM spec.
        ring = bd.Cylinder(3.0, 1.6) - bd.Cylinder(1.85, 2.2)
        if axis == (0, 1, 0):
            ring = ring.rotate(bd.Axis.X, 90.0)
        ring = ring.translate(pt)
        ideal_vol = ring.volume
        actual_vol = _intersect_vol(part, ring)
        ratio = actual_vol / ideal_vol if ideal_vol > 0 else 0.0
        ok = ratio >= 0.90
        flag = "" if ok else "  <-- BELOW 90% MIN ENGAGEMENT"
        print(f"  {'PASS' if ok else 'FAIL'} {label:18s} wall_engagement={ratio*100:5.1f}%{flag}")
        if not ok:
            failures.append(f"Gate2:{label}({ratio*100:.1f}%<90%)")
    return failures


def gate_3_static_interference(cfg) -> List[str]:
    print("\n[GATE 3] Full Internal X-Ray Static Interference (0.0 mm3 Target)")
    failures: List[str] = []
    ch = build_chassis_parts(cfg)
    elec = build_electronics_proxies(cfg)
    coxa = build_coxa_modular(cfg)
    femur = build_femur_modular(cfg)
    sts = load_normalized_sts3215()
    plug = sts3215_cable_keepout()
    specs = get_leg_specs(cfg)

    hip_plug = plug.rotate(bd.Axis.X, -90.0).translate((cfg.coxa_len_mm, 0.0, 0.0))
    knee_plug = plug.rotate(bd.Axis.X, -90.0).translate((cfg.femur_len_mm, 0.0, 0.0))

    vis_map = {vname: vsh for vname, vsh, _, _ in elec.get("_visual_layers", [])}
    door_open_core = bd.Compound(list(
        ch["lipo_door"].translate((-8.0, 0.0, 0.0)).intersect(
            bd.Box(77.0, 44.0, 3.0).translate((0.1, 0.0, -18.8))
        )
    ))
    pairs = [
        ("bus_bridge <-> tca9548a_mux", ch["bus_bridge"], elec["tca9548a_mux"]),
        ("bus_bridge <-> brain_pcb", ch["bus_bridge"], elec["brain_pcb"]),
        ("bus_bridge <-> imu_mpu6050", ch["bus_bridge"], elec["imu_mpu6050"]),
        ("bus_bridge <-> waveshare_bus", ch["bus_bridge"], elec["waveshare_bus_adapter"]),
        ("brain_pcb <-> ubec_5v", elec["brain_pcb"], elec["ubec_5v"]),
        ("ubec_5v <-> imu_mpu6050", elec["ubec_5v"], elec["imu_mpu6050"]),
        ("imu_mpu6050 <-> tca9548a_mux", elec["imu_mpu6050"], elec["tca9548a_mux"]),
        ("lipo_3s <-> chassis_lower", elec["lipo_3s"], ch["chassis_lower"]),
        ("lipo_3s <-> lipo_door", elec["lipo_3s"], ch["lipo_door"]),
        ("lipo_3s <-> brain_tray", elec["lipo_3s"], ch["brain_tray"]),
        ("lipo_body <-> lipo_door", vis_map["elec_lipo_body"], ch["lipo_door"]),
        ("lipo_xt60 <-> lipo_door", vis_map["elec_lipo_xt60"], ch["lipo_door"]),
        ("lipo_jst <-> lipo_door", vis_map["elec_lipo_jst"], ch["lipo_door"]),
        ("lipo_xt60 <-> chassis_lower", vis_map["elec_lipo_xt60"], ch["chassis_lower"]),
        ("lipo_jst <-> chassis_lower", vis_map["elec_lipo_jst"], ch["chassis_lower"]),
        ("lipo_door <-> chassis_lower", ch["lipo_door"], ch["chassis_lower"]),
        ("lipo_door_open <-> chassis", door_open_core, ch["chassis_lower"]),
        ("skid_rails <-> chassis_lower", ch["skid_rails"], ch["chassis_lower"]),
        ("skid_rails <-> lipo_door", ch["skid_rails"], ch["lipo_door"]),
        ("lipo_3s <-> skid_rails", elec["lipo_3s"], ch["skid_rails"]),
        ("brain_tray <-> chassis_lower", ch["brain_tray"], ch["chassis_lower"]),
        ("brain_tray <-> brain_pcb", ch["brain_tray"], elec["brain_pcb"]),
        ("chassis_top <-> chassis_lower", ch["chassis_top"], ch["chassis_lower"]),
        ("chassis_top <-> brain_tray", ch["chassis_top"], ch["brain_tray"]),
        ("chassis_top <-> bus_bridge", ch["chassis_top"], ch["bus_bridge"]),
        ("chassis_top <-> brain_pcb", ch["chassis_top"], elec["brain_pcb"]),
        ("chassis_top <-> ubec_5v", ch["chassis_top"], elec["ubec_5v"]),
        ("chassis_top <-> imu_mpu6050", ch["chassis_top"], elec["imu_mpu6050"]),
        ("chassis_top <-> tca9548a_mux", ch["chassis_top"], elec["tca9548a_mux"]),
        ("chassis_top <-> waveshare_bus", ch["chassis_top"], elec["waveshare_bus_adapter"]),
        ("chassis_top <-> cam_mlx90640", ch["chassis_top"], elec["cam_mlx90640"]),
        ("chassis_top <-> tof_side_l", ch["chassis_top"], elec["tof_side_l"]),
        ("chassis_top <-> tof_side_r", ch["chassis_top"], elec["tof_side_r"]),
        ("hip_servo <-> coxa_main", sts.rotate(bd.Axis.X, -90.0).translate((cfg.coxa_len_mm, 0.0, 0.0)), coxa["coxa_main"]),
        ("hip_plug <-> coxa_main", hip_plug, coxa["coxa_main"]),
        ("knee_servo <-> femur_plates", sts.rotate(bd.Axis.X, -90.0).translate((cfg.femur_len_mm, 0.0, 0.0)), femur["femur_plates"]),
        ("knee_plug <-> femur_plates", knee_plug, femur["femur_plates"]),
        ("visor_pod <-> chassis_lower", ch["visor_pod"], ch["chassis_lower"]),
        ("visor_pod <-> tof_front_l", ch["visor_pod"], elec["tof_front_l"]),
        ("visor_pod <-> tof_front_r", ch["visor_pod"], elec["tof_front_r"]),
        ("f1_glass <-> tof_front_l", ch["dark_optics"], elec["tof_front_l"]),
        ("f1_glass <-> tof_front_r", ch["dark_optics"], elec["tof_front_r"]),
    ]
    visor_leds_comp = bd.Compound([sh for k, sh in ch.items() if k.startswith("visor_led_")])
    pairs.extend([
        ("visor_leds <-> tof_front_l", visor_leds_comp, elec["tof_front_l"]),
        ("visor_leds <-> tof_front_r", visor_leds_comp, elec["tof_front_r"]),
        ("femur_spine <-> femur_plates", femur["femur_spine"], femur["femur_plates"]),
    ])
    mlx_step_layers = load_mlx90640_layers()
    if mlx_step_layers:
        mlx_vis_parts = [vsh for vname, vsh in vis_map.items() if vname.startswith("elec_cam_mlx90640_")]
        if mlx_vis_parts:
            mlx_real_step = bd.Compound(mlx_vis_parts)
        else:
            dome_len_c = min(cfg.chassis_total_length_mm - 18.0, cfg.bay_length_mm + 44.0)
            mlx_bx = dome_len_c / 2.0 - 1.5
            mlx_real_step = bd.Compound([sh.translate((mlx_bx - 2.6, 0.0, +27.5)) for _, sh, _ in mlx_step_layers])
        pairs.append(("chassis_top <-> mlx90640_step", ch["chassis_top"], mlx_real_step))
    else:
        print("  FAIL chassis_top <-> mlx90640_step    missing real MLX90640 STEP")
        failures.append("Gate3:mlx90640_step_missing")
    if "elec_usbc_extension" in vis_map:
        pairs.extend([
            ("usbc_ext <-> chassis_lower", vis_map["elec_usbc_extension"], ch["chassis_lower"]),
            ("usbc_ext <-> brain_tray", vis_map["elec_usbc_extension"], ch["brain_tray"]),
        ])
    if "elec_cam_ov2640_fpc" in vis_map:
        pairs.append(("ov2640_fpc <-> visor_pod", vis_map["elec_cam_ov2640_fpc"], ch["visor_pod"]))
    nose_x = cfg.chassis_total_length_mm / 2.0
    tof_y_ci = 19.2 if cfg.preset != "pi5" else 23.2
    for side_key, side_s in (("l", +1.0), ("r", -1.0)):
        tof_beam = (
            bd.Box(4.0, 4.8, 4.8)
            .translate((+4.5, 0.0, 0.0))
            .rotate(bd.Axis.Y, 15.0)
            .rotate(bd.Axis.Z, side_s * 10.0)
            .translate((nose_x - 1.0, side_s * tof_y_ci, +0.5))
        )
        pairs.append((f"tof_beam_{side_key} <-> visor_pod", tof_beam, ch["visor_pod"]))
    for sp in specs:
        y_srv = sts.rotate(bd.Axis.Z, sp.servo_orient_deg).translate((sp.yaw_x, sp.yaw_y, 0.0))
        y_plg = plug.rotate(bd.Axis.Z, sp.servo_orient_deg).translate((sp.yaw_x, sp.yaw_y, 0.0))
        pairs.append((f"yaw_{sp.name} <-> chassis_lower", y_srv, ch["chassis_lower"]))
        pairs.append((f"yaw_{sp.name} <-> tpu_seals", y_srv, ch["tpu_seals"]))
        c_leg = coxa["coxa_main"].rotate(bd.Axis.Z, sp.base_yaw_deg).translate((sp.yaw_x, sp.yaw_y, 0.0))
        pairs.append((f"coxa_{sp.name} <-> chassis_lower", c_leg, ch["chassis_lower"]))
        pairs.append((f"coxa_{sp.name} <-> chassis_top", c_leg, ch["chassis_top"]))
        pairs.append((f"yaw_plug_{sp.name} <-> chassis_lower", y_plg, ch["chassis_lower"]))
        pairs.append((f"yaw_plug_{sp.name} <-> lipo_3s", y_plg, elec["lipo_3s"]))
        pairs.append((f"yaw_plug_{sp.name} <-> bus_bridge", y_plg, ch["bus_bridge"]))
    for label, s1, s2 in pairs:
        vol = _intersect_vol(s1, s2)
        ok = vol < 1.0
        print(f"  {'PASS' if ok else 'FAIL'} {label:32s} intersect={vol:.2f} mm3")
        if not ok:
            failures.append(f"Gate3:{label}({vol:.1f})")
    return failures


def gate_4_kinematic_sweep(cfg) -> List[str]:
    print("\n[GATE 4] Dynamic Kinematic Sweep (Yaw +-30, Hip -30..+60, Knee -40..-105)")
    failures: List[str] = []
    specs = get_leg_specs(cfg)
    ch = build_chassis_parts(cfg)
    coxa = build_coxa_modular(cfg)
    femur = build_femur_modular(cfg)
    tibia = build_tibia_modular(cfg)

    sp_l1 = [s for s in specs if s.name == "L1"][0]
    sp_l2 = [s for s in specs if s.name == "L2"][0]
    sp_l3 = [s for s in specs if s.name == "L3"][0]

    def place_coxa(sp, dyaw: float) -> bd.Shape:
        return coxa["coxa_main"].rotate(bd.Axis.Z, sp.base_yaw_deg + dyaw).translate((sp.yaw_x, sp.yaw_y, 0.0))

    # 4A: L1 Coxa swept -10..+30 vs Visor Pod + L1/L2/L3 dynamic Yaw sweep vs chassis_lower & chassis_top
    for dyaw in (-10.0, 0.0, 30.0):
        c_l1 = place_coxa(sp_l1, dyaw)
        v_vis = _intersect_vol(c_l1, ch["visor_pod"])
        ok = v_vis < 1.0
        print(f"  {'PASS' if ok else 'FAIL'} L1_coxa(yaw={dyaw:+5.1f}) <-> visor_pod   intersect={v_vis:.2f} mm3")
        if not ok:
            failures.append(f"Gate4:L1_visor({dyaw})")
    for sp, sweep_list in ((sp_l1, (-10.0, 30.0)), (sp_l2, (-30.0, 30.0)), (sp_l3, (-30.0, 30.0))):
        for dyaw in sweep_list:
            c_leg = place_coxa(sp, dyaw)
            for cname in ("chassis_lower", "chassis_top"):
                v_ch = _intersect_vol(c_leg, ch[cname])
                ok_ch = v_ch < 1.0
                print(f"  {'PASS' if ok_ch else 'FAIL'} {sp.name}_coxa(yaw={dyaw:+5.1f}) <-> {cname:13s} intersect={v_ch:.2f} mm3")
                if not ok_ch:
                    failures.append(f"Gate4:{sp.name}_{cname}({dyaw})")

    # 4B: Worst-case opposing Yaw sweep within +-30 deg: L1 (+30 toward L2) vs L2 (-30 toward L1)
    l1_leg = (
        coxa["coxa_main"]
        + femur["femur_plates"].rotate(bd.Axis.Y, -cfg.hip_pitch_deg).translate((cfg.coxa_len_mm, 0.0, 0.0))
    ).rotate(bd.Axis.Z, sp_l1.base_yaw_deg + 30.0).translate((sp_l1.yaw_x, sp_l1.yaw_y, 0.0))
    l2_leg = (
        coxa["coxa_main"]
        + femur["femur_plates"].rotate(bd.Axis.Y, -cfg.hip_pitch_deg).translate((cfg.coxa_len_mm, 0.0, 0.0))
    ).rotate(bd.Axis.Z, sp_l2.base_yaw_deg - 30.0).translate((sp_l2.yaw_x, sp_l2.yaw_y, 0.0))
    v_adj = _intersect_vol(l1_leg, l2_leg)
    ok_adj = v_adj < 1.0
    print(f"  {'PASS' if ok_adj else 'FAIL'} L1(+30) <-> L2(-30) worst-case       intersect={v_adj:.2f} mm3")
    if not ok_adj:
        failures.append(f"Gate4:L1_L2_collision({v_adj:.1f})")

    # 4C: Hip sweep (-30..+60) Femur <-> Coxa & Knee sweep (-40..-105) Tibia <-> Femur
    for hip_deg in (-30.0, 32.0, 60.0):
        fem_p = femur["femur_plates"].rotate(bd.Axis.Y, -hip_deg).translate((cfg.coxa_len_mm, 0.0, 0.0))
        v_hc = _intersect_vol(fem_p, coxa["coxa_main"])
        ok_hc = v_hc < 250.0
        print(f"  {'PASS' if ok_hc else 'FAIL'} Femur(hip={hip_deg:+5.1f}) <-> Coxa         intersect={v_hc:.2f} mm3")
        if not ok_hc:
            failures.append(f"Gate4:Femur_Coxa({hip_deg})")

    for knee_deg in (-40.0, -100.0, -105.0):
        tib_p = tibia["tibia_carbon"].rotate(bd.Axis.Y, -knee_deg).translate((cfg.femur_len_mm, 0.0, 0.0))
        v_tf = _intersect_vol(tib_p, femur["femur_plates"])
        ok_tf = v_tf < 250.0
        print(f"  {'PASS' if ok_tf else 'FAIL'} Tibia(knee={knee_deg:+5.1f}) <-> Femur      intersect={v_tf:.2f} mm3")
        if not ok_tf:
            failures.append(f"Gate4:Tibia_Femur({knee_deg})")

    return failures


def main() -> int:
    cfg = PRESETS["compact"]
    print("=== SPIDER-LAB MECHANICAL CI VERIFICATION (COMPACT) ===")
    print_parts = build_modular_print_parts(cfg)

    all_failures: List[str] = []
    all_failures.extend(gate_1_topology_and_bed(print_parts))
    all_failures.extend(gate_2_fastener_perpendicularity(cfg))
    all_failures.extend(gate_3_static_interference(cfg))
    all_failures.extend(gate_4_kinematic_sweep(cfg))

    print("\n=== SUMMARY ===")
    if all_failures:
        print("FAILED GATES:", all_failures)
        return 1
    print("ALL 4 MECHANICAL CI GATES PASSED (0 FAILURES)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
