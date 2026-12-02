"""Quadruped (8-DOF, 4 Bacak) Parametrik CAD + DfAM + 1:1 MuJoCo Fizik Arketipi."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Tuple

from cad.lib.dfam import (
    PRINT_FIT,
    SERVO,
    PartDfamRecord,
    PartSpec,
    cut_checked,
    cut_m3_nut_pocket_checked,
    cut_passive_horn_pocket_checked,
    inspect_binary_stl,
)
from cad.lib.hardware_catalog import get_battery_spec, get_controller_spec, get_sensor_spec, get_servo_spec
from cad.lib.material_rules import canonicalize_material
from packages.core.contract_errors import DfamContractError, PlateOverflowError
from packages.core.validator import compute_bytes_sha256

from .base import CadBuildOutput


class QuadrupedArchetype:
    archetype_id = "quadruped"

    def part_specs(self, blueprint: Dict[str, Any]) -> List[PartSpec]:
        return [
            PartSpec("00_TEST_COUPON", 0, "coupon", load_bearing=False, is_test_coupon=True, required_m3_nut_pockets=1, required_passive_horn_pockets=1, required_wire_channels=1),
            PartSpec("01_CH_LOWER", 1, "chassis_lower", load_bearing=True, required_m3_nut_pockets=4, required_wire_channels=2, requires_trapezoid_key=True, requires_usbc_window=True, requires_power_switch=True),
            PartSpec("02_VISOR_POD", 1, "sensor_pod", load_bearing=True, required_wire_channels=1),
            PartSpec("03_BRAIN_SLED", 1, "sled", load_bearing=True),
            PartSpec("03B_BUS_SHELF", 1, "shelf", load_bearing=True),
            PartSpec("04_CH_TOP_LID", 1, "chassis_lid", load_bearing=True, rf_shield_sensitive=True, requires_trapezoid_key=True),
            PartSpec("05_SKID_RAILS", 1, "skid", load_bearing=False, flexible_required=True),
            PartSpec("08_FEMUR_L", 4, "link", load_bearing=True, required_wire_channels=1, requires_trapezoid_key=True, requires_zero_notch=True),
            PartSpec("09_FEMUR_R", 4, "link", load_bearing=True, required_m3_nut_pockets=2, required_wire_channels=1, requires_trapezoid_key=True, requires_zero_notch=True),
            PartSpec("10_FEMUR_SPINE_SNAP", 4, "snap_cover", load_bearing=False, required_wire_channels=1),
            PartSpec("11_TIBIA_L", 4, "link", load_bearing=True),
            PartSpec("12_TIBIA_R", 4, "link", load_bearing=True, required_m3_nut_pockets=2, required_passive_horn_pockets=1),
            PartSpec("13_FOOT_TPU_CLAW", 4, "foot", load_bearing=False, flexible_required=True),
        ]

    def _dims(self, blueprint: Dict[str, Any]) -> Dict[str, float]:
        cad = blueprint["cad"]
        ch = cad["chassis_mm"]
        ll = cad["link_lengths_mm"]
        return {
            "ch_l": float(ch["length"]),
            "ch_w": float(ch["width"]),
            "ch_h": float(ch["height"]),
            "wall": float(cad["wall_mm"]),
            "thigh": float(ll.get("thigh", ll.get("femur", 62.0))),
            "shin": float(ll.get("shin", ll.get("tibia", 72.0))),
            "foot_r": float(ll.get("foot_radius", 10.0)),
            "hip_deg": 32.0,
            "knee_deg": -72.0,
        }

    def _build_geometry_layout(self, blueprint: Dict[str, Any]) -> Dict[str, Any]:
        import build123d as bd
        from cad.components import build_trapezoid_key
        from cad.lib.hardware_catalog import BUS_ADAPTERS
        from cad.parts import build_test_coupon, orient_for_print_bed

        d = self._dims(blueprint)
        ch_l, ch_w, ch_h, wall = d["ch_l"], d["ch_w"], d["ch_h"], d["wall"]
        thigh_l, shin_l, foot_r = d["thigh"], d["shin"], d["foot_r"]

        records: Dict[str, PartDfamRecord] = {}

        # 1. 01_CH_LOWER & 04_CH_TOP_LID
        lower_h = ch_h * 0.65
        lid_h = ch_h * 0.35
        ch_lower_solid = bd.Box(ch_l, ch_w, lower_h).translate((0.0, 0.0, lower_h / 2.0))
        cav_l, cav_w = ch_l - 22.0, ch_w - 22.0
        if cav_l < 60.0 or cav_w < 38.0:
            raise DfamContractError(
                f"Quadruped iç haznesi ({cav_l:.1f}×{cav_w:.1f} mm) elektronik ve pil için çok dar!",
                remediation="cad.chassis_mm.length >= 100 ve width >= 64 olacak şekilde büyütün.",
                part="01_CH_LOWER",
            )
        ch_lower_solid, _ = cut_checked(
            ch_lower_solid,
            bd.Box(cav_l, cav_w, lower_h - wall).translate((0.0, 0.0, wall + (lower_h - wall) / 2.0)),
            part_name="01_CH_LOWER",
            feature_label="internal_bay",
            min_removed_volume_mm3=100.0,
        )
        # USB-C + KCD1 switch + 2 side wire channels + 4 M3 nut pockets + trapezoid key
        ch_lower_solid, _ = cut_checked(
            ch_lower_solid,
            bd.Box(20.0, 14.0, 10.0).translate((-ch_l / 2.0 + 4.0, -11.0, lower_h * 0.55)),
            part_name="01_CH_LOWER",
            feature_label="usbc_window",
        )
        ch_lower_solid, _ = cut_checked(
            ch_lower_solid,
            bd.Box(20.0, 19.5, 13.5).translate((-ch_l / 2.0 + 4.0, +11.0, lower_h * 0.50)),
            part_name="01_CH_LOWER",
            feature_label="kcd1_power_switch",
        )
        for side in (-1.0, 1.0):
            ch_lower_solid, _ = cut_checked(
                ch_lower_solid,
                bd.Box(cav_l - 10.0, PRINT_FIT.cable_groove_w_mm, PRINT_FIT.cable_groove_d_mm).translate((0.0, side * (cav_w / 2.0 + 3.5), lower_h - 2.0)),
                part_name="01_CH_LOWER",
                feature_label=f"wire_channel_{side}",
            )
        nuts_ok = 0
        for bx in (-cav_l * 0.42, cav_l * 0.42):
            for by in (-cav_w * 0.45, cav_w * 0.45):
                ch_lower_solid = ch_lower_solid + bd.Cylinder(5.2, lower_h - wall).translate((bx, by, wall + (lower_h - wall) / 2.0))
                ch_lower_solid, _ = cut_m3_nut_pocket_checked(
                    ch_lower_solid,
                    (bx, by, lower_h - 3.0),
                    part_name="01_CH_LOWER",
                )
                nuts_ok += 1
        ch_lower_solid = ch_lower_solid + build_trapezoid_key(8.0, 4.0, 2.5, clear=0.0).translate((0.0, cav_w / 2.0 + 4.0, lower_h))
        records["01_CH_LOWER"] = PartDfamRecord(
            name="01_CH_LOWER",
            m3_nut_pockets_verified=nuts_ok,
            wire_channels_verified=2,
            trapezoid_key_verified=True,
            usbc_window_verified=True,
            power_switch_verified=True,
        )

        # 04_CH_TOP_LID
        lid_solid = bd.Box(ch_l, ch_w, lid_h).translate((0.0, 0.0, lid_h / 2.0))
        lid_solid, _ = cut_checked(
            lid_solid,
            bd.Box(cav_l - 4.0, cav_w - 4.0, lid_h - wall).translate((0.0, 0.0, (lid_h - wall) / 2.0)),
            part_name="04_CH_TOP_LID",
            feature_label="lid_cavity",
        )
        lid_solid, _ = cut_checked(
            lid_solid,
            build_trapezoid_key(8.0, 4.0, 2.5, clear=PRINT_FIT.dovetail_clear_mm).translate((0.0, cav_w / 2.0 + 4.0, 0.2)),
            part_name="04_CH_TOP_LID",
            feature_label="trapezoid_slot",
            min_removed_volume_mm3=2.0,
        )
        records["04_CH_TOP_LID"] = PartDfamRecord(name="04_CH_TOP_LID", trapezoid_key_verified=True)

        # 02_VISOR_POD, 03_BRAIN_SLED, 03B_BUS_SHELF, 05_SKID_RAILS
        visor = bd.Box(16.0, 58.0, 26.0)
        visor, _ = cut_checked(
            visor,
            bd.Box(10.0, 14.0, 10.0),
            part_name="02_VISOR_POD",
            feature_label="sensor_wire_tunnel",
        )
        records["02_VISOR_POD"] = PartDfamRecord(name="02_VISOR_POD", wire_channels_verified=1)

        sled = bd.Box(cav_l - 4.0, cav_w - 4.0, 2.4)
        records["03_BRAIN_SLED"] = PartDfamRecord(name="03_BRAIN_SLED")

        shelf = bd.Box(38.0, 46.0, 2.4)
        records["03B_BUS_SHELF"] = PartDfamRecord(name="03B_BUS_SHELF")

        skids = bd.Compound([
            bd.Box(ch_l * 0.55, 7.6, 3.2).translate((0.0, -cav_w * 0.35, 0.0)),
            bd.Box(ch_l * 0.55, 7.6, 3.2).translate((0.0, +cav_w * 0.35, 0.0)),
        ])
        records["05_SKID_RAILS"] = PartDfamRecord(name="05_SKID_RAILS")

        # Thigh (08_FEMUR_L, 09_FEMUR_R, 10_FEMUR_SPINE_SNAP)
        gap_half = SERVO.horn_bracket_gap_mm / 2.0
        t_plate = 3.2
        y_mid = gap_half + t_plate / 2.0
        side_l = bd.Box(thigh_l + 24.0, t_plate, 32.0).translate((thigh_l / 2.0, +y_mid, 0.0))
        side_l = side_l + bd.Box(8.0, gap_half, 10.0).translate((thigh_l * 0.35, gap_half / 2.0, +10.0))
        side_l = side_l + bd.Box(8.0, gap_half, 10.0).translate((thigh_l * 0.35, gap_half / 2.0, -10.0))
        side_r = side_l.mirror(bd.Plane.XZ)

        side_l, _ = cut_checked(side_l, bd.Box(thigh_l * 0.6, 6.5, 5.0).translate((thigh_l * 0.45, +2.0, +13.5)), part_name="08_FEMUR_L", feature_label="wire_groove")
        side_l, _ = cut_checked(side_l, bd.Box(3.0, 6.0, 2.0).translate((0.0, +y_mid, +15.0)), part_name="08_FEMUR_L", feature_label="zero_notch", min_removed_volume_mm3=2.0)
        side_l, _ = cut_checked(side_l, build_trapezoid_key(5.0, 4.0, 2.5, clear=PRINT_FIT.dovetail_clear_mm).rotate(bd.Axis.X, -90.0).translate((thigh_l * 0.35, -0.2, -10.0)), part_name="08_FEMUR_L", feature_label="trap_slot", min_removed_volume_mm3=2.0)
        records["08_FEMUR_L"] = PartDfamRecord(name="08_FEMUR_L", wire_channels_verified=1, trapezoid_key_verified=True, zero_notch_verified=True)

        side_r, _ = cut_checked(side_r, bd.Box(thigh_l * 0.6, 6.5, 5.0).translate((thigh_l * 0.45, -2.0, +13.5)), part_name="09_FEMUR_R", feature_label="wire_groove")
        side_r, _ = cut_checked(side_r, bd.Box(3.0, 6.0, 2.0).translate((0.0, -y_mid, +15.0)), part_name="09_FEMUR_R", feature_label="zero_notch", min_removed_volume_mm3=2.0)
        fem_nuts = 0
        for bz in (-10.0, +10.0):
            side_r, _ = cut_m3_nut_pocket_checked(side_r, (thigh_l * 0.35, -(y_mid + t_plate / 2.0) + 1.2, bz), part_name="09_FEMUR_R", rot_x_deg=90.0)
            fem_nuts += 1
        side_r = side_r + build_trapezoid_key(5.0, 4.0, 2.5, clear=0.0).rotate(bd.Axis.X, -90.0).translate((thigh_l * 0.35, 0.0, -10.0))
        records["09_FEMUR_R"] = PartDfamRecord(name="09_FEMUR_R", m3_nut_pockets_verified=fem_nuts, wire_channels_verified=1, trapezoid_key_verified=True, zero_notch_verified=True)

        spine_snap = bd.Box(thigh_l * 0.55, 36.0, 3.6)
        spine_snap, _ = cut_checked(spine_snap, bd.Box(thigh_l * 0.45, 6.5, 2.2).translate((0.0, 0.0, -1.0)), part_name="10_FEMUR_SPINE_SNAP", feature_label="wire_cover_groove")
        records["10_FEMUR_SPINE_SNAP"] = PartDfamRecord(name="10_FEMUR_SPINE_SNAP", wire_channels_verified=1)

        # Shin (11_TIBIA_L, 12_TIBIA_R) + 13_FOOT_TPU_CLAW
        tibia_len_box = max(shin_l * 0.65 + 12.0, shin_l + 6.0)
        tibia_cx = tibia_len_box / 2.0 - 14.0
        tibia_l = bd.Box(tibia_len_box, t_plate, 24.0).translate((tibia_cx, +y_mid, 0.0))
        tibia_l = tibia_l + bd.Box(shin_l * 0.45, gap_half, 14.0).translate((shin_l * 0.38, gap_half / 2.0, 0.0))
        tibia_r = tibia_l.mirror(bd.Plane.XZ)
        tibia_r, _ = cut_passive_horn_pocket_checked(tibia_r, (0.0, -(y_mid - t_plate / 2.0 + 1.0), 0.0), part_name="12_TIBIA_R", rot_x_deg=90.0)
        tib_nuts = 0
        for bx in (shin_l * 0.28, shin_l * 0.50):
            tibia_r, _ = cut_m3_nut_pocket_checked(tibia_r, (bx, -7.2, 0.0), part_name="12_TIBIA_R", rot_x_deg=90.0)
            tib_nuts += 1
        records["11_TIBIA_L"] = PartDfamRecord(name="11_TIBIA_L")
        records["12_TIBIA_R"] = PartDfamRecord(name="12_TIBIA_R", m3_nut_pockets_verified=tib_nuts, passive_horn_pockets_verified=1)

        foot_tpu = bd.Cone(foot_r * 0.85, foot_r * 0.35, 20.0)
        records["13_FOOT_TPU_CLAW"] = PartDfamRecord(name="13_FOOT_TPU_CLAW")

        coupon = build_test_coupon()
        records["00_TEST_COUPON"] = PartDfamRecord(name="00_TEST_COUPON", m3_nut_pockets_verified=1, passive_horn_pockets_verified=1, wire_channels_verified=1)

        printable = {
            "00_TEST_COUPON": orient_for_print_bed(coupon),
            "01_CH_LOWER": orient_for_print_bed(ch_lower_solid),
            "02_VISOR_POD": orient_for_print_bed(visor, rot_xyz=(0.0, 90.0, 0.0)),
            "03_BRAIN_SLED": orient_for_print_bed(sled),
            "03B_BUS_SHELF": orient_for_print_bed(shelf),
            "04_CH_TOP_LID": orient_for_print_bed(lid_solid, rot_xyz=(180.0, 0.0, 0.0)),
            "05_SKID_RAILS": orient_for_print_bed(skids),
            "08_FEMUR_L": orient_for_print_bed(side_l, rot_xyz=(-90.0, 0.0, 0.0)),
            "09_FEMUR_R": orient_for_print_bed(side_r, rot_xyz=(+90.0, 0.0, 0.0)),
            "10_FEMUR_SPINE_SNAP": orient_for_print_bed(spine_snap, rot_xyz=(180.0, 0.0, 0.0)),
            "11_TIBIA_L": orient_for_print_bed(tibia_l, rot_xyz=(-90.0, 0.0, 0.0)),
            "12_TIBIA_R": orient_for_print_bed(tibia_r, rot_xyz=(+90.0, 0.0, 0.0)),
            "13_FOOT_TPU_CLAW": orient_for_print_bed(foot_tpu),
        }

        hw = blueprint["hardware"]
        ctrl_spec = get_controller_spec(hw["controller"])
        batt_spec = get_battery_spec(hw["battery"])
        ubec_spec = get_sensor_spec("ubec_5v_3a")
        imu_spec = get_sensor_spec("mpu6050_gy521")
        adapter_id = hw.get("bus_adapter") or "waveshare_bus_adapter_a"
        adapter_spec = BUS_ADAPTERS.get(adapter_id, BUS_ADAPTERS["waveshare_bus_adapter_a"])

        bl, bw, bh = batt_spec.cell_size_mm
        lipo_proxy = bd.Box(bl, bw, bh).translate((0.0, 0.0, wall + 0.5 + bh / 2.0))
        sled_bot_z = wall + 0.5 + bh + 1.5
        sled_placed = sled.translate((0.0, 0.0, sled_bot_z + 1.2))
        pcb_bot_z = sled_bot_z + 2.4 + 1.0

        cl, cw, ch_ctrl = ctrl_spec.size_mm
        if ctrl_spec.needs_active_cooler:
            ch_ctrl = 1.8 + ctrl_spec.cooler_size_mm[2]
        ctrl_proxy = bd.Box(cl, cw, ch_ctrl).translate((-10.0, -14.0, pcb_bot_z + ch_ctrl / 2.0))
        ubec_proxy = bd.Box(*ubec_spec.size_mm).translate((-24.0, +18.0, pcb_bot_z + ubec_spec.size_mm[2] / 2.0))
        imu_proxy = bd.Box(*imu_spec.size_mm).translate((+12.0, +18.0, pcb_bot_z + imu_spec.size_mm[2] / 2.0))
        shelf_x = max(36.0, cav_l / 2.0 - 24.0) if cav_l >= 130.0 else 0.0
        shelf_z = (sled_bot_z + 1.2) if cav_l >= 130.0 else (pcb_bot_z + ch_ctrl + 2.0)
        shelf_placed = shelf.translate((shelf_x, 0.0, shelf_z))
        ax, ay, az = adapter_spec.size_mm
        bus_proxy = bd.Box(ay, ax, az).translate((shelf_x, 0.0, shelf_z + 1.2 + az / 2.0 + 0.8))

        return {
            "d": d,
            "lower_h": lower_h,
            "lid_h": lid_h,
            "cav_l": cav_l,
            "cav_w": cav_w,
            "shelf_x": shelf_x,
            "shelf_z": shelf_z,
            "pcb_bot_z": pcb_bot_z,
            "records": records,
            "printable": printable,
            "ch_lower_solid": ch_lower_solid,
            "lid_solid": lid_solid,
            "visor": visor,
            "skids": skids,
            "sled_placed": sled_placed,
            "shelf_placed": shelf_placed,
            "lipo_proxy": lipo_proxy,
            "ctrl_proxy": ctrl_proxy,
            "ubec_proxy": ubec_proxy,
            "imu_proxy": imu_proxy,
            "bus_proxy": bus_proxy,
            "side_l": side_l,
            "side_r": side_r,
            "spine_snap": spine_snap,
            "tibia_l": tibia_l,
            "tibia_r": tibia_r,
            "foot_tpu": foot_tpu,
            "ctrl_spec": ctrl_spec,
            "batt_spec": batt_spec,
        }

    def _compose_assembly_groups(
        self,
        *,
        blueprint: Dict[str, Any],
        d: Dict[str, float],
        lower_h: float,
        ch_lower_solid: Any,
        lid_solid: Any,
        visor: Any,
        skids: Any,
        sled_placed: Any,
        shelf_placed: Any,
        lipo_proxy: Any,
        ctrl_proxy: Any,
        ubec_proxy: Any,
        imu_proxy: Any,
        bus_proxy: Any,
        side_l: Any,
        side_r: Any,
        spine_snap: Any,
        tibia_l: Any,
        tibia_r: Any,
        foot_tpu: Any,
        explode_top_z: float = 0.0,
        explode_visor_x: float = 0.0,
        explode_sled_z: float = 0.0,
        explode_shelf_z: float = 0.0,
        include_top_lid: bool = True,
        include_legs: bool = True,
        include_wires: bool = True,
        ground_at_z0: bool = True,
    ) -> Tuple[List[Tuple[str, Any, str]], float]:
        import build123d as bd
        from cad.components import build_wire_tube, load_normalized_sts3215, load_passive_horn

        ch_l, ch_w = d["ch_l"], d["ch_w"]
        thigh_l, shin_l = d["thigh"], d["shin"]
        sts = load_normalized_sts3215()
        ph = load_passive_horn()

        hip_deg = 18.0
        knee_deg = -38.0
        kz_est = lower_h * 0.45 - thigh_l * math.cos(math.radians(hip_deg))
        fz_est = kz_est - shin_l * math.cos(math.radians(hip_deg + knee_deg))
        stand_lift = max(0.0, -(fz_est - 10.0)) if ground_at_z0 else 0.0

        shelf_x = float(shelf_placed.bounding_box().center().X)
        shelf_z = float(shelf_placed.bounding_box().center().Z)

        raw_groups: List[Tuple[str, Any, str]] = [
            ("chassis_lower", ch_lower_solid, "carbon"),
            ("visor_pod", visor.translate((ch_l / 2.0 + explode_visor_x, 0.0, lower_h * 0.6)), "carbon"),
            ("skid_rails", skids.translate((0.0, 0.0, -1.6 - explode_top_z * 0.12)), "tpu"),
            ("brain_tray", sled_placed.translate((0.0, 0.0, explode_sled_z)), "titanium"),
            ("bus_shelf", shelf_placed.translate((0.0, 0.0, explode_shelf_z)), "titanium"),
            ("lipo_3s", lipo_proxy, "lipo_blue"),
            ("controller", ctrl_proxy.translate((0.0, 0.0, explode_sled_z)), "pcb_green"),
            ("ubec_5v", ubec_proxy.translate((0.0, 0.0, explode_sled_z)), "pcb_red"),
            ("imu_mpu6050", imu_proxy.translate((0.0, 0.0, explode_sled_z)), "pcb_purple"),
            ("bus_adapter", bus_proxy.translate((0.0, 0.0, explode_shelf_z)), "pcb_green"),
        ]
        if include_top_lid:
            raw_groups.append(("chassis_top", lid_solid.translate((0.0, 0.0, lower_h + explode_top_z)), "carbon"))

        leg_mounts = [
            ("FL", +ch_l * 0.44, +(ch_w / 2.0 + 20.0)),
            ("FR", +ch_l * 0.44, -(ch_w / 2.0 + 20.0)),
            ("RL", -ch_l * 0.44, +(ch_w / 2.0 + 20.0)),
            ("RR", -ch_l * 0.44, -(ch_w / 2.0 + 20.0)),
        ]
        for lname, lx, ly in leg_mounts:
            hip_sh = sts.rotate(bd.Axis.X, -90.0).translate((lx, ly, lower_h * 0.45))
            raw_groups.append((f"{lname}_hip_srv", hip_sh, "servo_dark"))
            if include_legs:
                fem_sh = (
                    side_l + side_r + spine_snap.translate((thigh_l * 0.45, 0.0, 15.8))
                ).rotate(bd.Axis.Y, 90.0 - hip_deg).translate((lx, ly, lower_h * 0.45))
                kx = lx + thigh_l * math.sin(math.radians(hip_deg))
                kz = lower_h * 0.45 - thigh_l * math.cos(math.radians(hip_deg))
                knee_sh = sts.rotate(bd.Axis.X, -90.0).translate((kx, ly, kz))
                ph_knee = ph.rotate(bd.Axis.X, 90.0).translate((kx, ly - 18.2, kz))
                tib_sh = (tibia_l + tibia_r).rotate(bd.Axis.Y, 90.0 - (hip_deg + knee_deg)).translate((kx, ly, kz))
                fx = kx + shin_l * math.sin(math.radians(hip_deg + knee_deg))
                fz = kz - shin_l * math.cos(math.radians(hip_deg + knee_deg))
                foot_sh = foot_tpu.translate((fx, ly, fz))
                raw_groups.extend([
                    (f"{lname}_femur", fem_sh, "carbon"),
                    (f"{lname}_knee_srv", knee_sh, "servo_dark"),
                    (f"{lname}_knee_ph", ph_knee, "chrome"),
                    (f"{lname}_tibia", tib_sh, "carbon"),
                    (f"{lname}_foot", foot_sh, "tpu"),
                ])

        if include_wires:
            ch_y = ch_w / 2.0 - 7.5
            # CH1-L (Mavi): Bus Adapter -> sol yan kablo kanali -> FL & RL servolari
            w_ch1 = bd.Compound([
                build_wire_tube([(shelf_x, +12.0, shelf_z + 6.0 + explode_shelf_z * 0.5), (shelf_x - 10.0, ch_y, lower_h - 3.0), (+ch_l * 0.44, ch_y, lower_h - 3.0), (+ch_l * 0.44, +(ch_w / 2.0 + 20.0), lower_h * 0.55)], 1.4),
                build_wire_tube([(shelf_x - 10.0, ch_y, lower_h - 3.0), (-ch_l * 0.44, ch_y, lower_h - 3.0), (-ch_l * 0.44, +(ch_w / 2.0 + 20.0), lower_h * 0.55)], 1.4),
            ])
            # CH2-R (Altin): Bus Adapter -> sag yan kablo kanali -> FR & RR servolari
            w_ch2 = bd.Compound([
                build_wire_tube([(shelf_x, -12.0, shelf_z + 6.0 + explode_shelf_z * 0.5), (shelf_x - 10.0, -ch_y, lower_h - 3.0), (+ch_l * 0.44, -ch_y, lower_h - 3.0), (+ch_l * 0.44, -(ch_w / 2.0 + 20.0), lower_h * 0.55)], 1.4),
                build_wire_tube([(shelf_x - 10.0, -ch_y, lower_h - 3.0), (-ch_l * 0.44, -ch_y, lower_h - 3.0), (-ch_l * 0.44, -(ch_w / 2.0 + 20.0), lower_h * 0.55)], 1.4),
            ])
            # 12V / 5V Guc (Kirmizi): LiPo -> arka KCD1 anahtar -> UBEC -> Bus Adapter
            w_pwr = bd.Compound([
                build_wire_tube([(-32.0, 0.0, 15.0), (-ch_l / 2.0 + 6.0, +11.0, lower_h * 0.50), (-24.0, +18.0, shelf_z + 6.0 + explode_sled_z * 0.5)], 1.5),
                build_wire_tube([(-24.0, +18.0, shelf_z + 6.0 + explode_sled_z * 0.5), (shelf_x, +6.0, shelf_z + 6.0 + explode_shelf_z * 0.5)], 1.4),
            ])
            # I2C / Sensor (Yesil): Visor Pod -> IMU -> Controller
            w_i2c = build_wire_tube([
                (ch_l / 2.0 + explode_visor_x * 0.5, 0.0, lower_h * 0.60),
                (+12.0, +18.0, shelf_z + 4.0 + explode_sled_z * 0.5),
                (-10.0, -14.0, shelf_z + 6.0 + explode_sled_z * 0.5),
            ], 1.2)
            raw_groups.extend([
                ("wire_ch1_left", w_ch1, "wire_blue"),
                ("wire_ch2_right", w_ch2, "wire_gold"),
                ("wire_power", w_pwr, "wire_red"),
                ("wire_i2c", w_i2c, "wire_green"),
            ])

        placed = [(gname, sh.translate((0.0, 0.0, stand_lift)), mat) for gname, sh, mat in raw_groups]
        return placed, stand_lift

    def build_cad(
        self,
        blueprint: Dict[str, Any],
        cad_dir: Path,
        physics_dir: Path,
    ) -> CadBuildOutput:
        import build123d as bd
        import trimesh
        from cad.build_hexapod import PALETTE, _pack_shapes_180mm

        asm_dir = cad_dir / "assembly"
        print_dir = cad_dir / "print_parts"
        plates_dir = cad_dir / "print_plates"
        for folder in (asm_dir, print_dir, plates_dir):
            folder.mkdir(parents=True, exist_ok=True)
            for old_f in folder.glob("*.st*"):
                old_f.unlink()

        layout = self._build_geometry_layout(blueprint)
        d = layout["d"]
        lower_h = layout["lower_h"]
        records = layout["records"]
        printable = layout["printable"]
        ch_lower_solid = layout["ch_lower_solid"]
        lid_solid = layout["lid_solid"]
        visor = layout["visor"]
        skids = layout["skids"]
        sled_placed = layout["sled_placed"]
        shelf_placed = layout["shelf_placed"]
        lipo_proxy = layout["lipo_proxy"]
        ctrl_proxy = layout["ctrl_proxy"]
        ubec_proxy = layout["ubec_proxy"]
        imu_proxy = layout["imu_proxy"]
        bus_proxy = layout["bus_proxy"]
        side_l = layout["side_l"]
        side_r = layout["side_r"]
        spine_snap = layout["spine_snap"]
        tibia_l = layout["tibia_l"]
        tibia_r = layout["tibia_r"]
        foot_tpu = layout["foot_tpu"]
        batt_spec = layout["batt_spec"]

        specs = self.part_specs(blueprint)
        qty_map = {s.name: s.qty for s in specs}
        parts_meta: Dict[str, Dict[str, Any]] = {}
        printed_mass_g = 0.0
        for pname, pshape in printable.items():
            stl_path = print_dir / f"{pname}.stl"
            step_path = print_dir / f"{pname}.step"
            bd.export_stl(pshape, str(stl_path))
            bd.export_step(pshape, str(step_path))
            metrics = inspect_binary_stl(stl_path)
            tm = trimesh.load_mesh(str(stl_path))
            vol_cm3 = abs(float(pshape.volume)) / 1000.0
            printed_mass_g += vol_cm3 * 1.25 * qty_map.get(pname, 0)
            parts_meta[pname] = {
                "qty": qty_map.get(pname, 1),
                "bbox_mm": list(metrics.size_mm),
                "min_z_mm": metrics.min_z_mm,
                "watertight": bool(tm.is_watertight and metrics.watertight),
                "mass_solid_1pc_g": round(vol_cm3 * 1.25, 1),
            }

        bed_max = float(blueprint["cad"]["print_bed_max_xy_mm"])
        allow_diag = bool(blueprint["cad"].get("allow_diagonal_plate_warning", False))
        mats = blueprint["cad"]["material_assignments"]
        split_rf_lid = canonicalize_material(mats["rf_lid"]) != canonicalize_material(mats["structural"])
        if split_rf_lid:
            plate_specs = [
                ("Plate_00_Test_Kuponu", [("00_TEST_COUPON", printable["00_TEST_COUPON"], 1)], 1, mats.get("test_coupon", mats["structural"])),
                ("Plate_01_Govde_AnaTekne", [("01_CH_LOWER", printable["01_CH_LOWER"], 1)], 1, mats["structural"]),
                ("Plate_02A_Vizor_ve_Kizak", [
                    ("02_VISOR_POD", printable["02_VISOR_POD"], 1),
                    ("03_BRAIN_SLED", printable["03_BRAIN_SLED"], 1),
                    ("03B_BUS_SHELF", printable["03B_BUS_SHELF"], 1),
                ], 1, mats["structural"]),
                ("Plate_02B_RF_Kapak", [("04_CH_TOP_LID", printable["04_CH_TOP_LID"], 1)], 1, mats["rf_lid"]),
                ("Plate_03_1x_Bacak_Seti", [
                    ("08_FEMUR_L", printable["08_FEMUR_L"], 1),
                    ("09_FEMUR_R", printable["09_FEMUR_R"], 1),
                    ("10_FEMUR_SPINE_SNAP", printable["10_FEMUR_SPINE_SNAP"], 1),
                    ("11_TIBIA_L", printable["11_TIBIA_L"], 1),
                    ("12_TIBIA_R", printable["12_TIBIA_R"], 1),
                ], 4, mats["structural"]),
                ("Plate_04_TPU_Ayak_ve_Kizak", [
                    ("05_SKID_RAILS", printable["05_SKID_RAILS"], 1),
                    ("13_FOOT_TPU_CLAW", printable["13_FOOT_TPU_CLAW"], 4),
                ], 1, mats["flexible"]),
            ]
        else:
            plate_specs = [
                ("Plate_00_Test_Kuponu", [("00_TEST_COUPON", printable["00_TEST_COUPON"], 1)], 1, mats.get("test_coupon", mats["structural"])),
                ("Plate_01_Govde_AnaTekne", [("01_CH_LOWER", printable["01_CH_LOWER"], 1)], 1, mats["structural"]),
                ("Plate_02_Kapak_Vizor_Kizak", [
                    ("04_CH_TOP_LID", printable["04_CH_TOP_LID"], 1),
                    ("02_VISOR_POD", printable["02_VISOR_POD"], 1),
                    ("03_BRAIN_SLED", printable["03_BRAIN_SLED"], 1),
                    ("03B_BUS_SHELF", printable["03B_BUS_SHELF"], 1),
                ], 1, mats["structural"]),
                ("Plate_03_1x_Bacak_Seti", [
                    ("08_FEMUR_L", printable["08_FEMUR_L"], 1),
                    ("09_FEMUR_R", printable["09_FEMUR_R"], 1),
                    ("10_FEMUR_SPINE_SNAP", printable["10_FEMUR_SPINE_SNAP"], 1),
                    ("11_TIBIA_L", printable["11_TIBIA_L"], 1),
                    ("12_TIBIA_R", printable["12_TIBIA_R"], 1),
                ], 4, mats["structural"]),
                ("Plate_04_TPU_Ayak_ve_Kizak", [
                    ("05_SKID_RAILS", printable["05_SKID_RAILS"], 1),
                    ("13_FOOT_TPU_CLAW", printable["13_FOOT_TPU_CLAW"], 4),
                ], 1, mats["flexible"]),
            ]
        plates_meta: Dict[str, Dict[str, Any]] = {}
        for base_name, item_list, repeat_count, plate_mat in plate_specs:
            packed_list = _pack_shapes_180mm(item_list, max_xy=bed_max, gap=5.5)
            for sub_idx, (_, comp_sh, item_names, size_xyz) in enumerate(packed_list):
                pname = base_name if len(packed_list) == 1 else f"{base_name}_{chr(65 + sub_idx)}"
                out_stl = plates_dir / f"{pname}.stl"
                bd.export_stl(comp_sh, str(out_stl))
                if (size_xyz[0] > bed_max + 0.5 or size_xyz[1] > bed_max + 0.5) and not allow_diag:
                    raise PlateOverflowError(f"{pname} tablayı aşıyor: {size_xyz}", part=pname)
                plates_meta[pname] = {
                    "print_repeats": repeat_count,
                    "bbox_mm": list(size_xyz),
                    "parts": item_names,
                    "material": plate_mat,
                }

        lid_assembled = lid_solid.translate((0.0, 0.0, lower_h))

        def _real_gap(a: Any, b: Any) -> float:
            try:
                if abs(float((a & b).volume)) > 0.1:
                    return 0.0
            except Exception:
                pass
            return round(float(a.distance_to(b)), 2)

        elec_proxies = [ctrl_proxy, ubec_proxy, imu_proxy, bus_proxy]
        min_pcb_gap = min(
            _real_gap(elec_proxies[i], elec_proxies[j])
            for i in range(len(elec_proxies))
            for j in range(i + 1, len(elec_proxies))
        )
        lipo_sled_gap = _real_gap(lipo_proxy, sled_placed)
        lid_clear_gap = min(_real_gap(ep, lid_assembled) for ep in elec_proxies)

        # Elektroniklerin alt gövde duvarlarıyla çarpışmadığını da doğrula
        for ep_name, ep_shape in [("lipo", lipo_proxy), ("controller", ctrl_proxy), ("ubec", ubec_proxy), ("imu", imu_proxy), ("bus_adapter", bus_proxy)]:
            if _real_gap(ep_shape, ch_lower_solid) <= 0.0:
                raise DfamContractError(
                    f"Quadruped '{ep_name}' modülü alt gövde (01_CH_LOWER) duvarına çarpıyor!",
                    remediation="cad.chassis_mm ölçülerini seçilen batarya ve kontrolcüye göre büyütün.",
                    part="01_CH_LOWER",
                )

        # Montaj STEP & GLB (4 bacak + servolar + kablolar + elektronikler dahil tam robot montajı)
        robot_id = blueprint["id"]
        asm_groups, _ = self._compose_assembly_groups(
            blueprint=blueprint,
            d=d,
            lower_h=lower_h,
            ch_lower_solid=ch_lower_solid,
            lid_solid=lid_solid,
            visor=visor,
            skids=skids,
            sled_placed=sled_placed,
            shelf_placed=shelf_placed,
            lipo_proxy=lipo_proxy,
            ctrl_proxy=ctrl_proxy,
            ubec_proxy=ubec_proxy,
            imu_proxy=imu_proxy,
            bus_proxy=bus_proxy,
            side_l=side_l,
            side_r=side_r,
            spine_snap=spine_snap,
            tibia_l=tibia_l,
            tibia_r=tibia_r,
            foot_tpu=foot_tpu,
            explode_top_z=0.0,
            explode_visor_x=0.0,
            explode_sled_z=0.0,
            explode_shelf_z=0.0,
            include_top_lid=True,
            include_legs=True,
            include_wires=True,
            ground_at_z0=True,
        )

        bd.export_step(bd.Compound([s for _, s, _ in asm_groups]), str(asm_dir / f"{robot_id}_assembly.step"))
        scene = trimesh.Scene()
        tmp_stl = cad_dir / "_tmp_q.stl"
        for idx, (gname, sh, mat_key) in enumerate(asm_groups):
            bd.export_stl(sh, str(tmp_stl))
            tm = trimesh.load_mesh(str(tmp_stl))
            rgb, _, _ = PALETTE[mat_key]
            rgba = [int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255), 255]
            tm.visual = trimesh.visual.ColorVisuals(mesh=tm, face_colors=rgba)
            scene.add_geometry(tm, node_name=f"{idx:02d}_{gname}")
        if tmp_stl.exists():
            tmp_stl.unlink()
        scene.export(str(asm_dir / f"{robot_id}_assembly.glb"))

        hw = blueprint["hardware"]
        servo_spec = get_servo_spec(hw["servos"][0]["model"])
        servo_total = sum(int(s["count"]) for s in hw["servos"])
        total_mass_g = round((printed_mass_g / 1.25) * 0.75 + servo_total * servo_spec.mass_g + batt_spec.mass_g + 75.0, 1)
        bb_all = bd.Compound([s for _, s, _ in asm_groups]).bounding_box()
        manifest = {
            "robot_id": robot_id,
            "archetype": "quadruped",
            "preset": blueprint.get("preset", "standard"),
            "checks": {
                "electronics_pairwise_min_gap_mm": min_pcb_gap,
                "brain_to_lid_clearance_mm": lid_clear_gap,
                "lipo_to_brain_tray_mm": lipo_sled_gap,
            },
            "stats": {
                "solid_100_parts_mass_g": round(printed_mass_g, 1),
                "realistic_print_35pct_mass_g": round((printed_mass_g / 1.25) * 0.75, 1),
                "total_estimated_mass_g": total_mass_g,
                "overall_bbox_mm": [round(bb_all.size.X, 1), round(bb_all.size.Y, 1), round(bb_all.size.Z, 1)],
            },
            "parts": parts_meta,
            "plates": plates_meta,
            "dfam_records": {k: v.to_dict() for k, v in records.items()},
        }
        (cad_dir / "manifest.json").write_bytes(json.dumps(manifest, indent=2).encode("utf-8"))

        physics_dir.mkdir(parents=True, exist_ok=True)
        model_xml_path = physics_dir / "model.xml"
        model_xml_path.write_bytes(self._generate_mjcf(blueprint, d).encode("utf-8"))
        robot_yaml_path = physics_dir / "robot.yaml"
        robot_yaml_path.write_bytes(self._generate_robot_yaml(blueprint).encode("utf-8"))

        return CadBuildOutput(
            part_specs=specs,
            dfam_records=records,
            manifest=manifest,
            robot_yaml_path=robot_yaml_path,
            model_xml_path=model_xml_path,
        )

    def _generate_robot_yaml(self, blueprint: Dict[str, Any]) -> str:
        rl = blueprint["rl_contract"]
        hz = float(rl["control_hz"])
        physics_dt = float(rl.get("physics_dt", 0.005))
        decimation = max(1, round((1.0 / hz) / physics_dt))
        default_pose = rl["default_pose"]
        servo_model = blueprint["hardware"]["servos"][0]["model"]
        servo_spec = get_servo_spec(servo_model)
        eff_max = min(float(blueprint["physics_gates"]["torque_limit_nm"]), servo_spec.stall_torque_nm)

        lines = [
            f"name: {blueprint['id']}",
            "schema_version: 1",
            "units: SI",
            "frame:",
            "  up: +Z",
            "  forward: +X",
            "joints:",
        ]
        sid = 1
        legs = [("FL", "uart1_left"), ("FR", "uart2_right"), ("RL", "uart1_left"), ("RR", "uart2_right")]
        for leg, bus in legs:
            for kind, lim, kp, kd in [
                ("hip", "[-0.9, 1.1]", 34.0, 2.0),
                ("knee", "[-1.9, -0.1]", 32.0, 1.8),
            ]:
                lines.extend([
                    f"- name: {leg}_{kind}",
                    f"  limit: {lim}",
                    f"  kp: {kp:.1f}",
                    f"  kd: {kd:.1f}",
                    f"  effort_max: {eff_max:.2f}",
                    f"  bus: {bus}",
                    f"  actuator_model: {servo_model}",
                    f"  servo_id: {sid}",
                    "  zero_tick: 2048",
                    "  direction: 1",
                ])
                sid += 1
        lines.append("default_pose:")
        for v in default_pose:
            lines.append(f"- {float(v):.6f}")
        lines.extend(["feet:", "- FL_foot", "- FR_foot", "- RL_foot", "- RR_foot", "control:", f"  physics_dt: {physics_dt}", f"  decimation: {decimation}", ""])
        return "\n".join(lines)

    def _generate_mjcf(self, blueprint: Dict[str, Any], d: Dict[str, float]) -> str:
        hx = d["ch_l"] / 2000.0
        hy = d["ch_w"] / 2000.0
        hz = d["ch_h"] / 2000.0
        thigh_m = d["thigh"] / 1000.0
        shin_m = d["shin"] / 1000.0
        foot_r_m = d["foot_r"] / 1000.0
        pose = blueprint["rl_contract"]["default_pose"]
        hip_q = float(pose[0])
        knee_q = float(pose[1])
        # Nominal ayak ucu derinligi -> govdeyi zemine oturt
        z_thigh = -thigh_m * math.cos(hip_q)
        z_shin = -shin_m * math.cos(hip_q + knee_q)
        stand_z = abs(z_thigh + z_shin) + foot_r_m + 0.004

        legs = [
            ("FL", +hx * 0.88, +hy + 0.020),
            ("FR", +hx * 0.88, -(hy + 0.020)),
            ("RL", -hx * 0.88, +hy + 0.020),
            ("RR", -hx * 0.88, -(hy + 0.020)),
        ]
        leg_xml: List[str] = []
        excludes: List[str] = []
        actuators: List[str] = []
        for lname, lx, ly in legs:
            leg_xml.append(
                f"""      <body name="{lname}_hip_link" pos="{lx:.4f} {ly:.4f} 0">
        <joint name="{lname}_hip" type="hinge" axis="0 1 0" range="-0.9 1.1"/>
        <geom name="{lname}_thigh_col" type="capsule" fromto="0 0 0 0 0 -{thigh_m:.4f}" size="0.013" mass="0.08"/>
        <body name="{lname}_knee_link" pos="0 0 -{thigh_m:.4f}">
          <joint name="{lname}_knee" type="hinge" axis="0 1 0" range="-1.9 -0.1"/>
          <geom name="{lname}_shin_col" type="capsule" fromto="0 0 0 0 0 -{shin_m:.4f}" size="0.010" mass="0.05"/>
          <body name="{lname}_foot_body" pos="0 0 -{shin_m:.4f}">
            <geom name="{lname}_foot" type="sphere" size="{foot_r_m:.4f}" mass="0.015" friction="1.25 0.03 0.006"/>
          </body>
        </body>
      </body>"""
            )
            excludes.extend([
                f'    <exclude body1="torso" body2="{lname}_hip_link"/>',
                f'    <exclude body1="{lname}_hip_link" body2="{lname}_knee_link"/>',
                f'    <exclude body1="{lname}_knee_link" body2="{lname}_foot_body"/>',
            ])
            actuators.extend([
                f'    <motor name="{lname}_hip_motor" joint="{lname}_hip"/>',
                f'    <motor name="{lname}_knee_motor" joint="{lname}_knee"/>',
            ])

        return "\n".join([
            f'<mujoco model="{blueprint["id"]}">',
            '  <compiler angle="radian" inertiafromgeom="auto"/>',
            '  <option timestep="0.005" gravity="0 0 -9.81" iterations="50" tolerance="1e-10" integrator="implicitfast"/>',
            '  <default>',
            '    <joint armature="0.02" damping="0.6" limited="true"/>',
            '    <geom contype="1" conaffinity="1" condim="4" friction="1.2 0.02 0.005"/>',
            '    <motor ctrlrange="-3.5 3.5" ctrllimited="true"/>',
            '  </default>',
            '  <worldbody>',
            '    <light pos="0 0 2" dir="0 0 -1" directional="true"/>',
            '    <geom name="floor" pos="0 0 0" size="0 0 1" type="plane" friction="1.2 0.02 0.005"/>',
            f'    <body name="torso" pos="0 0 {stand_z:.4f}">',
            '      <freejoint name="root"/>',
            f'      <geom name="torso_geom" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" mass="0.52"/>',
            *leg_xml,
            '    </body>',
            '  </worldbody>',
            '  <contact>',
            *excludes,
            '  </contact>',
            '  <actuator>',
            *actuators,
            '  </actuator>',
            '</mujoco>',
            '',
        ])

    @staticmethod
    def _solve_leg_ik(fx: float, fz: float, thigh_m: float, shin_m: float) -> Tuple[float, float]:
        r = math.hypot(fx, fz)
        min_r = abs(thigh_m - shin_m) + 0.006
        max_r = thigh_m + shin_m - 0.004
        r = max(min_r, min(max_r, r))
        cos_k = max(-1.0, min(1.0, (r * r - thigh_m * thigh_m - shin_m * shin_m) / (2.0 * thigh_m * shin_m)))
        knee = -math.acos(cos_k)
        a_term = thigh_m + shin_m * math.cos(knee)
        b_term = shin_m * math.sin(knee)
        hip = math.atan2(-fx, -fz) - math.atan2(b_term, a_term)
        return max(-0.88, min(1.08, hip)), max(-1.88, min(-0.12, knee))

    def verify_physics(self, blueprint: Dict[str, Any], physics_dir: Path) -> Dict[str, Any]:
        from dataclasses import replace
        import mujoco
        import numpy as np
        from cad.lib.hardware_catalog import SERVOS
        from packages.core.actuator_bam import BAMActuatorConfig, HexapodBAMActuatorGroup

        def _quat_to_euler_deg(quat: np.ndarray) -> Tuple[float, float, float]:
            qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
            roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
            sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
            pitch = math.asin(sinp)
            yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)

        def _bam_cfg(voltage: float, effort_lim: float) -> BAMActuatorConfig:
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
                effort_max=effort_lim,
                voltage_floor_ratio=0.72,
            )

        xml_bytes = (physics_dir / "model.xml").read_bytes()
        xml_str = xml_bytes.decode("utf-8")
        xml_sha = compute_bytes_sha256(xml_bytes)
        d = self._dims(blueprint)
        hx = d["ch_l"] / 2000.0
        thigh_m = d["thigh"] / 1000.0
        shin_m = d["shin"] / 1000.0

        pg = blueprint["physics_gates"]
        torque_limit = float(pg["torque_limit_nm"])
        max_static_tilt = float(pg.get("max_static_tilt_deg", pg.get("min_static_tilt_deg", 3.5)))
        step_h_mm = float(pg.get("step_height_mm", 0.0))
        step_h_m = step_h_mm / 1000.0
        nom_v = float(pg.get("voltage_nominal_v", 12.0))
        sag_v = float(pg.get("voltage_sag_test_v", 10.2)) if bool(pg.get("enable_voltage_sag", True)) else nom_v
        servo_model = blueprint["hardware"]["servos"][0]["model"]
        servo_stall = SERVOS[servo_model].stall_torque_nm if servo_model in SERVOS else torque_limit
        eff_limit = min(torque_limit, servo_stall)

        nom = np.array(blueprint["rl_contract"]["default_pose"], dtype=np.float32)
        hip0, knee0 = float(nom[0]), float(nom[1])
        x_nom = -thigh_m * math.sin(hip0) - shin_m * math.sin(hip0 + knee0)
        z_nom = -thigh_m * math.cos(hip0) - shin_m * math.cos(hip0 + knee0)
        kps = np.tile(np.array([34.0, 32.0], dtype=np.float32), 4)
        kds = np.tile(np.array([2.0, 1.8], dtype=np.float32), 4)

        # Test 1: Statik Denge
        model = mujoco.MjModel.from_xml_string(xml_str)
        data = mujoco.MjData(model)
        data.qpos[7:15] = nom
        mujoco.mj_forward(model, data)
        bam = HexapodBAMActuatorGroup(8, _bam_cfg(nom_v, eff_limit))
        bam.reset(data.qpos[7:15])
        max_tilt, max_tau = 0.0, 0.0
        dt = float(model.opt.timestep)
        for _ in range(int(1.5 / dt)):
            tau = bam.compute_control_torques(nom, data.qpos[7:15], data.qvel[6:14], kps, kds, dt=dt)
            data.ctrl[:] = tau
            mujoco.mj_step(model, data)
            r, p, _ = _quat_to_euler_deg(data.qpos[3:7])
            max_tilt = max(max_tilt, abs(r), abs(p))
            max_tau = max(max_tau, float(np.max(np.abs(tau))))
        t1 = {
            "passed": max_tilt <= max_static_tilt and max_tau < min(2.2, eff_limit),
            "total_mass_kg": round(float(np.sum(model.body_mass)), 3),
            "stand_z_m": round(float(data.qpos[2]), 4),
            "max_tilt_deg": round(max_tilt, 2),
            "static_peak_torque_nm": round(max_tau, 3),
        }

        # Test 2: Faz A (Düz Yürüyüş) + Faz B (Diferansiyel Dönüş) + Faz C (Gerçek MuJoCo Basamak Tırmanma @ Voltaj Düşümü)
        # Faz A: 1.8s düz trot (nom_v)
        mujoco.mj_resetData(model, data)
        data.qpos[7:15] = nom
        mujoco.mj_forward(model, data)
        bam.reset(data.qpos[7:15])
        x0 = float(data.qpos[0])
        t2_tilt, t2_tau, min_veff = 0.0, 0.0, nom_v
        for step_i in range(int(1.8 / dt)):
            ramp = min(1.0, (step_i * dt) / 0.25)
            ph = (step_i * dt) * 2.4 * 2.0 * math.pi
            tgt = nom.copy()
            for leg_i, offset in enumerate([0.0, math.pi, math.pi, 0.0]):
                p = ph + offset
                s = math.sin(p)
                sx = -0.025 * math.cos(p)
                sz = 0.026 * max(0.0, s) - 0.002 * max(0.0, -s)
                h_a, k_a = self._solve_leg_ik(x_nom + ramp * sx, z_nom + ramp * sz, thigh_m, shin_m)
                tgt[leg_i * 2 + 0] = h_a
                tgt[leg_i * 2 + 1] = k_a
            tau = bam.compute_control_torques(tgt, data.qpos[7:15], data.qvel[6:14], kps, kds, dt=dt)
            data.ctrl[:] = tau
            mujoco.mj_step(model, data)
            r, p, _ = _quat_to_euler_deg(data.qpos[3:7])
            t2_tilt = max(t2_tilt, abs(r), abs(p))
            t2_tau = max(t2_tau, float(np.max(np.abs(tau))))
            min_veff = min(min_veff, bam.last_effective_voltage)
        dx_flat = float(data.qpos[0]) - x0

        # Faz B: 1.4s diferansiyel skid-steer dönüş
        _, _, yaw0 = _quat_to_euler_deg(data.qpos[3:7])
        for step_i in range(int(1.4 / dt)):
            ph = (step_i * dt) * 2.4 * 2.0 * math.pi
            tgt = nom.copy()
            for leg_i, (offset, lr_sign) in enumerate([(0.0, -1.0), (math.pi, 1.0), (math.pi, -1.0), (0.0, 1.0)]):
                p = ph + offset
                s = math.sin(p)
                sx = -0.022 * lr_sign * math.cos(p)
                sz = 0.026 * max(0.0, s) - 0.002 * max(0.0, -s)
                h_a, k_a = self._solve_leg_ik(x_nom + sx, z_nom + sz, thigh_m, shin_m)
                tgt[leg_i * 2 + 0] = h_a
                tgt[leg_i * 2 + 1] = k_a
            tau = bam.compute_control_torques(tgt, data.qpos[7:15], data.qvel[6:14], kps, kds, dt=dt)
            data.ctrl[:] = tau
            mujoco.mj_step(model, data)
            r, p, _ = _quat_to_euler_deg(data.qpos[3:7])
            t2_tilt = max(t2_tilt, abs(r), abs(p))
            t2_tau = max(t2_tau, float(np.max(np.abs(tau))))
            min_veff = min(min_veff, bam.last_effective_voltage)
        _, _, yaw1 = _quat_to_euler_deg(data.qpos[3:7])
        dyaw_deg = (yaw1 - yaw0 + 180.0) % 360.0 - 180.0

        # Faz C: Gerçek MuJoCo step_height_mm basamak tırmanma testi (sag_v düşük voltaj altında!)
        climb_z_gain = 0.0
        climb_ok = True
        if step_h_m > 0.0:
            foot_r_m = d["foot_r"] / 1000.0
            step_start = max(hx + 0.025, hx * 0.88 + x_nom + foot_r_m + 0.025)
            step_cx = step_start + 0.45
            step_xml = xml_str.replace(
                '<geom name="floor"',
                f'<geom name="test_step_{int(round(step_h_mm))}mm" type="box" pos="{step_cx:.4f} 0 {step_h_m / 2.0:.5f}" size="0.45 0.45 {step_h_m / 2.0:.5f}" friction="1.25 0.02 0.005" rgba="0.85 0.45 0.12 1"/>\n    <geom name="floor"',
            )
            step_model = mujoco.MjModel.from_xml_string(step_xml)
            step_data = mujoco.MjData(step_model)
            step_data.qpos[7:15] = nom
            mujoco.mj_forward(step_model, step_data)
            z0_step = float(step_data.qpos[2])
            x0_step = float(step_data.qpos[0])
            bam_low = HexapodBAMActuatorGroup(8, _bam_cfg(sag_v, eff_limit))
            bam_low.reset(step_data.qpos[7:15])
            max_z_climb = z0_step
            climb_tilt = 0.0
            lift_m = min(0.044, max(0.038, step_h_m + 0.018))
            for step_i in range(int(4.0 / dt)):
                ramp = min(1.0, (step_i * dt) / 0.25)
                ph = (step_i * dt) * 2.5 * 2.0 * math.pi
                tgt = nom.copy()
                for leg_i, offset in enumerate([0.0, math.pi, math.pi, 0.0]):
                    p = ph + offset
                    s = math.sin(p)
                    sx = -0.030 * math.cos(p)
                    sz = lift_m * max(0.0, s) - 0.0025 * max(0.0, -s)
                    h_a, k_a = self._solve_leg_ik(x_nom + ramp * sx, z_nom + ramp * sz, thigh_m, shin_m)
                    tgt[leg_i * 2 + 0] = h_a
                    tgt[leg_i * 2 + 1] = k_a
                tau = bam_low.compute_control_torques(tgt, step_data.qpos[7:15], step_data.qvel[6:14], kps, kds, dt=dt)
                step_data.ctrl[:] = tau
                mujoco.mj_step(step_model, step_data)
                r, p, _ = _quat_to_euler_deg(step_data.qpos[3:7])
                tilt_now = max(abs(r), abs(p))
                climb_tilt = max(climb_tilt, tilt_now)
                t2_tilt = max(t2_tilt, tilt_now)
                t2_tau = max(t2_tau, float(np.max(np.abs(tau))))
                min_veff = min(min_veff, bam_low.last_effective_voltage)
                if tilt_now < 25.0:
                    max_z_climb = max(max_z_climb, float(step_data.qpos[2]))
            climb_z_gain = max_z_climb - z0_step
            climb_dx = float(step_data.qpos[0]) - x0_step
            climb_ok = (climb_z_gain >= step_h_m * 0.50) and (climb_dx >= 0.12) and (climb_tilt < 25.0)

        t2 = {
            "passed": bool(
                t2_tau <= torque_limit + 1e-3
                and t2_tilt < 25.0
                and dx_flat >= 0.06
                and abs(dyaw_deg) >= 20.0
                and climb_ok
            ),
            "dx_flat_1_8s_m": round(dx_flat, 3),
            "turn_deg_1_4s": round(dyaw_deg, 1),
            "step_height_mm": round(step_h_mm, 1),
            "climb_22mm_step_z_gain_m": round(climb_z_gain, 4),
            "max_tilt_deg": round(t2_tilt, 2),
            "peak_torque_nm": round(t2_tau, 3),
            "torque_limit_nm": torque_limit,
            "min_effective_voltage_v": round(min_veff, 2),
        }

        # Test 3: Düşüş + yanal darbe
        mujoco.mj_resetData(model, data)
        data.qpos[7:15] = nom
        data.qpos[2] += 0.05
        mujoco.mj_forward(model, data)
        bam.reset(data.qpos[7:15])
        y0 = float(data.qpos[1])
        drop_tilt = 0.0
        for _ in range(int(0.8 / dt)):
            tau = bam.compute_control_torques(nom, data.qpos[7:15], data.qvel[6:14], kps, kds, dt=dt)
            data.ctrl[:] = tau
            mujoco.mj_step(model, data)
            r, p, _ = _quat_to_euler_deg(data.qpos[3:7])
            drop_tilt = max(drop_tilt, abs(r), abs(p))
        data.qvel[1] += 0.55
        push_tilt = 0.0
        for _ in range(int(1.0 / dt)):
            tau = bam.compute_control_torques(nom, data.qpos[7:15], data.qvel[6:14], kps, kds, dt=dt)
            data.ctrl[:] = tau
            mujoco.mj_step(model, data)
            r, p, _ = _quat_to_euler_deg(data.qpos[3:7])
            push_tilt = max(push_tilt, abs(r), abs(p))
        r_e, p_e, _ = _quat_to_euler_deg(data.qpos[3:7])
        rec_tilt = max(abs(r_e), abs(p_e))
        t3 = {
            "passed": max(drop_tilt, push_tilt) < 18.0 and rec_tilt < 6.0,
            "drop_60mm_max_tilt_deg": round(drop_tilt, 2),
            "lateral_push_max_tilt_deg": round(push_tilt, 2),
            "recovered_tilt_deg": round(rec_tilt, 2),
            "lateral_slip_m": round(abs(float(data.qpos[1]) - y0), 3),
        }

        # Test 4: 200-poz dinamik self-collision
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
        scan_model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        scan_data = mujoco.MjData(scan_model)
        collisions: List[str] = []
        n_poses = max(200, int(blueprint["physics_gates"]["self_collision_poses"]))
        for idx in range(n_poses):
            t = idx / max(1, n_poses - 1) * math.pi * 4.0
            for leg in range(4):
                scan_data.qpos[leg * 2 + 0] = float(nom[leg * 2 + 0]) + 0.55 * math.sin(t + leg)
                scan_data.qpos[leg * 2 + 1] = float(nom[leg * 2 + 1]) + 0.55 * math.cos(t * 1.2 + leg)
            mujoco.mj_forward(scan_model, scan_data)
            for ci in range(scan_data.ncon):
                con = scan_data.contact[ci]
                g1 = mujoco.mj_id2name(scan_model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1)
                g2 = mujoco.mj_id2name(scan_model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2)
                if "floor" in (g1, g2):
                    continue
                pair = " <-> ".join(sorted([g1 or "", g2 or ""]))
                if pair not in collisions:
                    collisions.append(pair)
        t4 = {"passed": len(collisions) == 0, "swept_poses": n_poses, "self_collision_pairs": collisions}

        report = {
            "preset": blueprint.get("preset", "standard"),
            "robot_id": blueprint["id"],
            "model_xml_sha256": xml_sha,
            "test_1_static_balance": t1,
            "test_2_sts3215_torque_and_step": t2,
            "test_3_friction_drop_and_push": t3,
            "test_4_dynamic_self_collision": t4,
            "all_passed": t1["passed"] and t2["passed"] and t3["passed"] and t4["passed"],
        }
        (physics_dir / "PHYSICS_REPORT.json").write_bytes(json.dumps(report, indent=2).encode("utf-8"))
        return report

    def render_manual_images(
        self,
        blueprint: Dict[str, Any],
        cad_dir: Path,
        manual_images_dir: Path,
    ) -> Dict[str, Path]:
        import build123d as bd
        from cad.build_hexapod import _render_vtk_scene
        from cad.components import build_wire_tube, load_normalized_sts3215, load_passive_horn

        manual_images_dir.mkdir(parents=True, exist_ok=True)
        preset = blueprint.get("preset", "standard")
        bed_max = float(blueprint["cad"]["print_bed_max_xy_mm"])
        plates = sorted((cad_dir / "print_plates").glob("*.stl"))
        parts = sorted((cad_dir / "print_parts").glob("*.stl"))

        layout = self._build_geometry_layout(blueprint)
        d = layout["d"]
        lower_h = layout["lower_h"]
        common_kwargs = dict(
            blueprint=blueprint,
            d=d,
            lower_h=lower_h,
            ch_lower_solid=layout["ch_lower_solid"],
            lid_solid=layout["lid_solid"],
            visor=layout["visor"],
            skids=layout["skids"],
            sled_placed=layout["sled_placed"],
            shelf_placed=layout["shelf_placed"],
            lipo_proxy=layout["lipo_proxy"],
            ctrl_proxy=layout["ctrl_proxy"],
            ubec_proxy=layout["ubec_proxy"],
            imu_proxy=layout["imu_proxy"],
            bus_proxy=layout["bus_proxy"],
            side_l=layout["side_l"],
            side_r=layout["side_r"],
            spine_snap=layout["spine_snap"],
            tibia_l=layout["tibia_l"],
            tibia_r=layout["tibia_r"],
            foot_tpu=layout["foot_tpu"],
        )

        full_groups, stand_lift = self._compose_assembly_groups(
            **common_kwargs,
            explode_top_z=0.0,
            explode_visor_x=0.0,
            explode_sled_z=0.0,
            explode_shelf_z=0.0,
            include_top_lid=True,
            include_legs=True,
            include_wires=True,
            ground_at_z0=True,
        )

        outputs: Dict[str, Path] = {}

        # 00_full_vs_parts: Solda tam montajlı quadruped, sağda tek tek Z=0 baskı parçaları
        scene_00: List[Tuple[str, Any, str]] = [
            (f"asm_{n}", sh.translate((-230.0, 0.0, 0.0)), mat) for n, sh, mat in full_groups
        ]
        scene_00.append(("asm_pad", bd.Box(340.0, 340.0, 1.4).translate((-230.0, 0.0, -1.2)), "bed_grid"))
        for idx, pf in enumerate(parts):
            r, c = divmod(idx, 4)
            px = 70.0 + c * 145.0
            py = 195.0 - r * 145.0
            sh = bd.import_stl(str(pf))
            mat = "tpu" if ("TPU" in pf.name or "SKID" in pf.name) else ("titanium" if ("00_" in pf.name or "SLED" in pf.name or "BUS" in pf.name) else "carbon")
            scene_00.append((f"part_{pf.stem}", sh.translate((px, py, 0.0)), mat))
            scene_00.append((f"tile_{pf.stem}", bd.Box(128.0, 132.0, 1.4).translate((px, py, -1.2)), "bed_grid"))

        p00 = manual_images_dir / f"{preset}_manual_00_full_vs_parts.png"
        _render_vtk_scene(
            scene_00,
            p00,
            cam_pos=(100.0, -900.0, 680.0),
            focal=(60.0, 0.0, 30.0),
            size=(1600, 900),
            show_floor=True,
            floor_half=800.0,
        )
        outputs["full_vs_parts"] = p00

        # 01_print_plates_map: 180x180mm (veya bed_max) yazıcı tablaları
        scene_01: List[Tuple[str, Any, str]] = []
        for idx, pf in enumerate(plates):
            r, c = divmod(idx, 3)
            px = (c - 1) * (bed_max + 35.0)
            py = (0.5 - r) * (bed_max + 35.0)
            sh = bd.import_stl(str(pf))
            mat = "tpu" if "TPU" in pf.name else ("gold" if "00_" in pf.name else "carbon")
            scene_01.append((pf.stem, sh.translate((px, py, 0.0)), mat))
            scene_01.append((f"bed_{pf.stem}", bd.Box(bed_max, bed_max, 1.8).translate((px, py, -1.0)), "bed_grid"))
        p01 = manual_images_dir / f"{preset}_manual_01_print_plates_map.png"
        _render_vtk_scene(
            scene_01,
            p01,
            cam_pos=(0.0, -520.0, 620.0),
            focal=(0.0, 0.0, 0.0),
            size=(1600, 960),
            show_floor=True,
            floor_half=520.0,
        )
        outputs["print_plates"] = p01

        # 02_chassis_electronics_wiring: Açık alt gövde + patlatılmış üst kapak + elektronikler + 4 kablo kanalı
        chassis_wiring_groups, _ = self._compose_assembly_groups(
            **common_kwargs,
            explode_top_z=92.0,
            explode_visor_x=18.0,
            explode_sled_z=20.0,
            explode_shelf_z=38.0,
            include_top_lid=True,
            include_legs=False,
            include_wires=True,
            ground_at_z0=False,
        )
        p02 = manual_images_dir / f"{preset}_manual_02_chassis_electronics_wiring.png"
        _render_vtk_scene(
            chassis_wiring_groups,
            p02,
            cam_pos=(260.0, -250.0, 290.0),
            focal=(0.0, 0.0, lower_h + 24.0),
            size=(1600, 1000),
            show_floor=False,
        )
        outputs["chassis_wiring"] = p02

        # 03_visor_and_brain_sled: Ön vizör kartuşu + 03_BRAIN_SLED + 03B_BUS_SHELF + 04_CH_TOP_LID ayrılmış yakından
        visor_sled_groups, _ = self._compose_assembly_groups(
            **common_kwargs,
            explode_top_z=98.0,
            explode_visor_x=44.0,
            explode_sled_z=28.0,
            explode_shelf_z=46.0,
            include_top_lid=True,
            include_legs=False,
            include_wires=True,
            ground_at_z0=False,
        )
        visor_sled_filtered = [
            g for g in visor_sled_groups
            if not g[0].endswith("_hip_srv") and g[0] not in ("wire_ch1_left", "wire_ch2_right")
        ]
        p03 = manual_images_dir / f"{preset}_manual_03_visor_and_brain_sled.png"
        _render_vtk_scene(
            visor_sled_filtered,
            p03,
            cam_pos=(265.0, -145.0, 165.0),
            focal=(20.0, 0.0, lower_h + 20.0),
            size=(1600, 1000),
            show_floor=False,
        )
        outputs["visor_and_sled"] = p03

        # 04_leg_clamshell_exploded: Tek quadruped bacağının patlatılmış 2-yarım kapak + Passive_Horn_01 + kablo görünümü
        sts = load_normalized_sts3215()
        ph = load_passive_horn()
        thigh_l = d["thigh"]
        shin_l = d["shin"]
        x_fem = 22.0
        x_knee_srv = x_fem + thigh_l + 22.0
        x_tib = x_knee_srv + 26.0
        x_foot = x_tib + shin_l + 12.0
        leg_exp: List[Tuple[str, Any, str]] = [
            ("exp_hip_srv", sts.rotate(bd.Axis.X, -90.0), "servo_dark"),
            ("exp_femur_l", layout["side_l"].translate((x_fem, +24.0, 0.0)), "carbon"),
            ("exp_femur_r", layout["side_r"].translate((x_fem, -24.0, 0.0)), "carbon"),
            ("exp_femur_snap", layout["spine_snap"].translate((x_fem + thigh_l * 0.45, 0.0, +34.0)), "cyan"),
            ("exp_knee_srv", sts.rotate(bd.Axis.X, -90.0).translate((x_knee_srv, 0.0, 0.0)), "servo_dark"),
            ("exp_tibia_l", layout["tibia_l"].translate((x_tib, +22.0, 0.0)), "carbon"),
            ("exp_tibia_r", layout["tibia_r"].translate((x_tib, -22.0, 0.0)), "carbon"),
            ("exp_ph_knee", ph.rotate(bd.Axis.X, 90.0).translate((x_tib, -46.0, 0.0)), "chrome"),
            ("exp_foot_tpu", layout["foot_tpu"].rotate(bd.Axis.Y, 90.0).translate((x_foot, 0.0, 0.0)), "tpu"),
            ("exp_wire", build_wire_tube([(0.0, 0.0, +16.0), (x_fem + 10.0, 0.0, +18.0), (x_fem + thigh_l * 0.65, 0.0, +18.0), (x_knee_srv, 0.0, +8.0)], 1.6), "wire_blue"),
        ]
        p04 = manual_images_dir / f"{preset}_manual_04_leg_clamshell_exploded.png"
        _render_vtk_scene(
            leg_exp,
            p04,
            cam_pos=(135.0, -340.0, 145.0),
            focal=(105.0, 0.0, 0.0),
            size=(1600, 920),
            show_floor=False,
        )
        outputs["leg_exploded"] = p04

        # 05_wiring_and_servo_id_map: Üst kapaksız tepe görünümü (CH1-L / CH2-R / Güç / I2C + 4 bacak)
        open_top_groups, _ = self._compose_assembly_groups(
            **common_kwargs,
            explode_top_z=0.0,
            explode_visor_x=0.0,
            explode_sled_z=0.0,
            explode_shelf_z=0.0,
            include_top_lid=False,
            include_legs=True,
            include_wires=True,
            ground_at_z0=True,
        )
        p05 = manual_images_dir / f"{preset}_manual_05_wiring_and_servo_id_map.png"
        _render_vtk_scene(
            open_top_groups,
            p05,
            cam_pos=(0.0, -35.0, 560.0),
            focal=(0.0, 0.0, stand_lift),
            size=(1600, 1050),
            show_floor=True,
            floor_half=420.0,
        )
        outputs["wiring_top"] = p05

        return outputs
