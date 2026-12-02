"""Hexapod (18-DOF, 6 Bacak) CAD + 1:1 MuJoCo + DfAM BRep Doğrulamalı Arketip Adaptörü."""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

from cad.lib.dfam import PRINT_FIT, PartDfamRecord, PartSpec, inspect_binary_stl
from cad.lib.hardware_catalog import get_battery_spec, get_controller_spec, get_servo_spec
from cad.lib.material_rules import canonicalize_material
from packages.core.contract_errors import DfamContractError, PlateOverflowError
from packages.core.validator import compute_bytes_sha256

from .base import CadBuildOutput


def _probe_cavity_present(shape: Any, pos: tuple[float, float, float], probe_r: float, probe_h: float, *, rot_x: float = 0.0, rot_y: float = 0.0) -> bool:
    """Parçada beklenen cepte malzemenin oyulmuş (boş) ve çevresinde katı duvar olduğunu doğrular."""
    import build123d as bd

    inner = bd.Cylinder(probe_r, probe_h)
    outer = bd.Cylinder(probe_r + 3.0, probe_h + 2.0) - bd.Cylinder(probe_r + 0.5, probe_h + 3.0)
    if abs(rot_x) > 1e-4:
        inner = inner.rotate(bd.Axis.X, rot_x)
        outer = outer.rotate(bd.Axis.X, rot_x)
    if abs(rot_y) > 1e-4:
        inner = inner.rotate(bd.Axis.Y, rot_y)
        outer = outer.rotate(bd.Axis.Y, rot_y)
    inner = inner.translate(pos)
    outer = outer.translate(pos)
    try:
        inner_inter = abs(float((shape & inner).volume))
        outer_inter = abs(float((shape & outer).volume))
        inner_vol = abs(float(inner.volume))
        return (inner_inter <= inner_vol * 0.25) and (outer_inter >= 5.0)
    except Exception:
        return False


def _probe_box_cavity(shape: Any, pos: tuple[float, float, float], inner_xyz: tuple[float, float, float], wall_pad: float = 4.0) -> bool:
    """Kutu kesitli kablo kanalı / pencere / trapez yuvasının oyulmuş olduğunu ve çevresinde katı bulunduğunu doğrular."""
    import build123d as bd

    ix, iy, iz = inner_xyz
    inner = bd.Box(ix, iy, iz).translate(pos)
    outer = (bd.Box(ix + 2 * wall_pad, iy + 2 * wall_pad, iz + 2 * wall_pad) - bd.Box(ix + 0.4, iy + 0.4, iz + 0.4)).translate(pos)
    try:
        inner_inter = abs(float((shape & inner).volume))
        outer_inter = abs(float((shape & outer).volume))
        inner_vol = abs(float(inner.volume))
        return (inner_inter <= inner_vol * 0.30) and (outer_inter >= 5.0)
    except Exception:
        return False


def _probe_solid_present(shape: Any, pos: tuple[float, float, float], probe_xyz: tuple[float, float, float], min_vol: float = 15.0) -> bool:
    """Beklenen bölgede trapez kilit dişi gibi katı çıkıntının mevcut olduğunu doğrular."""
    import build123d as bd

    px, py, pz = probe_xyz
    probe = bd.Box(px, py, pz).translate(pos)
    try:
        return abs(float((shape & probe).volume)) >= min_vol
    except Exception:
        return False


class HexapodArchetype:
    archetype_id = "hexapod"

    def part_specs(self, blueprint: Dict[str, Any]) -> List[PartSpec]:
        return [
            PartSpec("00_TEST_COUPON", 0, "coupon", load_bearing=False, is_test_coupon=True, required_m3_nut_pockets=1, required_passive_horn_pockets=1, required_wire_channels=1),
            PartSpec("01_CH_LOWER", 1, "chassis_lower", load_bearing=True, required_m3_nut_pockets=4, required_wire_channels=2, requires_trapezoid_key=True, requires_usbc_window=True, requires_power_switch=True),
            PartSpec("02_VISOR_POD", 1, "sensor_pod", load_bearing=True, required_wire_channels=1),
            PartSpec("03_BRAIN_SLED", 1, "sled", load_bearing=True),
            PartSpec("03B_BUS_SHELF", 1, "shelf", load_bearing=True),
            PartSpec("04_CH_TOP_LID", 1, "chassis_lid", load_bearing=True, rf_shield_sensitive=True, requires_trapezoid_key=True),
            PartSpec("05_SKID_RAILS", 1, "skid", load_bearing=False, flexible_required=True),
            PartSpec("06_COXA_BOT", 6, "joint_clamshell", load_bearing=True, required_m3_nut_pockets=2, required_passive_horn_pockets=1, requires_zero_notch=True),
            PartSpec("07_COXA_TOP", 6, "joint_clamshell", load_bearing=True, required_wire_channels=1, requires_zero_notch=True),
            PartSpec("08_FEMUR_L", 6, "link", load_bearing=True, required_wire_channels=1, requires_trapezoid_key=True, requires_zero_notch=True),
            PartSpec("09_FEMUR_R", 6, "link", load_bearing=True, required_m3_nut_pockets=3, required_wire_channels=1, requires_trapezoid_key=True, requires_zero_notch=True),
            PartSpec("10_FEMUR_SPINE_SNAP", 6, "snap_cover", load_bearing=False, required_wire_channels=1),
            PartSpec("11_TIBIA_L", 6, "link", load_bearing=True),
            PartSpec("12_TIBIA_R", 6, "link", load_bearing=True, required_m3_nut_pockets=2, required_passive_horn_pockets=1),
            PartSpec("13_FOOT_TPU_CLAW", 6, "foot", load_bearing=False, flexible_required=True),
        ]

    def _config_from_blueprint(self, blueprint: Dict[str, Any]) -> Any:
        from cad.config import PRESETS

        preset_name = blueprint.get("preset", "compact")
        if preset_name not in PRESETS:
            preset_name = "compact"
        base = PRESETS[preset_name]  # type: ignore[index]
        cad = blueprint["cad"]
        ch = cad["chassis_mm"]
        ll = cad["link_lengths_mm"]
        hw = blueprint["hardware"]
        ctrl = get_controller_spec(hw["controller"])
        batt = get_battery_spec(hw["battery"])

        target_width = float(ch["width"])
        base_width = (base.yaw_mid_y_mm + base.wing_outer_y_margin_mm) * 2.0
        if abs(target_width - base_width) > 0.25:
            half_delta = (target_width - base_width) / 2.0
            yaw_mid_y = max(base.bay_width_mm / 2.0 + 12.0, base.yaw_mid_y_mm + half_delta)
            yaw_fr_y = max(base.bay_width_mm / 2.0 + 10.0, base.yaw_front_rear_y_mm + half_delta)
        else:
            yaw_mid_y = base.yaw_mid_y_mm
            yaw_fr_y = base.yaw_front_rear_y_mm

        return replace(
            base,
            wall_mm=float(cad["wall_mm"]),
            deck_plate_mm=float(cad["wall_mm"]),
            chassis_total_length_mm=float(ch["length"]),
            wing_body_height_mm=float(ch["height"]),
            yaw_mid_y_mm=yaw_mid_y,
            yaw_front_rear_y_mm=yaw_fr_y,
            bay_length_mm=float(ch.get("bay_length", base.bay_length_mm)),
            bay_width_mm=float(ch.get("bay_width", base.bay_width_mm)),
            bay_inner_height_mm=float(ch.get("bay_inner_height", base.bay_inner_height_mm)),
            canopy_dome_extra_z_mm=float(ch.get("canopy_extra_z", base.canopy_dome_extra_z_mm)),
            coxa_len_mm=float(ll.get("coxa", base.coxa_len_mm)),
            femur_len_mm=float(ll.get("femur", base.femur_len_mm)),
            tibia_len_mm=float(ll.get("tibia", base.tibia_len_mm)),
            foot_max_radius_mm=float(ll.get("foot_radius", base.foot_max_radius_mm)),
            brain_board_name=ctrl.display_name,
            brain_board_size_mm=ctrl.size_mm,
            needs_active_cooler=ctrl.needs_active_cooler,
            lipo_size_mm=batt.cell_size_mm,
        )

    def _build_assembly_with_cfg(self, cfg: Any, preset_key: str) -> Any:
        # Temporarily inject cfg into PRESETS if custom dimensions are used
        from cad import build_hexapod as bh
        from cad import config as cad_cfg

        prev = cad_cfg.PRESETS.get(preset_key)  # type: ignore[arg-type]
        cad_cfg.PRESETS[preset_key] = cfg  # type: ignore[index]
        bh.PRESETS[preset_key] = cfg  # type: ignore[index]
        try:
            return bh.assemble_hexapod(preset_key)  # type: ignore[arg-type]
        finally:
            if prev is not None:
                cad_cfg.PRESETS[preset_key] = prev  # type: ignore[index]
                bh.PRESETS[preset_key] = prev  # type: ignore[index]

    def build_cad(
        self,
        blueprint: Dict[str, Any],
        cad_dir: Path,
        physics_dir: Path,
    ) -> CadBuildOutput:
        import build123d as bd
        import trimesh
        from cad.build_hexapod import PALETTE, _pack_shapes_180mm
        from cad.export_web_skin import generate_full_cad_mjcf
        from cad.parts import get_leg_specs
        from cad import config as cad_cfg
        from cad import build_hexapod as bh

        preset_key = blueprint.get("preset", "compact")
        if preset_key not in ("compact", "pi5"):
            preset_key = "compact"
        cfg = self._config_from_blueprint(blueprint)

        bundle = self._build_assembly_with_cfg(cfg, preset_key)

        asm_dir = cad_dir / "assembly"
        print_dir = cad_dir / "print_parts"
        plates_dir = cad_dir / "print_plates"
        for d in (asm_dir, print_dir, plates_dir):
            d.mkdir(parents=True, exist_ok=True)
            for old_f in d.glob("*.st*"):
                old_f.unlink()

        specs = self.part_specs(blueprint)
        qty_map = {s.name: s.qty for s in specs}

        printed_mass_g = 0.0
        parts_meta: Dict[str, Dict[str, Any]] = {}
        for pname, pshape in bundle.printable_parts.items():
            stl_path = print_dir / f"{pname}.stl"
            step_path = print_dir / f"{pname}.step"
            bd.export_stl(pshape, str(stl_path))
            bd.export_step(pshape, str(step_path))

            metrics = inspect_binary_stl(stl_path)
            if abs(metrics.min_z_mm) > 0.05:
                raise DfamContractError(f"{pname} baskı zeminine (Z=0) oturmamış: minZ={metrics.min_z_mm}", part=pname)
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

        pp = bundle.printable_parts
        bed_max = float(blueprint["cad"]["print_bed_max_xy_mm"])
        allow_diag = bool(blueprint["cad"].get("allow_diagonal_plate_warning", False))

        mats = blueprint["cad"]["material_assignments"]
        split_rf_lid = canonicalize_material(mats["rf_lid"]) != canonicalize_material(mats["structural"])
        if split_rf_lid:
            plate_specs = [
                ("Plate_00_Test_Kuponu", [("00_TEST_COUPON", pp["00_TEST_COUPON"], 1)], 1, mats.get("test_coupon", mats["structural"])),
                ("Plate_01_Govde_AnaTekne", [("01_CH_LOWER", pp["01_CH_LOWER"], 1)], 1, mats["structural"]),
                ("Plate_02A_Vizor_ve_Kizak", [
                    ("02_VISOR_POD", pp["02_VISOR_POD"], 1),
                    ("03_BRAIN_SLED", pp["03_BRAIN_SLED"], 1),
                    ("03B_BUS_SHELF", pp["03B_BUS_SHELF"], 1),
                ], 1, mats["structural"]),
                ("Plate_02B_RF_Kapak", [("04_CH_TOP_LID", pp["04_CH_TOP_LID"], 1)], 1, mats["rf_lid"]),
                ("Plate_03_1x_Bacak_Seti", [
                    ("06_COXA_BOT", pp["06_COXA_BOT"], 1),
                    ("07_COXA_TOP", pp["07_COXA_TOP"], 1),
                    ("08_FEMUR_L", pp["08_FEMUR_L"], 1),
                    ("09_FEMUR_R", pp["09_FEMUR_R"], 1),
                    ("10_FEMUR_SPINE_SNAP", pp["10_FEMUR_SPINE_SNAP"], 1),
                    ("11_TIBIA_L", pp["11_TIBIA_L"], 1),
                    ("12_TIBIA_R", pp["12_TIBIA_R"], 1),
                ], 6, mats["structural"]),
                ("Plate_04_TPU_Ayak_ve_Kizak", [
                    ("05_SKID_RAILS", pp["05_SKID_RAILS"], 1),
                    ("13_FOOT_TPU_CLAW", pp["13_FOOT_TPU_CLAW"], 6),
                ], 1, mats["flexible"]),
            ]
        else:
            plate_specs = [
                ("Plate_00_Test_Kuponu", [("00_TEST_COUPON", pp["00_TEST_COUPON"], 1)], 1, mats.get("test_coupon", mats["structural"])),
                ("Plate_01_Govde_AnaTekne", [("01_CH_LOWER", pp["01_CH_LOWER"], 1)], 1, mats["structural"]),
                ("Plate_02_Kapak_Vizor_Kizak", [
                    ("04_CH_TOP_LID", pp["04_CH_TOP_LID"], 1),
                    ("02_VISOR_POD", pp["02_VISOR_POD"], 1),
                    ("03_BRAIN_SLED", pp["03_BRAIN_SLED"], 1),
                    ("03B_BUS_SHELF", pp["03B_BUS_SHELF"], 1),
                ], 1, mats["structural"]),
                ("Plate_03_1x_Bacak_Seti", [
                    ("06_COXA_BOT", pp["06_COXA_BOT"], 1),
                    ("07_COXA_TOP", pp["07_COXA_TOP"], 1),
                    ("08_FEMUR_L", pp["08_FEMUR_L"], 1),
                    ("09_FEMUR_R", pp["09_FEMUR_R"], 1),
                    ("10_FEMUR_SPINE_SNAP", pp["10_FEMUR_SPINE_SNAP"], 1),
                    ("11_TIBIA_L", pp["11_TIBIA_L"], 1),
                    ("12_TIBIA_R", pp["12_TIBIA_R"], 1),
                ], 6, mats["structural"]),
                ("Plate_04_TPU_Ayak_ve_Kizak", [
                    ("05_SKID_RAILS", pp["05_SKID_RAILS"], 1),
                    ("13_FOOT_TPU_CLAW", pp["13_FOOT_TPU_CLAW"], 6),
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
                    raise PlateOverflowError(
                        f"{pname} ({size_xyz[0]}x{size_xyz[1]} mm) {bed_max:.0f}mm tablasını aşıyor!",
                        remediation="allow_diagonal_plate_warning: true yapın veya print_bed_max_xy_mm büyütün.",
                        part=pname,
                    )
                plates_meta[pname] = {
                    "print_repeats": repeat_count,
                    "bbox_mm": list(size_xyz),
                    "parts": item_names,
                    "material": plate_mat,
                }

        # Tam Montaj STEP + GLB
        robot_id = blueprint["id"]
        all_shapes = [sh for _, sh, _ in bundle.groups]
        asm_step = asm_dir / f"{robot_id}_assembly.step"
        bd.export_step(bd.Compound(all_shapes), str(asm_step))

        scene = trimesh.Scene()
        tmp_stl = cad_dir / "_tmp_export.stl"
        for idx, (gname, sh, mat_key) in enumerate(bundle.groups):
            bd.export_stl(sh, str(tmp_stl))
            tm = trimesh.load_mesh(str(tmp_stl))
            rgb, _, _ = PALETTE[mat_key]
            rgba = [int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255), 255]
            tm.visual = trimesh.visual.ColorVisuals(mesh=tm, face_colors=rgba)
            scene.add_geometry(tm, node_name=f"{idx:02d}_{gname}")
        if tmp_stl.exists():
            tmp_stl.unlink()
        asm_glb = asm_dir / f"{robot_id}_assembly.glb"
        scene.export(str(asm_glb))

        # BRep DfAM kayıtları: gerçek parçalar üstünde geometrik boşluk kanıtı
        dfam_records = self._verify_brep_dfam_records(cfg, pp, specs)

        servo_spec = get_servo_spec(blueprint["hardware"]["servos"][0]["model"])
        servo_total = sum(int(s["count"]) for s in blueprint["hardware"]["servos"])
        batt_spec = get_battery_spec(blueprint["hardware"]["battery"])
        servo_mass_g = servo_total * servo_spec.mass_g
        lipo_mass_g = batt_spec.mass_g
        elec_mass_g = 185.0 if cfg.needs_active_cooler else 85.0
        fasteners_g = 90.0 if preset_key == "compact" else 95.0
        realistic_print_g = (printed_mass_g / 1.25) * 0.85
        total_mass_g = realistic_print_g + servo_mass_g + lipo_mass_g + elec_mass_g + fasteners_g
        bb_all = bd.Compound(all_shapes).bounding_box()

        stats = {
            "solid_100_parts_mass_g": round(printed_mass_g, 1),
            "realistic_print_35pct_mass_g": round(realistic_print_g, 1),
            "total_estimated_mass_g": round(total_mass_g, 1),
            "overall_bbox_mm": [round(bb_all.size.X, 1), round(bb_all.size.Y, 1), round(bb_all.size.Z, 1)],
        }
        manifest = {
            "robot_id": robot_id,
            "archetype": "hexapod",
            "preset": preset_key,
            "checks": bundle.checks,
            "stats": stats,
            "parts": parts_meta,
            "plates": plates_meta,
            "dfam_records": {k: v.to_dict() for k, v in dfam_records.items()},
        }
        (cad_dir / "manifest.json").write_bytes(json.dumps(manifest, indent=2).encode("utf-8"))

        # 1:1 Physics robot.yaml + model.xml
        physics_dir.mkdir(parents=True, exist_ok=True)
        prev = cad_cfg.PRESETS.get(preset_key)  # type: ignore[arg-type]
        cad_cfg.PRESETS[preset_key] = cfg  # type: ignore[index]
        bh.PRESETS[preset_key] = cfg  # type: ignore[index]
        try:
            xml_str = generate_full_cad_mjcf(preset_key)  # type: ignore[arg-type]
        finally:
            if prev is not None:
                cad_cfg.PRESETS[preset_key] = prev  # type: ignore[index]
                bh.PRESETS[preset_key] = prev  # type: ignore[index]

        model_xml_path = physics_dir / "model.xml"
        model_xml_path.write_bytes(xml_str.encode("utf-8"))

        robot_yaml_path = physics_dir / "robot.yaml"
        robot_yaml_path.write_bytes(self._generate_robot_yaml(blueprint, cfg).encode("utf-8"))

        return CadBuildOutput(
            part_specs=specs,
            dfam_records=dfam_records,
            manifest=manifest,
            robot_yaml_path=robot_yaml_path,
            model_xml_path=model_xml_path,
        )

    def _verify_brep_dfam_records(
        self,
        cfg: Any,
        pp: Dict[str, Any],
        specs: List[PartSpec],
    ) -> Dict[str, PartDfamRecord]:
        from cad.parts import build_chassis_parts, build_coxa_modular, build_femur_modular, build_tibia_modular

        # Yerel koordinatta BRep boşluk doğrulaması (kesilmemiş parçada False döner!)
        chassis = build_chassis_parts(cfg)
        coxa = build_coxa_modular(cfg)
        femur = build_femur_modular(cfg)
        tibia = build_tibia_modular(cfg)

        # 06_COXA_BOT & 07_COXA_TOP: Passive_Horn_01, 2x M3 somun, kablo kanalı ve 0° çentik
        arm_z_mid = 18.35 + cfg.coxa_plate_t_mm / 2.0
        ph_z = -(arm_z_mid - cfg.coxa_plate_t_mm / 2.0 + 1.5)
        coxa_ph_ok = _probe_cavity_present(coxa["coxa_bot"], (0.0, 0.0, ph_z), probe_r=9.0, probe_h=2.4)
        coxa_nuts = sum(
            1 for sy in (-12.5, +12.5)
            if _probe_cavity_present(coxa["coxa_bot"], (20.5, sy, -(arm_z_mid - cfg.coxa_plate_t_mm / 2.0) + 1.4), probe_r=2.6, probe_h=2.4)
        )
        coxa_bot_notch = _probe_box_cavity(coxa["coxa_bot"], (-12.5, 0.0, -arm_z_mid), (2.2, 1.0, 2.2), wall_pad=2.5)
        coxa_top_notch = _probe_box_cavity(coxa["coxa_top"], (-12.5, 0.0, +arm_z_mid), (2.2, 1.0, 2.2), wall_pad=2.5)
        coxa_top_wire = _probe_box_cavity(coxa["coxa_top"], (14.0, 0.0, arm_z_mid - 2.8), (10.0, 4.5, 3.0), wall_pad=3.5)

        # 01_CH_LOWER & 04_CH_TOP_LID: 4x M3 somun, USB-C, KCD1 anahtar, 2x yan kablo kanalı, trapez kilit
        split_z = 16.0
        tail_x = -cfg.chassis_total_length_mm / 2.0
        nose_x = cfg.chassis_total_length_mm / 2.0
        ch_nuts = sum(
            1
            for bx in (-cfg.bay_length_mm * 0.42, cfg.bay_length_mm * 0.42)
            for by in (-(cfg.bay_width_mm / 2.0 + 4.8), cfg.bay_width_mm / 2.0 + 4.8)
            if _probe_cavity_present(chassis["chassis_lower"], (bx, by, split_z - 6.0), probe_r=2.5, probe_h=2.4)
        )
        ch_wires = sum(
            1
            for side in (-1.0, 1.0)
            if _probe_box_cavity(chassis["chassis_lower"], (0.0, side * (cfg.bay_width_mm / 2.0 + 4.8), 9.0), (8.0, 4.5, 8.0), wall_pad=4.0)
        )
        ch_usbc = _probe_box_cavity(chassis["chassis_lower"], (tail_x + 2.0, -10.5, 12.2), (8.0, 8.0, 4.0), wall_pad=6.0)
        ch_switch = _probe_box_cavity(chassis["chassis_lower"], (tail_x + 2.0, +10.5, +2.0), (8.0, 12.0, 8.0), wall_pad=6.0)
        ch_trap = _probe_solid_present(chassis["chassis_lower"], (28.0, cfg.bay_width_mm / 2.0 + 4.0, split_z + 1.2), (8.0, 4.0, 2.2), min_vol=15.0)
        top_bb = chassis["chassis_top"].bounding_box()
        lid_hollow = _probe_solid_present(chassis["chassis_top"], (0.0, 0.0, 22.0), (16.0, 16.0, 6.0), min_vol=1.0)
        lid_ceil = _probe_solid_present(chassis["chassis_top"], (0.0, 0.0, top_bb.max.Z - 1.0), (16.0, 16.0, 2.0), min_vol=400.0)
        lid_rim = _probe_solid_present(chassis["chassis_top"], (28.0, top_bb.max.Y - 6.0, 17.5), (10.0, 6.0, 3.0), min_vol=100.0)
        lid_trap = (not lid_hollow) and lid_ceil and lid_rim

        # 02_VISOR_POD: kablo tüneli
        visor_wire = _probe_box_cavity(chassis["visor_pod"], (nose_x - 5.0, 0.0, 0.0), (8.0, 9.0, 6.0), wall_pad=4.0)

        # 08_FEMUR_L, 09_FEMUR_R, 10_FEMUR_SPINE_SNAP
        y_mid = 18.35 + cfg.femur_plate_t_mm / 2.0
        sx_end = cfg.femur_len_mm - 36.5
        spine_mid = (13.0 + (cfg.femur_len_mm - 15.5)) / 2.0
        fem_nuts = sum(
            1 for bx, bz in [(14.5, +13.4), (sx_end, +13.0), (14.5, -13.4)]
            if _probe_cavity_present(femur["femur_r"], (bx, -(y_mid + cfg.femur_plate_t_mm / 2.0) + 1.2, bz), probe_r=2.5, probe_h=2.4, rot_x=90.0)
        )
        fem_l_wire = _probe_box_cavity(femur["femur_l"], (cfg.femur_len_mm * 0.60, +0.8, +14.8), (6.0, 1.4, 2.0), wall_pad=3.5)
        fem_r_wire = _probe_box_cavity(femur["femur_r"], (cfg.femur_len_mm * 0.60, -0.8, +14.8), (6.0, 1.4, 2.0), wall_pad=3.5)
        fem_l_trap = (not _probe_solid_present(femur["femur_l"], (sx_end, +1.2, -13.0), (3.0, 1.5, 2.0), min_vol=0.5)) and _probe_solid_present(femur["femur_l"], (10.5, +4.0, -13.0), (4.0, 2.0, 3.0), min_vol=15.0)
        fem_r_trap = _probe_solid_present(femur["femur_r"], (sx_end, +1.2, -13.0), (4.0, 1.8, 2.5), min_vol=6.0)
        fem_l_notch = _probe_solid_present(femur["femur_l"], (12.0, y_mid, +12.0), (8.0, cfg.femur_plate_t_mm + 0.5, 6.0), min_vol=20.0)
        fem_r_notch = _probe_solid_present(femur["femur_r"], (12.0, -y_mid, +12.0), (8.0, cfg.femur_plate_t_mm + 0.5, 6.0), min_vol=20.0)
        spine_wire = _probe_box_cavity(femur["femur_spine"], (spine_mid, 0.0, +16.2), (14.0, 5.0, 1.6), wall_pad=4.0)

        # 12_TIBIA_R: Passive_Horn_01 & 2x M3 somun cebi
        tib_ph_ok = _probe_cavity_present(tibia["tibia_r"], (0.0, -(18.35 + 1.2), 0.0), probe_r=9.0, probe_h=2.4, rot_x=90.0)
        tib_nuts = sum(
            1 for bx, bz in [(25.0, +6.5), (max(44.0, cfg.tibia_len_mm - cfg.foot_max_radius_mm - 29.0) - 4.0, 0.0)]
            if _probe_cavity_present(tibia["tibia_r"], (bx, -7.2, bz), probe_r=2.5, probe_h=2.4, rot_x=90.0)
        )

        # 00_TEST_COUPON: Gerçek M3 somun, Passive_Horn_01 ve kablo oluğu kesim probları
        coupon_sh = pp["00_TEST_COUPON"]
        coupon_nut = _probe_cavity_present(coupon_sh, (-22.0, -14.0, 10.6), probe_r=2.4, probe_h=2.4)
        coupon_ph = _probe_cavity_present(coupon_sh, (+10.0, -13.0, 10.4), probe_r=8.5, probe_h=2.2)
        coupon_wire = _probe_box_cavity(coupon_sh, (+12.0, -14.0, 9.6), (14.0, 4.5, 3.5), wall_pad=3.5)

        records: Dict[str, PartDfamRecord] = {}
        for sp in specs:
            if sp.name == "00_TEST_COUPON":
                records[sp.name] = PartDfamRecord(
                    name=sp.name,
                    m3_nut_pockets_verified=1 if coupon_nut else 0,
                    passive_horn_pockets_verified=1 if coupon_ph else 0,
                    wire_channels_verified=1 if coupon_wire else 0,
                )
            elif sp.name == "01_CH_LOWER":
                records[sp.name] = PartDfamRecord(
                    name=sp.name,
                    m3_nut_pockets_verified=ch_nuts,
                    wire_channels_verified=ch_wires,
                    trapezoid_key_verified=ch_trap,
                    usbc_window_verified=ch_usbc,
                    power_switch_verified=ch_switch,
                )
            elif sp.name == "02_VISOR_POD":
                records[sp.name] = PartDfamRecord(name=sp.name, wire_channels_verified=1 if visor_wire else 0)
            elif sp.name == "04_CH_TOP_LID":
                records[sp.name] = PartDfamRecord(name=sp.name, trapezoid_key_verified=lid_trap)
            elif sp.name == "06_COXA_BOT":
                records[sp.name] = PartDfamRecord(
                    name=sp.name,
                    m3_nut_pockets_verified=coxa_nuts,
                    passive_horn_pockets_verified=1 if coxa_ph_ok else 0,
                    zero_notch_verified=coxa_bot_notch,
                )
            elif sp.name == "07_COXA_TOP":
                records[sp.name] = PartDfamRecord(
                    name=sp.name,
                    wire_channels_verified=1 if coxa_top_wire else 0,
                    zero_notch_verified=coxa_top_notch,
                )
            elif sp.name == "08_FEMUR_L":
                records[sp.name] = PartDfamRecord(
                    name=sp.name,
                    wire_channels_verified=1 if fem_l_wire else 0,
                    trapezoid_key_verified=fem_l_trap,
                    zero_notch_verified=fem_l_notch,
                )
            elif sp.name == "09_FEMUR_R":
                records[sp.name] = PartDfamRecord(
                    name=sp.name,
                    m3_nut_pockets_verified=fem_nuts,
                    wire_channels_verified=1 if fem_r_wire else 0,
                    trapezoid_key_verified=fem_r_trap,
                    zero_notch_verified=fem_r_notch,
                )
            elif sp.name == "10_FEMUR_SPINE_SNAP":
                records[sp.name] = PartDfamRecord(name=sp.name, wire_channels_verified=1 if spine_wire else 0)
            elif sp.name == "12_TIBIA_R":
                records[sp.name] = PartDfamRecord(
                    name=sp.name,
                    m3_nut_pockets_verified=tib_nuts,
                    passive_horn_pockets_verified=1 if tib_ph_ok else 0,
                )
            else:
                records[sp.name] = PartDfamRecord(name=sp.name)

        return records

    def _generate_robot_yaml(self, blueprint: Dict[str, Any], cfg: Any) -> str:
        from cad.parts import get_leg_specs

        specs = get_leg_specs(cfg)
        rl = blueprint["rl_contract"]
        hz = float(rl["control_hz"])
        physics_dt = float(rl.get("physics_dt", 0.005))
        decimation = max(1, round((1.0 / hz) / physics_dt))

        servo_model = blueprint["hardware"]["servos"][0]["model"]
        servo_spec = get_servo_spec(servo_model)
        eff_max = min(float(blueprint["physics_gates"]["torque_limit_nm"]), servo_spec.stall_torque_nm)
        bp_default_pose = [float(v) for v in rl["default_pose"]]

        lines = [
            f"name: {blueprint['id']}",
            "schema_version: 1",
            "units: SI",
            "frame:",
            "  up: +Z",
            "  forward: +X",
            "joints:",
        ]
        pose_lines: List[str] = ["default_pose:"]
        feet_lines: List[str] = ["feet:"]
        servo_id = 1
        for leg_idx, sp in enumerate(specs):
            bus = "uart1_left" if sp.name.startswith("L") else "uart2_right"
            for dof_idx, (kind, lim, kp, kd) in enumerate([
                ("yaw", "[-0.78, 0.78]", 32.0, 1.8),
                ("hip", "[-1.75, 1.75]", 42.0, 2.2),
                ("knee", "[-2.25, 2.45]", 36.0, 2.0),
            ]):
                q0 = bp_default_pose[leg_idx * 3 + dof_idx]
                lines.extend([
                    f"- name: {sp.name}_{kind}",
                    f"  limit: {lim}",
                    f"  kp: {kp:.1f}",
                    f"  kd: {kd:.1f}",
                    f"  effort_max: {eff_max:.2f}",
                    f"  bus: {bus}",
                    f"  actuator_model: {servo_model}",
                    f"  servo_id: {servo_id}",
                    "  zero_tick: 2048",
                    "  direction: 1",
                ])
                pose_lines.append(f"- {q0:.6f}")
                servo_id += 1
            feet_lines.append(f"- {sp.name}_foot")

        lines.extend(pose_lines)
        lines.extend(feet_lines)
        lines.extend([
            "control:",
            f"  physics_dt: {physics_dt}",
            f"  decimation: {decimation}",
            "",
        ])
        return "\n".join(lines)

    def verify_physics(
        self,
        blueprint: Dict[str, Any],
        physics_dir: Path,
    ) -> Dict[str, Any]:
        from cad import build_hexapod as bh
        from cad import config as cad_cfg
        from cad.verify_cad_physics import (
            run_test_1_static_balance,
            run_test_2_sts3215_torque_walk_step,
            run_test_3_friction_drop_and_push,
            run_test_4_dynamic_self_collision,
        )

        preset_key = blueprint.get("preset", "compact")
        if preset_key not in ("compact", "pi5"):
            preset_key = "compact"
        cfg = self._config_from_blueprint(blueprint)

        xml_path = physics_dir / "model.xml"
        xml_bytes = xml_path.read_bytes()
        xml_str = xml_bytes.decode("utf-8")
        xml_sha = compute_bytes_sha256(xml_bytes)

        prev = cad_cfg.PRESETS.get(preset_key)  # type: ignore[arg-type]
        cad_cfg.PRESETS[preset_key] = cfg  # type: ignore[index]
        bh.PRESETS[preset_key] = cfg  # type: ignore[index]
        try:
            report = {
                "preset": preset_key,
                "robot_id": blueprint["id"],
                "model_xml_sha256": xml_sha,
                "test_1_static_balance": run_test_1_static_balance(preset_key, xml_str),  # type: ignore[arg-type]
                "test_2_sts3215_torque_and_step": run_test_2_sts3215_torque_walk_step(preset_key, xml_str),  # type: ignore[arg-type]
                "test_3_friction_drop_and_push": run_test_3_friction_drop_and_push(preset_key, xml_str),  # type: ignore[arg-type]
                "test_4_dynamic_self_collision": run_test_4_dynamic_self_collision(preset_key, xml_str),  # type: ignore[arg-type]
            }
        finally:
            if prev is not None:
                cad_cfg.PRESETS[preset_key] = prev  # type: ignore[index]
                bh.PRESETS[preset_key] = prev  # type: ignore[index]

        report["all_passed"] = all(
            report[k]["passed"]
            for k in (
                "test_1_static_balance",
                "test_2_sts3215_torque_and_step",
                "test_3_friction_drop_and_push",
                "test_4_dynamic_self_collision",
            )
        )
        out_path = physics_dir / "PHYSICS_REPORT.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    def render_manual_images(
        self,
        blueprint: Dict[str, Any],
        cad_dir: Path,
        manual_images_dir: Path,
    ) -> Dict[str, Path]:
        from cad.manual_generator import render_manual_plates

        preset_key = blueprint.get("preset", "compact")
        if preset_key not in ("compact", "pi5"):
            preset_key = "compact"
        manual_images_dir.mkdir(parents=True, exist_ok=True)
        outputs = render_manual_plates(
            preset_key,
            out_img_dir=manual_images_dir,
            plates_dir=cad_dir / "print_plates",
        )
        # Varsa lego ilustrasyonlarını da koru (cad/exports/<preset>/manual_images/lego_*)
        legacy_imgs = Path(__file__).resolve().parent.parent / "exports" / preset_key / "manual_images"
        if legacy_imgs.exists():
            for jpg in legacy_imgs.glob("lego_*.jpg"):
                shutil.copy2(jpg, manual_images_dir / jpg.name)
        return outputs
