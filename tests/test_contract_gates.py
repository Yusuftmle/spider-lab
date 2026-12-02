"""
Fail-Closed Sözleşme Kapıları (Pozitif + Kasıtlı-Bozuk Negatif) ve Çoklu-Robot Testleri.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import struct
from pathlib import Path
from typing import Tuple

import jsonschema
import pytest
import yaml

from apps.robot_cli.main import _scaffold_template
from cad.archetypes import get_archetype
from cad.contracts.gate import CadContractValidator
from cad.lib.dfam import PartDfamRecord
from cad.manual_generator import generate_manual_documents
from packages.core.contract_errors import (
    BlueprintSchemaError,
    BundleSealError,
    DfamContractError,
    MaterialContractError,
    ParityGateError,
    PhysicsGateError,
    PlateOverflowError,
)
from packages.core.validator import (
    SCHEMAS_DIR,
    compute_bundle_seal_hash,
    compute_file_sha256,
    validate_blueprint,
    validate_bundle_seal,
    validate_robot_spec,
)
from packages.platform.bundle_builder import build_robot_bundle, verify_robot_bundle
from packages.platform.parity_gate import verify_policy_parity

REPO_ROOT = Path(__file__).resolve().parent.parent
COMPACT_BUNDLE = REPO_ROOT / "robots" / "bundles" / "hexapod_compact"
PI5_BUNDLE = REPO_ROOT / "robots" / "bundles" / "hexapod_pi5"


def _write_box_stl(
    path: Path,
    size_xyz: Tuple[float, float, float],
    *,
    z_offset: float = 0.0,
    drop_last_triangle: bool = False,
) -> None:
    sx, sy, sz = size_xyz
    x0, x1 = -sx / 2.0, sx / 2.0
    y0, y1 = -sy / 2.0, sy / 2.0
    z0, z1 = z_offset, z_offset + sz
    verts = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    tris = [
        (0, 2, 1), (0, 3, 2),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (1, 2, 6), (1, 6, 5),
        (2, 3, 7), (2, 7, 6),
        (3, 0, 4), (3, 4, 7),
    ]
    if drop_last_triangle:
        tris = tris[:-1]
    buf = bytearray(b"test_box_stl".ljust(80, b"\0"))
    buf.extend(struct.pack("<I", len(tris)))
    for a, b, c in tris:
        buf.extend(struct.pack("<3f", 0.0, 0.0, 0.0))
        buf.extend(struct.pack("<3f", *verts[a]))
        buf.extend(struct.pack("<3f", *verts[b]))
        buf.extend(struct.pack("<3f", *verts[c]))
        buf.extend(struct.pack("<H", 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def _copy_compact_bundle(tmp_path: Path) -> Tuple[Path, Path, dict]:
    dst = tmp_path / "hexapod_compact"
    shutil.copytree(COMPACT_BUNDLE, dst)
    bp = yaml.safe_load((dst / "blueprint.yaml").read_text(encoding="utf-8"))
    return dst, dst / "release", bp


# ---------------------------------------------------------------------------
# 1. Tüm Mevcut & Yeni Şemaların Pozitif Doğrulaması
# ---------------------------------------------------------------------------
def test_all_robot_yamls_pass_robot_schema() -> None:
    robot_schema = SCHEMAS_DIR / "robot.schema.json"
    candidates = [
        REPO_ROOT / "robots" / "hexapod_6leg" / "robot.yaml",
        REPO_ROOT / "robots" / "quadruped_8dof" / "robot.yaml",
        REPO_ROOT / "robots" / "octopod_8leg" / "robot.yaml",
        REPO_ROOT / "apps" / "web_demo" / "public" / "assets" / "hexapod_cad" / "robot_cad_compact.yaml",
        COMPACT_BUNDLE / "release" / "physics" / "robot.yaml",
    ]
    for ry in candidates:
        assert ry.exists(), f"Beklenen robot.yaml eksik: {ry}"
        assert validate_robot_spec(ry, schema_path=robot_schema) is True


def test_blueprints_and_ipc_schema_validity() -> None:
    bp_c = validate_blueprint(COMPACT_BUNDLE / "blueprint.yaml")
    assert bp_c["id"] == "hexapod_compact"
    bp_p = validate_blueprint(PI5_BUNDLE / "blueprint.yaml")
    assert bp_p["id"] == "hexapod_pi5"

    ipc_schema = json.loads((SCHEMAS_DIR / "ipc_protocol.schema.json").read_text(encoding="utf-8"))
    valid_cmd = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "robot.set_command",
        "params": {"vx": 0.3, "vy": 0.0, "wz": 0.1, "mode": "walk"},
    }
    jsonschema.validate(instance=valid_cmd, schema=ipc_schema)

    bad_cmd = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "robot.set_command",
        "params": {"vx": 0.3, "vy": 0.0, "wz": 0.1, "mode": "walk", "unknown_field": 99},
    }
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=bad_cmd, schema=ipc_schema)


def test_hexapod_compact_release_bundle_passes_all_5_gates() -> None:
    res = verify_robot_bundle("hexapod_compact")
    assert res["robot_id"] == "hexapod_compact"
    assert res["parts_verified"] == 15
    assert res["plates_verified"] >= 5
    assert res["policies_verified"] >= 1
    assert all(v == "PASS" for v in res["gates"].values())


# ---------------------------------------------------------------------------
# 2. Kapı 1 Negatif Testleri: Blueprint Şema, Katalog & Filament Sözleşmesi
# ---------------------------------------------------------------------------
def test_blueprint_missing_field_and_unknown_field_blocked() -> None:
    bp = yaml.safe_load((COMPACT_BUNDLE / "blueprint.yaml").read_text(encoding="utf-8"))

    missing_dfam = copy.deepcopy(bp)
    del missing_dfam["dfam_requirements"]
    with pytest.raises(BlueprintSchemaError):
        validate_blueprint(missing_dfam)

    unknown_key = copy.deepcopy(bp)
    unknown_key["unexpected_extra"] = True
    with pytest.raises(BlueprintSchemaError):
        validate_blueprint(unknown_key)


def test_incompatible_camera_and_unknown_hardware_blocked() -> None:
    bp = yaml.safe_load((COMPACT_BUNDLE / "blueprint.yaml").read_text(encoding="utf-8"))

    bad_cam = copy.deepcopy(bp)
    bad_cam["hardware"]["sensors"] = [
        {"model": "mpu6050_gy521", "count": 1, "bus": "i2c_main"},
        {"model": "rpi_cam_wide", "count": 1, "bus": "csi"},  # Pi MIPI-CSI ESP32-S3'e uymaz!
    ]
    with pytest.raises(BlueprintSchemaError):
        validate_blueprint(bad_cam)

    bad_ctrl = copy.deepcopy(bp)
    bad_ctrl["hardware"]["controller"] = "non_existent_mcu"
    with pytest.raises(BlueprintSchemaError):
        validate_blueprint(bad_ctrl)


def test_material_contract_blocks_pla_structural_and_petg_cf_lid() -> None:
    bp = yaml.safe_load((COMPACT_BUNDLE / "blueprint.yaml").read_text(encoding="utf-8"))

    pla_bp = copy.deepcopy(bp)
    pla_bp["cad"]["material_assignments"]["structural"] = "PLA"
    with pytest.raises(MaterialContractError):
        validate_blueprint(pla_bp)

    cf_lid_bp = copy.deepcopy(bp)
    cf_lid_bp["cad"]["material_assignments"]["rf_lid"] = "PETG-CF"
    with pytest.raises(MaterialContractError):
        validate_blueprint(cf_lid_bp)

    rigid_foot_bp = copy.deepcopy(bp)
    rigid_foot_bp["cad"]["material_assignments"]["flexible"] = "PETG"
    with pytest.raises(MaterialContractError):
        validate_blueprint(rigid_foot_bp)

    bad_wall_bp = copy.deepcopy(bp)
    bad_wall_bp["cad"]["wall_mm"] = 2.5  # 0.40 mm nozulun tam katı değil!
    with pytest.raises(MaterialContractError):
        validate_blueprint(bad_wall_bp)


# ---------------------------------------------------------------------------
# 3. Kapı 2 Negatif Testleri: DfAM Cepleri, Watertight, Z=0 ve 180mm Tabla
# ---------------------------------------------------------------------------
def test_dfam_blocks_missing_passive_horn_nut_pocket_and_coupon(tmp_path: Path) -> None:
    _, rel, bp = _copy_compact_bundle(tmp_path)
    specs = get_archetype("hexapod").part_specs(bp)
    manifest_p = rel / "cad" / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    # A. 06_COXA_BOT: Passive_Horn_01 unutulmuş -> DfamContractError
    bad_passive = copy.deepcopy(manifest)
    bad_passive["dfam_records"]["06_COXA_BOT"]["passive_horn_pockets_verified"] = 0
    manifest_p.write_text(json.dumps(bad_passive), encoding="utf-8")
    with pytest.raises(DfamContractError, match="Passive_Horn_01"):
        CadContractValidator().validate_release(bp, rel, specs)

    # B. 01_CH_LOWER: 5.80 mm M3 somun cebi eksik -> DfamContractError
    bad_nut = copy.deepcopy(manifest)
    bad_nut["dfam_records"]["01_CH_LOWER"]["m3_nut_pockets_verified"] = 2  # gereken 4
    manifest_p.write_text(json.dumps(bad_nut), encoding="utf-8")
    with pytest.raises(DfamContractError, match="somun cebi"):
        CadContractValidator().validate_release(bp, rel, specs)

    # C. 00_TEST_COUPON silinmiş -> DfamContractError
    manifest_p.write_text(json.dumps(manifest), encoding="utf-8")
    (rel / "cad" / "print_parts" / "00_TEST_COUPON.stl").unlink()
    with pytest.raises(DfamContractError):
        CadContractValidator().validate_release(bp, rel, specs)


def test_dfam_blocks_non_watertight_and_floating_z_stl(tmp_path: Path) -> None:
    _, rel, bp = _copy_compact_bundle(tmp_path)
    specs = get_archetype("hexapod").part_specs(bp)

    coupon_stl = rel / "cad" / "print_parts" / "00_TEST_COUPON.stl"
    # Açık kenarlı bozuk STL
    _write_box_stl(coupon_stl, (40.0, 30.0, 10.0), z_offset=0.0, drop_last_triangle=True)
    with pytest.raises(DfamContractError, match="watertight"):
        CadContractValidator().validate_release(bp, rel, specs)

    # Z=0 temasından havada (+2.5 mm) kalan STL
    _write_box_stl(coupon_stl, (40.0, 30.0, 10.0), z_offset=2.5, drop_last_triangle=False)
    with pytest.raises(DfamContractError, match="Z=0"):
        CadContractValidator().validate_release(bp, rel, specs)


def test_plate_overflow_error_blocks_oversized_bed(tmp_path: Path) -> None:
    _, rel, bp = _copy_compact_bundle(tmp_path)
    specs = get_archetype("hexapod").part_specs(bp)
    plate_stl = rel / "cad" / "print_plates" / "Plate_01_Govde_AnaTekne.stl"

    # 195x195 mm > 180x180 mm sınırını aşıyor!
    _write_box_stl(plate_stl, (195.0, 195.0, 20.0), z_offset=0.0)
    with pytest.raises(PlateOverflowError):
        CadContractValidator().validate_release(bp, rel, specs)

    # allow_diagonal_plate_warning: true olsa bile 260x260 mm çapraz sığmaz -> hala PlateOverflowError!
    bp_diag = copy.deepcopy(bp)
    bp_diag["cad"]["allow_diagonal_plate_warning"] = True
    _write_box_stl(plate_stl, (260.0, 260.0, 20.0), z_offset=0.0)
    with pytest.raises(PlateOverflowError):
        CadContractValidator().validate_release(bp_diag, rel, specs)


# ---------------------------------------------------------------------------
# 4. Kapı 3 Negatif Testleri: MuJoCo Fizik, Tork, Çarpışma & Bayat Rapor
# ---------------------------------------------------------------------------
def test_physics_gate_blocks_missing_failed_overtorque_collision_and_stale_report(tmp_path: Path) -> None:
    _, rel, bp = _copy_compact_bundle(tmp_path)
    specs = get_archetype("hexapod").part_specs(bp)
    phys_p = rel / "physics" / "PHYSICS_REPORT.json"
    orig_phys = json.loads(phys_p.read_text(encoding="utf-8"))

    # A. all_passed == False
    bad1 = copy.deepcopy(orig_phys)
    bad1["all_passed"] = False
    phys_p.write_text(json.dumps(bad1), encoding="utf-8")
    with pytest.raises(PhysicsGateError):
        CadContractValidator().validate_release(bp, rel, specs)

    # B. Tork sınırı aşılmış
    bad2 = copy.deepcopy(orig_phys)
    bad2["test_2_sts3215_torque_and_step"]["peak_torque_nm"] = 3.45
    phys_p.write_text(json.dumps(bad2), encoding="utf-8")
    with pytest.raises(PhysicsGateError):
        CadContractValidator().validate_release(bp, rel, specs)

    # C. Self-collision saptanmış
    bad3 = copy.deepcopy(orig_phys)
    bad3["test_4_dynamic_self_collision"]["self_collision_pairs"] = ["L1_femur_col <-> L2_femur_col"]
    phys_p.write_text(json.dumps(bad3), encoding="utf-8")
    with pytest.raises(PhysicsGateError):
        CadContractValidator().validate_release(bp, rel, specs)

    # F. Basamak tırmanma (step_height_mm) Z kazanımı yetersiz!
    bad_step = copy.deepcopy(orig_phys)
    bad_step["test_2_sts3215_torque_and_step"]["climb_22mm_step_z_gain_m"] = 0.0
    phys_p.write_text(json.dumps(bad_step), encoding="utf-8")
    with pytest.raises(PhysicsGateError, match="Basamak"):
        CadContractValidator().validate_release(bp, rel, specs)

    # D. Bayat PHYSICS_REPORT.json (model.xml değişmiş!)
    phys_p.write_text(json.dumps(orig_phys), encoding="utf-8")
    xml_p = rel / "physics" / "model.xml"
    xml_p.write_bytes(xml_p.read_bytes() + b"\n<!-- modified -->\n")
    with pytest.raises(PhysicsGateError, match="bayat"):
        CadContractValidator().validate_release(bp, rel, specs)

    # E. PHYSICS_REPORT.json tamamen silinmiş
    phys_p.unlink()
    with pytest.raises(PhysicsGateError):
        CadContractValidator().validate_release(bp, rel, specs)


def test_quadruped_verify_physics_real_step_climb_and_impossible_step_fails(tmp_path: Path) -> None:
    bp = _scaffold_template("quad_phys_test", "quadruped")
    arch = get_archetype("quadruped")
    phys_dir = tmp_path / "physics"
    phys_dir.mkdir(parents=True, exist_ok=True)
    d = arch._dims(bp)
    (phys_dir / "model.xml").write_text(arch._generate_mjcf(bp, d), encoding="utf-8")

    rep = arch.verify_physics(bp, phys_dir)
    assert rep["all_passed"] is True
    t2 = rep["test_2_sts3215_torque_and_step"]
    assert t2["passed"] is True
    assert t2["step_height_mm"] == pytest.approx(20.0)
    assert t2["climb_22mm_step_z_gain_m"] >= 0.012
    assert abs(t2["turn_deg_1_4s"]) >= 20.0

    # İmkansız basamak yüksekliği (50 mm) ile fail-closed kontrolü
    bp_hard = copy.deepcopy(bp)
    bp_hard["physics_gates"]["step_height_mm"] = 50.0
    rep_fail = arch.verify_physics(bp_hard, phys_dir)
    assert rep_fail["all_passed"] is False
    assert rep_fail["test_2_sts3215_torque_and_step"]["passed"] is False
    assert rep_fail["test_2_sts3215_torque_and_step"]["climb_22mm_step_z_gain_m"] < 0.025


def test_quadruped_manual_render_and_e2e_bundle_in_uv(tmp_path: Path) -> None:
    quad_src = (REPO_ROOT / "cad" / "archetypes" / "quadruped.py").read_text(encoding="utf-8")
    assert "_compose_assembly_groups" in quad_src
    assert "spine_snap.translate(" in quad_src
    assert "build_wire_tube" in quad_src
    assert "load_passive_horn" in quad_src
    assert "03B_BUS_SHELF" in quad_src
    assert "scene_parts[:4]" not in quad_src
    assert "scene_parts[-5:]" not in quad_src

    if importlib.util.find_spec("build123d") is not None and importlib.util.find_spec("vtk") is not None:
        q_dir = tmp_path / "quad_e2e"
        q_dir.mkdir(parents=True, exist_ok=True)
        bp = _scaffold_template("quad_e2e", "quadruped")
        (q_dir / "blueprint.yaml").write_text(yaml.safe_dump(bp, sort_keys=False, allow_unicode=True), encoding="utf-8")
        build_robot_bundle(q_dir, render_images=True, skip_cad=False, refresh_baseline=True, strict=True)
        res = verify_robot_bundle(q_dir)
        assert res["parts_verified"] == 13
        assert res["plates_verified"] == 6
        assert res["policies_verified"] >= 1

        img_dir = q_dir / "release" / "manual" / "manual_images"
        imgs = {}
        for suffix in (
            "00_full_vs_parts.png",
            "01_print_plates_map.png",
            "02_chassis_electronics_wiring.png",
            "03_visor_and_brain_sled.png",
            "04_leg_clamshell_exploded.png",
            "05_wiring_and_servo_id_map.png",
        ):
            p = img_dir / f"{bp['preset']}_manual_{suffix}"
            assert p.exists(), f"Missing quadruped manual render: {p}"
            data = p.read_bytes()
            assert len(data) > 10_000, f"Manual render too small: {p}"
            imgs[suffix] = data
        assert len({imgs[k] for k in ("02_chassis_electronics_wiring.png", "03_visor_and_brain_sled.png", "04_leg_clamshell_exploded.png", "05_wiring_and_servo_id_map.png")}) == 4
        bom_txt = (q_dir / "release" / "manual" / "BOM.csv").read_text(encoding="utf-8")
        md_txt = (q_dir / "release" / "manual" / "KURULUM_KITAPCIGI.md").read_text(encoding="utf-8")
        assert "Passive_Horn_01 Karşı Yatak Diski,4," in bom_txt
        assert "06_COXA_BOT" not in md_txt
        assert (q_dir / "release" / "manual" / "KURULUM_KITAPCIGI.html").exists()
        assert (q_dir / "release" / "bundle.seal.json").exists()


# ---------------------------------------------------------------------------
# 5. Kapı 4 & 5 Negatif Testleri: Kitapçık Görseli, BOM, Seal & Parity
# ---------------------------------------------------------------------------
def test_bundle_seal_blocks_missing_image_bom_tampered_seal_and_robot_hash(tmp_path: Path) -> None:
    _, rel, bp = _copy_compact_bundle(tmp_path)
    specs = get_archetype("hexapod").part_specs(bp)

    # A. Kitapçık görseli silinirse hem CadContractValidator hem validate_bundle_seal reddeder!
    img = next((rel / "manual" / "manual_images").glob("*.png"))
    img_backup = img.read_bytes()
    img.unlink()
    with pytest.raises(BundleSealError):
        CadContractValidator().validate_release(bp, rel, specs)
    with pytest.raises(BundleSealError):
        validate_bundle_seal(rel)
    img.write_bytes(img_backup)

    # B. Strict manual generator without PHYSICS_REPORT raises BundleSealError
    (rel / "physics" / "PHYSICS_REPORT.json").unlink()
    with pytest.raises(BundleSealError):
        generate_manual_documents(
            preset="compact",
            out_dir=rel / "manual",
            manifest_path=rel / "cad" / "manifest.json",
            physics_report_path=rel / "physics" / "PHYSICS_REPORT.json",
            blueprint=bp,
            strict=True,
        )


def test_tampered_seal_and_policy_hash_rejected(tmp_path: Path) -> None:
    _, rel, _ = _copy_compact_bundle(tmp_path)

    # Mühürlü bundle_sha256 bozulursa BundleSealError
    seal_p = rel / "bundle.seal.json"
    seal = json.loads(seal_p.read_text(encoding="utf-8"))
    tampered_seal = copy.deepcopy(seal)
    tampered_seal["robot_id"] = "fake_robot"
    seal_p.write_text(json.dumps(tampered_seal), encoding="utf-8")
    with pytest.raises(BundleSealError):
        validate_bundle_seal(rel)

    # Politika robot_hash uyuşmazsa BundleSealError
    seal_p.write_text(json.dumps(seal), encoding="utf-8")
    pol_p = rel / "policies" / "walk.json"
    pol = json.loads(pol_p.read_text(encoding="utf-8"))
    pol["manifest"]["robot_hash"] = "sha256:" + "0" * 64
    pol_p.write_text(json.dumps(pol), encoding="utf-8")
    with pytest.raises(BundleSealError):
        validate_bundle_seal(rel)
    with pytest.raises(BundleSealError):
        verify_policy_parity(pol_p, rel / "physics" / "robot.yaml")


def test_parity_gate_tolerance_enforcement(tmp_path: Path) -> None:
    rel = COMPACT_BUNDLE / "release"
    pol_p = rel / "policies" / "walk.json"
    rob_p = rel / "physics" / "robot.yaml"
    res = verify_policy_parity(pol_p, rob_p, num_samples=100)
    assert res["passed"] is True
    assert res["max_abs_diff"] < 1e-5

    # İmkansız sıfır tolerans -> ParityGateError fırlatmalı (veya sentetik aşırı dar eşik)
    with pytest.raises(ParityGateError):
        verify_policy_parity(pol_p, rob_p, num_samples=50, tolerance=0.0)


# ---------------------------------------------------------------------------
# 6. Morfoloji Değiştirme (Scaffold -> Quadruped) & Rust Workspace Yapı Testi
# ---------------------------------------------------------------------------
def test_scaffold_quadruped_blueprint_and_rust_workspace_structure() -> None:
    q_bp = _scaffold_template("test_quadruped", "quadruped")
    validated = validate_blueprint(q_bp)
    assert validated["archetype"] == "quadruped"
    assert len(validated["rl_contract"]["default_pose"]) == 8

    # Rust workspace üyeleri ve fail-closed sözleşme kontrolü
    rust_root = REPO_ROOT / "runtime_rust"
    assert (rust_root / "Cargo.toml").exists()
    for crate in ("proto", "robot_core", "robotd", "sensord", "linkd", "robotctl"):
        assert (rust_root / "crates" / crate / "Cargo.toml").exists()
    proto_src = (rust_root / "crates" / "proto" / "src" / "lib.rs").read_text(encoding="utf-8")
    assert proto_src.count("deny_unknown_fields") >= 6
    core_bundle_src = (rust_root / "crates" / "robot_core" / "src" / "bundle.rs").read_text(encoding="utf-8")
    assert "BootGateError" in core_bundle_src
    assert "impl SealedBundle" in core_bundle_src and "pub fn load" in core_bundle_src
    robotd_src = (rust_root / "crates" / "robotd" / "src" / "main.rs").read_text(encoding="utf-8")
    assert "SealedBundle::load" in robotd_src


# ---------------------------------------------------------------------------
# 7. Regresyon Kapıları: RF Kapak İzolasyonu, Boş Checks, Eksik Tabla/Adet, Fizik/Slot, IPC Şema
# ---------------------------------------------------------------------------
def test_cad_gate_blocks_rf_contamination_empty_checks_missing_plate_and_qty(tmp_path: Path) -> None:
    _, rel, bp = _copy_compact_bundle(tmp_path)
    arch = get_archetype("hexapod")
    specs = arch.part_specs(bp)
    man_p = rel / "cad" / "manifest.json"
    orig_man = json.loads(man_p.read_text(encoding="utf-8"))

    # A. structural=PETG-CF ve rf_lid=PETG iken 04_CH_TOP_LID karma/CF tabladaysa MaterialContractError!
    bp_cf = copy.deepcopy(bp)
    bp_cf["cad"]["material_assignments"]["structural"] = "PETG-CF"
    bp_cf["cad"]["material_assignments"]["rf_lid"] = "PETG"
    with pytest.raises(MaterialContractError):
        CadContractValidator().validate_release(bp_cf, rel, specs)
    cf_plate_man = copy.deepcopy(orig_man)
    for pl_k, pl_v in cf_plate_man["plates"].items():
        if pl_k not in ("Plate_00_Test_Kuponu", "Plate_04_TPU_Ayak_ve_Kizak"):
            pl_v["material"] = "PETG-CF"
    man_p.write_text(json.dumps(cf_plate_man, indent=2), encoding="utf-8")
    with pytest.raises(MaterialContractError, match="RF"):
        CadContractValidator().validate_release(bp_cf, rel, specs)
    man_p.write_text(json.dumps(orig_man, indent=2), encoding="utf-8")

    # B. manifest["checks"] boşaltılırsa DfamContractError (sessizce atlamamalı!)
    bad_checks = copy.deepcopy(orig_man)
    bad_checks["checks"] = {}
    man_p.write_text(json.dumps(bad_checks, indent=2), encoding="utf-8")
    with pytest.raises(DfamContractError, match="checks"):
        CadContractValidator().validate_release(bp, rel, specs)

    # C. manifest["plates"] içinden bir tabla silinirse DfamContractError!
    bad_plates = copy.deepcopy(orig_man)
    bad_plates["plates"].pop("Plate_03_1x_Bacak_Seti")
    man_p.write_text(json.dumps(bad_plates, indent=2), encoding="utf-8")
    with pytest.raises(DfamContractError, match="06_COXA_BOT"):
        CadContractValidator().validate_release(bp, rel, specs)

    # D. manifest["parts"] adedi PartSpec.qty ile uyuşmazsa DfamContractError!
    bad_qty = copy.deepcopy(orig_man)
    bad_qty["parts"]["08_FEMUR_L"]["qty"] = 1
    man_p.write_text(json.dumps(bad_qty, indent=2), encoding="utf-8")
    with pytest.raises(DfamContractError, match="adet"):
        CadContractValidator().validate_release(bp, rel, specs)


def test_blueprint_chassis_envelope_and_physics_failure_error_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A. İç donanımdan küçük şasi BlueprintSchemaError fırlatmalı
    tiny_q = _scaffold_template("tiny_quad", "quadruped")
    tiny_q["cad"]["chassis_mm"] = {"length": 90.0, "width": 55.0, "height": 24.0}
    with pytest.raises(BlueprintSchemaError):
        validate_blueprint(tiny_q)

    # B. Fizik doğrulaması başarısız olduğunda BundleSealError değil PhysicsGateError fırlatmalı!
    from cad.archetypes.base import CadBuildOutput
    from packages.platform import bundle_builder

    dst = tmp_path / "fail_phys"
    shutil.copytree(COMPACT_BUNDLE, dst)
    real_arch = get_archetype("hexapod")

    class _FailPhysicsArch:
        def part_specs(self, bp_arg: dict) -> list:
            return real_arch.part_specs(bp_arg)

        def build_cad(self, bp_arg: dict, cad_dir: Path, phys_dir: Path) -> CadBuildOutput:
            return CadBuildOutput(
                part_specs=real_arch.part_specs(bp_arg),
                dfam_records={},
                manifest=json.loads((cad_dir / "manifest.json").read_text(encoding="utf-8")),
                robot_yaml_path=phys_dir / "robot.yaml",
                model_xml_path=phys_dir / "model.xml",
            )

        def verify_physics(self, bp_arg: dict, phys_dir: Path) -> dict:
            p = phys_dir / "PHYSICS_REPORT.json"
            rep = json.loads(p.read_text(encoding="utf-8"))
            rep["all_passed"] = False
            p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            return rep

        def render_manual_images(self, bp_arg: dict, cad_dir: Path, out_dir: Path) -> dict:
            return {}

    monkeypatch.setattr(bundle_builder, "get_archetype", lambda _name: _FailPhysicsArch())
    with pytest.raises(PhysicsGateError):
        bundle_builder.build_robot_bundle(dst, render_images=False, skip_cad=False)


def test_duplicate_policy_slot_blocked_and_cli_export_preserves_slot_and_action_scale(
    tmp_path: Path,
) -> None:
    import argparse
    from apps.robot_cli.main import cmd_export
    from packages.algos.ppo import PPOTrainer
    from packages.backends.cpu_reference import CpuReferenceBackend
    from packages.core.types import ObsTermSpec
    from packages.core.validator import load_robot_spec
    from packages.envs.rewards import AliveReward
    from packages.envs.terminations import NanState
    from packages.envs.vector_env import SpiderVectorEnv
    from packages.platform.bundle_builder import reseal_bundle

    dst, rel, bp = _copy_compact_bundle(tmp_path)
    walk_p = rel / "policies" / "walk.json"
    dup_p = rel / "policies" / "walk_copy.json"
    shutil.copy2(walk_p, dup_p)
    with pytest.raises(BundleSealError, match="slot"):
        reseal_bundle(dst)
    dup_p.unlink()

    # Blueprint action_scale değiştirilip farklı hidden_units=(32, 32) ile checkpoint export edilmeli
    bp["rl_contract"]["action_scale"] = 0.25
    (dst / "blueprint.yaml").write_text(yaml.safe_dump(bp, sort_keys=False), encoding="utf-8")

    spec = load_robot_spec(rel / "physics" / "robot.yaml")
    n = spec.num_dof
    obs_spec = [
        ObsTermSpec("base_ang_vel", 3, scale=0.25, clip=5.0),
        ObsTermSpec("projected_gravity", 3),
        ObsTermSpec("command_vel", 3),
        ObsTermSpec("command_pose", 4),
        ObsTermSpec("joint_pos_rel", n),
        ObsTermSpec("joint_vel", n, scale=0.05),
        ObsTermSpec("last_action", n),
        ObsTermSpec("gait_phase", 2, real_sensor={"type": "software_clock", "frequency_hz": 1.5}),
    ]
    b = CpuReferenceBackend()
    b.init_robot(spec, xml_path=rel / "physics" / "model.xml")
    env = SpiderVectorEnv(
        robot_spec=spec,
        obs_spec=obs_spec,
        reward_terms=[AliveReward(0.1)],
        termination_terms=[NanState()],
        backends=[b],
        action_scale=0.25,
    )
    trainer = PPOTrainer(env=env, hidden_units=(32, 32), num_steps=16, minibatch_size=8, device="cpu")
    ckpt = tmp_path / "stand_32x32.pt"
    trainer.save_checkpoint(ckpt)

    rc = cmd_export(
        argparse.Namespace(
            robot=str(dst),
            checkpoint=str(ckpt),
            slot="stand",
            kind="episodic",
            duration_s=2.0,
        )
    )
    assert rc == 0
    stand_art = json.loads((rel / "policies" / "stand.json").read_text(encoding="utf-8"))
    assert stand_art["manifest"]["slot"] == "stand"
    assert stand_art["manifest"]["kind"] == "episodic"
    assert stand_art["manifest"]["duration_s"] == 2.0
    assert abs(stand_art["manifest"]["action_spec"]["scale"] - 0.25) < 1e-6

    sealed = validate_bundle_seal(rel, blueprint_path=dst / "blueprint.yaml")
    slots = {p["slot"] for p in sealed["policies"]}
    assert slots == {"walk", "stand"}
    # Tekrar mühürleme parity_stand.json dosyasını politika sanıp çökmemeli!
    reseal_bundle(dst)
    sealed2 = validate_bundle_seal(rel, blueprint_path=dst / "blueprint.yaml")
    assert {p["slot"] for p in sealed2["policies"]} == {"walk", "stand"}


def test_ipc_schema_strictness_and_rust_hardening_guards() -> None:
    ipc_schema = json.loads((SCHEMAS_DIR / "ipc_protocol.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(
        {"jsonrpc": "2.0", "id": 1, "method": "hello", "params": {"client": "robotctl", "api_version": 1}},
        ipc_schema,
    )
    jsonschema.validate({"jsonrpc": "2.0", "id": 2, "method": "robot.get_health"}, ipc_schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(
            {"jsonrpc": "2.0", "id": 3, "method": "hello", "params": {"unexpected": True}},
            ipc_schema,
        )
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(
            {"jsonrpc": "2.0", "id": 4, "method": "robot.get_health", "params": {"extra": 1}},
            ipc_schema,
        )
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(
            {"jsonrpc": "2.0", "method": "robot.telemetry", "params": {"seq": 1}},
            ipc_schema,
        )

    rust_root = REPO_ROOT / "runtime_rust" / "crates"
    proto_src = (rust_root / "proto" / "src" / "lib.rs").read_text(encoding="utf-8")
    bundle_src = (rust_root / "robot_core" / "src" / "bundle.rs").read_text(encoding="utf-8")
    policy_src = (rust_root / "robot_core" / "src" / "policy.rs").read_text(encoding="utf-8")
    bus_src = (rust_root / "robot_core" / "src" / "bus.rs").read_text(encoding="utf-8")
    safety_src = (rust_root / "robot_core" / "src" / "safety.rs").read_text(encoding="utf-8")
    robotd_src = (rust_root / "robotd" / "src" / "main.rs").read_text(encoding="utf-8")
    linkd_src = (rust_root / "linkd" / "src" / "main.rs").read_text(encoding="utf-8")
    obs_src = (rust_root / "robot_core" / "src" / "obs.rs").read_text(encoding="utf-8")
    robotctl_src = (rust_root / "robotctl" / "src" / "main.rs").read_text(encoding="utf-8")

    bundle_test_src = (rust_root / "robot_core" / "tests" / "bundle_and_parity.rs").read_text(encoding="utf-8")
    assert "pub fn notify_call" in proto_src
    assert "CadManifestStub" in bundle_src
    assert "duplicate policy slot" in bundle_src
    assert "BundleHashMismatch" in bundle_src
    assert "canonical_json_sha256" in bundle_src
    assert "is_valid_sha256_str" in bundle_src
    assert "deny_unknown_fields" in bundle_src
    assert "phys.model_xml_sha256.as_deref() != Some(seal.model_xml_sha256.as_str())" in bundle_src
    assert "JsonMlpRunner::from_artifact(&artifact, Some(&seal.robot_yaml_sha256))" in bundle_src
    assert "compute_file_sha256(&pol_p).unwrap()" in bundle_test_src
    assert "unsupported activation" in policy_src
    assert "WeightsHashMismatch" in policy_src
    assert "verify_weights_hash" in policy_src
    assert "canonical_json_sha256" in policy_src
    assert "input.joint_pos.len() != default_pose.len()" in obs_src
    assert "PolicyError::DimensionMismatch" in obs_src
    assert "encode_sts_torque_enable" in bus_src and "duplicate servo id" in bus_src
    assert "self.bus.sync_write(&self.last_safe_pose)" in safety_src
    assert "control_loop_slow" in robotd_src
    assert "LoopFaultState" in robotd_src
    assert "bus_write_error" in robotd_src
    assert "obs_error" in robotd_src
    assert "policy_forward_error" in robotd_src
    assert "safety_fault" in robotd_src
    assert "update_rate_fault" in robotd_src
    assert "parse_control_mode" in robotctl_src
    assert "validate_finite_twist" in robotctl_src
    assert "eval_rpc_exit_code" in robotctl_src
    assert ".unwrap_or(ControlMode::Walk)" not in robotctl_src
    assert "Request::notify_call" in linkd_src
    assert "parse_ws_command" in linkd_src
    assert "code::PARSE_ERROR" in linkd_src
    assert "code::INVALID_PARAMS" in linkd_src
    assert "Response::err" in linkd_src

    expected_canon = json.dumps(
        {
            "z": 1,
            "a": [0.0, -0.0, 50.0, 1e-4, 9.999999999999999e-5, 1e-5, 4.746147780343435e-9, 1e15, 1e16, 1.5e16],
            "m": "a\x7fbü",
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    assert expected_canon in policy_src

    for src in (bundle_src, policy_src, obs_src, robotd_src, linkd_src, robotctl_src):
        assert "&& let" not in src


def test_manual_bom_dynamic_adapter_materials_and_servo_table(tmp_path: Path) -> None:
    dst, rel, bp = _copy_compact_bundle(tmp_path)
    bp_custom = copy.deepcopy(bp)
    bp_custom["hardware"]["bus_adapter"] = "u2d2"
    bp_custom["cad"]["material_assignments"]["structural"] = "PETG-CF"
    bp_custom["cad"]["material_assignments"]["rf_lid"] = "PETG"
    out_manual = tmp_path / "manual_out"
    shutil.copytree(rel / "manual" / "manual_images", out_manual / "manual_images")
    html_p, md_p = generate_manual_documents(
        preset="compact",
        out_dir=out_manual,
        manifest_path=rel / "cad" / "manifest.json",
        physics_report_path=rel / "physics" / "PHYSICS_REPORT.json",
        blueprint=bp_custom,
        robot_yaml_path=rel / "physics" / "robot.yaml",
        strict=True,
    )
    bom_txt = (out_manual / "BOM.csv").read_text(encoding="utf-8")
    md_txt = md_p.read_text(encoding="utf-8")
    html_txt = html_p.read_text(encoding="utf-8")
    assert "ROBOTIS U2D2 USB-TTL" in bom_txt
    assert "Waveshare Bus Servo Adapter (A)" not in bom_txt
    assert "PETG-CF" in html_txt and "PETG-CF" in md_txt
    assert "L1_yaw" in html_txt and "uart1_left" in html_txt and "2048" in html_txt
    assert "L1_yaw" in md_txt and "uart1_left" in md_txt
