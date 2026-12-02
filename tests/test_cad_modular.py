"""Moduler LEGO 3D baski, datasheet olcu ve 1:1 CAD fizik dogrulama birim testleri."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
COMPACT_DIR = REPO_ROOT / "cad" / "exports" / "compact"


def _stl_bbox_mm(stl_path: Path) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    raw = stl_path.read_bytes()
    tri_count = struct.unpack("<I", raw[80:84])[0]
    expected_len = 84 + tri_count * 50
    assert len(raw) == expected_len and tri_count > 0, f"Invalid binary STL: {stl_path}"
    min_x = min_y = min_z = float("inf")
    max_x = max_y = max_z = float("-inf")
    for idx in range(tri_count):
        base = 84 + idx * 50 + 12  # normal (12B) atla, 3 vertex (36B) oku
        vals = struct.unpack("<9f", raw[base : base + 36])
        for v_idx in range(3):
            x, y, z = vals[v_idx * 3 : v_idx * 3 + 3]
            if x < min_x:
                min_x = x
            if y < min_y:
                min_y = y
            if z < min_z:
                min_z = z
            if x > max_x:
                max_x = x
            if y > max_y:
                max_y = y
            if z > max_z:
                max_z = z
    return (min_x, min_y, min_z), (max_x, max_y, max_z)


def test_important_cad_notes_present() -> None:
    notes = (REPO_ROOT / "cad" / "ONEMLI_BASKI_VE_DONANIM_NOTLARI.md").read_text(encoding="utf-8")
    assert "Düz `PETG`" in notes
    assert "5.80 mm" in notes
    assert "2.4" in notes


def test_no_stale_ball_or_claw_foot_artifacts() -> None:
    for preset in ("compact", "pi5"):
        parts_dir = REPO_ROOT / "cad" / "exports" / preset / "parts"
        if parts_dir.exists():
            assert not (parts_dir / "tpu_claw_foot.stl").exists()
            assert not (parts_dir / "tpu_ball_foot.stl").exists()


def test_compact_modular_print_parts_flat_watertight_and_clear() -> None:
    manifest = json.loads((COMPACT_DIR / "manifest.json").read_text(encoding="utf-8"))
    checks = manifest["checks"]
    assert checks["yaw_L1_R1_wiring_corridor_mm"] >= 22.0
    assert checks["yaw_L3_R3_wiring_corridor_mm"] >= 22.0
    assert checks["electronics_pairwise_min_gap_mm"] >= 1.5
    assert checks["brain_to_lid_clearance_mm"] >= 1.5
    assert checks["front_sensor_to_yaw_L1_mm"] >= 4.0

    expected_parts = {
        "00_TEST_COUPON", "01_CH_LOWER", "02_VISOR_POD", "03_BRAIN_SLED", "03B_BUS_SHELF",
        "04_CH_TOP_LID", "05_SKID_RAILS", "06_COXA_BOT", "07_COXA_TOP",
        "08_FEMUR_L", "09_FEMUR_R", "10_FEMUR_SPINE_SNAP",
        "11_TIBIA_L", "12_TIBIA_R", "13_FOOT_TPU_CLAW",
    }
    assert expected_parts.issubset(set(manifest["parts"].keys()))

    for pname in expected_parts:
        pmeta = manifest["parts"][pname]
        assert pmeta["watertight"] is True, f"{pname} watertight degil!"
        stl_file = COMPACT_DIR / "print_parts" / f"{pname}.stl"
        assert stl_file.exists(), f"Eksik baski parcasi: {stl_file}"
        bmin, _ = _stl_bbox_mm(stl_file)
        assert abs(bmin[2]) < 0.05, f"{pname} Z=0 baski zeminine oturmuyor: minZ={bmin[2]}"


def test_compact_plates_fit_180mm_universal_bed() -> None:
    plates_dir = COMPACT_DIR / "print_plates"
    stls = list(plates_dir.glob("*.stl"))
    assert len(stls) >= 5
    for stl_file in stls:
        bmin, bmax = _stl_bbox_mm(stl_file)
        assert abs(bmin[2]) < 0.05, f"{stl_file.name} Z=0 duzleminde degil"
        sx = bmax[0] - bmin[0]
        sy = bmax[1] - bmin[1]
        assert sx <= 180.5 and sy <= 180.5, f"{stl_file.name} 180x180mm sinirini asti: {sx:.1f}x{sy:.1f}"


def test_compact_physics_report_all_passed() -> None:
    report_file = COMPACT_DIR / "PHYSICS_REPORT.json"
    assert report_file.exists(), "cad.verify_cad_physics raporu uretilmemis"
    rep = json.loads(report_file.read_text(encoding="utf-8"))
    assert rep["all_passed"] is True
    assert rep["test_2_sts3215_torque_and_step"]["peak_torque_nm"] <= 2.95
    assert rep["test_4_dynamic_self_collision"]["self_collision_pairs"] == []
