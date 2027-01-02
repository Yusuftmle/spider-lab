"""
LEGO Tarzi Resimli 3D Baski & Kablo Kanalli Kurulum Kitapcigi Ureticisi
-----------------------------------------------------------------------
1. VTK CAD motoruyla %100 olculu 6 adet teknik montaj/kablo/tabla gorseli uretir.
2. Varsa `image-generator` araciyla zenginlestirilmis LEGO stilindeki gorselleri de kitaba baglar.
3. Guncel `manifest.json` + `PHYSICS_REPORT.json` verileriyle `KURULUM_KITAPCIGI.html` ve `.md` yazar.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from cad.lib.hardware_catalog import BATTERIES, BUS_ADAPTERS, CONTROLLERS, SENSORS, SERVOS
from packages.core.contract_errors import BundleSealError

CAD_ROOT = Path(__file__).resolve().parent
EXPORTS_DIR = CAD_ROOT / "exports"
RENDERS_DIR = CAD_ROOT / "renders"


def _pad_tile(cx: float, cy: float, sx: float, sy: float, z: float = -1.2) -> Any:
    import build123d as bd

    return bd.Box(sx, sy, 1.4).translate((cx, cy, z))


def render_manual_plates(
    preset: str = "compact",
    *,
    out_img_dir: Optional[Path] = None,
    plates_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    import build123d as bd
    from .build_hexapod import (
        _render_vtk_scene,
        assemble_hexapod,
    )
    from .components import (
        PRINT_FIT,
        build_wire_tube,
        load_normalized_sts3215,
        load_passive_horn,
    )
    from .config import PRESETS
    from .parts import (
        build_coxa_modular,
        build_femur_modular,
        build_modular_print_parts,
        build_tibia_modular,
    )

    cfg = PRESETS[preset]  # type: ignore[index]
    manual_renders = RENDERS_DIR / "manual"
    manual_renders.mkdir(parents=True, exist_ok=True)
    export_img_dir = out_img_dir or (EXPORTS_DIR / preset / "manual_images")
    export_img_dir.mkdir(parents=True, exist_ok=True)
    plates_dir = plates_dir or (EXPORTS_DIR / preset / "print_plates")

    outputs: Dict[str, Path] = {}

    # 1. manual_00_full_vs_parts.png: Solda butun montajli robot, sagda her parca kendi ayri Z=0 zemininde
    bundle = assemble_hexapod(preset, explode_top_z=0.0, include_wires=True)
    parts = build_modular_print_parts(cfg)
    scene_00: List[Tuple[str, bd.Shape, str]] = [
        (f"asm_{n}", sh.translate((-245.0, 0.0, 0.0)), mat) for n, sh, mat in bundle.groups
    ]
    scene_00.append(("asm_pad", _pad_tile(-245.0, 0.0, 440.0, 440.0, z=-1.2), "bed_grid"))

    # Sagda 5x3 izgarada 15 ayri baski parcasi kendi bireysel alt zemin karolarinda
    cols = 4
    spacing_x, spacing_y = 145.0, 155.0
    origin_x, origin_y = +115.0, +190.0
    for idx, (pname, sh) in enumerate(parts.items()):
        r, c = divmod(idx, cols)
        px = origin_x + c * spacing_x
        py = origin_y - r * spacing_y
        mat = "tpu" if ("TPU" in pname or "SKID" in pname) else ("titanium" if ("00_" in pname or "SLED" in pname or "BUS" in pname) else "carbon")
        scene_00.append((f"part_{pname}", sh.translate((px, py, 0.0)), mat))
        scene_00.append((f"tile_{pname}", _pad_tile(px, py, 128.0, 132.0, z=-1.2), "bed_grid"))

    p00 = manual_renders / f"{preset}_manual_00_full_vs_parts.png"
    _render_vtk_scene(
        scene_00, p00,
        cam_pos=(105.0, -980.0, 740.0), focal=(65.0, 0.0, 20.0),
        size=(1920, 1080), show_floor=True, floor_half=860.0,
    )
    outputs["full_vs_parts"] = p00

    # 2. manual_01_print_plates_map.png: 180x180 mm evrensel yazici tablalarinin usten/3-4 gorunumu
    plate_files = sorted(plates_dir.glob("*.stl"))
    scene_01: List[Tuple[str, bd.Shape, str]] = []
    if plate_files:
        p_cols = 3
        for idx, pf in enumerate(plate_files):
            r, c = divmod(idx, p_cols)
            px = (c - 1) * 215.0
            py = (0.5 - r) * 215.0
            sh = bd.import_stl(str(pf))
            mat = "tpu" if "TPU" in pf.name else ("gold" if "00_" in pf.name else "carbon")
            scene_01.append((pf.stem, sh.translate((px, py, 0.0)), mat))
            # 180x180mm gorunur yazici tepsisi altligi
            bed = bd.Box(PRINT_FIT.plate_max_xy_mm, PRINT_FIT.plate_max_xy_mm, 1.8).translate((px, py, -1.0))
            scene_01.append((f"bed_{pf.stem}", bed, "bed_grid"))
    p01 = manual_renders / f"{preset}_manual_01_print_plates_map.png"
    _render_vtk_scene(
        scene_01, p01,
        cam_pos=(0.0, -520.0, 620.0), focal=(0.0, 0.0, 0.0),
        size=(1680, 1020), show_floor=True, floor_half=520.0,
    )
    outputs["print_plates"] = p01

    # 3. manual_02_chassis_electronics_wiring.png: Acik alt tekne + cift kat kizak + 4 renkli kablo kanallari
    exp_wiring = assemble_hexapod(preset, explode_top_z=102.0, include_wires=True)
    # Sadece govde, ic kartlar, Yaw servolari ve kablolari izole et ki kablo gecisleri cam gibi gorunsun
    torso_wiring_groups = [
        item for item in exp_wiring.groups
        if not any(item[0].startswith(p) for p in ("L1_", "R1_", "L2_", "R2_", "L3_", "R3_", "servos_hip", "servos_knee", "passive_horns"))
    ]
    p02 = manual_renders / f"{preset}_manual_02_chassis_electronics_wiring.png"
    _render_vtk_scene(
        torso_wiring_groups, p02,
        cam_pos=(285.0, -275.0, 325.0), focal=(0.0, 0.0, bundle.torso_z_mm + 24.0),
        size=(1600, 1000), show_floor=False,
    )
    outputs["chassis_wiring"] = p02

    # 4. manual_03_visor_and_brain_sled.png: Burun kartusu (02_VISOR_POD) + 03_BRAIN_SLED + 04_CH_TOP_LID ayrilmis yakindan
    visor_groups = [
        item for item in exp_wiring.groups
        if item[0] in (
            "chassis_lower", "visor_pod", "chassis_top", "brain_tray", "bus_bridge",
            "lipo_3s", "brain_pcb", "wire_i2c", "wire_power", "wire_gnd", "wire_uart",
            "wire_ch1_left", "wire_ch2_right",
            "titanium_lower_trim", "chrome_lower_trim", "gold_lower_trim", "cyan_lower_optics",
            "amber_optics", "dark_optics", "chrome_lid_fasteners", "servos_yaw",
            "brass_inserts_lower", "brass_inserts_visor",
            "brass_inserts_tray", "brass_inserts_shelf", "fasteners_tray", "fasteners_shelf",
        ) or item[0].startswith("elec_")
    ]
    p03 = manual_renders / f"{preset}_manual_03_visor_and_brain_sled.png"
    _render_vtk_scene(
        visor_groups, p03,
        cam_pos=(280.0, -140.0, 175.0), focal=(20.0, 0.0, bundle.torso_z_mm + 18.0),
        size=(1600, 1000), show_floor=False,
    )
    outputs["visor_and_sled"] = p03

    # 5. manual_04_leg_clamshell_exploded.png: Tek bacagin iki-yarim kapak + Passive_Horn_01 + kablo esneme yolu patlatilmisi
    coxa = build_coxa_modular(cfg)
    femur = build_femur_modular(cfg)
    tibia = build_tibia_modular(cfg)
    sts = load_normalized_sts3215()
    ph = load_passive_horn()
    x_hip = cfg.coxa_len_mm + 22.0
    x_knee = x_hip + cfg.femur_len_mm + 26.0
    x_foot = x_knee + 28.0

    leg_exp: List[Tuple[str, bd.Shape, str]] = [
        ("exp_coxa_bot", coxa["coxa_bot"].translate((0.0, 0.0, -24.0)), "carbon"),
        ("exp_coxa_top", coxa["coxa_top"].translate((0.0, 0.0, +24.0)), "carbon"),
        ("exp_ph_yaw", ph.rotate(bd.Axis.X, 180.0).translate((0.0, 0.0, -44.0)), "chrome"),
        ("exp_yaw_srv", sts.translate((0.0, 0.0, 0.0)), "servo_dark"),
        ("exp_hip_srv", sts.rotate(bd.Axis.X, -90.0).translate((cfg.coxa_len_mm + 4.0, 0.0, 0.0)), "servo_dark"),
        ("exp_femur_l", femur["femur_l"].translate((x_hip, +24.0, 0.0)), "carbon"),
        ("exp_femur_r", femur["femur_r"].translate((x_hip, -24.0, 0.0)), "carbon"),
        ("exp_femur_snap", femur["femur_spine"].translate((x_hip, 0.0, +28.0)), "cyan"),
        ("exp_knee_srv", sts.rotate(bd.Axis.X, -90.0).translate((x_hip + cfg.femur_len_mm + 4.0, 0.0, 0.0)), "servo_dark"),
        ("exp_tibia_l", tibia["tibia_l"].translate((x_knee, +22.0, 0.0)), "carbon"),
        ("exp_tibia_r", tibia["tibia_r"].translate((x_knee, -22.0, 0.0)), "carbon"),
        ("exp_ph_knee", ph.rotate(bd.Axis.X, 90.0).translate((x_knee, -46.0, 0.0)), "chrome"),
        ("exp_foot_tpu", tibia["tpu_foot"].translate((x_foot, 0.0, 0.0)), "tpu"),
        # Mavi kablo yolu: Yaw -> Coxa ic kanali -> Femur sirt olugu -> Knee
        ("exp_wire", build_wire_tube([(0, 0, +16), (14, 0, +14), (x_hip - 12, 0, +12), (x_hip + 35, 0, +16), (x_hip + cfg.femur_len_mm - 20, 0, 0)], 1.6), "wire_blue"),
    ]
    p04 = manual_renders / f"{preset}_manual_04_leg_clamshell_exploded.png"
    _render_vtk_scene(
        leg_exp, p04,
        cam_pos=(165.0, -415.0, 170.0), focal=(135.0, 0.0, 0.0),
        size=(1680, 960), show_floor=False,
    )
    outputs["leg_exploded"] = p04

    # 6. manual_05_wiring_and_servo_id_map.png: Ust kapaksiz tepe gorunumu (L1..R3 kablo haritasi)
    open_top = [
        item for item in bundle.groups
        if not any(item[0].startswith(k) for k in ("chassis_top", "titanium_lid", "gold_lid", "cyan_lid", "chrome_lid"))
    ]
    p05 = manual_renders / f"{preset}_manual_05_wiring_and_servo_id_map.png"
    _render_vtk_scene(
        open_top, p05,
        cam_pos=(0.0, -45.0, 680.0), focal=(0.0, 0.0, bundle.torso_z_mm),
        size=(1600, 1100), show_floor=True, floor_half=450.0,
    )
    outputs["wiring_top"] = p05

    # Kopyala -> exports/<preset>/manual_images/
    for k, src in outputs.items():
        shutil.copy2(src, export_img_dir / src.name)

    return outputs


def _compute_bom_rows(
    manifest: Dict[str, Any],
    *,
    preset: str = "compact",
    blueprint: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    parts = manifest.get("parts", {})
    petg_g = 0.0
    tpu_g = 0.0
    for pname, meta in parts.items():
        qty = int(meta.get("qty", 0))
        if qty <= 0:
            continue
        realistic_1pc = float(meta.get("mass_solid_1pc_g", 0.0)) * 0.68
        if "TPU" in pname or "SKID" in pname:
            tpu_g += realistic_1pc * qty
        else:
            petg_g += realistic_1pc * qty

    if blueprint is not None:
        hw = blueprint["hardware"]
        archetype = blueprint.get("archetype", "hexapod")
        num_legs = 6 if archetype == "hexapod" else (4 if archetype == "quadruped" else 2)
        servo_entries = hw.get("servos", [])
        servo_total = sum(int(s["count"]) for s in servo_entries)
        servo_model = servo_entries[0]["model"] if servo_entries else "STS3215_12V"
        ctrl_id = hw.get("controller", "esp32_s3_devkitc_1")
        batt_id = hw.get("battery", "lipo_3s_1500mah_xt60")
        bus_adapter_id = hw.get("bus_adapter", "waveshare_bus_adapter_a")
        sensors_list = hw.get("sensors", [])
        mats = blueprint["cad"]["material_assignments"]
        struct_mat = mats["structural"]
        flex_mat = mats["flexible"]
    else:
        num_legs = 6
        servo_total = 18
        servo_model = "STS3215_12V"
        ctrl_id = "raspberry_pi_5" if preset == "pi5" else "esp32_s3_devkitc_1"
        batt_id = "lipo_3s_2200mah_xt60" if preset == "pi5" else "lipo_3s_1500mah_xt60"
        bus_adapter_id = "waveshare_bus_adapter_a"
        sensors_list = [
            {"model": "vl53l8cx_tof", "count": 5, "bus": "i2c_mux (0x29 @ TCA9548A 0x70 ch0–4)"},
            {"model": "mpu6050_gy521", "count": 1, "bus": "i2c_main (0x68)"},
            {"model": "tca9548a_mux", "count": 1, "bus": "i2c_main (0x70, 8-kanal mux)"},
            {"model": "ubec_5v_3a", "count": 1, "bus": "5V ray (yük ≤ 2.0 A, LED ≤ %30)"},
            {"model": "mlx90640_thermal", "count": 1, "bus": "i2c_mux/main (0x33)"},
            {"model": "ov2640_cam", "count": 1, "bus": "i2c SCCB (0x30) / DVP"},
        ]
        struct_mat = "Düz PETG (Karbonsuz)"
        flex_mat = "TPU 95A"

    ctrl_name = CONTROLLERS[ctrl_id].display_name if ctrl_id in CONTROLLERS else ctrl_id
    batt_name = BATTERIES[batt_id].display_name if batt_id in BATTERIES else batt_id
    if batt_id == "lipo_3s_1500mah_xt60" and "25C" not in batt_name:
        batt_name = f"{batt_name} (≥25C–35C)"
    adapter_name = BUS_ADAPTERS[bus_adapter_id].display_name if bus_adapter_id in BUS_ADAPTERS else bus_adapter_id
    servo_name = SERVOS[servo_model].display_name if servo_model in SERVOS else servo_model
    needs_passive = SERVOS[servo_model].requires_passive_horn if servo_model in SERVOS else True
    has_coxa = "06_COXA_BOT" in parts

    m3_x25_qty = 4                                      # 04_CH_TOP_LID (4x M3 brass heat-set insert'e girer)
    m3_x40_qty = num_legs * 2 if has_coxa else 0        # Coxa iki-yarım kapak kilidi
    m3_x45_qty = num_legs * 3                           # Femur iki-yarım kapak kilidi
    m3_x22_qty = num_legs * 2                           # Tibia iki-yarım kapak kilidi
    m3_x16_qty = num_legs                               # Tibia/ayak ucu eksenel kilit
    m3_nut_qty = m3_x40_qty + m3_x45_qty + m3_x22_qty + m3_x16_qty  # 48 (42 bacak + 6 ayak ucu; üst kapak pirinç insertlü)
    m25_qty = servo_total * 4 + 25                      # 72 aktif horn + 3 M2.5×12 raf + 22 insert montaj = 97
    m2_qty = 12                                         # 2 ESP32 + 4 UBEC + 2 MPU6050 + 2 Mux + 2 arka USB-C flanş
    insert_total_qty = 29                               # 4× M3 (üst kapak) + 25× M2.5 (12 yaw, 4 kızak, 2 vizör, 3 raf, 4 Waveshare)

    rows: List[Dict[str, Any]] = [
        {"category": "Filament", "item": f"{struct_mat} (Gövde, Kapak, Bacaklar)", "qty": f"{round(petg_g, 1)} g", "spec": "0.4mm nozul, 4-5 duvar, %35 Gyroid, PLA YASAK", "source": "Plate_00..03"},
        {"category": "Filament", "item": f"{flex_mat} (Ayak & Alt Kızaklar)", "qty": f"{round(tpu_g, 1)} g", "spec": "0.4mm nozul, esnek taban", "source": "Plate_04"},
        {"category": "Aktüatör", "item": servo_name, "qty": servo_total, "spec": "0-4095 tick, sıfır=2048", "source": "Her bacak eklemleri"},
    ]
    if needs_passive:
        passive_qty = num_legs * (2 if has_coxa else 1)
        passive_src = "Yaw & Knee karşı duvar" if has_coxa else "Knee karşı duvar"
        rows.append({"category": "Mekanik", "item": "Passive_Horn_01 Karşı Yatak Diski", "qty": passive_qty, "spec": "Ø20.0 × 3.1 mm", "source": passive_src})

    rows.extend([
        {"category": "Bağlantı", "item": "M3×25 mm İmbus Cıvata", "qty": m3_x25_qty, "spec": "Üst kapak kilidi (4× M3 pirinç insert)", "source": "04_CH_TOP_LID"},
    ])
    if m3_x40_qty > 0:
        rows.append({"category": "Bağlantı", "item": "M3×40 mm İmbus Cıvata", "qty": m3_x40_qty, "spec": "Coxa çift kapak kilidi", "source": "06_COXA_BOT + 07_COXA_TOP"})
    rows.extend([
        {"category": "Bağlantı", "item": "M3×45 mm İmbus Cıvata", "qty": m3_x45_qty, "spec": "Femur/Üst bacak çift kapak kilidi", "source": "08_FEMUR_L + 09_FEMUR_R"},
        {"category": "Bağlantı", "item": "M3×22 mm İmbus Cıvata", "qty": m3_x22_qty, "spec": "Tibia/Alt bacak çift kapak kilidi", "source": "11_TIBIA_L + 12_TIBIA_R"},
        {"category": "Bağlantı", "item": "M3×16 mm İmbus Cıvata", "qty": m3_x16_qty, "spec": "Ayak ucu eksenel kilit (somunlu)", "source": "13_FOOT_TPU_CLAW"},
        {"category": "Bağlantı", "item": "DIN 934 M3 Altıgen Somun", "qty": m3_nut_qty, "spec": "5.80 mm basma cebi (42 bacak + 6 ayak ucu)", "source": "Bacak ve ayak ucu cepleri"},
        {"category": "Bağlantı", "item": "M2.5 Vida (Horn + Insert)", "qty": m25_qty, "spec": "72× aktif horn + 3× M2.5×12 raf + 22× gövde/kızak/vizör/Waveshare", "source": "Horn, 01_CH_LOWER, 02_VISOR_POD, 03/03B"},
        {"category": "Bağlantı", "item": "M2 Vida", "qty": m2_qty, "spec": "ESP32 (2), UBEC (4), IMU (2), Mux (2), USB-C (2)", "source": "03_BRAIN_SLED & arka USB-C flanş"},
        {"category": "Bağlantı", "item": "Pirinç Heat-Set Insert (M3 & M2.5)", "qty": insert_total_qty, "spec": "4× M3×5×4 + 25× M2.5×4×3.5 (havya gerekir)", "source": "01_CH_LOWER, 02_VISOR_POD, 03_BRAIN_SLED, 03B_BUS_SHELF"},
        {"category": "Elektronik", "item": ctrl_name, "qty": 1, "spec": "Ana beyin (standart DevKitC-1 N16R8'de DVP yok)", "source": "03_BRAIN_SLED"},
        {"category": "Elektronik", "item": adapter_name, "qty": 1, "spec": "1 paylaşılan half-duplex UART (2× 3-pin paralel)", "source": "03B_BUS_SHELF"},
        {"category": "Güç", "item": batt_name, "qty": 1, "spec": "3S 1500mAh ≥25C–35C ana batarya paketi", "source": "01_CH_LOWER pil cebi"},
        {"category": "Güç", "item": "Velcro Pil Kayışı", "qty": 2, "spec": "3S LiPo titreşimsiz sabitleme", "source": "01_CH_LOWER pil cebi"},
        {"category": "Güç", "item": "KCD1 Harici Güç Anahtarı (19×13 mm)", "qty": 1, "spec": "Acil dıştan kapatma", "source": "01_CH_LOWER arka duvar"},
        {"category": "Güç", "item": "XT60 Konnektör + Kablo Çifti", "qty": 1, "spec": "12V ana güç hattı", "source": "Arka XT60 tüneli"},
        {"category": "Optik/LED", "item": "WS2812B-2020 Adreslenebilir LED", "qty": 18, "spec": "5V, parlaklık ≤ %30 (UBEC toplam < 2.0 A)", "source": "02_VISOR_POD ön şerit"},
        {"category": "Optik/LED", "item": "940 nm IR-Pass Akrilik Cam (f1_front_glass)", "qty": 1, "spec": "VL53L8CX lazer geçişine uygun koyu cam", "source": "02_VISOR_POD ön pencere"},
        {"category": "Kablo/Conta", "item": "USB-C Panel Uzatma Kablosu", "qty": 1, "spec": "Arka erişim → ESP32-S3 UART portu", "source": "01_CH_LOWER arka duvar"},
        {"category": "Kablo/Conta", "item": "TPU Conta / Sızdırmazlık Şeridi", "qty": 1, "spec": "USB-C / şasi kenar contası", "source": "01_CH_LOWER / arka port"},
    ])
    sensor_meta = {
        "vl53l8cx_tof": ("I2C 0x29 — TCA9548A (0x70) ch0–4", "02_VISOR_POD (2× ön) + 04_CH_TOP_LID (2× yan, 1× tavan)"),
        "mlx90640_thermal": ("I2C 0x33 — doğrudan veya mux", "04_CH_TOP_LID ön alnı (vizör içinde değil)"),
        "mpu6050_gy521": ("I2C 0x68 — ana I2C0", "03_BRAIN_SLED"),
        "tca9548a_mux": ("I2C 0x70 — 8-kanal mux (ch0–4 ToF)", "03_BRAIN_SLED"),
        "ov2640_cam": ("I2C 0x30 (SCCB) / DVP (DevKitC-1 uyumsuz)", "02_VISOR_POD merkez"),
        "ubec_5v_3a": ("5V 3A — yük ≤ 2.0 A (LED ≤ %30)", "03_BRAIN_SLED"),
    }
    for sen in sensors_list:
        sid = sen["model"]
        sname = SENSORS[sid].display_name if sid in SENSORS else sid
        default_spec, default_src = sensor_meta.get(sid, ("I2C / SPI", "02_VISOR_POD / Kızak"))
        rows.append({"category": "Sensör/Güç", "item": sname, "qty": int(sen["count"]), "spec": sen.get("bus", default_spec), "source": default_src})
    return rows


def generate_bom_csv(
    manifest: Dict[str, Any],
    out_csv_path: Path,
    *,
    preset: str = "compact",
    blueprint: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, List[Dict[str, Any]]]:
    """Tam malzeme listesi (BOM.csv) üretir."""
    rows = _compute_bom_rows(manifest, preset=preset, blueprint=blueprint)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with out_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["category", "item", "qty", "spec", "source"])
        writer.writeheader()
        writer.writerows(rows)
    return out_csv_path, rows


def _verify_manual_integrity(html_path: Path, md_path: Path, manual_dir: Path, bom_path: Path, phys: Dict[str, Any]) -> None:
    if not phys or phys.get("all_passed") is not True:
        raise BundleSealError(
            "Strict kitapçık doğrulaması başarısız: PHYSICS_REPORT.json eksik veya all_passed != true!",
            remediation="Önce fizik doğrulamasını geçirip PHYSICS_REPORT.json üretin.",
            part=str(manual_dir),
        )
    if not bom_path.exists() or bom_path.stat().st_size == 0:
        raise BundleSealError(
            f"BOM.csv üretilmemiş: {bom_path}",
            remediation="generate_bom_csv() ile BOM tablosunu üretin.",
            part=str(bom_path),
        )
    html_txt = html_path.read_text(encoding="utf-8")
    md_txt = md_path.read_text(encoding="utf-8")
    refs = re.findall(r'<img\b[^>]*\bsrc=["\']([^"\']+)["\']', html_txt, flags=re.IGNORECASE) + re.findall(r'!\[[^\]]*\]\(([^)]+)\)', md_txt)
    if not refs:
        raise BundleSealError(
            "Kitapçıkta hiç görsel referansı yok!",
            remediation="render_manual_plates() ile teknik görseller üretip ekleyin.",
            part=str(html_path),
        )
    for ref in refs:
        p = (manual_dir / ref.strip()).resolve()
        if not p.exists() or p.stat().st_size == 0:
            raise BundleSealError(
                f"Kitapçıkta referans edilen görsel diskte bulunamadı: '{ref}'",
                remediation="Eksik görseli oluşturun veya kırık bağlantıyı düzeltin.",
                part=ref,
            )


def generate_manual_documents(
    preset: str = "compact",
    image_gen_files: Optional[Dict[str, Path]] = None,
    *,
    out_dir: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    physics_report_path: Optional[Path] = None,
    blueprint: Optional[Dict[str, Any]] = None,
    robot_yaml_path: Optional[Path] = None,
    strict: bool = False,
) -> Tuple[Path, Path]:
    from .config import PRESETS

    out_dir = out_dir or (EXPORTS_DIR / preset)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_img_dir = out_dir / "manual_images"
    export_img_dir.mkdir(parents=True, exist_ok=True)

    m_path = manifest_path or (out_dir / "manifest.json")
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    phys_path = physics_report_path or (out_dir / "PHYSICS_REPORT.json")
    phys = json.loads(phys_path.read_text(encoding="utf-8")) if phys_path.exists() else {}

    bom_path, bom_rows = generate_bom_csv(manifest, out_dir / "BOM.csv", preset=preset, blueprint=blueprint)

    # Eger image-generator ciktilari verildiyse manual_images icine kopyala
    lego_imgs: Dict[str, str] = {}
    if image_gen_files:
        for key, path in image_gen_files.items():
            if path and path.exists():
                dst = export_img_dir / path.name
                if path.resolve() != dst.resolve():
                    shutil.copy2(path, dst)
                lego_imgs[key] = f"manual_images/{dst.name}"

    def vtk_img(name: str) -> str:
        # Eğer custom dosya ismi yoksa ilk uygun png'yi bul veya beklenen ismi döndür
        candidate = f"manual_images/{preset}_manual_{name}.png"
        if (out_dir / candidate).exists():
            return candidate
        existing = sorted(export_img_dir.glob(f"*_{name}.png"))
        if existing:
            return f"manual_images/{existing[0].name}"
        return candidate

    parts = manifest["parts"]
    plates = manifest["plates"]
    checks = manifest["checks"]
    stats = manifest["stats"]

    if blueprint is not None:
        robot_title = blueprint["id"].upper()
        ch_l = blueprint["cad"]["chassis_mm"]["length"]
        ch_w = blueprint["cad"]["chassis_mm"]["width"]
        ll = blueprint["cad"]["link_lengths_mm"]
        if "coxa" in ll:
            leg_summary = f"Coxa {ll.get('coxa', 54):.0f} / Femur {ll.get('femur', 70):.0f} / Tibia {ll.get('tibia', 92):.0f} mm"
        elif "neck" in ll:
            leg_summary = f"Neck {ll.get('neck', 75):.0f} / Arm {ll.get('arm', 85):.0f} / Track {ll.get('track_length', 115):.0f} mm"
        else:
            leg_summary = f"Thigh {ll.get('thigh', 85):.0f} / Shin {ll.get('shin', 95):.0f} mm"
        mats_bp = blueprint["cad"]["material_assignments"]
        struct_mat = mats_bp["structural"]
        lid_mat = mats_bp["rf_lid"]
        flex_mat = mats_bp["flexible"]
        coupon_mat = mats_bp.get("test_coupon", struct_mat)
        bus_adapter_id = blueprint["hardware"].get("bus_adapter", "waveshare_bus_adapter_a")
        adapter_label = BUS_ADAPTERS[bus_adapter_id].display_name if bus_adapter_id in BUS_ADAPTERS else bus_adapter_id
    else:
        cfg_obj = PRESETS[preset]  # type: ignore[index]
        robot_title = f"SPIDER-LAB MINI-HEXAPOD ({preset.upper()})"
        ch_l = cfg_obj.chassis_total_length_mm
        ch_w = (cfg_obj.yaw_mid_y_mm + cfg_obj.wing_outer_y_margin_mm) * 2.0
        leg_summary = f"Coxa {cfg_obj.coxa_len_mm:.0f} / Femur {cfg_obj.femur_len_mm:.0f} / Tibia {cfg_obj.tibia_len_mm:.0f} mm"
        struct_mat = "Düz PETG"
        lid_mat = "Düz PETG"
        flex_mat = "TPU 95A"
        coupon_mat = struct_mat
        adapter_label = "Waveshare Bus Servo Adapter (A)"

    has_coxa = "06_COXA_BOT" in parts

    def _part_mat(pname: str) -> str:
        if "TPU" in pname or "SKID" in pname:
            return flex_mat
        if "04_CH_TOP_LID" in pname:
            return lid_mat
        if "00_TEST_COUPON" in pname:
            return coupon_mat
        return struct_mat

    ryml = robot_yaml_path or (out_dir.parent / "physics" / "robot.yaml")
    servo_rows_md: List[str] = []
    servo_rows_html = ""
    if ryml.exists():
        rdata = yaml.safe_load(ryml.read_text(encoding="utf-8")) or {}
        for idx, j in enumerate(rdata.get("joints", []), start=1):
            jname = str(j.get("name", f"joint_{idx}"))
            sid = int(j.get("servo_id", idx))
            jbus = str(j.get("bus", "uart1_left"))
            act_model = str(j.get("actuator_model", "STS3215_12V"))
            ztick = int(j.get("zero_tick", 2048))
            jdir = int(j.get("direction", 1))
            lim = j.get("limit", [0.0, 0.0])
            servo_rows_md.append(
                f"| `{jname}` | `{sid}` | `{jbus}` | `{act_model}` | `{ztick}` | `{jdir:+d}` | `{lim[0]} .. {lim[1]}` |"
            )
            servo_rows_html += (
                f"<tr><td><code>{jname}</code></td><td><b>{sid}</b></td><td><code>{jbus}</code></td>"
                f"<td>{act_model}</td><td><code>{ztick}</code></td><td>{jdir:+d}</td>"
                f"<td><code>{lim[0]} .. {lim[1]}</code></td></tr>"
            )

    # Markdown Versiyonu
    md_lines = [
        f"# 🛠️ {robot_title} RESİMLİ LEGO KURULUM KİTAPÇIĞI",
        "",
        f"> **Gövde / Bacak Ölçüsü:** `{ch_l:.0f} × {ch_w:.0f} mm` ana şasi · `{leg_summary}` · Toplam montajlı kütlesi **`~{stats['total_estimated_mass_g']} g`**",
        f"> **Yazıcı & Filament:** Yapısal parçalar **`{struct_mat}`** · RF Üst Kapak **`{lid_mat}`** · Esnek parçalar **`{flex_mat}`** (`05_SKID_RAILS` ve `13_FOOT_TPU_CLAW`, nozul `0.4 mm`, katman `0.20 mm`, **`4–5 duvar`**, **`%35–40 Gyroid`**). **Yapısal PLA kullanılmaz!**",
        "",
        "---",
        "",
        "## 📦 BÖLÜM 1: Bütün Robot vs. Ayrı Baskı Parçaları (Z=0 Desteksiz)",
        "",
        f"![Bütün Hal ve Ayrı Baskı Parçaları]({vtk_img('00_full_vs_parts')})",
        "",
    ]
    if "overview" in lego_imgs:
        md_lines += [f"![LEGO Parça Görsel Rehberi]({lego_imgs['overview']})", ""]

    md_lines += [
        "| Parça Kodu | Adet | Malzeme | Boyut (mm) | Tek Parça (g) | Görevi / İşaret |",
        "| :--- | :---: | :--- | :---: | :---: | :--- |",
    ]
    for pname, meta in parts.items():
        mat = _part_mat(pname)
        desc = {
            "00_TEST_COUPON": "25 dk kalibrasyon test kuponu (ilk bunu bas!)",
            "01_CH_LOWER": "Ana alt tekne (`Yaw/Hip` yuvaları, kablo kanalları, USB-C, anahtar)",
            "02_VISOR_POD": "Tak-çıkar ön sensör kartuşu (`2× ToF` + `OV2640` + `18× WS2812B` + `940 nm IR-pass cam`)",
            "03_BRAIN_SLED": "Altı tam kapalı yalıtımlı kızak (`ESP32-S3/Pi5`, `UBEC`, `Mux`, `IMU`)",
            "03B_BUS_SHELF": f"Üst `{adapter_label}` rafı",
            "04_CH_TOP_LID": f"`{lid_mat}` `4× M3` RF-dostu üst kapak (ön alında `MLX90640`, yan/tavan `ToF`)",
            "05_SKID_RAILS": "Alt kırlangıç kızak rayları",
            "06_COXA_BOT": "Alt Coxa kapağı (`Ø20.5 Passive_Horn` yatağı + `M3` somun)",
            "07_COXA_TOP": "Üst Coxa kapağı (`Ø14 mm` kablo esneme cebi + `0°` çentik)",
            "08_FEMUR_L": "Sol Femur/Üst Bacak kapağı (dorsal `6.5×5.0` kablo oluklu)",
            "09_FEMUR_R": "Sağ Femur/Üst Bacak kapağı (`5.80 mm` somun cepleri + trapez kilit)",
            "10_FEMUR_SPINE_SNAP": "Vidasız çıtçıt kablo kapağı",
            "11_TIBIA_L": "Sol Tibia/Alt Bacak kabuk şaftı (`12 mm` altıgen uç)",
            "12_TIBIA_R": "Sağ Tibia/Alt Bacak kabuk şaftı (`Passive_Horn` yatağı + `M3` somun)",
            "13_FOOT_TPU_CLAW": "Konik `3`-tırnak TPU pençe pabuç (**top ayak yok!**)",
        }.get(pname, pname)
        md_lines.append(f"| `{pname}` | `{meta['qty']}×` | {mat} | `{meta['bbox_mm'][0]}×{meta['bbox_mm'][1]}×{meta['bbox_mm'][2]}` | `{meta['mass_solid_1pc_g']} g` | {desc} |")

    md_lines += [
        "",
        "## 🧾 BÖLÜM 1B: Eksiksiz Malzeme Listesi (`BOM.csv` Özeti)",
        "",
        "| Kategori | Bileşen | Adet / Miktar | Teknik Özellik | Montaj Yeri |",
        "| :--- | :--- | :---: | :--- | :--- |",
    ]
    for brow in bom_rows:
        md_lines.append(f"| {brow['category']} | {brow['item']} | **{brow['qty']}** | {brow['spec']} | {brow['source']} |")

    md_lines += [
        "",
        "## 🖨️ BÖLÜM 2: Evrensel Yazıcı Baskı Tablaları (`print_plates/`)",
        "",
        f"![180x180 Baskı Tablaları]({vtk_img('01_print_plates_map')})",
        "",
        "> **İlk Kural:** Önce yalnızca **`Plate_00_Test_Kuponu.stl`** basıp (`~15 g`, ~25 dk) elindeki `M3` somunu, bir adet servoyu ve horn deliklerini test et! Tam oturuyorsa diğer tablaları bas.",
        "",
        "| Tabla Dosyası | Kaç Kez Basılacak? | Malzeme | Alan (mm) | İçindekiler |",
        "| :--- | :---: | :--- | :---: | :--- |",
    ]
    for pl_name, pmeta in plates.items():
        bb = pmeta["bbox_mm"]
        md_lines.append(f"| `{pl_name}.stl` | **`{pmeta['print_repeats']}×`** | {pmeta['material']} | `{bb[0]} × {bb[1]} × {bb[2]}` | {', '.join(pmeta['parts'])} |")

    md_lines += [
        "",
        "---",
        "",
        "## 🔩 ADIM 1: `M3` Somunları Bastır & Gövde Servolarını ID'leyip Tak",
        "",
        f"![Alt Gövde Elektronik ve Kablo Kanalları]({vtk_img('02_chassis_electronics_wiring')})",
        "",
    ]
    if "chassis" in lego_imgs:
        md_lines += [f"![LEGO Gövde & Kablolama İllüstrasyonu]({lego_imgs['chassis']})", ""]

    md_lines += [
        "1. **Servolara ID Yaz:** Montajdan önce tüm servoları `Bus Servo Adapter` ile bilgisayara tek tek bağlayıp ID ata ve hepsini **`2048` (`0°` orta nokta)** konumuna getir!",
        "2. **`29×` Pirinç Heat-Set Insert & `M3` Somun:** `01_CH_LOWER` (`4× M3` kapak + `12× M2.5` yaw + `4× M2.5` kızak), `02_VISOR_POD` (`2× M2.5`), `03_BRAIN_SLED` (`3× M2.5`) ve `03B_BUS_SHELF` (`4× M2.5`) yuvalarına havya ile pirinç insert yerleştir. Bacak ve ayak ucundaki `5.80 mm` ceplere `DIN 934 M3` somunları bastır (`48×` toplam somun: 42 bacak + 6 ayak ucu).",
        "3. **Gövde Servolarını Tak:** Sol servolar `CH1-L`, sağ servolar `CH2-R` orta koridora bakacak şekilde yerleştir (`L1/R1` içe Yaw mekanik limiti **`-10°`** — `02_VISOR_POD`'a çarpmaması için).",
        "4. **Alt Tarafa LiPo + KCD1 Anahtar:** `3S 1500mAh ≥25C–35C LiPo` için `2× Velcro` kayışı geçirip bağla; `XT60` ucunu arka şalter/sigorta boşluğundan (`SW/XT60`) çek.",
        "",
        "---",
        "",
        "## 🔌 ADIM 2: Kablo Kanalları (`CH1-L`, `CH2-R`, `Güç`, `I²C`) & Kızak Montajı",
        "",
        f"![Ön Vizor ve Elektronik Kızak]({vtk_img('03_visor_and_brain_sled')})",
        "",
        "> ⚠️ **UART / UBEC / I²C Mimari Notları:**",
        "> - **`Waveshare Bus Servo Adapter (A)`:** İki adet 3-pin çıkışı **paralel bağlı tek paylaşılan half-duplex UART hattıdır** (bağımsız `UART1`/`UART2` değildir!). Sol/sağ bacak kabloları fiziksel ayrım için iki kanala dağılır.",
        "> - **`UBEC 5V 3A` Yük Bütçesi:** `18× WS2812B-2020` LED parlaklığını **`≤ %30`** ile sınırla; böylece toplam 5V yükü güvenle **`< 2.0 A`** altında kalır.",
        "> - **`I²C` Adres Haritası:** `TCA9548A (0x70)` kanal `0–4` → **`5× VL53L8CX (0x29)`**, **`MLX90640 (0x33)`** (`04_CH_TOP_LID` ön alnı), **`MPU6050 (0x68)`**, **`OV2640 (0x30)`** *(not: standart `ESP32-S3-DevKitC-1 N16R8` kartında DVP kamera soketi yoktur; `GPIO 33–37` Octal PSRAM'a ayrılıdır)*.",
        "",
        "| Kablo Rengi | Hat Adı | Başlangıç | Geçtiği Gömülü Kanal | Bitiş Noktası |",
        "| :--- | :--- | :--- | :--- | :--- |",
        "| 🔵 **Mavi** | `CH1-L` (Paylaşılan UART — sol kol) | `Bus Adapter` 3-pin (paralel) | `01_CH_LOWER` **Sol kanal (`CH1-L`)** | Sol bacak servoları (`L1–L3`) |",
        "| 🟡 **Sarı** | `CH2-R` (Paylaşılan UART — sağ kol) | `Bus Adapter` 3-pin (paralel) | `01_CH_LOWER` **Sağ kanal (`CH2-R`)** | Sağ bacak servoları (`R1–R3`) |",
        "| 🔴 **Kırmızı/Siyah** | `12V + 5V Güç` | `LiPo XT60` → KCD1 Şalter | Arka güç tüneli → Alt kat yan | Direkt `12V → Bus Adapter` + `UBEC → 5V Kontrolcü (<2.0A)` |",
        "| 🟢 **Yeşil** | `I²C + Kam` | `02_VISOR_POD` + `04_CH_TOP_LID` | Merkez tünel (`GPIO 8 SDA / 9 SCL`) | `TCA9548A (0x70)` ch0–4 → `5× VL53L8CX (0x29)`, `MLX90640 (0x33)`, `MPU6050 (0x68)`, `OV2640 (0x30)` |",
        "",
        "1. **`03_BRAIN_SLED` Kartları (`M2` / `M2.5`):** Kontrolcü (`USB-C` arka uzatma kablosuyla arka pencereye bağlanır), `UBEC 5V`, `MPU-6050 (0x68)` ve `TCA9548A (0x70)` yalıtımlı kızağa takılır ve raylara oturtulur.",
        "2. **`03B_BUS_SHELF` Rafı:** `Waveshare Bus Servo Adapter (A)` (`28×37 mm` delikler) üzerine `4× M2.5` ile bağlanır (`TX-TX, RX-RX, GND`, tek paylaşılan half-duplex UART!).",
        "3. **`02_VISOR_POD` Ön Kartuş:** `2× VL53L8CX`, `OV2640`, `18× WS2812B-2020` ve `940 nm IR-pass` camı takıp ön kırlangıç raydan kilitle (**`MLX90640` `04_CH_TOP_LID` ön alnına takılır**).",
        "",
        "---",
        "",
        "## 🦾 ADIM 3: LEGO İki-Yarım Kapaklı Bacak Montajı",
        "",
        f"![Bacak Patlatılmış LEGO Montaj]({vtk_img('04_leg_clamshell_exploded')})",
        "",
    ]
    if "leg" in lego_imgs:
        md_lines += [f"![LEGO Bacak & Kablo Adımları]({lego_imgs['leg']})", ""]

    step3_md: List[str] = []
    step3_html_items: List[str] = []
    if has_coxa:
        step3_md.append("1. **Kök / Coxa (`06_COXA_BOT` + `07_COXA_TOP`):** `Passive_Horn_01`'i alt yuvaya oturt, kabloyu esneme cebinden geçir ve `2× M3×40 mm` + `M3` somun ile sık (**`0°` çentiklere dikkat!** `L1/R1` içe Yaw limiti `-10°`).")
        step3_md.append("2. **Üst Bacak / Femur (`08_FEMUR_L` + `09_FEMUR_R` + `10_FEMUR_SPINE_SNAP`):** Sağ kapaktaki `5.80 mm` somun ceplerine `M3` somunları bastır, `3× M3×45 mm` cıvatayla kilitle ve kablo çıtçıt kapağını tak.")
        step3_md.append("3. **Alt Bacak & Pençe (`11_TIBIA_L` + `12_TIBIA_R` + `13_FOOT_TPU_CLAW`):** `Passive_Horn_01` üstünde `2× M3×22 mm` + `M3` somun ile kapat; TPU pençe botunu altıgen uca geçirip ucundan tek `M3×16 mm` cıvata + `M3` somun ile sabitle.")
        step3_html_items.append("<li><b>Kök / Coxa:</b> Alt yuvaya <code>Passive_Horn_01</code> koy, kabloyu esneme halkası cebinden geçir ve <code>2× M3×40 mm</code> + <code>M3</code> somun ile kilitle (<code>L1/R1</code> içe Yaw limiti <code>-10°</code>).</li>")
    else:
        step3_md.append("1. **Üst Bacak / Femur (`08_FEMUR_L` + `09_FEMUR_R` + `10_FEMUR_SPINE_SNAP`):** Sağ kapaktaki `5.80 mm` somun ceplerine `M3` somunları bastır, `3× M3×45 mm` cıvatayla kilitle ve kablo çıtçıt kapağını tak.")
        step3_md.append("2. **Alt Bacak & Pençe (`11_TIBIA_L` + `12_TIBIA_R` + `13_FOOT_TPU_CLAW`):** `Passive_Horn_01` üstünde `2× M3×22 mm` + `M3` somun ile kapat; TPU pençe botunu altıgen uca geçirip ucundan tek `M3×16 mm` cıvata + `M3` somun ile sabitle.")
    step3_html_items.extend([
        "<li><b>Üst Bacak / Femur:</b> Sağ kapaktaki <code>5.80 mm</code> somun ceplerine <code>M3</code> somunları bastır, <code>3× M3×45 mm</code> ile sık ve kablo çıtçıt kapağını bas.</li>",
        "<li><b>Alt Bacak &amp; Pençe:</b> İki yarım şaftı <code>Passive_Horn_01</code> üstünde <code>2× M3×22 mm</code> + <code>M3</code> somun ile kapat; TPU pençe botunu altıgen uca bastırıp tek <code>M3×16 mm</code> + <code>M3</code> somun ile kilitle.</li>",
    ])
    md_lines.extend(step3_md)
    md_lines += [
        "",
        "---",
        "",
        "## 🧭 ADIM 4: Son Kontrol, Servo ID Haritası & Kapağı Kapat (`4× M3×25`)",
        "",
        f"![Üstten Kablo ve Servo ID Haritası]({vtk_img('05_wiring_and_servo_id_map')})",
        "",
        f"* **`04_CH_TOP_LID`:** `{lid_mat}` kapağı trapez hizalama dişleri üzerinden oturtup **`4× M3×25 mm`** vidayla kapat (`01_CH_LOWER` köşelerindeki `4× M3` pirinç heat-set insert'lere girer). Kod atarken kapağı açmana gerek kalmaz — arka **`USB-C`** penceresini kullan!",
        "",
    ]
    if servo_rows_md:
        md_lines += [
            "### 🔌 Servo ID, Bus ve Sıfır Noktası (2048 Tick) Haritası",
            "",
            "| Eklem | Servo ID | Bus | Aktüatör | Zero Tick | Yön | Limit (rad) |",
            "| :--- | :---: | :--- | :--- | :---: | :---: | :---: |",
            *servo_rows_md,
            "",
        ]

    if phys:
        t1 = phys["test_1_static_balance"]
        t2 = phys["test_2_sts3215_torque_and_step"]
        t3 = phys["test_3_friction_drop_and_push"]
        t4 = phys["test_4_dynamic_self_collision"]
        md_lines += [
            "---",
            "",
            "## ✅ BÖLÜM 3: Doğrulanmış `1:1` CAD BRep & MuJoCo Fizik Test Karnesi",
            "",
            f"* **BRep İç Açıklıklar:** En yakın iki kart arası **`{checks.get('electronics_pairwise_min_gap_mm', 'N/A')} mm`**, `Bus Adapter ↔ Tavan` **`{checks.get('brain_to_lid_clearance_mm', 'N/A')} mm`**.",
            f"* **Test 1 — Statik Denge & CoM:** Kütle `{t1['total_mass_kg']} kg`, ayakta eğim **`{t1['max_tilt_deg']}°`**, statik tork **`{t1['static_peak_torque_nm']} Nm`** (`{'GEÇTİ' if t1['passed'] else 'KALDI'}`).",
            f"* **Test 2 — Aktüatör Tork & `12V → 10.2V` Yürüyüş:** Düz yol `{t2['dx_flat_1_8s_m']} m`, dönüş `{t2['turn_deg_1_4s']}°`, basamak yükselmesi **`+{t2['climb_22mm_step_z_gain_m']} m`**, tepe tork **`{t2['peak_torque_nm']} Nm`** (`{'GEÇTİ' if t2['passed'] else 'KALDI'}`).",
            f"* **Test 3 — Düşüş & Darbe Sönümleme:** `60 mm` düşüş max eğim `{t3['drop_60mm_max_tilt_deg']}°`, darbe toparlanması **`{t3['recovered_tilt_deg']}°`** (`{'GEÇTİ' if t3['passed'] else 'KALDI'}`).",
            f"* **Test 4 — Dinamik Self-Collision (`{t4['swept_poses']}` Eklem Pozu):** Çakışan link çifti sayısı **`{len(t4['self_collision_pairs'])}`** (`{'GEÇTİ' if t4['passed'] else 'KALDI'}`).",
            "",
        ]

    md_path = out_dir / "KURULUM_KITAPCIGI.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # Zengin, Yazdirilabilir HTML Versiyonu (PDF Export Dostu)
    def html_gallery(*srcs: str) -> str:
        imgs = [s for s in srcs if s]
        grid_cls = "img-grid-2" if len(imgs) >= 2 else "img-grid-1"
        tags = "".join(f'<img src="{s}" alt="Montaj gorseli" loading="lazy"/>' for s in imgs)
        return f'<div class="{grid_cls}">{tags}</div>'

    part_rows = ""
    for pname, meta in parts.items():
        mat = _part_mat(pname)
        part_rows += (
            f"<tr><td><code>{pname}</code></td><td><b>{meta['qty']}×</b></td><td>{mat}</td>"
            f"<td><code>{meta['bbox_mm'][0]}×{meta['bbox_mm'][1]}×{meta['bbox_mm'][2]}</code></td>"
            f"<td>{meta['mass_solid_1pc_g']} g</td>"
            f"<td>{'✅' if meta['watertight'] else '⚠️'} minZ={meta['min_z_mm']}</td></tr>"
        )

    bom_html_rows = ""
    for brow in bom_rows:
        bom_html_rows += (
            f"<tr><td>{brow['category']}</td><td><b>{brow['item']}</b></td>"
            f"<td><code>{brow['qty']}</code></td><td>{brow['spec']}</td><td>{brow['source']}</td></tr>"
        )

    plate_rows = ""
    for pl_name, pmeta in plates.items():
        bb = pmeta["bbox_mm"]
        plate_rows += (
            f"<tr><td><code>{pl_name}.stl</code></td><td><b>{pmeta['print_repeats']}×</b></td>"
            f"<td>{pmeta['material']}</td><td><code>{bb[0]}×{bb[1]}×{bb[2]}</code></td>"
            f"<td>{', '.join(pmeta['parts'])}</td></tr>"
        )

    phys_cards = ""
    if phys:
        t1, t2, t3, t4 = phys["test_1_static_balance"], phys["test_2_sts3215_torque_and_step"], phys["test_3_friction_drop_and_push"], phys["test_4_dynamic_self_collision"]
        phys_cards = f"""
        <div class="card">
          <h2>✅ Doğrulanmış 1:1 CAD BRep &amp; MuJoCo Fizik Test Karnesi</h2>
          <div class="kpi-grid">
            <div class="kpi"><span>Statik Denge</span><b>{t1['max_tilt_deg']}° eğim</b><small>{t1['static_peak_torque_nm']} Nm @ {t1['total_mass_kg']} kg</small></div>
            <div class="kpi"><span>ST3215 (10.2V–12V)</span><b>{t2['peak_torque_nm']} / {t2.get('torque_limit_nm', 2.94)} Nm</b><small>Basamak: +{t2['climb_22mm_step_z_gain_m']}m</small></div>
            <div class="kpi"><span>Darbe &amp; Düşüş</span><b>{t3['recovered_tilt_deg']}° toparlandı</b><small>0.90 m/s itme · {t3['lateral_slip_m']}m kayma</small></div>
            <div class="kpi"><span>Dinamik Çakışma</span><b>{len(t4['self_collision_pairs'])} Çarpışma</b><small>{t4['swept_poses']} ekstrem eklem pozu</small></div>
          </div>
          <p class="note"><b>BRep İç Mesafeler:</b> Kartlar min ara <code>{checks.get('electronics_pairwise_min_gap_mm', 'N/A')} mm</code> · Kapak üst payı <code>{checks.get('brain_to_lid_clearance_mm', 'N/A')} mm</code>.</p>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8"/>
<title>{robot_title} Resimli LEGO Kurulum Kitapçığı</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --line:#334155; --txt:#f1f5f9; --muted:#94a3b8; --cyan:#38bdf8; --gold:#fbbf24; --green:#34d399; --red:#f87171; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:28px; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--txt); line-height:1.55; }}
  .wrap {{ max-width:1180px; margin:0 auto; }}
  .hero {{ background:linear-gradient(135deg,#0f172a,#1e293b); border:1px solid var(--cyan); border-radius:16px; padding:26px; margin-bottom:22px; }}
  h1 {{ margin:0 0 8px 0; font-size:26px; color:#f8fafc; }}
  h2 {{ margin:0 0 12px 0; font-size:19px; color:var(--cyan); border-bottom:1px solid var(--line); padding-bottom:6px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:22px; margin-bottom:22px; page-break-inside:avoid; }}
  .img-grid-1 img {{ width:100%; border-radius:10px; border:1px solid var(--line); }}
  .img-grid-2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin:12px 0; }}
  .img-grid-2 img {{ width:100%; border-radius:10px; border:1px solid var(--line); }}
  table {{ width:100%; border-collapse:collapse; margin:12px 0; font-size:13px; }}
  th, td {{ border:1px solid var(--line); padding:8px 10px; text-align:left; }}
  th {{ background:#0f172a; color:var(--gold); }}
  code {{ background:#0f172a; color:#67e8f9; padding:2px 6px; border-radius:5px; font-size:12px; }}
  .pill {{ display:inline-block; padding:3px 9px; border-radius:999px; font-size:12px; font-weight:700; margin-right:6px; }}
  .b {{ background:#0ea5e933; color:#7dd3fc; border:1px solid #0ea5e9; }}
  .y {{ background:#f59e0b33; color:#fde68a; border:1px solid #f59e0b; }}
  .r {{ background:#ef444433; color:#fca5a5; border:1px solid #ef4444; }}
  .g {{ background:#10b98133; color:#6ee7b7; border:1px solid #10b981; }}
  .warn {{ background:#f59e0b1a; border-left:4px solid var(--gold); padding:10px 14px; border-radius:6px; margin:12px 0; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:12px 0; }}
  .kpi {{ background:#0f172a; border:1px solid var(--line); border-radius:10px; padding:12px; text-align:center; }}
  .kpi span {{ display:block; font-size:11px; color:var(--muted); }}
  .kpi b {{ display:block; font-size:18px; color:var(--green); margin:4px 0; }}
  @media print {{ body {{ background:#fff; color:#111; }} .card,.hero {{ background:#fff; border-color:#cbd5e1; color:#111; }} th {{ background:#f1f5f9; color:#111; }} code {{ background:#f1f5f9; color:#0f172a; }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1>🛠️ {robot_title} — RESİMLİ LEGO KURULUM KİTAPÇIĞI</h1>
    <p><b>Gövde:</b> <code>{ch_l:.0f} × {ch_w:.0f} mm</code> · <b>Bacaklar:</b> <code>{leg_summary}</code> · <b>Toplam Tahmini Kütle:</b> <code>{stats['total_estimated_mass_g']} g</code></p>
    <p><span class="pill b">🔵 Mavi: CH1-L (Sol)</span><span class="pill y">🟡 Sarı: CH2-R (Sağ)</span><span class="pill r">🔴 Kırmızı: 12V / 5V Güç</span><span class="pill g">🟢 Yeşil: I²C &amp; Sensör</span></p>
    <div class="warn"><b>Baskı Altın Reçete:</b> Yapısal parçalar <b>{struct_mat}</b>, RF üst kapak <b>{lid_mat}</b>, <code>05_SKID_RAILS</code> &amp; <code>13_FOOT_TPU_CLAW</code> <b>{flex_mat}</b> · Nozul <code>0.4 mm</code> · Katman <code>0.20 mm</code> · <b>4–5 Duvar</b> · <b>%35–40 Gyroid</b> · <b>Support YOK (tüm parçalar Z=0 düz zemininde!)</b> · <i>Yapısal PLA kullanmayın!</i></div>
  </div>

  <div class="card">
    <h2>📦 1. Bütün Montajlı Robot vs. Tek Tek Z=0 Baskı Parçaları</h2>
    {html_gallery(vtk_img('00_full_vs_parts'), lego_imgs.get('overview', ''))}
    <table><thead><tr><th>Parça Kodu</th><th>Adet</th><th>Malzeme</th><th>Boyut (mm)</th><th>Kütle</th><th>Baskı Doğrulama</th></tr></thead><tbody>{part_rows}</tbody></table>
  </div>

  <div class="card">
    <h2>🧾 1B. Tedarik &amp; Malzeme Listesi (BOM.csv)</h2>
    <table><thead><tr><th>Kategori</th><th>Bileşen</th><th>Miktar</th><th>Özellik</th><th>Konum</th></tr></thead><tbody>{bom_html_rows}</tbody></table>
  </div>

  <div class="card">
    <h2>🖨️ 2. Evrensel Yazıcı Tablaları (Önce 25 dk Test Kuponu!)</h2>
    {html_gallery(vtk_img('01_print_plates_map'))}
    <div class="warn"><b>İlk İş:</b> Önce yalnızca <code>Plate_00_Test_Kuponu.stl</code> (~15 g) basın; elinizdeki <code>M3</code> somunu <code>5.80 mm</code> cebe bastırıp tek bir servoyu deneyin!</div>
    <table><thead><tr><th>Tabla STL</th><th>Kaç Kez?</th><th>Malzeme</th><th>Ölçü (mm)</th><th>İçerik</th></tr></thead><tbody>{plate_rows}</tbody></table>
  </div>

  <div class="card">
    <h2>🔩 Adım 1 — M3 Somunları Bastır &amp; Gövde Servo Yerleşimi</h2>
    {html_gallery(vtk_img('02_chassis_electronics_wiring'), lego_imgs.get('chassis', ''))}
    <ul>
      <li><b>Servo Ön Hazırlığı:</b> Tüm servolara ID atayıp hepsini <code>2048 (0°)</code> orta konuma getirin. <code>L1/R1</code> içe Yaw mekanik limiti <code>-10°</code>'dir.</li>
      <li><b>Hibrit Bağlantı (Insert + Somun):</b> Gövde, vizör, kızak ve raf yuvalarındaki <code>29×</code> pirinç heat-set insert'ü (<code>4× M3 + 25× M2.5</code>) havya ile takın; bacak ve ayak ucundaki <code>5.80 mm</code> ceplere <code>DIN 934 M3</code> somunları bastırın (toplam <code>48×</code>: 42 bacak + 6 ayak ucu).</li>
      <li><b>Kablo Koridoru:</b> Fiş çıkışları iç kablo koridoruna bakacak şekilde oturtun.</li>
    </ul>
  </div>

  <div class="card">
    <h2>🔌 Adım 2 — Renkli Kablolar, Kızak &amp; Tak-Çıkar Ön Sensör Podu</h2>
    {html_gallery(vtk_img('03_visor_and_brain_sled'))}
    <div class="warn">
      <b>Elektrik / I²C Mimarisi:</b>
      <code>Waveshare Bus Servo Adapter (A)</code> iki 3-pin çıkışı <b>paralel bağlı tek paylaşılan half-duplex UART hattıdır</b> (bağımsız <code>UART1</code>/<code>UART2</code> değil).
      <b>I²C Haritası:</b> <code>TCA9548A (0x70)</code> ch0–4 → <code>5× VL53L8CX (0x29)</code>, <code>MLX90640 (0x33)</code> (<code>04_CH_TOP_LID</code> ön alnı), <code>MPU6050 (0x68)</code>, <code>OV2640 (0x30)</code> (standart DevKitC-1'de DVP yok).
      <b>UBEC 5V 3A:</b> <code>18× WS2812B-2020</code> parlaklık <b>≤ %30</b> (toplam 5V yükü <b>&lt; 2.0 A</b>).
    </div>
    <ul>
      <li><b>Alt Pil:</b> <code>3S 1500mAh ≥25C–35C</code> LiPo tabana <code>2× Velcro</code> kayışla bağlanır, XT60 arkadaki <code>KCD1</code> güç şalterine gider.</li>
      <li><b><code>03_BRAIN_SLED</code> (Yalıtım Kalkanı):</b> Üstüne kontrolcü (USB-C arka uzatma kablosuyla arkaya bakar), <code>UBEC 5V</code>, <code>MPU-6050 (0x68)</code> ve <code>TCA9548A (0x70)</code> <code>M2/M2.5</code> ile vidalanır.</li>
      <li><b><code>03B_BUS_SHELF</code>:</b> <code>{adapter_label}</code> üst rafta durur (<code>4× M2.5</code>).</li>
      <li><b><code>02_VISOR_POD</code>:</b> <code>2× VL53L8CX</code>, <code>OV2640</code>, <code>18× WS2812B-2020</code> ve <code>940 nm IR-pass</code> cam kartuşa takılıp öndeki raydan aşağı sürülerek kilitlenir (<code>MLX90640</code> üst kapak ön alnındadır).</li>
    </ul>
  </div>

  <div class="card">
    <h2>🦾 Adım 3 — LEGO İki-Yarım Kapaklı Bacak Montajı</h2>
    {html_gallery(vtk_img('04_leg_clamshell_exploded'), lego_imgs.get('leg', ''))}
    <ol>
      {"".join(step3_html_items)}
    </ol>
  </div>

  <div class="card">
    <h2>🧭 Adım 4 — Üstten Kablo Haritası, Servo ID &amp; Kapağı Kapat</h2>
    {html_gallery(vtk_img('05_wiring_and_servo_id_map'))}
    <p><b>Son Adım:</b> <code>{lid_mat}</code> <code>04_CH_TOP_LID</code> kapağını kapatıp <code>4× M3×25 mm</code> vidayı sık. Kod güncellerken kapağı açma — arkadaki <b>USB-C</b> penceresini kullan!</p>
    {('<table><thead><tr><th>Eklem</th><th>ID</th><th>Bus</th><th>Aktüatör</th><th>Zero</th><th>Yön</th><th>Limit (rad)</th></tr></thead><tbody>' + servo_rows_html + '</tbody></table>') if servo_rows_html else ''}
  </div>

  {phys_cards}
</div>
</body>
</html>
"""
    html_path = out_dir / "KURULUM_KITAPCIGI.html"
    html_path.write_text(html, encoding="utf-8")

    if strict:
        _verify_manual_integrity(html_path, md_path, out_dir, bom_path, phys)

    return html_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render LEGO manual plates & generate HTML/MD booklet")
    parser.add_argument("--preset", choices=["compact", "pi5"], default="compact")
    args = parser.parse_args()
    imgs = render_manual_plates(args.preset)
    html_p, md_p = generate_manual_documents(args.preset)
    print("Manual VTK images:", {k: str(v) for k, v in imgs.items()})
    print("Manual HTML:", html_p)
    print("Manual MD:", md_p)


if __name__ == "__main__":
    main()
