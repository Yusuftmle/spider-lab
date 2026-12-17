"""Gercek donanim proxy bilesenleri (STS3215 STEP, Passive_Horn, elektronikler, DfAM & kablo demetleri)."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import build123d as bd

from .config import PRINT_FIT, HexapodCadConfig, ServoSpec


ASSETS_DIR = Path(__file__).resolve().parent / "assets"
SERVO = ServoSpec()


@lru_cache(maxsize=1)
def load_normalized_sts3215() -> bd.Shape:
    """
    SO-ARM100 (Apache-2.0) STS3215_03a.step modelini yukler ve merkezler:
    - Orijin (0, 0, 0): Cikis mil ekseni & ust/alt horn orta duzlemi
    - Mil ekseni: +Z
    - Govde on kisa ucu (+X): +11.45 mm, arka uzun ucu (-X): -33.95 mm
    """
    step_path = ASSETS_DIR / "STS3215_03a.step"
    if not step_path.exists():
        raise FileNotFoundError(f"STS3215 STEP dosyasi bulunamadi: {step_path}")
    raw = bd.import_step(str(step_path))
    return raw.translate((-SERVO.shaft_offset_from_center_mm, 0.0, -0.50))


@lru_cache(maxsize=1)
def load_passive_horn() -> bd.Shape:
    """
    Feetech/SO-ARM100 Passive_Horn_01.step karsi yatak diskini yukler (O20.0 x 3.1 mm).
    Orijin alt oturma duzleminde (Z = 0 .. 3.1 mm).
    """
    step_path = ASSETS_DIR / "Passive_Horn_01.step"
    if not step_path.exists():
        raise FileNotFoundError(f"Passive_Horn_01 STEP dosyasi bulunamadi: {step_path}")
    raw = bd.import_step(str(step_path))
    bb = raw.bounding_box()
    cx = (bb.min.X + bb.max.X) / 2.0
    cy = (bb.min.Y + bb.max.Y) / 2.0
    return raw.translate((-cx, -cy, -bb.min.Z))


@lru_cache(maxsize=1)
def load_esp32_s3_step() -> bd.Shape | None:
    """YD-ESP32-S3 / ESP32-S3-DevKitC-1 resmi STEP modelini XY duzlemine yatirip merkezler (Z_min = 0)."""
    step_path = ASSETS_DIR / "electronics" / "ESP32_S3_DevKit.step"
    if not step_path.exists():
        return None
    raw = bd.import_step(str(step_path)).rotate(bd.Axis.X, -90.0)
    bb = raw.bounding_box()
    return raw.translate((-(bb.min.X + bb.max.X) / 2.0, -(bb.min.Y + bb.max.Y) / 2.0, -bb.min.Z))


@lru_cache(maxsize=1)
def load_mlx90640_step() -> bd.Shape | None:
    """Adafruit 4469 MLX90640 Stemma QT resmi STEP modelini +X bakacak sekilde merkezler."""
    step_path = ASSETS_DIR / "electronics" / "MLX90640_Adafruit.step"
    if not step_path.exists():
        return None
    raw = bd.import_step(str(step_path)).rotate(bd.Axis.Y, 90.0)
    bb = raw.bounding_box()
    return raw.translate((-(bb.min.X + bb.max.X) / 2.0, -(bb.min.Y + bb.max.Y) / 2.0, -(bb.min.Z + bb.max.Z) / 2.0))


def sts3215_cable_keepout(clear_len: float = PRINT_FIT.servo_rear_plug_clear_mm) -> bd.Shape:
    """
    Servo -X arka yuzeyindeki (X = -33.95 mm) cift 3-pin Molex 5264 soket + kablo kivrima hacmi.
    BRep bosluk kontrolu ve kablo cikis oyuklarinda dogrudan kullanilir.
    """
    return bd.Box(clear_len, 18.0, 22.0).translate((-33.95 - clear_len / 2.0, 0.0, -4.0))


def horn_hole_offsets() -> List[Tuple[float, float, float]]:
    """STS3215 O20 mm horn uzerindeki 4x M2.5 + merkez M3 vida koordinatlari: (x, y, dia)."""
    d = SERVO.horn_bolt_offset_xy_mm
    dh = SERVO.horn_screw_hole_d_mm
    return [
        (0.0, 0.0, SERVO.center_screw_hole_d_mm),
        (d, d, dh),
        (d, -d, dh),
        (-d, d, dh),
        (-d, -d, dh),
    ]


def teardrop_cylinder(radius: float, length: float, axis: str = "Y") -> bd.Shape:
    """
    FDM yatay deliklerde tepe sarkmasini sifirlayan 45 deg damla (teardrop) profili.
    axis='Y': X-Z duzleminde (+Z tepe ucu) kesit alip Y boyunca ekstrude eder.
    axis='X': Y-Z duzleminde (+Z tepe ucu) kesit alip X boyunca ekstrude eder.
    axis='Z': Standart dikey silindir (Z ekseninde sarkma olmaz).
    """
    if axis == "Z":
        return bd.Cylinder(radius, length)

    r = float(radius)
    # 45 deg teget nokta: (-r*sin45, +r*cos45) .. (0, r*sqrt(2)) .. (+r*sin45, +r*cos45)
    s45 = math.sqrt(2.0) / 2.0
    apex = r * math.sqrt(2.0)
    with bd.BuildPart() as p:
        plane = bd.Plane.XZ if axis == "Y" else bd.Plane.YZ
        with bd.BuildSketch(plane):
            bd.Circle(r)
            bd.Polygon((r * s45, r * s45), (0.0, apex), (-r * s45, r * s45), align=None)
        bd.extrude(amount=length / 2.0, both=True)
    return p.part


def build_hex_nut_pocket(across_flats: float = PRINT_FIT.m3_nut_flat_mm, depth: float = PRINT_FIT.m3_nut_depth_mm) -> bd.Shape:
    """DIN 934 M3 somun icin FDM büzülme payli (+0.30 mm) altigen cep (Z = -depth/2..+depth/2)."""
    circum_r = across_flats / math.sqrt(3.0)
    with bd.BuildPart() as p:
        with bd.BuildSketch(bd.Plane.XY):
            bd.RegularPolygon(radius=circum_r, side_count=6)
        bd.extrude(amount=depth / 2.0, both=True)
    return p.part


def build_trapezoid_key(
    width_x: float = 10.0,
    width_y: float = 6.0,
    height_z: float = 3.2,
    taper: float = 1.4,
    clear: float = 0.0,
) -> bd.Shape:
    """
    Z-ekseninde kirilan ince silindir pim yerine genis tabanli 45 deg trapez Poka-Yoke kilidi.
    clear > 0 ise disi yuva oyugu olarak her yonden genisler.
    """
    wx = width_x + 2.0 * clear
    wy = width_y + 2.0 * clear
    hx0, hy0 = wx / 2.0, wy / 2.0
    hx1 = max(1.5, hx0 - taper)
    hy1 = max(1.5, hy0 - taper)
    hz = height_z + clear
    with bd.BuildPart() as p:
        with bd.BuildSketch(bd.Plane.XY):
            bd.Rectangle(wx, wy)
        with bd.BuildSketch(bd.Plane.XY.offset(hz)):
            bd.Rectangle(hx1 * 2.0, hy1 * 2.0)
        bd.loft()
    return p.part


def build_embossed_tag(text: str, font_size: float = 4.5, depth: float = 0.65) -> bd.Shape | None:
    """Parca kodlari / yon oklari icin temiz 3B kabartma veya oyma metin katisi."""
    try:
        with bd.BuildPart() as p:
            with bd.BuildSketch(bd.Plane.XY):
                bd.Text(text, font_size=font_size, align=(bd.Align.CENTER, bd.Align.CENTER))
            bd.extrude(amount=depth)
        return p.part
    except Exception:
        return None


def build_wire_tube(points: Sequence[Tuple[float, float, float]], radius: float = 1.4) -> bd.Shape:
    """Verilen 3B noktalar boyunca renk kodlu kablo demeti borusu olusturur."""
    segs: List[bd.Shape] = []
    for i in range(len(points) - 1):
        p0 = bd.Vector(*points[i])
        p1 = bd.Vector(*points[i + 1])
        vec = p1 - p0
        dist = vec.length
        if dist < 0.2:
            continue
        mid = (p0 + p1) * 0.5
        dvec = vec.normalized()
        z_axis = bd.Vector(0, 0, 1)
        dot = max(-1.0, min(1.0, z_axis.dot(dvec)))
        cyl = bd.Cylinder(radius, dist)
        if abs(1.0 - dot) < 1e-5:
            placed = cyl
        elif abs(1.0 + dot) < 1e-5:
            placed = cyl.rotate(bd.Axis.X, 180.0)
        else:
            rot_ax = z_axis.cross(dvec).normalized()
            ang_deg = math.degrees(math.acos(dot))
            placed = cyl.rotate(bd.Axis((0, 0, 0), tuple(rot_ax)), ang_deg)
        segs.append(placed.translate(tuple(mid)))
        segs.append(bd.Sphere(radius).translate(points[i]))
    if points:
        segs.append(bd.Sphere(radius).translate(points[-1]))
    return bd.Compound(segs)


@lru_cache(maxsize=1)
def load_waveshare_bus_adapter() -> bd.Shape | None:
    """Resmi Waveshare Bus Servo Adapter (A) STEP modelini yukler; PCB altini Z=0'a ve +90 deg dondurup ortalar (3D boolean yok!)."""
    step_path = ASSETS_DIR / "electronics" / "waveshare_raw" / "Bus Servo Adapter (A).step"
    if not step_path.exists():
        return None
    raw = bd.import_step(str(step_path))
    bb = raw.bounding_box()
    cx = (bb.min.X + bb.max.X) / 2.0
    cy = (bb.min.Y + bb.max.Y) / 2.0
    pcb_bottom_z = -1.6
    # Alt pin uzantilarini atlamak yerine sadece PCB ve ust bilesen katilarini sec (hizli!)
    kept = [s for s in raw.solids() if s.bounding_box().max.Z > -1.55]
    clean = bd.Compound(kept) if kept else raw
    return clean.translate((-cx, -cy, -pcb_bottom_z)).rotate(bd.Axis.Z, 90.0)


def _esp32_s3_pin_xyz(board_x: float, board_y: float, pcb_z: float, side: int, pin_idx: int) -> Tuple[float, float, float]:
    """
    ESP32-S3-DevKitC-1 N16R8 2x22 header pin (2.54 mm adim) gercek koordinatini dondurur.
    side = -1 -> sol header sırası (Y = board_y - 11.43), side = +1 -> sag header sirasi (Y = board_y + 11.43).
    pin_idx: 0 (en -X USB ucu) .. 21 (en +X RF anten ucu).
    """
    px = board_x - 26.67 + pin_idx * 2.54
    py = board_y + side * 11.43
    pz = pcb_z + 1.6 + 4.8
    return (px, py, pz)


def _build_detailed_esp32_s3(board_x: float, board_y: float, pcb_bottom_z: float) -> Tuple[bd.Shape, List[Tuple[str, bd.Shape, str, str]]]:
    """Gercek Espressif ESP32-S3-DevKitC-1 N16R8 (69 x 25.4 mm PCB, WROOM-1 RF kalkani, 2x USB-C, 2x22 altin pin)."""
    vis: List[Tuple[str, bd.Shape, str, str]] = []
    pcb = bd.Box(69.0, 25.4, 1.6).translate((board_x, board_y, pcb_bottom_z + 0.8))
    vis.append(("elec_esp_pcb", pcb, "pcb_black", "pcb"))

    # ESP32-S3-WROOM-1 alüminyum RF kalkani (+X on ucu) + PCB anten uzantisi
    shield = bd.Box(18.0, 18.0, 3.2).translate((board_x + 19.0, board_y, pcb_bottom_z + 1.6 + 1.6))
    vis.append(("elec_esp_rf_shield", shield, "metal_alu", "pcb"))

    # 2x USB-C portu (-X arka ucu, USB + UART)
    usb_uart = bd.Box(7.5, 9.0, 3.2).translate((board_x - 32.0, board_y - 6.0, pcb_bottom_z + 1.6 + 1.6))
    usb_otg = bd.Box(7.5, 9.0, 3.2).translate((board_x - 32.0, board_y + 6.0, pcb_bottom_z + 1.6 + 1.6))
    vis.append(("elec_esp_usbc", bd.Compound([usb_uart, usb_otg]), "chrome", "pcb"))

    # CP2102N USB-UART koprusu + AMS1117 3.3V regulator + BOOT/RST butonlar + WS2812 LED
    cp2102 = bd.Box(5.0, 5.0, 1.2).translate((board_x - 16.0, board_y, pcb_bottom_z + 2.2))
    ldo = bd.Box(6.5, 4.0, 1.8).translate((board_x - 5.0, board_y - 3.5, pcb_bottom_z + 2.5))
    btn_boot = bd.Box(3.5, 2.8, 1.6).translate((board_x - 24.0, board_y + 5.5, pcb_bottom_z + 2.4))
    btn_rst = bd.Box(3.5, 2.8, 1.6).translate((board_x - 24.0, board_y - 5.5, pcb_bottom_z + 2.4))
    rgb_led = bd.Box(2.2, 2.2, 0.9).translate((board_x + 4.0, board_y + 4.5, pcb_bottom_z + 2.05))
    vis.append(("elec_esp_ics", bd.Compound([cp2102, ldo, btn_boot, btn_rst]), "servo_dark", "pcb"))
    vis.append(("elec_esp_rgb", rgb_led, "cyan", "pcb"))

    # 2x22 altin 2.54 mm pin header'lar + siyah plastik taraklar
    shroud_l = bd.Box(55.88, 2.54, 2.5).translate((board_x, board_y - 11.43, pcb_bottom_z + 1.6 + 1.25))
    shroud_r = bd.Box(55.88, 2.54, 2.5).translate((board_x, board_y + 11.43, pcb_bottom_z + 1.6 + 1.25))
    vis.append(("elec_esp_header_bar", bd.Compound([shroud_l, shroud_r]), "tpu", "pcb"))

    pins = []
    for side in (-1, 1):
        for i in range(22):
            px, py, _ = _esp32_s3_pin_xyz(board_x, board_y, pcb_bottom_z, side, i)
            pins.append(bd.Box(0.64, 0.64, 6.2).translate((px, py, pcb_bottom_z + 1.6 + 3.1)))
    vis.append(("elec_esp_pins", bd.Compound(pins), "gold", "pcb"))

    envelope = bd.Box(69.0, 25.4, 9.0).translate((board_x, board_y, pcb_bottom_z + 4.5))
    return envelope, vis


def _build_detailed_lipo_3s(lx: float, ly: float, lz: float, bay_floor_z: float) -> Tuple[bd.Shape, List[Tuple[str, bd.Shape, str, str]]]:
    """3 katmanli 3S 1500mAh LiPo pil paketi + sari XT60 guc fisi + beyaz 4-pin JST-XH balans soketi."""
    vis: List[Tuple[str, bd.Shape, str, str]] = []
    lipo_z_center = bay_floor_z + lz / 2.0
    cell_h = (lz - 2.0) / 3.0
    cells = []
    for c_idx in range(3):
        cz = bay_floor_z + 1.0 + cell_h * (c_idx + 0.5)
        cells.append(bd.Box(lx - 2.0, ly - 1.2, cell_h - 0.6).translate((0.0, 0.0, cz)))
    pouch = bd.Compound(cells)
    sleeve = bd.Box(lx - 4.0, ly, lz - 0.8).translate((0.0, 0.0, lipo_z_center))
    cap_front = bd.Box(4.0, ly - 0.5, lz - 1.0).translate((lx / 2.0 - 2.0, 0.0, lipo_z_center))
    cap_back = bd.Box(4.0, ly - 0.5, lz - 1.0).translate((-lx / 2.0 + 2.0, 0.0, lipo_z_center))
    vis.append(("elec_lipo_body", bd.Compound([pouch, sleeve]), "lipo_blue", "lipo"))
    vis.append(("elec_lipo_caps", bd.Compound([cap_front, cap_back]), "tpu", "lipo"))

    # XT60 sari govde + altin pinler (-X kuyruk sol)
    xt60_body = bd.Box(11.5, 15.6, 8.0).translate((-lx / 2.0 - 5.5, +8.5, bay_floor_z + 8.5))
    xt60_pins = bd.Compound([
        bd.Cylinder(1.8, 7.0, rotation=(0, 90, 0)).translate((-lx / 2.0 - 10.5, +5.0, bay_floor_z + 8.5)),
        bd.Cylinder(1.8, 7.0, rotation=(0, 90, 0)).translate((-lx / 2.0 - 10.5, +12.0, bay_floor_z + 8.5)),
    ])
    # JST-XH beyaz 4-pin balans konnektoru (-X kuyruk sag)
    jst_xh = bd.Box(8.0, 12.2, 6.2).translate((-lx / 2.0 - 4.2, -9.5, bay_floor_z + 7.5))
    vis.append(("elec_lipo_xt60", xt60_body, "xt60_yellow", "lipo"))
    vis.append(("elec_lipo_xt60_pins", xt60_pins, "gold", "lipo"))
    vis.append(("elec_lipo_jst", jst_xh, "jst_white", "lipo"))

    # BRep carpismalari icin guvenli birlesik zarf
    lipo_env = bd.Box(lx, ly, lz).translate((0.0, 0.0, lipo_z_center))
    xt60_keepout = bd.Box(12.0, 22.0, 14.0).translate((-lx / 2.0 - 6.0, 0.0, bay_floor_z + 9.0))
    return bd.Compound([lipo_env, xt60_keepout]), vis


def _build_detailed_vl53l8cx(
    name_prefix: str,
    pos: Tuple[float, float, float],
    rot_xyz: Tuple[float, float, float],
    lift_group: str,
    pre_rot_z: float = 0.0,
    optic_mat: str = "cyan",
) -> Tuple[bd.Shape, List[Tuple[str, bd.Shape, str, str]]]:
    """ST VL53L8CX 8x8 ToF PCB (12.4x15.2mm) + cift VCSEL/SPAD optik pencere + SMD + 4-pin 2.54mm header."""
    def xf(sh: bd.Shape) -> bd.Shape:
        if abs(pre_rot_z) > 1e-6:
            sh = sh.rotate(bd.Axis.Z, pre_rot_z)
        return (
            sh.rotate(bd.Axis.X, rot_xyz[0])
            .rotate(bd.Axis.Y, rot_xyz[1])
            .rotate(bd.Axis.Z, rot_xyz[2])
            .translate(pos)
        )

    pcb_raw = bd.Box(12.4, 15.2, 1.6)
    mnt_holes = bd.Compound([
        bd.Cylinder(1.05, 3.0).translate((+3.8, sy * 5.4, 0.0)) for sy in (-1.0, 1.0)
    ])
    pcb = xf((pcb_raw - mnt_holes).clean())
    ic_pkg = xf(bd.Box(6.4, 3.0, 1.56).translate((0.0, 0.0, 1.58)))
    # Gercek VL53L8CX cift optik pencere (VCSEL + SPAD) + 2x 0603 SMD kapasitor
    optic_lens = xf(bd.Compound([
        bd.Box(1.8, 1.6, 0.35).translate((+1.5, 0.0, 2.42)),
        bd.Box(2.4, 1.8, 0.35).translate((-1.3, 0.0, 2.42)),
    ]))
    smd_caps = [
        xf(bd.Box(1.6, 0.8, 0.6).translate((+4.2, sy * 2.2, 1.1))) for sy in (-1.0, 1.0)
    ]
    hdr_shroud = xf(bd.Box(2.5, 10.2, 1.6).translate((-4.2, 0.0, -1.6)))
    hdr_pins = xf(bd.Compound([
        bd.Box(0.64, 0.64, 3.2).translate((-4.2, (i - 1.5) * 2.54, -2.0)) for i in range(4)
    ]))
    hdr = bd.Compound([hdr_shroud, hdr_pins])
    vis = [
        (f"elec_{name_prefix}_pcb", pcb, "pcb_green", lift_group),
        (f"elec_{name_prefix}_ic", bd.Compound([ic_pkg, hdr_shroud, *smd_caps]), "tpu", lift_group),
        (f"elec_{name_prefix}_pins", hdr_pins, "gold", lift_group),
        (f"elec_{name_prefix}_optic", optic_lens, optic_mat, lift_group),
    ]
    return bd.Compound([pcb, ic_pkg, optic_lens, hdr]), vis


def build_electronics_proxies(cfg: HexapodCadConfig) -> Dict[str, bd.Shape]:
    """
    Insa edilecek gercek donanimlarin datasheet-dogrulamali BRep montajlarini ve pin-uyumlu
    cok-materyalli gorsel katmanlarini (`visual_layers`) uretir:
    - 3S 1500mAh LiPo (3 hucre + XT60 + JST-XH)
    - ESP32-S3-DevKitC-1 N16R8 (WROOM-1 RF kalkan + 2x USB-C + 2x22 altin pin header)
    - Waveshare Bus Servo Adapter (A) (resmi STEP modeli veya detayli BRep)
    - UBEC 5V 3A, TCA9548A, GY-521 MPU6050
    - 6x ST VL53L8CX (on 2x, yan 2x, arka 1x, UST KAPAK 1x) + MLX90640 + OV2640
    """
    items: Dict[str, bd.Shape] = {}
    visuals: List[Tuple[str, bd.Shape, str, str]] = []
    is_pi5 = cfg.preset == "pi5"

    # 1. Alt katman: 3S LiPo + XT60 + JST-XH
    lx, ly, lz = cfg.lipo_size_mm
    bay_floor_z = -(cfg.wing_body_height_mm / 2.0 - cfg.deck_plate_mm)  # -18.0 mm
    lipo_shape, lipo_vis = _build_detailed_lipo_3s(lx, ly, lz, bay_floor_z)
    items["lipo_3s"] = lipo_shape
    visuals.extend(lipo_vis)

    # 2. Yalitilmis orta kizak (03_BRAIN_SLED) uzerinde Ana Kontrolcu & Alt Moduller
    bx, by, bz = cfg.brain_board_size_mm
    sled_bottom_z = bay_floor_z + lz + 1.5      # +8.5 mm
    sled_top_z = sled_bottom_z + 2.4            # +10.9 mm
    pcb_bottom_z = sled_top_z + 2.5             # +13.4 mm

    if is_pi5:
        board_x = -35.0
        items["brain_pcb"] = bd.Box(bx, by, 1.8).translate((board_x, 0.0, pcb_bottom_z + 0.9))
        cooler_h = 13.7
        items["pi5_cooler"] = bd.Box(63.5, 42.5, cooler_h).translate((board_x, 0.0, pcb_bottom_z + 1.8 + cooler_h / 2.0))
        items["ubec_5v"] = bd.Box(26.0, 21.0, 8.0).translate((24.5, -24.0, pcb_bottom_z + 4.0))
        items["imu_mpu6050"] = bd.Box(21.0, 16.0, 4.0).translate((22.0, 0.0, pcb_bottom_z + 2.0))
        items["tca9548a_mux"] = bd.Box(31.0, 18.0, 4.0).translate((27.0, 23.0, pcb_bottom_z + 2.0))
        items["waveshare_bus_adapter"] = bd.Box(33.0, 42.0, 10.0).translate((62.0, 0.0, pcb_bottom_z + 5.0))
    else:
        # Gercek ESP32-S3-DevKitC-1 N16R8 (-43.5..+25.5 X -> arka (-45, +-21.5) kizak vidalarindan ve on rafdan temiz!)
        board_x = -9.0
        board_y = -10.5
        esp_env, esp_vis = _build_detailed_esp32_s3(board_x, board_y, pcb_bottom_z)
        items["brain_pcb"] = esp_env
        esp_step = load_esp32_s3_step()
        if esp_step is not None:
            visuals.append(("elec_brain_step", esp_step.translate((board_x, board_y, pcb_bottom_z - 2.0)), "pcb_black", "pcb"))
        else:
            visuals.extend(esp_vis)

        # Arka panel USB-C soketinden (Y=0.0 ortali) ESP32-S3 USB-UART portuna giden dahili USB-C uzatma kablosu ve fis basligi
        tail_x = -cfg.chassis_total_length_mm / 2.0
        usbc_rear_housing = bd.Box(5.5, 10.6, 5.2).translate((tail_x + 9.2, 0.0, -6.5))
        usbc_esp_plug = bd.Box(5.2, 9.6, 4.2).translate((board_x - 36.8, board_y - 6.0, pcb_bottom_z + 3.2))
        usbc_cable_pts = [
            (tail_x + 11.8, 0.0, -6.5),
            (-54.0, -4.0, -6.5),
            (-46.5, -8.5, +4.0),
            (-46.5, -11.5, +13.5),
            (-46.5, -15.5, +16.6),
            (board_x - 38.5, board_y - 6.0, pcb_bottom_z + 3.2),
        ]
        usbc_cable = build_wire_tube(usbc_cable_pts, radius=1.35)
        visuals.append(("elec_usbc_extension", bd.Compound([usbc_rear_housing, usbc_esp_plug, usbc_cable]), "tpu", "pcb"))

        # UBEC 5V 3A (26.0x20.0mm: ferrit bobin + aliminyum kondansator + SOIC-8 buck IC + Schottky diyot + 3-pin header)
        ux, uy = -28.0, +16.5
        ubec_raw = bd.Box(26.0, 20.0, 1.6).translate((ux, uy, pcb_bottom_z + 0.8))
        ubec_holes = bd.Compound([bd.Cylinder(1.05, 3.0).translate((ux + sx * 10.8, uy + sy * 7.8, pcb_bottom_z + 0.8)) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)])
        ubec_pcb = (ubec_raw - ubec_holes).clean()
        ubec_coil = bd.Box(8.5, 8.5, 4.8).translate((ux - 3.0, uy, pcb_bottom_z + 4.0))
        ubec_cap = bd.Cylinder(3.2, 5.2).translate((ux + 8.0, uy - 3.5, pcb_bottom_z + 4.2))
        ubec_ic = bd.Box(4.9, 3.9, 1.4).translate((ux + 2.8, uy + 4.2, pcb_bottom_z + 2.3))
        ubec_diode = bd.Box(4.2, 2.6, 2.0).translate((ux - 3.0, uy - 6.2, pcb_bottom_z + 2.6))
        ubec_smds = [bd.Box(1.8, 1.0, 0.8).translate((ux + ox, uy + oy, pcb_bottom_z + 2.0)) for ox, oy in [(+3.0, -4.0), (+5.5, -4.0), (+3.0, +0.5)]]
        ubec_hdr_shroud = bd.Box(2.5, 8.0, 1.8).translate((ux + 11.0, uy, pcb_bottom_z + 2.4))
        ubec_pins = bd.Compound([
            bd.Box(0.64, 0.64, 4.4).translate((ux + 11.0, uy + (i - 1) * 2.54, pcb_bottom_z + 2.6)) for i in range(3)
        ] + [
            (bd.Cylinder(1.7, 0.2) - bd.Cylinder(1.05, 0.6)).translate((ux + sx * 10.8, uy + sy * 7.8, pcb_bottom_z + 1.65)) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)
        ])
        items["ubec_5v"] = bd.Compound([ubec_pcb, ubec_coil, ubec_cap])
        visuals.extend([
            ("elec_ubec_pcb", ubec_pcb, "pcb_red", "pcb"),
            ("elec_ubec_parts", bd.Compound([ubec_coil, ubec_ic, ubec_diode, ubec_hdr_shroud, *ubec_smds]), "tpu", "pcb"),
            ("elec_ubec_cap", ubec_cap, "chrome", "pcb"),
            ("elec_ubec_pins", ubec_pins, "gold", "pcb"),
        ])

        # MPU6050 GY-521 (20.8x15.6mm mavi PCB: 2x M3 montaj deligi + QFN-24 IC + LDO + SMD + 8-pin 2.54mm header)
        ix, iy = -2.0, +15.5
        imu_raw = bd.Box(20.8, 15.6, 1.6).translate((ix, iy, pcb_bottom_z + 0.8))
        imu_holes = bd.Compound([bd.Cylinder(1.55, 3.0).translate((ix + 7.4, iy + sy * 5.0, pcb_bottom_z + 0.8)) for sy in (-1.0, 1.0)])
        imu_pcb = (imu_raw - imu_holes).clean()
        imu_ic = bd.Box(4.0, 4.0, 0.9).translate((ix + 0.5, iy, pcb_bottom_z + 2.05))
        imu_ldo = bd.Box(2.9, 1.6, 1.0).translate((ix - 3.6, iy + 3.8, pcb_bottom_z + 2.1))
        imu_smds = [bd.Box(1.6, 0.8, 0.6).translate((ix + ox, iy + oy, pcb_bottom_z + 1.9)) for ox, oy in [(-3.6, -2.5), (-3.6, -4.2), (+4.2, 0.0)]]
        imu_hdr_shroud = bd.Box(2.5, 14.0, 1.8).translate((ix - 8.2, iy, pcb_bottom_z + 2.4))
        imu_pins = bd.Compound([
            bd.Box(0.64, 0.64, 4.2).translate((ix - 8.2, iy + (i - 3.5) * 1.8, pcb_bottom_z + 2.6)) for i in range(8)
        ] + [
            (bd.Cylinder(2.3, 0.2) - bd.Cylinder(1.55, 0.6)).translate((ix + 7.4, iy + sy * 5.0, pcb_bottom_z + 1.65)) for sy in (-1.0, 1.0)
        ])
        items["imu_mpu6050"] = bd.Compound([imu_pcb, imu_ic])
        visuals.extend([
            ("elec_imu_pcb", imu_pcb, "lipo_blue", "pcb"),
            ("elec_imu_ic", bd.Compound([imu_ic, imu_ldo, imu_hdr_shroud, *imu_smds]), "tpu", "pcb"),
            ("elec_imu_pins", imu_pins, "gold", "pcb"),
        ])

        # TCA9548A 8-kanalli I2C Mux (30.6x17.6x1.6mm gercek breakout + TSSOP-24 + 24 bacak + 2x12 pin header)
        mux_cx, mux_cy = 26.5, +15.0
        mux_board = bd.Box(30.6, 17.6, 1.6).translate((mux_cx, mux_cy, pcb_bottom_z + 0.8))
        mux_holes = bd.Compound([
            bd.Cylinder(1.35, 3.0).translate((mux_cx + sx * 12.8, mux_cy, pcb_bottom_z + 0.8))
            for sx in (-1.0, 1.0)
        ])
        mux_pcb = (mux_board - mux_holes).clean()
        mux_ic = bd.Box(7.8, 4.4, 1.1).translate((mux_cx, mux_cy, pcb_bottom_z + 2.15))
        mux_ic_leads = [
            bd.Box(0.32, 0.9, 0.35).translate((mux_cx + (i - 5.5) * 0.65, mux_cy + sy * 2.55, pcb_bottom_z + 1.75))
            for sy in (-1.0, 1.0)
            for i in range(12)
        ]
        mux_smds = [
            bd.Box(1.6, 0.8, 0.6).translate((mux_cx + ox, mux_cy + oy, pcb_bottom_z + 1.9))
            for ox, oy in [(-6.2, -1.2), (-6.2, +1.2), (+6.2, 0.0)]
        ]
        mux_hdr_shrouds = bd.Compound([
            bd.Box(26.0, 2.5, 1.8).translate((mux_cx, mux_cy + sy * 7.2, pcb_bottom_z + 2.4))
            for sy in (-1.0, 1.0)
        ])
        mux_hdr_pins = [
            bd.Box(0.64, 0.64, 4.2).translate((mux_cx + (i - 4.5) * 2.54, mux_cy + sy * 7.2, pcb_bottom_z + 2.6))
            for sy in (-1.0, 1.0)
            for i in range(10)
        ]
        mux_ring_pads = [
            (bd.Cylinder(2.1, 0.2) - bd.Cylinder(1.35, 0.6)).translate((mux_cx + sx * 12.8, mux_cy, pcb_bottom_z + 1.65))
            for sx in (-1.0, 1.0)
        ]
        items["tca9548a_mux"] = bd.Compound([mux_pcb, mux_ic])
        visuals.extend([
            ("elec_mux_pcb", mux_pcb, "pcb_purple", "pcb"),
            ("elec_mux_ic", bd.Compound([mux_ic, *mux_smds, mux_hdr_shrouds]), "tpu", "pcb"),
            ("elec_mux_pins", bd.Compound([*mux_ic_leads, *mux_hdr_pins, *mux_ring_pads]), "gold", "pcb"),
        ])

        # Waveshare Bus Servo Adapter (A): Resmi indirilen STEP modeli gorsel katmana konur;
        # BRep distance_to carpisma kontrolu icin hizli zarf kutusu korunur.
        shelf_pcb_z = 22.7
        ws_env = bd.Box(33.8, 42.0, 12.6).translate((45.0, 0.0, shelf_pcb_z + 6.3))
        items["waveshare_bus_adapter"] = ws_env
        ws_step = load_waveshare_bus_adapter()
        if ws_step is not None:
            ws_placed = ws_step.translate((43.0, 0.0, shelf_pcb_z))
            visuals.append(("elec_bus_adapter_step", ws_placed, "pcb_black", "shelf"))
        else:
            ws_pcb = bd.Box(33.0, 42.0, 1.6).translate((43.0, 0.0, shelf_pcb_z + 0.8))
            ws_sock = bd.Compound([
                bd.Box(8.0, 11.0, 6.0).translate((43.0, sy, shelf_pcb_z + 4.6)) for sy in (-11.0, +11.0)
            ])
            visuals.extend([
                ("elec_bus_pcb", ws_pcb, "pcb_black", "shelf"),
                ("elec_bus_sockets", ws_sock, "jst_white", "shelf"),
            ])

    # 3. On Sensör Kartusu (02_VISOR_POD) + Yan/Arka/UST KAPAK VL53L8CX ToF Modulleri
    nose_x = cfg.chassis_total_length_mm / 2.0
    tail_x = -cfg.chassis_total_length_mm / 2.0
    canopy_outer_z = cfg.wing_body_height_mm / 2.0 + cfg.canopy_dome_extra_z_mm
    tot_w = (cfg.yaw_mid_y_mm + cfg.wing_outer_y_margin_mm) * 2.0
    spine_outer_w = cfg.bay_width_mm + 2.0 * cfg.wall_mm
    dome_w = max(spine_outer_w + 22.0, min(86.0, tot_w - 22.0)) if not is_pi5 else max(spine_outer_w + 22.0, tot_w - 22.0)

    # F1 Merkez RGB kamera (OV2640 Z=+1.0) + Ust Kapak On Alninda MLX90640 Termal Kamera (X=+66.3, Z=+28.5)
    cam_pcb = bd.Box(1.6, 14.8, 13.6).translate((nose_x - 3.6, 0.0, +1.0))
    cam_fpc = bd.Box(0.4, 8.2, 12.0).translate((nose_x - 4.5, 0.0, -3.5))
    cam_housing = bd.Box(4.2, 8.6, 8.6).translate((nose_x - 0.8, 0.0, +1.0))
    cam_barrel = bd.Cylinder(4.0, 5.2, rotation=(0, 90, 0)).translate((nose_x + 2.6, 0.0, +1.0))
    cam_glass = bd.Cylinder(3.1, 0.6, rotation=(0, 90, 0)).translate((nose_x + 5.2, 0.0, +1.0))
    items["cam_ov2640" if not is_pi5 else "cam_rgb_wide"] = bd.Compound([cam_pcb, cam_housing, cam_barrel])
    visuals.extend([
        ("elec_cam_ov2640_pcb", cam_pcb, "pcb_green", "visor"),
        ("elec_cam_ov2640_fpc", cam_fpc, "gold", "visor"),
        ("elec_cam_ov2640_body", bd.Compound([cam_housing, cam_barrel]), "tpu", "visor"),
        ("elec_cam_ov2640_lens", cam_glass, "smoked_glass", "visor"),
    ])
    dome_len_c = min(cfg.chassis_total_length_mm - 18.0, cfg.bay_length_mm + 44.0)
    mlx_bx = dome_len_c / 2.0 - 1.5
    mlx_pcb = bd.Box(5.0, 16.8, 12.8).translate((mlx_bx - 3.2, 0.0, +28.5))
    mlx_lens = bd.Cylinder(3.8, 5.0, rotation=(0, 90, 0)).translate((mlx_bx + 1.5, 0.0, +28.5))
    items["cam_mlx90640"] = bd.Compound([mlx_pcb, mlx_lens])
    mlx_step = load_mlx90640_step()
    if mlx_step is not None:
        visuals.append(("elec_cam_mlx90640_step", mlx_step.translate((mlx_bx - 1.5, 0.0, +28.5)), "pcb_black", "lid"))
    else:
        visuals.extend([
            ("elec_cam_mlx90640_pcb", mlx_pcb, "pcb_purple", "lid"),
            ("elec_cam_mlx90640_lens", mlx_lens, "chrome", "lid"),
        ])

    # 2x On VL53L8CX ToF (-15 deg asagi bakis -> 105 deg Y pitch + +-10 deg disari toe, arka cepten montaj)
    tof_y = 19.2 if not is_pi5 else 23.2
    for side in (-1.0, 1.0):
        name = f"tof_front_{'l' if side > 0 else 'r'}"
        env, vis = _build_detailed_vl53l8cx(
            name,
            (nose_x - 1.0, side * tof_y, +0.5),
            (0.0, 105.0, side * 10.0),
            "visor",
            pre_rot_z=90.0,
            optic_mat="tpu",
        )
        items[name] = env
        visuals.extend(vis)

    # 2x Yan-Ust VL53L8CX ToF (X=+28mm, dome yan duvarlari) + Arka VL53L8CX ToF (Z=+8.5mm) + UST KAPAK Tavan VL53L8CX ToF
    if not is_pi5:
        for side in (-1.0, 1.0):
            sname = f"tof_side_{'l' if side > 0 else 'r'}"
            senv, svis = _build_detailed_vl53l8cx(
                sname,
                (28.0, side * (dome_w / 2.0 - 0.2), 16.0 + 7.2),
                (-side * 90.0, 0.0, 0.0),
                "lid",
                pre_rot_z=90.0,
                optic_mat="tpu",
            )
            items[sname] = senv
            visuals.extend(svis)
        _, tvis = _build_detailed_vl53l8cx("tof_top_ceil", (36.0, 0.0, canopy_outer_z - 2.6), (0.0, 0.0, 0.0), "lid", optic_mat="tpu")
        visuals.extend(tvis)

    items["_visual_layers"] = visuals  # type: ignore[assignment]
    return items


def build_wiring_harness_tubes(cfg: HexapodCadConfig) -> Dict[str, bd.Shape]:
    """
    Renk kodlu, duvar delmeyen, ESP32-S3 gercek GPIO pinlerine bagli kablo demetleri:
    - blue  : CH1-L (Waveshare Bus Adapter -> Sol CH1-L kanali -> L1, L2, L3 Yaw arka soketleri)
    - gold  : CH2-R (Waveshare Bus Adapter -> Sag CH2-R kanali -> R1, R2, R3 Yaw arka soketleri)
    - red   : 12V / 5V Guc (LiPo XT60 + -> KCD1 -> UBEC 5V -> ESP32-S3 5V pini & Bus Adapter 12V)
    - black : GND Referansi (LiPo XT60 - -> UBEC GND -> ESP32-S3 GND pini)
    - green : I2C0 (ESP32-S3 GPIO8/GPIO9 -> TCA9548A -> On/Yan/Arka/UST KAPAK ToF + MLX90640 + IMU)
    - uart  : UART1 (ESP32-S3 GPIO17/GPIO18 -> Waveshare Bus Servo Adapter A)
    """
    nose_x = cfg.chassis_total_length_mm / 2.0
    tail_x_sw = -cfg.chassis_total_length_mm / 2.0 + 6.0
    raceway_y = cfg.bay_width_mm / 2.0 + 4.2
    mid_y = cfg.yaw_mid_y_mm
    canopy_outer_z = cfg.wing_body_height_mm / 2.0 + cfg.canopy_dome_extra_z_mm

    lx, ly, lz = cfg.lipo_size_mm
    bay_floor_z = -(cfg.wing_body_height_mm / 2.0 - cfg.deck_plate_mm)
    pcb_bottom_z = bay_floor_z + lz + 1.5 + 2.4 + 2.5  # +13.4 mm
    board_x, board_y = (-13.0, -10.5) if cfg.preset != "pi5" else (-35.0, 0.0)

    # ESP32-S3-DevKitC-1 N16R8 gercek guvenli GPIO pin koordinatlari (Octal PSRAM 33-37 kullanilmaz!)
    pin_5v = _esp32_s3_pin_xyz(board_x, board_y, pcb_bottom_z, +1, 2)
    pin_gnd = _esp32_s3_pin_xyz(board_x, board_y, pcb_bottom_z, +1, 3)
    pin_sda = _esp32_s3_pin_xyz(board_x, board_y, pcb_bottom_z, +1, 8)   # GPIO8 I2C0 SDA
    pin_scl = _esp32_s3_pin_xyz(board_x, board_y, pcb_bottom_z, +1, 9)   # GPIO9 I2C0 SCL
    pin_tx1 = _esp32_s3_pin_xyz(board_x, board_y, pcb_bottom_z, +1, 14)  # GPIO17 UART1 TX
    pin_rx1 = _esp32_s3_pin_xyz(board_x, board_y, pcb_bottom_z, +1, 15)  # GPIO18 UART1 RX

    blue_tubes: List[bd.Shape] = []
    gold_tubes: List[bd.Shape] = []

    # 1. CH1-L (Sol) ve CH2-R (Sag) Servo Bus Hatlari (ic koridordan Y=+-18..+-20.5 -> kapak altindan ASLA tasmaz!)
    for side in (+1.0, -1.0):
        target = blue_tubes if side > 0 else gold_tubes
        ry_inner = side * 20.5
        trunk_pts = [
            (43.0, side * 18.0, 22.0),
            (34.0, side * 19.0, 18.5),
            (22.0, ry_inner, 16.8),
            (-26.0, ry_inner, 16.8),
            (-42.0, side * 25.0, 17.0),
            (-50.0, side * 29.0, 17.0),
        ]
        target.append(build_wire_tube(trunk_pts, radius=1.10))
        mid_branch = [(-12.0, ry_inner, 18.0), (-22.0, side * (mid_y - 7.0), 18.0)]
        target.append(build_wire_tube(mid_branch, radius=0.95))

    # 2. Kirmizi 12V / 5V Guc Hatti -> 03_BRAIN_SLED arka penceresinden (X=-45.5, Y=+10.2) standoff disindan 0mm temasla yukselir
    power_xt60_ubec = [
        (-lx / 2.0 - 5.5, +10.2, bay_floor_z + 10.5),
        (-45.5, +10.2, +4.5),
        (-45.5, +10.2, +13.4),
        (-40.0, +16.5, +15.8),
        (-34.0, +18.5, +15.8),
    ]
    power_ubec_esp5v = [
        (-23.0, +15.5, pcb_bottom_z + 2.8),
        (-23.0, +9.0, pcb_bottom_z + 5.2),
        (pin_5v[0], pin_5v[1] + 2.5, pin_5v[2]),
        pin_5v,
    ]
    power_ubec_bus12v = [
        (-34.0, +18.5, +15.8),
        (-10.0, +22.8, +18.0),
        (+21.5, +22.8, +24.8),
        (+39.0, +22.8, +24.8),
    ]

    # Siyah GND hatti -> X=-45.5, Y=+7.0 sled arka penceresinden 0mm temasla yukselir
    gnd_wire = [
        (-lx / 2.0 - 5.5, +7.0, bay_floor_z + 10.5),
        (-45.5, +7.0, +4.5),
        (-45.5, +7.0, +13.2),
        (-39.0, +18.5, +14.0),
        (-23.0, +18.5, pcb_bottom_z + 2.8),
        (-23.0, +7.0, pcb_bottom_z + 5.0),
        (pin_gnd[0], pin_gnd[1] + 2.5, pin_gnd[2]),
        pin_gnd,
    ]

    # 3. Yesil I2C0 (ESP32-S3 GPIO8/9 -> TCA9548A -> On Vizor 03B rafi altindan + Tavan ToF 03B arkasindan!)
    i2c_esp_to_mux = [
        pin_sda,
        (pin_sda[0], +7.5, pcb_bottom_z + 4.5),
        (+18.0, +8.0, pcb_bottom_z + 4.5),
        (+21.5, +9.0, pcb_bottom_z + 3.2),
    ]
    scl_esp_to_mux = [
        pin_scl,
        (pin_scl[0], +6.2, pcb_bottom_z + 4.5),
        (+21.0, +6.5, pcb_bottom_z + 4.5),
        (+24.5, +9.0, pcb_bottom_z + 3.2),
    ]
    # On vizor I2C cifti: 03B_BUS_SHELF (Z=20.1mm) ve bacaklar ICINDEN Z=14.2mm koridorundan temiz gecer
    i2c_visor_l = [
        (nose_x - 14.0, +4.0, +1.0),
        (nose_x - 30.0, +4.5, +11.5),
        (+42.0, +5.5, +14.5),
        (+23.0, +12.5, pcb_bottom_z + 2.4),
    ]
    i2c_visor_r = [
        (nose_x - 14.0, -4.0, +1.0),
        (nose_x - 30.0, -4.5, +11.5),
        (+42.0, -4.5, +14.5),
        (+23.0, +10.5, pcb_bottom_z + 2.4),
    ]
    # Tavan ToF I2C: Waveshare/03B onunden DEGIL arka kenarindan (X=20mm) yukselip kapak oluguna girer!
    dome_w_c = max(cfg.bay_width_mm + 2.0 * cfg.wall_mm + 22.0, min(88.0, ((mid_y + cfg.wing_outer_y_margin_mm) * 2.0) - 22.0)) if cfg.preset != "pi5" else max(cfg.bay_width_mm + 2.0 * cfg.wall_mm + 22.0, ((mid_y + cfg.wing_outer_y_margin_mm) * 2.0) - 22.0)
    i2c_top_ceil = [
        (+21.0, +15.0, pcb_bottom_z + 2.8),
        (+20.0, +19.5, pcb_bottom_z + 4.5),
        (+20.0, +19.5, canopy_outer_z - 4.4),
        (+28.0, +8.5, canopy_outer_z - 3.8),
        (+35.0, 0.0, canopy_outer_z - 3.4),
    ]
    # Kalan 5 kablo demeti: 2x Yan ToF + Arka ToF + MLX90640 Termal + OV2640 RGB
    i2c_side_tof_l = [
        (+24.0, +19.5, pcb_bottom_z + 3.4),
        (+28.0, +21.5, +26.0),
        (+28.0, +(dome_w_c / 2.0 - 2.0), +26.5),
    ]
    i2c_side_tof_r = [
        (+19.5, +19.0, pcb_bottom_z + 3.4),
        (+19.5, +12.0, +26.8),
        (+19.5, -21.0, +26.8),
        (+28.0, -21.5, +26.5),
        (+28.0, -(dome_w_c / 2.0 - 2.0), +26.5),
    ]
    i2c_rear_tof = [
        (+14.0, +22.5, pcb_bottom_z + 3.2),
        (+14.0, +22.5, +25.5),
        (-34.0, +18.0, +25.5),
        (-47.5, +4.0, +25.0),
        (-47.5, +4.0, +10.5),
        (-66.0, 0.0, +8.5),
        (-76.5, 0.0, +8.5),
    ]
    i2c_thermal_mlx = [
        (+28.0, +14.0, pcb_bottom_z + 3.2),
        (+38.0, +16.0, +24.5),
        (+61.0, +4.0, +28.0),
        (+65.5, 0.0, +28.5),
    ]
    data_rgb_ov2640 = [
        (+18.0, -5.5, +23.8),
        (+22.5, -5.5, +23.6),
        (+22.6, -5.5, +15.0),
        (+52.0, -3.5, +14.8),
        (nose_x - 28.0, 0.0, +8.5),
        (nose_x - 15.0, 0.0, +1.0),
    ]

    # 4. Mor/Turkuaz UART1 (ESP32-S3 GPIO17/18 -> 03B raf arkasindan asip Waveshare UART pinine)
    uart_tx = [
        pin_tx1,
        (pin_tx1[0], +4.0, pcb_bottom_z + 5.0),
        (+21.5, +3.0, +24.8),
        (+27.0, -2.0, +24.8),
    ]
    uart_rx = [
        pin_rx1,
        (pin_rx1[0], +2.5, pcb_bottom_z + 5.0),
        (+21.5, +0.5, +24.8),
        (+27.0, +1.5, +24.8),
    ]

    return {
        "wire_ch1_left": bd.Compound(blue_tubes),
        "wire_ch2_right": bd.Compound(gold_tubes),
        "wire_power": bd.Compound([
            build_wire_tube(power_xt60_ubec, 1.30),
            build_wire_tube(power_ubec_esp5v, 1.00),
            build_wire_tube(power_ubec_bus12v, 1.25),
        ]),
        "wire_gnd": build_wire_tube(gnd_wire, 1.10),
        "wire_i2c": bd.Compound([
            build_wire_tube(i2c_esp_to_mux, 0.80),
            build_wire_tube(scl_esp_to_mux, 0.80),
            build_wire_tube(i2c_visor_l, 0.95),
            build_wire_tube(i2c_visor_r, 0.95),
            build_wire_tube(i2c_top_ceil, 0.80),
            build_wire_tube(i2c_side_tof_l, 0.75),
            build_wire_tube(i2c_side_tof_r, 0.75),
            build_wire_tube(i2c_rear_tof, 0.75),
            build_wire_tube(i2c_thermal_mlx, 0.75),
        ]),
        "wire_uart": bd.Compound([
            build_wire_tube(uart_tx, 0.80),
            build_wire_tube(uart_rx, 0.80),
            build_wire_tube(data_rgb_ov2640, 0.85),
        ]),
    }


def build_standoff_hex(radius_mm: float, length_mm: float) -> bd.Shape:
    """Alti-kose anodized gold/brass ara standoff dikmesi (tam boy length_mm)."""
    with bd.BuildPart() as p:
        with bd.BuildSketch(bd.Plane.XY):
            bd.RegularPolygon(radius=radius_mm, side_count=6)
        bd.extrude(amount=length_mm / 2.0, both=True)
    return p.part


def build_fastener_head(head_r: float = 2.4, head_h: float = 1.6) -> bd.Shape:
    """Gorsel estetik icin imbus/havsa civata basi."""
    c1 = bd.Cylinder(head_r, head_h)
    c2 = bd.Cylinder(head_r * 0.55, head_h + 0.4)
    return bd.Compound([c1, c2])
