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
# Tek kaynak: ESP32-S3-DevKitC-1 N16R8 merkez konumu (build_electronics_proxies & build_wiring_harness_tubes ortak)
ESP32_BOARD_XY: Tuple[float, float] = (-9.0, -10.5)
ESP32_PCB_THICKNESS_MM = 1.02
WAVESHARE_POS_XYZ: Tuple[float, float, float] = (43.0, 0.0, 22.7)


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
    """YD-ESP32-S3 / ESP32-S3-DevKitC-1 resmi STEP modelini duz yuzey yukari, USB-C -X (arka) bakacak sekilde merkezler (PCB alt Z=0)."""
    layers = load_esp32_s3_layers()
    if not layers:
        return None
    return bd.Compound([sh for _, sh, _ in layers])


@lru_cache(maxsize=1)
def load_esp32_s3_layers() -> Tuple[Tuple[str, bd.Shape, str], ...]:
    """
    Resmi ESP32_S3_DevKit.step (408 kati) modelini cok-materyalli olarak siniflandirir:
    - Orijinal dosya X:-90'da bas asagi & USB +X idi; X:+90 + Z:180 ile duz cevrilip USB-C -X (arka pencere) yone bakar.
    - Pin header ve plastik taraklar PCB ust yuzeyine aynalanir (kizak tabanini delmez, Dupont ustten takilir).
    - PCB alt yuzeyi Z = 0.0 mm olarak hizalanir.
    """
    step_path = ASSETS_DIR / "electronics" / "ESP32_S3_DevKit.step"
    if not step_path.exists():
        return ()
    raw = bd.import_step(str(step_path)).rotate(bd.Axis.X, 90.0).rotate(bd.Axis.Z, 180.0)
    bb = raw.bounding_box()
    centered = raw.translate((-(bb.min.X + bb.max.X) / 2.0, -(bb.min.Y + bb.max.Y) / 2.0, -bb.min.Z))
    sols = centered.solids()
    if not sols:
        return ()

    pcb_bb = sols[0].bounding_box()
    pcb_z_min = pcb_bb.min.Z  # ~7.69 mm
    pcb_z_mid = (pcb_bb.min.Z + pcb_bb.max.Z) / 2.0

    # Ustte kalan tum parcalar PCB alt Z=0 duzlemine oturtulur
    def to_pcb_z0(sh: bd.Shape) -> bd.Shape:
        return sh.translate((0.0, 0.0, -pcb_z_min))

    def mirror_up_to_top(sh: bd.Shape) -> bd.Shape:
        return sh.mirror(bd.Plane.XY.offset(pcb_z_mid)).translate((0.0, 0.0, -pcb_z_min))

    buckets: Dict[str, List[bd.Shape]] = {
        "pcb_black": [],
        "metal_alu": [],
        "chrome": [],
        "gold": [],
        "servo_dark": [],
        "tpu": [],
    }
    for s in sols:
        b = s.bounding_box()
        vol = float(s.volume)
        cx = (b.min.X + b.max.X) / 2.0
        cy = (b.min.Y + b.max.Y) / 2.0
        sx, sy, sz = b.size.X, b.size.Y, b.size.Z

        # 2x22 Header pinleri (Z uzunlugu > 8 mm) & siyah plastik taraklar (X boyu > 45 mm)
        if abs(cy) > 10.8 and sz > 8.0 and sx < 1.2:
            buckets["gold"].append(bd.Box(0.64, 0.64, 8.60).translate((cx, cy, 4.30)))
        elif abs(cy) > 10.8 and sx > 45.0 and sz > 1.8:
            buckets["tpu"].append(mirror_up_to_top(s))
        # Header lehim padleri (pcb ust/altindaki ufak kareler, |Y| > 11.5)
        elif abs(cy) > 11.5 and sz < 2.0:
            if b.min.Z >= pcb_z_min - 0.1:
                buckets["gold"].append(to_pcb_z0(s))
        # Ana PCB katisi
        elif sx > 50.0 and sy > 24.0:
            buckets["pcb_black"].append(to_pcb_z0(s))
        # ESP32-S3-WROOM-1 aluminyum RF kalkan kutusu
        elif 14.0 < sx < 20.0 and 14.0 < sy < 18.0 and vol > 120.0:
            buckets["metal_alu"].append(to_pcb_z0(s))
        # WROOM-1 modul alt PCB tabani
        elif sx > 20.0 and sy > 15.0 and vol > 250.0:
            buckets["tpu"].append(to_pcb_z0(s))
        # 2x USB-C portu (-X ucu): dis metal kovan (dusuk hacimli bos kabuk) & ic dil
        elif cx < -24.0 and b.max.Z > pcb_z_min + 2.0 and sy > 6.5:
            if vol < 50.0:
                buckets["chrome"].append(to_pcb_z0(s))
            else:
                buckets["tpu"].append(to_pcb_z0(s))
        # BOOT / RST dokunsal butonlar (X ~ -3.3 & +2.2, Y ~ -5.0)
        elif -6.0 < cx < 5.0 and -8.5 < cy < -1.5 and sz > 1.2:
            buckets["tpu"].append(to_pcb_z0(s))
        # Orta/buyuk IC paketleri (CP2102N, LDO, QFN vb.)
        elif vol >= 6.0 and b.min.Z >= pcb_z_min:
            buckets["servo_dark"].append(to_pcb_z0(s))
        # Kucuk ust SMD parcalari (metalik uclu kapasitor/direnc gorunumu)
        elif b.min.Z >= pcb_z_min and vol >= 0.15:
            if max(sx, sy) < 2.2 and sz > 0.35:
                buckets["metal_alu"].append(to_pcb_z0(s))
            else:
                buckets["servo_dark"].append(to_pcb_z0(s))

    # Gorsel tamamlayici: BOOT/RST buton metal kapaklari + RGB WS2812 + kirmizi PWR LED + altin PCB anten yolu
    btn_caps = bd.Compound([
        bd.Cylinder(1.05, 0.55).translate((-3.3, -5.0, 2.95)),
        bd.Cylinder(1.05, 0.55).translate((+2.2, -5.0, 2.95)),
    ])
    buckets["chrome"].append(btn_caps)
    ant_meander = bd.Compound([
        bd.Box(5.2, 0.7, 0.12).translate((28.8, -5.5 + i * 2.2, 1.88)) for i in range(6)
    ] + [
        bd.Box(0.7, 2.8, 0.12).translate((31.1 if i % 2 == 0 else 26.5, -4.4 + i * 2.2, 1.88)) for i in range(5)
    ])
    buckets["gold"].append(ant_meander)

    result: List[Tuple[str, bd.Shape, str]] = [
        (f"elec_esp_{mat}", bd.Compound(sh_list), mat)
        for mat, sh_list in buckets.items()
        if sh_list
    ]
    result.append(("elec_esp_rgb", bd.Box(2.0, 2.0, 0.75).translate((+1.5, +4.5, 1.40)), "cyan"))
    result.append(("elec_esp_pwr_led", bd.Box(1.5, 0.9, 0.55).translate((-20.5, +5.8, 1.30)), "wire_red"))
    return tuple(result)


@lru_cache(maxsize=1)
def load_mlx90640_step() -> bd.Shape | None:
    """Adafruit 4469 MLX90640 Stemma QT resmi STEP modelini +X bakacak sekilde merkezler."""
    layers = load_mlx90640_layers()
    if not layers:
        return None
    return bd.Compound([sh for _, sh, _ in layers])


@lru_cache(maxsize=1)
def load_mlx90640_layers() -> Tuple[Tuple[str, bd.Shape, str], ...]:
    """MLX90640 resmi STEP (22 kati) modelini cok-materyalli siniflandirir."""
    step_path = ASSETS_DIR / "electronics" / "MLX90640_Adafruit.step"
    if not step_path.exists():
        return ()
    raw = bd.import_step(str(step_path)).rotate(bd.Axis.Y, -90.0).rotate(bd.Axis.X, 90.0)
    bb = raw.bounding_box()
    centered = raw.translate((-(bb.min.X + bb.max.X) / 2.0, -(bb.min.Y + bb.max.Y) / 2.0, -(bb.min.Z + bb.max.Z) / 2.0))
    buckets: Dict[str, List[bd.Shape]] = {
        "pcb_black": [],
        "metal_alu": [],
        "jst_white": [],
        "gold": [],
        "servo_dark": [],
    }
    for s in centered.solids():
        b = s.bounding_box()
        vol = float(s.volume)
        if vol > 400.0:
            buckets["pcb_black"].append(s)
        elif b.max.X > 0.5 and vol > 20.0:
            buckets["metal_alu"].append(s)
        elif 35.0 < vol < 65.0 and abs((b.min.Y + b.max.Y) / 2.0) > 6.5:
            buckets["jst_white"].append(s)
        elif b.size.X > 5.0 and b.size.Y < 1.2 and b.size.Z < 1.2:
            buckets["gold"].append(s)
        elif vol >= 0.2:
            buckets["servo_dark"].append(s)
    return tuple(
        (f"elec_cam_mlx90640_{mat}", bd.Compound(sh_list), mat)
        for mat, sh_list in buckets.items()
        if sh_list
    )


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


def _smooth_wire_polyline(
    points: Sequence[Tuple[float, float, float]],
    bend_radius: float = 2.8,
    arc_steps: int = 4,
) -> List[Tuple[float, float, float]]:
    """Keskin kablo dirseklerini yumusak dairesel gecislerle (fillet) yuvarlar."""
    if len(points) < 3 or bend_radius <= 0.1:
        return list(points)
    out: List[Tuple[float, float, float]] = [points[0]]
    for i in range(1, len(points) - 1):
        p_prev = bd.Vector(*points[i - 1])
        p_cur = bd.Vector(*points[i])
        p_next = bd.Vector(*points[i + 1])
        v0 = p_prev - p_cur
        v1 = p_next - p_cur
        l0, l1 = v0.length, v1.length
        if l0 < 0.6 or l1 < 0.6:
            out.append(points[i])
            continue
        r = min(bend_radius, l0 * 0.42, l1 * 0.42)
        u0 = v0.normalized()
        u1 = v1.normalized()
        dot = max(-1.0, min(1.0, u0.dot(u1)))
        if dot < -0.995 or dot > 0.995:
            out.append(points[i])
            continue
        a = p_cur + u0 * r
        b = p_cur + u1 * r
        for k in range(arc_steps + 1):
            t = k / float(arc_steps)
            mt = 1.0 - t
            pt = a * (mt * mt) + p_cur * (2.0 * mt * t) + b * (t * t)
            out.append((pt.X, pt.Y, pt.Z))
    out.append(points[-1])
    return out


def build_wire_tube(
    points: Sequence[Tuple[float, float, float]],
    radius: float = 1.4,
    bend_radius: float = 2.6,
) -> bd.Shape:
    """Verilen 3B noktalar boyunca yumusak dirsekli, renk kodlu kablo demeti borusu olusturur."""
    pts = _smooth_wire_polyline(points, bend_radius=bend_radius, arc_steps=4)
    segs: List[bd.Shape] = []
    for i in range(len(pts) - 1):
        p0 = bd.Vector(*pts[i])
        p1 = bd.Vector(*pts[i + 1])
        vec = p1 - p0
        dist = vec.length
        if dist < 0.15:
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
        segs.append(bd.Sphere(radius).translate(pts[i]))
    if pts:
        segs.append(bd.Sphere(radius).translate(pts[-1]))
    return bd.Compound(segs)


@lru_cache(maxsize=1)
def load_waveshare_bus_adapter() -> bd.Shape | None:
    """Resmi Waveshare Bus Servo Adapter (A) STEP modelini yukler; PCB altini Z=0'a ve +90 deg dondurup ortalar."""
    layers = load_waveshare_bus_layers()
    if not layers:
        return None
    return bd.Compound([sh for _, sh, _ in layers])


@lru_cache(maxsize=1)
def load_waveshare_bus_layers() -> Tuple[Tuple[str, bd.Shape, str], ...]:
    """
    Resmi Waveshare Bus Servo Adapter (A) STEP modelini (117 kati) gercek PBR materyallerine ayirir:
    - pcb_black: ana PCB
    - term_green: 2-pin vidali guc terminali
    - jst_white: 2x 3-pin servo bus soketleri (CH1-L / CH2-R)
    - chrome: USB-C metal kabuk + klemens vidalari & tutuculari
    - gold: 2x3 / 1x3 UART/PWR header pinleri
    - tpu / servo_dark: DC barrel jack, IC paketleri, header plastik taraklari, SMD direncler
    - metal_alu: metalik SMD kondansator uclari
    """
    step_path = ASSETS_DIR / "electronics" / "waveshare_raw" / "Bus Servo Adapter (A).step"
    if not step_path.exists():
        return ()
    raw = bd.import_step(str(step_path))
    bb = raw.bounding_box()
    cx = (bb.min.X + bb.max.X) / 2.0
    cy = (bb.min.Y + bb.max.Y) / 2.0
    pcb_bottom_z = -1.6
    kept = [s for s in raw.solids() if s.bounding_box().max.Z > -1.55]
    if not kept:
        return ()

    buckets: Dict[str, List[bd.Shape]] = {
        "pcb_black": [],
        "term_green": [],
        "jst_white": [],
        "chrome": [],
        "gold": [],
        "servo_dark": [],
        "metal_alu": [],
    }
    for s_raw in kept:
        s = s_raw.translate((-cx, -cy, -pcb_bottom_z)).rotate(bd.Axis.Z, 90.0)
        b = s.bounding_box()
        vol = float(s.volume)
        cx_s = (b.min.X + b.max.X) / 2.0
        cy_s = (b.min.Y + b.max.Y) / 2.0
        sx, sy, sz = b.size.X, b.size.Y, b.size.Z

        if sx > 28.0 and sy > 38.0:
            buckets["pcb_black"].append(s)
        # 2-pin yesil vidali klemens govdesi (X~13.3, Y~-0.15)
        elif vol > 200.0 and cx_s > 9.0 and abs(cy_s) < 4.5:
            buckets["term_green"].append(s)
        # Klemens ust vidalari & ic baski klemleri
        elif cx_s > 11.5 and abs(cy_s) < 3.5 and b.min.Z >= 2.8:
            buckets["chrome"].append(s)
        # 2x 3-pin servo header soketleri (X~-14.2, Y~+1.5 ve -10.5)
        elif 120.0 < vol < 200.0 and cx_s < -10.0:
            buckets["jst_white"].append(s)
        # USB-C dis metal kabugu (cx~13.1, cy~11.1)
        elif cx_s > 9.0 and cy_s > 5.5 and 35.0 < vol < 55.0:
            buckets["chrome"].append(s)
        # USB-C ic plastik govde
        elif cx_s > 9.0 and cy_s > 5.5 and vol >= 55.0:
            buckets["servo_dark"].append(s)
        # DC 5.5x2.1mm barrel jack (cx~9.6, cy~-11.1)
        elif vol > 500.0:
            buckets["servo_dark"].append(s)
        # Altin uzun header pinleri (UART / PWR)
        elif sz > 9.0 and sx < 1.5 and sy < 1.5:
            buckets["gold"].append(s)
        # Header plastik govdeleri, IC paketleri
        elif vol >= 2.0:
            buckets["servo_dark"].append(s)
        # Kucuk SMD bilesenler
        elif vol >= 0.08:
            if max(sx, sy) < 1.8 and sz > 0.3:
                buckets["metal_alu"].append(s)
            else:
                buckets["servo_dark"].append(s)

    return tuple(
        (f"elec_bus_{mat}", bd.Compound(sh_list), mat)
        for mat, sh_list in buckets.items()
        if sh_list
    )


def _esp32_s3_pin_xyz(board_x: float, board_y: float, pcb_z: float, side: int, pin_idx: int) -> Tuple[float, float, float]:
    """
    ESP32-S3-DevKitC-1 N16R8 STEP dogrulamali 2x22 header pin (2.54 mm adim) koordinati.
    side = -1 -> sag/dis (-Y) sirasi, side = +1 -> sol/ic (+Y) sirasi (UBEC/IMU/TCA9548A tarafi).
    pin_idx: 0 (en -X USB ucu) .. 21 (en +X RF anten ucu).
    """
    px = board_x - 29.465 + pin_idx * 2.54
    py = board_y + side * 12.70
    pz = pcb_z + ESP32_PCB_THICKNESS_MM + 5.80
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
    """Konturlu 3 hucreli 3S 1500mAh LiPo paketi + Kapton bant + Amass XT60 + JST-XH balans soketi ve kablo uclari."""
    vis: List[Tuple[str, bd.Shape, str, str]] = []
    lipo_z_center = bay_floor_z + lz / 2.0
    cell_h = (lz - 2.0) / 3.0
    cells = []
    for c_idx in range(3):
        cz = bay_floor_z + 1.0 + cell_h * (c_idx + 0.5)
        cells.append(bd.chamfer(bd.Box(lx - 2.4, ly - 1.2, cell_h - 0.55).edges(), length=0.55).translate((0.0, 0.0, cz)))
    pouch = bd.Compound(cells)
    sleeve = bd.chamfer(bd.Box(lx - 7.0, ly - 0.2, lz - 1.0).edges(), length=1.2).translate((0.0, 0.0, lipo_z_center))
    cap_front = bd.chamfer(bd.Box(4.2, ly - 0.5, lz - 1.2).edges(), length=0.6).translate((lx / 2.0 - 2.1, 0.0, lipo_z_center))
    cap_back = bd.chamfer(bd.Box(4.2, ly - 0.5, lz - 1.2).edges(), length=0.6).translate((-lx / 2.0 + 2.1, 0.0, lipo_z_center))
    kapton_bands = bd.Compound([
        bd.Box(2.8, ly + 0.05, lz - 0.9).translate((-lx / 2.0 + 5.6, 0.0, lipo_z_center)),
        bd.Box(2.8, ly + 0.05, lz - 0.9).translate((+lx / 2.0 - 5.6, 0.0, lipo_z_center)),
    ])
    vis.append(("elec_lipo_body", bd.Compound([pouch, sleeve]), "lipo_blue", "lipo"))
    vis.append(("elec_lipo_caps", bd.Compound([cap_front, cap_back]), "tpu", "lipo"))
    vis.append(("elec_lipo_kapton", kapton_bands, "gold", "lipo"))

    # Konturlu Amass XT60 sari govde (D-kesitli pahli prizma + oyuk + altin mermi soketler)
    xt_x = -lx / 2.0 - 5.8
    xt_y = +6.2
    xt_z = bay_floor_z + 8.5
    with bd.BuildPart() as p_xt60:
        with bd.BuildSketch(bd.Plane.YZ):
            bd.Polygon(
                (-7.6, -4.0), (+5.6, -4.0), (+7.6, -2.0),
                (+7.6, +2.0), (+5.6, +4.0), (-7.6, +4.0),
                align=None,
            )
        bd.extrude(amount=5.5, both=True)
    xt60_raw = bd.chamfer(p_xt60.part.edges(), length=0.35).translate((xt_x, xt_y, xt_z))
    xt60_recess = bd.Compound([
        bd.Cylinder(2.3, 4.0, rotation=(0, 90, 0)).translate((xt_x - 4.2, xt_y - 3.6, xt_z)),
        bd.Cylinder(2.3, 4.0, rotation=(0, 90, 0)).translate((xt_x - 4.2, xt_y + 3.6, xt_z)),
    ])
    xt60_body = xt60_raw - xt60_recess
    xt60_pins = bd.Compound([
        (bd.Cylinder(1.75, 5.0, rotation=(0, 90, 0)) - bd.Cylinder(1.15, 5.6, rotation=(0, 90, 0))).translate((xt_x - 3.2, xt_y - 3.6, xt_z)),
        (bd.Cylinder(1.75, 5.0, rotation=(0, 90, 0)) - bd.Cylinder(1.15, 5.6, rotation=(0, 90, 0))).translate((xt_x - 3.2, xt_y + 3.6, xt_z)),
    ])
    # Pilden XT60'a giden kalin 14AWG kirmizi/siyah silikon cikis uclari + makaron
    xt_lead_red = build_wire_tube([(-lx / 2.0 + 0.5, xt_y + 2.6, xt_z), (xt_x + 5.2, xt_y + 2.6, xt_z)], radius=1.55)
    xt_lead_blk = build_wire_tube([(-lx / 2.0 + 0.5, xt_y - 2.6, xt_z), (xt_x + 5.2, xt_y - 2.6, xt_z)], radius=1.55)
    xt_boots = bd.Compound([
        bd.Cylinder(2.1, 2.8, rotation=(0, 90, 0)).translate((xt_x + 5.8, xt_y + 2.6, xt_z)),
        bd.Cylinder(2.1, 2.8, rotation=(0, 90, 0)).translate((xt_x + 5.8, xt_y - 2.6, xt_z)),
    ])

    # JST-XH beyaz 4-pin balans konnektoru (-X kuyruk sag) + kilavuz tirnaklari + 4 ince balans teli
    jx_x = -lx / 2.0 - 4.4
    jx_y = -8.0
    jx_z = bay_floor_z + 7.5
    jst_outer = bd.chamfer(bd.Box(7.2, 12.2, 6.0).edges(), length=0.25).translate((jx_x, jx_y, jx_z))
    jst_cavity = bd.Box(4.0, 10.6, 4.4).translate((jx_x - 2.0, jx_y, jx_z))
    jst_ribs = bd.Compound([
        bd.Box(6.8, 0.7, 0.8).translate((jx_x + 0.2, jx_y + sy * 4.2, jx_z + 3.1)) for sy in (-1.0, 1.0)
    ])
    jst_xh = (jst_outer - jst_cavity) + jst_ribs
    jst_pins = bd.Compound([
        bd.Box(0.64, 0.64, 4.0).rotate(bd.Axis.Y, 90.0).translate((jx_x - 1.6, jx_y + (i - 1.5) * 2.54, jx_z))
        for i in range(4)
    ])
    bal_red = build_wire_tube([(-lx / 2.0 + 0.5, jx_y + 3.81, jx_z), (jx_x + 3.2, jx_y + 3.81, jx_z)], radius=0.55)
    bal_blk = bd.Compound([
        build_wire_tube([(-lx / 2.0 + 0.5, jx_y + (i - 1.5) * 2.54, jx_z), (jx_x + 3.2, jx_y + (i - 1.5) * 2.54, jx_z)], radius=0.55)
        for i in range(3)
    ])

    vis.append(("elec_lipo_xt60", xt60_body, "xt60_yellow", "lipo"))
    vis.append(("elec_lipo_xt60_pins", bd.Compound([xt60_pins, jst_pins]), "gold", "lipo"))
    vis.append(("elec_lipo_leads_red", bd.Compound([xt_lead_red, bal_red]), "wire_red", "lipo"))
    vis.append(("elec_lipo_leads_blk", bd.Compound([xt_lead_blk, bal_blk, xt_boots]), "heatshrink_black", "lipo"))
    vis.append(("elec_lipo_jst", jst_xh, "jst_white", "lipo"))

    # BRep carpismalari icin guvenli birlesik zarf (degistirilmedi!)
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
        # Gercek ESP32-S3-DevKitC-1 N16R8 (-41.0..+23.0 X -> USB-C arka pencereye bakar, RF anten onde!)
        board_x, board_y = ESP32_BOARD_XY
        esp_env, esp_vis = _build_detailed_esp32_s3(board_x, board_y, pcb_bottom_z)
        items["brain_pcb"] = esp_env
        esp_layers = load_esp32_s3_layers()
        if esp_layers:
            for lname, lsh, lmat in esp_layers:
                visuals.append((lname, lsh.translate((board_x, board_y, pcb_bottom_z)), lmat, "pcb"))
        else:
            visuals.extend(esp_vis)

        # Arka panel USB-C soketinden (Y=0.0, Z=-9.5) ESP32-S3 gercek USB-UART portuna (X=-41.0, Y=-16.15, Z=15.5) uzatma kablosu
        tail_x = -cfg.chassis_total_length_mm / 2.0
        usbc_z = -9.5
        usbc_rear_housing = bd.chamfer(bd.Box(5.5, 10.6, 5.2).edges(), length=0.4).translate((tail_x + 9.2, 0.0, usbc_z))
        usbc_esp_plug = bd.chamfer(bd.Box(6.2, 9.6, 4.4).edges(), length=0.4).translate((board_x - 33.4, board_y - 5.65, pcb_bottom_z + 2.1))
        usbc_esp_boot = bd.Cylinder(1.85, 3.0, rotation=(0, 90, 0)).translate((board_x - 37.6, board_y - 5.65, pcb_bottom_z + 2.1))
        usbc_cable_pts = [
            (tail_x + 11.8, 0.0, usbc_z),
            (-52.5, 0.0, usbc_z),
            (-52.5, 0.0, +11.4),
            (-46.8, -3.5, +12.6),
            (-46.8, -10.5, +13.8),
            (-47.4, -14.8, +14.8),
            (board_x - 38.4, board_y - 5.65, pcb_bottom_z + 2.1),
        ]
        usbc_cable = build_wire_tube(usbc_cable_pts, radius=1.35)
        visuals.append(("elec_usbc_extension", bd.Compound([usbc_rear_housing, usbc_esp_plug, usbc_esp_boot, usbc_cable]), "tpu", "pcb"))

        # Arka panel KCD1-101 guc salteri (19.2x13.2 mm kesit, Y=0.0, Z=+7.8): dis cerceve + gomme govde + egimli mandal + 2x pirinc terminal
        kcd1_z = +7.8
        kcd1_outer_flange = bd.chamfer(bd.Box(2.2, 21.0, 15.0).edges(), length=0.45).translate((tail_x - 1.1, 0.0, kcd1_z))
        kcd1_face_recess = bd.Box(2.6, 16.0, 10.4).translate((tail_x - 1.6, 0.0, kcd1_z))
        kcd1_body = bd.Box(13.8, 18.6, 12.6).translate((tail_x + 6.9, 0.0, kcd1_z))
        kcd1_housing = (kcd1_outer_flange - kcd1_face_recess + kcd1_body).clean()
        kcd1_rocker = (
            bd.chamfer(bd.Box(3.4, 14.8, 9.4).edges(), length=0.35)
            .rotate(bd.Axis.Y, -11.0)
            .translate((tail_x - 1.7, 0.0, kcd1_z))
        )
        kcd1_mark_i = bd.Box(0.35, 0.8, 2.8).rotate(bd.Axis.Y, -11.0).translate((tail_x - 3.35, -3.8, kcd1_z + 0.3))
        kcd1_terminals = bd.Compound([
            bd.Box(6.4, 4.8, 0.8).translate((tail_x + 17.0, sy_t, kcd1_z))
            for sy_t in (-3.6, +3.6)
        ])
        visuals.append(("elec_kcd1_body", kcd1_housing, "tpu", "pcb"))
        visuals.append(("elec_kcd1_rocker", kcd1_rocker, "servo_dark", "pcb"))
        visuals.append(("elec_kcd1_mark", kcd1_mark_i, "titanium", "pcb"))
        visuals.append(("elec_kcd1_pins", kcd1_terminals, "brass", "pcb"))

        # Kablo baglanan 7 ESP32-S3 pinine disi siyah Dupont soket basliklari (5V, GND, SDA, SCL, OV2640, TX1, RX1)
        esp_dupont_boots = bd.Compound([
            bd.Box(2.45, 2.45, 3.8).translate((
                _esp32_s3_pin_xyz(board_x, board_y, pcb_bottom_z, +1, pidx)[0],
                _esp32_s3_pin_xyz(board_x, board_y, pcb_bottom_z, +1, pidx)[1],
                pcb_bottom_z + ESP32_PCB_THICKNESS_MM + 5.80,
            ))
            for pidx in (2, 3, 8, 9, 12, 14, 15)
        ])
        visuals.append(("elec_esp_dupont_plugs", esp_dupont_boots, "tpu", "pcb"))

        # UBEC 5V 3A (26.0x20.0mm: pahli kapali bobin + cift aluminyum kondansator + SOIC-8 bacakli IC + Schottky diyot + 3-pin Dupont cikis)
        ux, uy = -28.0, +16.5
        ubec_raw = bd.Box(26.0, 20.0, 1.6).translate((ux, uy, pcb_bottom_z + 0.8))
        ubec_holes = bd.Compound([bd.Cylinder(1.05, 3.0).translate((ux + sx * 10.8, uy + sy * 7.8, pcb_bottom_z + 0.8)) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)])
        ubec_pcb = (ubec_raw - ubec_holes).clean()
        ubec_coil = bd.chamfer(bd.Box(8.5, 8.5, 4.8).edges(), length=0.55).translate((ux - 3.0, uy, pcb_bottom_z + 4.0))
        ubec_coil_cap = bd.Cylinder(2.9, 0.25).translate((ux - 3.0, uy, pcb_bottom_z + 6.42))
        ubec_cap_1 = bd.Cylinder(3.1, 5.2).translate((ux + 8.0, uy - 3.6, pcb_bottom_z + 4.2))
        ubec_cap_2 = bd.Cylinder(2.5, 4.6).translate((ux - 10.0, uy - 4.2, pcb_bottom_z + 3.9))
        ubec_cap_marks = bd.Compound([
            bd.Box(3.4, 0.35, 0.15).translate((ux + 8.0, uy - 3.6, pcb_bottom_z + 6.82)),
            bd.Box(0.35, 3.4, 0.15).translate((ux + 8.0, uy - 3.6, pcb_bottom_z + 6.82)),
            bd.Box(2.6, 0.3, 0.15).translate((ux - 10.0, uy - 4.2, pcb_bottom_z + 6.22)),
            bd.Box(0.3, 2.6, 0.15).translate((ux - 10.0, uy - 4.2, pcb_bottom_z + 6.22)),
        ])
        ubec_ic = bd.Box(4.9, 3.9, 1.4).translate((ux + 2.8, uy + 4.2, pcb_bottom_z + 2.3))
        ubec_ic_leads = [
            bd.Box(0.42, 0.9, 0.35).translate((ux + 2.8 + (i - 1.5) * 1.27, uy + 4.2 + sy * 2.25, pcb_bottom_z + 1.78))
            for sy in (-1.0, 1.0) for i in range(4)
        ]
        ubec_diode = bd.chamfer(bd.Box(4.2, 2.6, 2.0).edges(), length=0.2).translate((ux - 3.0, uy - 6.2, pcb_bottom_z + 2.6))
        ubec_smds = [bd.Box(1.8, 1.0, 0.8).translate((ux + ox, uy + oy, pcb_bottom_z + 2.0)) for ox, oy in [(+3.0, -4.0), (+5.5, -4.0), (+3.0, +0.5)]]
        ubec_hdr_shroud = bd.Box(2.5, 8.0, 1.8).translate((ux + 11.0, uy, pcb_bottom_z + 2.4))
        ubec_dupont_plug = bd.Box(2.6, 7.6, 4.0).translate((ux + 11.0, uy, pcb_bottom_z + 4.8))
        ubec_in_pads = bd.Compound([
            bd.Box(2.4, 2.8, 0.25).translate((ux - 11.4, uy + sy * 3.0, pcb_bottom_z + 1.65)) for sy in (-1.0, 1.0)
        ])
        ubec_pins = bd.Compound([
            bd.Box(0.64, 0.64, 4.4).translate((ux + 11.0, uy + (i - 1) * 2.54, pcb_bottom_z + 2.6)) for i in range(3)
        ] + [
            (bd.Cylinder(1.7, 0.2) - bd.Cylinder(1.05, 0.6)).translate((ux + sx * 10.8, uy + sy * 7.8, pcb_bottom_z + 1.65)) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)
        ] + ubec_ic_leads)
        items["ubec_5v"] = bd.Compound([ubec_pcb, ubec_coil, ubec_cap_1])
        visuals.extend([
            ("elec_ubec_pcb", ubec_pcb, "pcb_red", "pcb"),
            ("elec_ubec_parts", bd.Compound([ubec_coil, ubec_ic, ubec_diode, ubec_hdr_shroud, ubec_dupont_plug, ubec_cap_marks, *ubec_smds]), "tpu", "pcb"),
            ("elec_ubec_cap", bd.Compound([ubec_cap_1, ubec_cap_2, ubec_coil_cap]), "metal_alu", "pcb"),
            ("elec_ubec_pins", bd.Compound([ubec_pins, ubec_in_pads]), "gold", "pcb"),
        ])

        # MPU6050 GY-521 (20.8x15.6mm mavi PCB: 2x M3 montaj deligi + QFN-24 IC + LDO + PWR LED + 8-pin header)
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
            ("elec_imu_pcb", imu_pcb, "pcb_blue", "pcb"),
            ("elec_imu_ic", bd.Compound([imu_ic, imu_ldo, imu_hdr_shroud, *imu_smds]), "tpu", "pcb"),
            ("elec_imu_led", bd.Box(1.4, 0.8, 0.55).translate((ix + 4.4, iy + 4.5, pcb_bottom_z + 1.9)), "wire_green", "pcb"),
            ("elec_imu_pins", imu_pins, "gold", "pcb"),
        ])

        # TCA9548A 8-kanalli I2C Mux (30.6x17.6x1.6mm mor PCB + TSSOP-24 + 2x10 header + Dupont soket basligi)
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
        mux_dupont_plugs = bd.Compound([
            bd.Box(5.2, 2.6, 3.6).translate((23.0, mux_cy - 7.2, pcb_bottom_z + 4.4)),
            bd.Box(5.2, 2.6, 3.6).translate((21.0, mux_cy + 7.2, pcb_bottom_z + 4.4)),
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
            ("elec_mux_ic", bd.Compound([mux_ic, *mux_smds, mux_hdr_shrouds, mux_dupont_plugs]), "tpu", "pcb"),
            ("elec_mux_pins", bd.Compound([*mux_ic_leads, *mux_hdr_pins, *mux_ring_pads]), "gold", "pcb"),
        ])

        # Waveshare Bus Servo Adapter (A): Resmi STEP modelinin cok-materyalli katmanlari!
        ws_x, ws_y, shelf_pcb_z = WAVESHARE_POS_XYZ
        ws_env = bd.Box(33.8, 42.0, 12.6).translate((45.0, 0.0, shelf_pcb_z + 6.3))
        items["waveshare_bus_adapter"] = ws_env
        ws_layers = load_waveshare_bus_layers()
        if ws_layers:
            for lname, lsh, lmat in ws_layers:
                visuals.append((lname, lsh.translate((ws_x, ws_y, shelf_pcb_z)), lmat, "shelf"))
            # 2x 3-pin servo header fisleri (CH1-L/CH2-R) + 2-pin UART Dupont fisi + 2-pin klemens kablo kovanlari
            servo_plugs = bd.Compound([
                bd.chamfer(bd.Box(4.8, 9.2, 6.2).edges(), length=0.3).translate((ws_x - 18.8, +1.47, shelf_pcb_z + 3.1)),
                bd.chamfer(bd.Box(4.8, 9.2, 6.2).edges(), length=0.3).translate((ws_x - 18.8, -10.47, shelf_pcb_z + 3.1)),
            ])
            uart_plug = bd.Box(3.0, 5.4, 5.0).translate((38.15, +14.65, shelf_pcb_z + 8.5))
            visuals.append(("elec_bus_plugs", bd.Compound([servo_plugs, uart_plug]), "tpu", "shelf"))
        else:
            ws_pcb = bd.Box(33.0, 42.0, 1.6).translate((ws_x, ws_y, shelf_pcb_z + 0.8))
            ws_sock = bd.Compound([
                bd.Box(8.0, 11.0, 6.0).translate((ws_x, sy, shelf_pcb_z + 4.6)) for sy in (-11.0, +11.0)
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
    mlx_layers = load_mlx90640_layers()
    if mlx_layers:
        for lname, lsh, lmat in mlx_layers:
            visuals.append((lname, lsh.translate((mlx_bx - 2.6, 0.0, +27.5)), lmat, "lid"))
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
    board_x, board_y = ESP32_BOARD_XY if cfg.preset != "pi5" else (-35.0, 0.0)
    ws_x, ws_y, ws_z = WAVESHARE_POS_XYZ

    # ESP32-S3-DevKitC-1 N16R8 gercek STEP pin koordinatlari (Octal PSRAM 33-37 kullanilmaz!)
    pin_5v = _esp32_s3_pin_xyz(board_x, board_y, pcb_bottom_z, +1, 2)
    pin_gnd = _esp32_s3_pin_xyz(board_x, board_y, pcb_bottom_z, +1, 3)
    pin_sda = _esp32_s3_pin_xyz(board_x, board_y, pcb_bottom_z, +1, 8)   # GPIO8 I2C0 SDA
    pin_scl = _esp32_s3_pin_xyz(board_x, board_y, pcb_bottom_z, +1, 9)   # GPIO9 I2C0 SCL
    pin_tx1 = _esp32_s3_pin_xyz(board_x, board_y, pcb_bottom_z, +1, 14)  # GPIO17 UART1 TX
    pin_rx1 = _esp32_s3_pin_xyz(board_x, board_y, pcb_bottom_z, +1, 15)  # GPIO18 UART1 RX

    blue_tubes: List[bd.Shape] = []
    gold_tubes: List[bd.Shape] = []

    # 1. CH1-L (Sol) ve CH2-R (Sag) Servo Bus Hatlari -> gercek Waveshare 3-pin beyaz soketlerden cikar,
    #    ESP32-S3 kartinin/pinlerinin disindaki temiz yan koridordan (Y=+20.5 / Y=-25.6) yuruyup yan kanal girisine iner
    ws_hdr_y = {+1.0: +1.47, -1.0: -10.47}
    for side in (+1.0, -1.0):
        target = blue_tubes if side > 0 else gold_tubes
        ry_inner = +20.5 if side > 0 else -25.6
        w_rad = 1.00 if side > 0 else 0.85
        entry_y = +16.0 if side > 0 else -25.0
        trunk_pts = [
            (ws_x - 20.6, ws_hdr_y[side], ws_z + 3.1),
            (20.6, entry_y, ws_z + 2.4),
            (20.6, ry_inner, 16.4),
            (-26.0, ry_inner, 16.2),
            (-41.0, side * 24.4, 15.8),
            (-42.0, side * 25.0, 12.0),
        ]
        target.append(build_wire_tube(trunk_pts, radius=w_rad))
        mid_branch = [(0.0, ry_inner, 16.9), (0.0, side * 31.2, 16.9), (0.0, side * 31.2, 9.5)]
        target.append(build_wire_tube(mid_branch, radius=0.80))

    # 2. Kirmizi 12V / 5V Guc Hatti -> XT60 disi fisten (-47.2, +9.8) chassis_lower duvarina degmeden UBEC girisine
    power_xt60_ubec = [
        (-lx / 2.0 - 9.2, +9.8, bay_floor_z + 8.5),
        (-47.4, +9.8, bay_floor_z + 15.5),
        (-45.5, +9.6, +4.5),
        (-45.5, +9.6, +13.4),
        (-39.4, +19.5, pcb_bottom_z + 1.8),
    ]
    power_ubec_esp5v = [
        (-17.0, +16.5, pcb_bottom_z + 6.4),
        (-17.0, +10.5, pcb_bottom_z + 7.2),
        (pin_5v[0], pin_5v[1] + 2.6, pin_5v[2] + 0.5),
        pin_5v,
    ]
    # 12V Bus -> Waveshare gercek yesil vidali klemens +12V girisi (X=59.8, Y=+1.60, Z=27.2; ws_screw_3 (56.9, 18.0) temiz!)
    power_ubec_bus12v = [
        (-39.4, +19.5, pcb_bottom_z + 1.8),
        (-34.0, +23.2, +18.2),
        (+21.5, +23.8, +25.4),
        (+61.4, +23.2, +27.6),
        (+62.4, +1.60, +27.2),
        (+58.2, +1.60, +27.2),
    ]

    # Siyah GND hatti -> XT60 negatif ucu (-47.2, +2.6) -> sled arka yarigi -> UBEC GND -> ESP32 GND & Waveshare klemens GND
    gnd_xt60_ubec = [
        (-lx / 2.0 - 9.2, +2.6, bay_floor_z + 8.5),
        (-47.0, +3.6, bay_floor_z + 15.5),
        (-45.5, +4.2, +4.5),
        (-45.5, +4.2, +13.2),
        (-39.4, +13.5, pcb_bottom_z + 1.8),
    ]
    gnd_ubec_esp = [
        (-17.0, +13.96, pcb_bottom_z + 6.4),
        (-17.0, +8.4, pcb_bottom_z + 6.8),
        (pin_gnd[0], pin_gnd[1] + 2.6, pin_gnd[2] + 0.5),
        pin_gnd,
    ]
    gnd_bus_term = [
        (-39.4, +13.5, pcb_bottom_z + 1.8),
        (-35.5, +24.4, +17.0),
        (+22.0, +24.4, +23.6),
        (+59.8, +23.2, +26.4),
        (+62.2, -1.90, +26.4),
        (+58.2, -1.90, +26.4),
    ]

    # 3. Yesil I2C0 (ESP32-S3 gercek GPIO8/9 -> TCA9548A header -> On Vizor / Tavan / Yan / Arka ToF + MLX90640)
    i2c_esp_to_mux = [
        pin_sda,
        (pin_sda[0], +5.2, pcb_bottom_z + 6.8),
        (+20.8, +5.5, pcb_bottom_z + 6.6),
        (+21.7, +7.8, pcb_bottom_z + 5.6),
    ]
    scl_esp_to_mux = [
        pin_scl,
        (pin_scl[0], +4.0, pcb_bottom_z + 6.8),
        (+23.8, +4.2, pcb_bottom_z + 6.6),
        (+24.3, +7.8, pcb_bottom_z + 5.6),
    ]
    # On vizor I2C cifti: 03B_BUS_SHELF (Z=20.1mm) altindaki Z=14.5mm temiz koridordan gecer
    i2c_visor_l = [
        (nose_x - 14.0, +4.0, +1.0),
        (nose_x - 30.0, +4.5, +11.5),
        (+42.0, +5.5, +14.8),
        (+23.0, +11.8, pcb_bottom_z + 3.4),
    ]
    i2c_visor_r = [
        (nose_x - 14.0, -4.0, +1.0),
        (nose_x - 30.0, -4.5, +11.5),
        (+42.0, -4.5, +14.8),
        (+23.0, +9.8, pcb_bottom_z + 3.4),
    ]
    dome_w_c = max(cfg.bay_width_mm + 2.0 * cfg.wall_mm + 22.0, min(88.0, ((mid_y + cfg.wing_outer_y_margin_mm) * 2.0) - 22.0)) if cfg.preset != "pi5" else max(cfg.bay_width_mm + 2.0 * cfg.wall_mm + 22.0, ((mid_y + cfg.wing_outer_y_margin_mm) * 2.0) - 22.0)
    i2c_top_ceil = [
        (+21.0, +22.2, pcb_bottom_z + 5.4),
        (+20.0, +22.2, canopy_outer_z - 4.4),
        (+28.0, +8.5, canopy_outer_z - 3.8),
        (+35.0, 0.0, canopy_outer_z - 3.4),
    ]
    i2c_side_tof_l = [
        (+22.2, +22.2, pcb_bottom_z + 5.4),
        (+28.0, +23.0, +26.0),
        (+28.0, +(dome_w_c / 2.0 - 2.2), +26.2),
    ]
    i2c_side_tof_r = [
        (+19.5, +22.2, pcb_bottom_z + 5.4),
        (+19.5, +12.0, +26.8),
        (+19.5, -21.0, +26.8),
        (+28.0, -21.5, +26.2),
        (+28.0, -(dome_w_c / 2.0 - 2.2), +26.2),
    ]
    i2c_rear_tof = [
        (+18.4, +22.2, pcb_bottom_z + 5.0),
        (+14.0, +22.5, +25.5),
        (-34.0, +18.0, +25.5),
        (-47.5, +4.0, +25.0),
        (-47.5, +4.0, +10.5),
        (-66.0, 0.0, +8.5),
        (-76.5, 0.0, +8.5),
    ]
    i2c_thermal_mlx = [
        (+24.2, +22.2, pcb_bottom_z + 5.2),
        (+24.2, +24.4, +26.4),
        (+56.0, +24.4, +28.4),
        (+63.2, +16.0, +28.4),
        (+65.5, 0.0, +28.5),
    ]
    data_rgb_ov2640 = [
        (pin_tx1[0] - 5.08, pin_tx1[1], pcb_bottom_z + 7.2),
        (+15.0, +3.6, +22.0),
        (+22.2, +3.6, +21.5),
        (+22.6, -3.5, +15.0),
        (+52.0, -3.5, +14.8),
        (nose_x - 28.0, 0.0, +8.5),
        (nose_x - 15.0, 0.0, +1.0),
    ]

    # 4. Mor UART1 (ESP32-S3 gercek GPIO17/18 -> Waveshare 2x3 Dupont fisi ustunden temiz giris)
    uart_tx = [
        pin_tx1,
        (pin_tx1[0], +4.4, pcb_bottom_z + 8.0),
        (+21.8, +10.2, +31.8),
        (+38.15, +13.38, +34.4),
        (+38.15, +13.38, +32.0),
    ]
    uart_rx = [
        pin_rx1,
        (pin_rx1[0], +2.8, pcb_bottom_z + 8.2),
        (+21.2, +12.8, +32.4),
        (+38.15, +15.92, +34.4),
        (+38.15, +15.92, +32.0),
    ]

    return {
        "wire_ch1_left": bd.Compound(blue_tubes),
        "wire_ch2_right": bd.Compound(gold_tubes),
        "wire_power": bd.Compound([
            build_wire_tube(power_xt60_ubec, 1.25),
            build_wire_tube(power_ubec_esp5v, 0.90),
            build_wire_tube(power_ubec_bus12v, 1.15),
        ]),
        "wire_gnd": bd.Compound([
            build_wire_tube(gnd_xt60_ubec, 1.15),
            build_wire_tube(gnd_ubec_esp, 0.85),
            build_wire_tube(gnd_bus_term, 1.05),
        ]),
        "wire_i2c": bd.Compound([
            build_wire_tube(i2c_esp_to_mux, 0.72),
            build_wire_tube(scl_esp_to_mux, 0.72),
            build_wire_tube(i2c_visor_l, 0.85),
            build_wire_tube(i2c_visor_r, 0.85),
            build_wire_tube(i2c_top_ceil, 0.72),
            build_wire_tube(i2c_side_tof_l, 0.70),
            build_wire_tube(i2c_side_tof_r, 0.70),
            build_wire_tube(i2c_rear_tof, 0.70),
            build_wire_tube(i2c_thermal_mlx, 0.70),
        ]),
        "wire_uart": bd.Compound([
            build_wire_tube(uart_tx, 0.72),
            build_wire_tube(uart_rx, 0.72),
            build_wire_tube(data_rgb_ov2640, 0.78),
        ]),
    }


def build_standoff_hex(radius_mm: float, length_mm: float) -> bd.Shape:
    """Alti-kose anodized gold/brass ara standoff dikmesi (tam boy length_mm)."""
    with bd.BuildPart() as p:
        with bd.BuildSketch(bd.Plane.XY):
            bd.RegularPolygon(radius=radius_mm, side_count=6)
        bd.extrude(amount=length_mm / 2.0, both=True)
    return p.part


def build_din912_screw(
    nominal_d: float = 3.0,
    length: float = 10.0,
    include_shank: bool = True,
    head_r_override: float | None = None,
    head_h_override: float | None = None,
    thread_rings: bool = True,
) -> bd.Shape:
    """
    ISO 4762 / DIN 912 imbus silindir basli civata (pahli kafa + altigen alyan yuvasi + saplama + dis gorunumu).
    Orijin (0, 0, 0) bas alti oturma duzlemindedir: kafa Z = [0..head_h], saplama Z = [-length..0].
    """
    dims = {
        2.0: (1.90, 2.0, 1.50, 1.0),
        2.5: (2.25, 2.5, 2.00, 1.3),
        3.0: (2.75, 3.0, 2.50, 1.6),
    }
    def_r, def_h, af, sock_d = dims.get(round(nominal_d, 1), (nominal_d * 0.92, nominal_d, nominal_d * 0.83, nominal_d * 0.53))
    head_r = head_r_override if head_r_override is not None else def_r
    head_h = head_h_override if head_h_override is not None else def_h
    sock_d = min(sock_d, head_h * 0.62)
    af = min(af, head_r * 1.15)

    ch_top = min(0.32, head_h * 0.16)
    ch_bot = min(0.16, head_h * 0.08)
    head_body = bd.Cylinder(head_r, head_h).translate((0.0, 0.0, head_h / 2.0))
    try:
        top_edges = head_body.edges().filter_by_position(bd.Axis.Z, head_h - 0.05, head_h + 0.05)
        head_body = bd.chamfer(top_edges, length=ch_top)
        bot_edges = head_body.edges().filter_by_position(bd.Axis.Z, -0.05, 0.05)
        head_body = bd.chamfer(bot_edges, length=ch_bot)
    except Exception:
        pass

    circum_r = af / math.sqrt(3.0)
    with bd.BuildPart() as p_sock:
        with bd.BuildSketch(bd.Plane.XY):
            bd.RegularPolygon(radius=circum_r, side_count=6)
        bd.extrude(amount=sock_d + 0.25)
    head = head_body - p_sock.part.translate((0.0, 0.0, head_h - sock_d))

    if not include_shank or length <= 0.2:
        return head

    shank_r = nominal_d / 2.0
    tip_ch = min(0.45, length * 0.18)
    shank = bd.Cylinder(shank_r, length).translate((0.0, 0.0, -length / 2.0))
    try:
        tip_edges = shank.edges().filter_by_position(bd.Axis.Z, -length - 0.05, -length + 0.05)
        shank = bd.chamfer(tip_edges, length=tip_ch)
    except Exception:
        pass
    parts: List[bd.Shape] = [head, shank]
    if thread_rings and length >= 3.5:
        pitch = 0.50 if nominal_d >= 2.9 else (0.45 if nominal_d >= 2.4 else 0.40)
        z_cur = -length + tip_ch + pitch
        z_end = min(-0.6, -length * 0.15)
        n_rings = 0
        while z_cur <= z_end and n_rings < 12:
            ring = bd.Cone(shank_r * 1.03, shank_r * 0.88, pitch * 0.45).translate((0.0, 0.0, z_cur))
            parts.append(ring)
            z_cur += pitch * 1.5
            n_rings += 1
    return bd.Compound(parts)


def build_brass_heat_set_insert(
    outer_d: float = 4.10,
    inner_d: float = 2.50,
    length: float = 4.0,
) -> bd.Shape:
    """
    Tek-kati revolve ile uretilen tirtikli/kanalli pirinc heat-set insert (gercek ic delik + pahli giris!).
    Orijin (0, 0, 0) ust kenardadir: govde Z = [-length..0] araliginda yuvaya gomulur.
    """
    r_out = outer_d / 2.0
    r_groove = r_out * 0.84
    r_pilot = r_out * 0.78
    r_in = inner_d / 2.0
    r_chamf = min(r_out - 0.18, r_in * 1.24)
    pilot_h = min(0.75, length * 0.22)
    z_bot = -length
    z_p = z_bot + pilot_h

    # Dis kontur: ust dudak -> 3 tirtik bandi + derin oluk -> konik pilot burun -> ic delik -> giris pahi
    band_span = max(0.8, (length - pilot_h - 0.45))
    z_step = band_span / 3.0
    pts: List[Tuple[float, float]] = [
        (r_chamf, 0.0),
        (r_out, 0.0),
        (r_out, -0.35),
    ]
    for i in range(3):
        zt = -0.35 - i * z_step
        zb = zt - z_step * 0.60
        zg = zt - z_step
        pts.append((r_groove, zt - 0.04))
        pts.append((r_out, zt - 0.10))
        pts.append((r_out, zb))
        if i < 2:
            pts.append((r_groove, zb - 0.06))
            pts.append((r_groove, zg + 0.06))
        else:
            pts.append((r_groove, z_p))
    pts.extend([
        (r_pilot, z_bot),
        (r_in, z_bot),
        (r_in, -0.40),
    ])
    with bd.BuildPart() as p_ins:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(*pts, align=None)
        bd.revolve(axis=bd.Axis.Z, revolution_arc=360.0)
    return p_ins.part


def build_m3_hex_nut(
    across_flats: float = 5.50,
    thickness: float = 2.40,
    bore_d: float = 2.55,
) -> bd.Shape:
    """DIN 934 M3 altigen somun (cift tarafli pahli yuzey + O2.55 mm disli ic delik, merkez Z=0)."""
    circum_r = across_flats / math.sqrt(3.0)
    with bd.BuildPart() as p_hex:
        with bd.BuildSketch(bd.Plane.XY):
            bd.RegularPolygon(radius=circum_r, side_count=6)
        bd.extrude(amount=thickness / 2.0, both=True)
    nut_body = p_hex.part
    try:
        nut_body = bd.chamfer(
            p_hex.part.edges().filter_by(lambda e: abs(e.center().Z) > thickness * 0.4),
            length=min(0.28, thickness * 0.14),
        )
    except Exception:
        pass
    return nut_body - bd.Cylinder(bore_d / 2.0, thickness + 0.8)


def build_fastener_head(head_r: float = 2.4, head_h: float = 1.6) -> bd.Shape:
    """
    Geriye uyumlu DIN 912 pahli imbus civata basi (altigen alyan girintili, merkez Z=0).
    Tum mevcut cagiricilari bloklu silindirden gercek soket basina yukseltir.
    """
    nom_d = 3.0 if head_r >= 2.15 else (2.5 if head_r >= 1.8 else 2.0)
    screw = build_din912_screw(
        nominal_d=nom_d,
        length=0.0,
        include_shank=False,
        head_r_override=head_r,
        head_h_override=head_h,
        thread_rings=False,
    )
    return screw.translate((0.0, 0.0, -head_h / 2.0))
