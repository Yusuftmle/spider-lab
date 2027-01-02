"""Gercek uretilebilir (DfAM 3D baski LEGO clamshell + kablo kanalli) parametrik CAD parcalari."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import build123d as bd

from .components import (
    PRINT_FIT,
    SERVO,
    build_brass_heat_set_insert,
    build_din912_screw,
    build_embossed_tag,
    build_fastener_head,
    build_hex_nut_pocket,
    build_m3_hex_nut,
    build_trapezoid_key,
    horn_hole_offsets,
    teardrop_cylinder,
)
from .config import HexapodCadConfig


@dataclass(frozen=True)
class LegPoseSpec:
    name: str
    yaw_x: float
    yaw_y: float
    base_yaw_deg: float        # Bacak referans yonu (deg)
    servo_orient_deg: float    # Govde icindeki Yaw STS3215 acisi
    side_sign: float           # +1 sol, -1 sag


def get_leg_specs(cfg: HexapodCadConfig) -> List[LegPoseSpec]:
    """Cat-Morph (Web Sim uyumlu: On +-24, Orta +-90, Arka +-156) sifir carpismali Yaw yerlesimi."""
    xf = cfg.yaw_front_rear_x_mm
    yf = cfg.yaw_front_rear_y_mm
    ym = cfg.yaw_mid_y_mm
    a1, a2, a3 = cfg.yaw_angles_deg
    is_pi5 = cfg.preset == "pi5"
    # Compact modda on/arka Yaw servolar enine (+90/-90) konumlanir; yf=46.5 mm sayesinde L1<->R1 arasi 25.1 mm!
    o_fr_l = 0.0 if is_pi5 else +90.0
    o_fr_r = 0.0 if is_pi5 else -90.0
    o_rr_l = +180.0 if is_pi5 else +90.0
    o_rr_r = -180.0 if is_pi5 else -90.0

    return [
        LegPoseSpec("L1", +xf, +yf, 90.0 - a1, o_fr_l, +1.0),
        LegPoseSpec("R1", +xf, -yf, -(90.0 - a1), o_fr_r, -1.0),
        LegPoseSpec("L2", 0.0, +ym, 90.0 + a2, 0.0, +1.0),
        LegPoseSpec("R2", 0.0, -ym, -(90.0 + a2), 0.0, -1.0),
        LegPoseSpec("L3", -xf, +yf, 90.0 - a3, o_rr_l, +1.0),
        LegPoseSpec("R3", -xf, -yf, -(90.0 - a3), o_rr_r, -1.0),
    ]


def _chamfer_safe(shape: bd.Shape, amount: float) -> bd.Shape:
    try:
        return bd.chamfer(shape.edges(), length=amount)
    except Exception:
        try:
            return bd.chamfer(shape.edges(), length=amount * 0.5)
        except Exception:
            return shape


def _safe_cut(base: bd.Shape, cutter: bd.Shape) -> bd.Shape:
    try:
        return base - cutter
    except Exception:
        return base


def _apply_deboss(
    shape: bd.Shape,
    text: str,
    pos: Tuple[float, float, float],
    font_size: float = 3.8,
    depth: float = 0.65,
    rot_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bd.Shape:
    tag = build_embossed_tag(text, font_size=font_size, depth=depth + 0.3)
    if tag is None:
        return shape
    rx, ry, rz = rot_xyz
    if abs(rx) > 1e-4:
        tag = tag.rotate(bd.Axis.X, rx)
    if abs(ry) > 1e-4:
        tag = tag.rotate(bd.Axis.Y, ry)
    if abs(rz) > 1e-4:
        tag = tag.rotate(bd.Axis.Z, rz)
    return _safe_cut(shape, tag.translate(pos))


def _octagonal_prism(length_x: float, width_y: float, height_z: float, bevel_xy: float) -> bd.Shape:
    hx = length_x / 2.0
    hy = width_y / 2.0
    bx = min(bevel_xy, hx * 0.45)
    by = min(bevel_xy, hy * 0.45)
    pts = [
        (hx - bx, hy),
        (hx, hy - by),
        (hx, -(hy - by)),
        (hx - bx, -hy),
        (-(hx - bx), -hy),
        (-hx, -(hy - by)),
        (-hx, hy - by),
        (-(hx - bx), hy),
    ]
    with bd.BuildPart() as p:
        with bd.BuildSketch(bd.Plane.XY):
            bd.Polygon(*pts, align=None)
        bd.extrude(amount=height_z / 2.0, both=True)
    return p.part


def _drill_horn_pattern(target: bd.Shape, axis_z_dir: bool = True) -> bd.Shape:
    """STS3215 O20mm horn (4x M2.5 + merkez M3) delik grubunu deler."""
    cutters: List[bd.Shape] = []
    for hx, hy, dia in horn_hole_offsets():
        c = bd.Cylinder(dia / 2.0, 22.0)
        if not axis_z_dir:
            c = c.rotate(bd.Axis.X, -90.0)
        c = c.translate((hx, hy, 0.0) if axis_z_dir else (hx, 0.0, hy))
        cutters.append(c)
    return _safe_cut(target, bd.Compound(cutters))


def orient_for_print_bed(shape: bd.Shape, rot_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> bd.Shape:
    """
    Parcanin baski duzlemine duz oturmasini saglar, XY merkezler ve Z_min = 0.0 mm yapar.
    """
    s = shape
    rx, ry, rz = rot_xyz
    if abs(rx) > 1e-4:
        s = s.rotate(bd.Axis.X, rx)
    if abs(ry) > 1e-4:
        s = s.rotate(bd.Axis.Y, ry)
    if abs(rz) > 1e-4:
        s = s.rotate(bd.Axis.Z, rz)
    bb = s.bounding_box()
    return s.translate((-(bb.min.X + bb.max.X) / 2.0, -(bb.min.Y + bb.max.Y) / 2.0, -bb.min.Z))


# ---------------------------------------------------------------------------
# 00_TEST_COUPON: ~25 Dakika / 15g Ilk Baski Kalibrasyon Kuponu
# ---------------------------------------------------------------------------
def build_test_coupon(cfg: HexapodCadConfig | None = None) -> bd.Shape:
    """
    Tum govdeyi basmadan once yazici toleransini 25 dakikada dogrulayan kupon:
    - Gercek STS3215 gecer cebi (45.8 x 25.2 mm) + -X 9.5 mm soket cikis kanali
    - M3 5.80 mm altigen somun cebi + O4.2 mm pirinc insert + O3.35 mm gecis deligi
    - Passive_Horn_01 (O20.5 x 3.3 mm) karsi yatak cebi + 4x M2.5 horn deligi
    - 6.5 x 5.0 mm kablo kanali + 0.20 mm trapez kilit testi
    """
    base = _chamfer_safe(bd.Box(66.0, 48.0, 12.0).translate((0.0, 0.0, 6.0)), PRINT_FIT.elephants_foot_chamfer_mm)
    # 1. Servo cebi + -X arka fis yuvası
    servo_test = bd.Box(SERVO.body_length_mm + 0.5, SERVO.body_width_mm + 0.5, 9.0).translate((-7.0, +7.5, 8.2))
    plug_slot = bd.Box(10.0, 18.0, 9.0).translate((-30.0, +7.5, 8.2))
    # 2. M3 5.80mm somun + O4.2mm insert test delikleri
    nut_pass = bd.Cylinder(PRINT_FIT.m3_clearance_d_mm / 2.0, 16.0).translate((-22.0, -14.0, 6.0))
    nut_hex = build_hex_nut_pocket(PRINT_FIT.m3_nut_flat_mm, 3.2).translate((-22.0, -14.0, 10.6))
    insert_bore = bd.Cylinder(PRINT_FIT.m3_insert_bore_d_mm / 2.0, 7.0).translate((-10.0, -14.0, 9.0))
    # 3. Passive_Horn_01 (O20.5x3.3) + 4x M2.5 horn test
    ph_pocket = bd.Cylinder(PRINT_FIT.passive_horn_pocket_d_mm / 2.0, PRINT_FIT.passive_horn_pocket_depth_mm).translate((+10.0, -13.0, 10.4))
    horn_pass = _drill_horn_pattern(bd.Cylinder(11.0, 14.0).translate((0, 0, 0)), axis_z_dir=True)
    # 4. Kablo kanali + trapez gecme cebi
    cable_groove = bd.Box(40.0, PRINT_FIT.cable_groove_w_mm, PRINT_FIT.cable_groove_d_mm).translate((+6.0, -14.0, 9.6))
    trap_slot = build_trapezoid_key(10.0, 6.0, 3.5, clear=PRINT_FIT.dovetail_clear_mm).translate((+25.0, +7.5, 8.6))

    cutters = [servo_test, plug_slot, nut_pass, nut_hex, insert_bore, ph_pocket, cable_groove, trap_slot]
    out = _safe_cut(base, bd.Compound(cutters))
    for hx, hy, dia in horn_hole_offsets():
        out = _safe_cut(out, bd.Cylinder(dia / 2.0, 14.0).translate((+10.0 + hx, -13.0 + hy, 6.0)))
    out = _apply_deboss(out, "00 TEST M3-5.8", (-8.0, +19.5, 11.7), font_size=3.2)
    return orient_for_print_bed(out)


# ---------------------------------------------------------------------------
# A. GOVDE MODULLERI (01_CH_LOWER, 02_VISOR_POD, 03_BRAIN_SLED, 03B_BUS_SHELF, 04_CH_TOP_LID, 05_SKID_RAILS)
# ---------------------------------------------------------------------------
def _hull_footprint_pts(cfg: HexapodCadConfig) -> List[Tuple[float, float]]:
    tot_l = cfg.chassis_total_length_mm
    tot_w = (cfg.yaw_mid_y_mm + cfg.wing_outer_y_margin_mm) * 2.0
    wing_w_fr = (cfg.yaw_front_rear_y_mm + cfg.wing_outer_y_margin_mm) * 2.0
    spine_outer_w = cfg.bay_width_mm + 2.0 * cfg.wall_mm
    nose_x = tot_l / 2.0
    tail_x = -tot_l / 2.0
    fr_x = cfg.yaw_front_rear_x_mm
    nose_shoulder_x = nose_x - 6.0
    fr_corner_x = min(nose_shoulder_x - 0.5, fr_x + 15.0)
    mid_shoulder_x = max(14.0, fr_x - 24.0)
    waist_y = min(tot_w / 2.0 - 4.0, max(wing_w_fr / 2.0 - 2.0, spine_outer_w / 2.0 + 13.0))
    return [
        (nose_shoulder_x, spine_outer_w / 2.0 - 2.0),
        (nose_x, spine_outer_w / 2.0 - 9.0),
        (nose_x, -(spine_outer_w / 2.0 - 9.0)),
        (nose_shoulder_x, -(spine_outer_w / 2.0 - 2.0)),
        (fr_corner_x, -wing_w_fr / 2.0 + 1.0),
        (mid_shoulder_x, -waist_y),
        (16.0, -(tot_w / 2.0 - 2.5)),
        (0.0, -tot_w / 2.0),
        (-18.0, -(tot_w / 2.0 - 2.5)),
        (-mid_shoulder_x, -waist_y),
        (-fr_corner_x, -wing_w_fr / 2.0 + 1.0),
        (-nose_shoulder_x, -(spine_outer_w / 2.0 - 2.0)),
        (tail_x, -(spine_outer_w / 2.0 - 9.0)),
        (tail_x, spine_outer_w / 2.0 - 9.0),
        (-nose_shoulder_x, spine_outer_w / 2.0 - 2.0),
        (-fr_corner_x, wing_w_fr / 2.0 - 1.0),
        (-mid_shoulder_x, waist_y),
        (-18.0, tot_w / 2.0 - 2.5),
        (0.0, tot_w / 2.0),
        (16.0, tot_w / 2.0 - 2.5),
        (mid_shoulder_x, waist_y),
        (fr_corner_x, wing_w_fr / 2.0 - 1.0),
    ]


def _swept_arm_prism(
    x0: float, x1: float, half_y: float, z_min: float, z_max: float, deg_min: float, deg_max: float
) -> bd.Shape:
    """Tek bir 2D polar zarf poligonundan hizli swept-volume kesicisi uretir (250x Box yerine 1 solid!)."""
    r_out = math.hypot(x1, half_y) + 0.4
    ang_pad = math.degrees(math.atan2(half_y, max(1.0, x1)))
    a0 = math.radians(deg_min)
    a1 = math.radians(deg_max)
    pts: List[Tuple[float, float]] = [
        (x0 * math.cos(a0) + half_y * math.sin(a0), x0 * math.sin(a0) - half_y * math.cos(a0)),
        (x1 * math.cos(a0) + half_y * math.sin(a0), x1 * math.sin(a0) - half_y * math.cos(a0)),
    ]
    t_start = math.radians(deg_min - ang_pad)
    t_end = math.radians(deg_max + ang_pad)
    for i in range(1, 10):
        t = t_start + (t_end - t_start) * (i / 10.0)
        pts.append((r_out * math.cos(t), r_out * math.sin(t)))
    pts.extend([
        (x1 * math.cos(a1) - half_y * math.sin(a1), x1 * math.sin(a1) + half_y * math.cos(a1)),
        (x0 * math.cos(a1) - half_y * math.sin(a1), x0 * math.sin(a1) + half_y * math.cos(a1)),
    ])
    with bd.BuildPart() as p:
        with bd.BuildSketch(bd.Plane.XY):
            bd.Polygon(*pts, align=None)
        bd.extrude(amount=(z_max - z_min) / 2.0, both=True)
    return p.part.translate((0.0, 0.0, (z_min + z_max) / 2.0))


def build_chassis_parts(cfg: HexapodCadConfig) -> Dict[str, bd.Shape]:
    """
    LEGO ayrilabilir moduler sasi:
    - chassis_lower (01_CH_LOWER): Duz alt tekne + 6x Yaw drop-in yatagi + sogutma yariklari +
      Sol/Sag kablo kanallari + 4x 5.80mm M3 somun bossu + USB-C/guc anahtari + trapez kilitler
    - visor_pod (02_VISOR_POD): Tak-cikar on sensor kartusu (ToF + MLX90640 + OV2640)
    - brain_tray (03_BRAIN_SLED): Alt kati tamamen kapali yalitım kalkanli elektronik kizagi
    - bus_bridge (03B_BUS_SHELF): Yaw ustu Waveshare Bus Servo Adapter (A) rafi
    - chassis_top (04_CH_TOP_LID): Karbonsuz duz PETG kolay acilir 4-vidali stealth ust kaporta
    - skid_rails (05_SKID_RAILS): Kirlengic gecme TPU alt kizaklar
    """
    specs = get_leg_specs(cfg)
    tot_l = cfg.chassis_total_length_mm
    tot_w = (cfg.yaw_mid_y_mm + cfg.wing_outer_y_margin_mm) * 2.0
    body_h = cfg.wing_body_height_mm                      # 40.8 mm
    split_z = 16.0                                        # Alt tekne (-20.4..+16.0) / Ust kaporta (+16.0..canopy)
    canopy_outer_z = body_h / 2.0 + cfg.canopy_dome_extra_z_mm
    bay_floor_z = -(body_h / 2.0 - cfg.deck_plate_mm)     # -18.0 mm
    canopy_inner_z = canopy_outer_z - cfg.deck_plate_mm

    spine_outer_w = cfg.bay_width_mm + 2.0 * cfg.wall_mm
    nose_x = tot_l / 2.0
    tail_x = -tot_l / 2.0
    is_pi5 = cfg.preset == "pi5"

    # 1. Ana Govde Kabugu + Alt Z=0 Elephant's Foot Pahi
    with bd.BuildPart() as p_hull:
        with bd.BuildSketch(bd.Plane.XY):
            bd.Polygon(*_hull_footprint_pts(cfg), align=None)
        bd.extrude(amount=body_h / 2.0, both=True)
    hull_base = _chamfer_safe(p_hull.part, 1.2)

    # 2. Ust Stealth Kubbe (Flat-top print uyumlu sekizgen kubbe — bacak altın halkalarına +2mm pay bırakır)
    dome_len = min(tot_l - 18.0, cfg.bay_length_mm + 44.0)
    dome_w = max(spine_outer_w + 22.0, min(86.0, tot_w - 22.0)) if not is_pi5 else max(spine_outer_w + 22.0, tot_w - 22.0)
    dome_h = canopy_outer_z - 14.0
    dome_z_mid = 14.0 + dome_h / 2.0
    dome_outer = _chamfer_safe(
        _octagonal_prism(dome_len, dome_w, dome_h, bevel_xy=10.0),
        min(3.0, dome_h * 0.25),
    ).translate((0.0, 0.0, dome_z_mid))

    # Ust kubbe tavanini tamamen duzlestir (tersten basilirken 0 destek!)
    roof_flattener = bd.Box(tot_l + 40.0, tot_w + 40.0, 30.0).translate((0.0, 0.0, canopy_outer_z + 15.0))
    hull_solid = _safe_cut(hull_base + dome_outer, roof_flattener)

    # 3. Ic Hazne (Bay) + Genis Kubbe Ici (Z > 20.5 mm Yaw servolari ustu tamamen acik raf!)
    lower_cav_h = (split_z + 2.0) - bay_floor_z
    lower_cav = _octagonal_prism(cfg.bay_length_mm, cfg.bay_width_mm, lower_cav_h, bevel_xy=5.0).translate(
        (0.0, 0.0, bay_floor_z + lower_cav_h / 2.0)
    )
    xt60_pocket = bd.Box(15.0, 34.0, 16.0).translate((-cfg.lipo_size_mm[0] / 2.0 - 5.5, 0.0, bay_floor_z + 8.5))
    upper_cav_h = canopy_inner_z - 15.5
    upper_cav_top = _octagonal_prism(dome_len - 2.0 * cfg.wall_mm - 4.0, dome_w - 2.0 * cfg.wall_mm - 6.0, max(2.0, upper_cav_h - 6.0), bevel_xy=8.0).translate(
        (0.0, 0.0, 21.5 + max(2.0, upper_cav_h - 6.0) / 2.0)
    )
    upper_cav_low = _octagonal_prism(dome_len - 2.0 * cfg.wall_mm - 4.0, dome_w - 2.0 * cfg.wall_mm - 16.0, 6.5, bevel_xy=8.0).translate(
        (0.0, 0.0, 15.5 + 6.5 / 2.0)
    )
    upper_cav = upper_cav_top + upper_cav_low
    pocket_cutters: List[bd.Shape] = [lower_cav, xt60_pocket, upper_cav]

    # Alttan LiPo cirt-cirt (Velcro) yuvasi + USB-C & Harici KCD1 Guc Salteri (arka kuyruk)
    for vx in (-20.0, +20.0):
        pocket_cutters.append(bd.Box(16.0, 3.4, 4.0).translate((vx, -20.5, bay_floor_z + 2.5)))
        pocket_cutters.append(bd.Box(16.0, 3.4, 4.0).translate((vx, +20.5, bay_floor_z + 2.5)))
    # Alt kat arka duvar (Y=0.0): USB-C (Z=-9.5) + ustte gercek KCD1 (19.2x13.2 mm) guc anahtari & ic hazneye kesintisiz koridor
    usbc_z = -9.5
    usbc_flange_z = -2.4
    kcd1_z = +7.8
    pocket_cutters.append(bd.Box(14.0, 15.0, 7.5).translate((tail_x + 2.0, 0.0, usbc_z)))
    pocket_cutters.append(bd.Box(44.0, 10.6, 7.5).translate((tail_x + 22.0, 0.0, usbc_z)))
    # KCD1-101 guc salteri: 19.2x13.2 mm panel kesiti (2.6 mm tutma duvari) + ic govde cebi + L3/R3 arasi kesintisiz kablo koridoru
    pocket_cutters.append(bd.Box(5.6, 19.2, 13.2).translate((tail_x + 1.4, 0.0, kcd1_z)))
    pocket_cutters.append(bd.Box(14.0, 20.4, 14.2).translate((tail_x + 9.2, 0.0, kcd1_z)))
    pocket_cutters.append(bd.Box(28.0, 10.8, 11.4).translate((tail_x + 28.0, 0.0, kcd1_z - 0.3)))

    # On 02_VISOR_POD surme kartusu yuvasi + Yan Kilitleme Kanallari + On/Arka Merkez Kablo & Soket Koridoru
    pod_slot_cut = bd.Box(17.6, 61.8, 34.4).translate((nose_x, 0.0, -1.0))
    pod_rail_cut_l = bd.Box(5.6, 2.8, 28.0).translate((nose_x - 6.2, +(61.2 / 2.0 + 0.8), +2.0))
    pod_rail_cut_r = bd.Box(5.6, 2.8, 28.0).translate((nose_x - 6.2, -(61.2 / 2.0 + 0.8), +2.0))
    front_wire_corridor = bd.Box(42.0, 22.0, 22.0).translate((nose_x - 25.0, 0.0, +4.5))
    rear_wire_corridor = bd.Box(30.0, 18.0, 20.0).translate((tail_x + 27.0, 0.0, +4.0))
    pocket_cutters.extend([pod_slot_cut, pod_rail_cut_l, pod_rail_cut_r, front_wire_corridor, rear_wire_corridor])

    # 05_SKID_RAILS alt kirlangic (45 deg dovetail) disi kanallari (bay_width=54 -> sy=+-24.3 mm, pil kapagi raylarina 1.1+ mm temiz duvar!)
    for sy in (-cfg.bay_width_mm / 2.0 + 2.7, cfg.bay_width_mm / 2.0 - 2.7):
        with bd.BuildPart() as p_dt_cut:
            with bd.BuildSketch(bd.Plane.YZ):
                bd.Polygon((-2.65, -20.8), (+2.65, -20.8), (+3.45, -18.85), (-3.45, -18.85), align=None)
            bd.extrude(amount=(cfg.bay_length_mm - 16.0) / 2.0, both=True)
        pocket_cutters.append(p_dt_cut.part.translate((0.0, sy, 0.0)))

    # Alttan vidasiz, destek-siz 41° >< kirlangic rayli + cift compliant mandalli 3S LiPo pil kapagi yuvasi
    # Aciklik pil zarfina (+0.4/-0.6mm) tam uyar; arka XT60 ve JST-XH %100 dolu 2.4mm taban ustunde kapali kalir!
    lx_bat, ly_bat = cfg.lipo_size_mm[0], cfg.lipo_size_mm[1]
    hatch_open_x0 = -lx_bat / 2.0 - 0.4         # -38.4 mm (compact)
    hatch_open_x1 = +lx_bat / 2.0 + 0.6         # +38.6 mm (compact)
    hatch_open_y = ly_bat / 2.0 + 0.2           # 18.2 mm
    hatch_groove_depth = 1.05                   # 41.2° (<45° self-supporting!), skid dovetail duvar >= 1.74 mm
    hatch_slide = 8.0                           # Tek el drop-in -> +8.0 mm ileri surgu kilit!
    hatch_lug_len = 8.0
    hatch_slot_len = hatch_lug_len + 0.6        # 8.6 mm drop-in boslugu (kapak etegi altinda %100 gizli!)
    hatch_lug_xs = (
        -round(lx_bat * 0.315, 1),              # -23.9 mm -> lug [-27.9, -19.9], open [-35.9, -27.9]
        +round(lx_bat * 0.315, 1),              # +23.9 mm -> lug [+19.9, +27.9], open [+11.9, +19.9]
    )
    hatch_bot_z = -body_h / 2.0                 # -20.4 mm
    hatch_mid_z = hatch_bot_z + 1.2             # -19.2 mm
    hatch_top_z = bay_floor_z                   # -18.0 mm

    lipo_hatch_cut = bd.Box(
        hatch_open_x1 - hatch_open_x0, hatch_open_y * 2.0, 5.0
    ).translate(((hatch_open_x0 + hatch_open_x1) / 2.0, 0.0, hatch_mid_z))
    pocket_cutters.append(lipo_hatch_cut)

    # Sol/Sag 41° kum saati (><) erkek-disi kilitleme kanallari (+Z ve -Z her iki yonde pozitif kilit, 0 destek!)
    rail_x_len = (hatch_open_x1 - hatch_open_x0) + 0.2
    rail_x_mid = (hatch_open_x0 + hatch_open_x1) / 2.0
    for sy_side in (-1.0, 1.0):
        gy0 = sy_side * (hatch_open_y - 0.1)
        gy1 = sy_side * (hatch_open_y + hatch_groove_depth)
        gy_base = sy_side * (hatch_open_y - 0.1)
        pts_yz = (
            [(gy_base, hatch_bot_z - 0.2), (gy1, hatch_mid_z), (gy_base, hatch_top_z + 0.2)]
            if sy_side > 0
            else [(gy_base, hatch_top_z + 0.2), (gy1, hatch_mid_z), (gy_base, hatch_bot_z - 0.2)]
        )
        with bd.BuildPart() as p_hg:
            with bd.BuildSketch(bd.Plane.YZ):
                bd.Polygon(*pts_yz, align=None)
            bd.extrude(amount=rail_x_len / 2.0, both=True)
        pocket_cutters.append(p_hg.part.translate((rail_x_mid, 0.0, 0.0)))
        # Disi ray icindeki kapali-gorunmez drop-in yuvalari (kapak etegi altinda %100 gizlenir!)
        for lx_c in hatch_lug_xs:
            drop_x_c = lx_c - hatch_slide
            pocket_cutters.append(
                bd.Box(hatch_slot_len, hatch_groove_depth + 0.2, 4.0).translate(
                    (drop_x_c, sy_side * (hatch_open_y + (hatch_groove_depth - 0.1) / 2.0), hatch_mid_z)
                )
            )

    # On kenar (+X) 41° >< kilit cebi (burun dilini +Z/-Z kilitleyerek sarkmayi sifirlar, 0 destek!)
    with bd.BuildPart() as p_fg:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(
                (hatch_open_x1 - 0.1, hatch_bot_z - 0.2),
                (hatch_open_x1 + hatch_groove_depth, hatch_mid_z),
                (hatch_open_x1 - 0.1, hatch_top_z + 0.2),
                align=None,
            )
        bd.extrude(amount=11.4, both=True)
    pocket_cutters.append(p_fg.part)

    # Arka dolu zemin (-X, XT60/JST-XH altinda 1.2mm kapali PETG kalkanli!) kor V-detent mandal yuvalari (0 delik!)
    detent_x = hatch_open_x0 - 4.6               # -43.0 mm (compact)
    for dy_det in (-4.5, +4.5):
        with bd.BuildPart() as p_det:
            with bd.BuildSketch(bd.Plane.XZ):
                bd.Polygon(
                    (detent_x - 1.3, hatch_bot_z - 0.2),
                    (detent_x + 1.3, hatch_bot_z - 0.2),
                    (detent_x, hatch_bot_z + 1.20),
                    align=None,
                )
            bd.extrude(amount=2.3, both=True)
        pocket_cutters.append(p_det.part.translate((0.0, dy_det, 0.0)))

    # Sol/Sag CH1-L ve CH2-R kablo kanallari + Yaw Servo Yuvalari + Sogutma Yarigi
    gold_rings_bot: List[bd.Shape] = []
    top_wing_cutters: List[bd.Shape] = []
    for sp in specs:
        # Yaw drop-in cep (STS3215 govde Z=-18.2..+18.2 icin +0.5 mm baski payi ile Z=-18.3..+18.7)
        servo_pocket = (
            bd.Box(SERVO.body_length_mm + 0.6, SERVO.body_width_mm + 0.6, 37.0)
            .translate((-11.25, 0.0, 0.2))
            .rotate(bd.Axis.Z, sp.servo_orient_deg)
            .translate((sp.yaw_x, sp.yaw_y, 0.0))
        )
        servo_flange_pocket = (
            bd.Box(SERVO.body_length_mm + 2.2, SERVO.body_width_mm + 1.6, 13.9)
            .translate((-11.25, 0.0, 11.75))
            .rotate(bd.Axis.Z, sp.servo_orient_deg)
            .translate((sp.yaw_x, sp.yaw_y, 0.0))
        )
        # Servo -X arka fis koridoru (plug Z=-15..+7 icin Z=-16..+12 tam acik!) + kasa sogutma hava yarigi
        rear_plug_cut = (
            bd.Box(PRINT_FIT.servo_rear_plug_clear_mm + 2.0, 19.0, 28.0)
            .translate((-33.95 - (PRINT_FIT.servo_rear_plug_clear_mm + 2.0) / 2.0, 0.0, -2.0))
            .rotate(bd.Axis.Z, sp.servo_orient_deg)
            .translate((sp.yaw_x, sp.yaw_y, 0.0))
        )
        cool_vent = (
            bd.Box(18.0, 32.0, 12.0)
            .translate((-15.0, 0.0, 0.0))
            .rotate(bd.Axis.Z, sp.servo_orient_deg)
            .translate((sp.yaw_x, sp.yaw_y, -2.0))
        )
        # Coxa ust/alt plaka dairesi YALNIZCA |Z|>=17.5..21.2'da kesilir (ust kapak Z>21.2 duvarini delmez!)
        yaw_c_clearance = bd.Compound([
            bd.Cylinder(20.0, 3.7).translate((sp.yaw_x, sp.yaw_y, +19.35)),
            bd.Cylinder(20.0, 10.0).translate((sp.yaw_x, sp.yaw_y, -22.5)),
        ])
        d_min, d_max = (-10.0, +30.0) if sp.name == "L1" else ((-30.0, +10.0) if sp.name == "R1" else (-30.0, +30.0))
        a_min, a_max = sp.base_yaw_deg + d_min - 2.0, sp.base_yaw_deg + d_max + 2.0
        wing_sweeps: List[bd.Shape] = [
            _swept_arm_prism(-14.0, 28.0, 19.0, +17.5, +21.2, a_min, a_max).translate((sp.yaw_x, sp.yaw_y, 0.0)),
            _swept_arm_prism(-14.0, 28.0, 19.0, -27.0, -17.5, a_min, a_max).translate((sp.yaw_x, sp.yaw_y, 0.0)),
            _swept_arm_prism(+12.0, 46.0, 19.0, +9.5, +26.5, a_min, a_max).translate((sp.yaw_x, sp.yaw_y, 0.0)),
            _swept_arm_prism(+12.0, 46.0, 19.0, -26.5, -9.5, a_min, a_max).translate((sp.yaw_x, sp.yaw_y, 0.0)),
            _swept_arm_prism(+12.0, 50.0, 19.0, -(body_h / 2.0 + 6.0), +(body_h / 2.0 + 6.0), a_min, a_max).translate((sp.yaw_x, sp.yaw_y, 0.0)),
        ]
        if sp.name in ("L2", "R2"):
            # L2/R2 dis agizdaki 2 mm kopuk kenar seridini temizle (servo 3 ic/yan duvardan saglam tutulur)
            wing_sweeps.append(bd.Box(26.0, 8.0, body_h + 12.0).translate((0.0, sp.side_sign * 63.0, 0.0)))
        wing_slot = bd.Compound(wing_sweeps)
        top_coxa_clear = bd.Compound([
            bd.Cylinder(19.6, 6.0).translate((sp.yaw_x, sp.yaw_y, +20.2)),
            _swept_arm_prism(-14.0, 25.0, 17.8, +17.8, +21.2, a_min, a_max).translate((sp.yaw_x, sp.yaw_y, 0.0)),
        ])
        top_wing_cutters.append(top_coxa_clear)
        # Yan ic kablo kanalina baglanti olugu (CH1-L / CH2-R — vida bossu Y=40.5'ten ayri Y=31.2 kanalinda)
        side_y = sp.side_sign * (cfg.bay_width_mm / 2.0 + 4.2)
        raceway_cut = bd.Box(max(14.0, abs(sp.yaw_x) + 6.0), PRINT_FIT.cable_groove_w_mm, 14.0).translate(
            (sp.yaw_x * 0.42, side_y, 9.0)
        )
        pocket_cutters.extend([servo_pocket, servo_flange_pocket, rear_plug_cut, cool_vent, yaw_c_clearance, wing_slot, raceway_cut])
        gold_rings_bot.append(
            (bd.Cylinder(12.2, 1.4) - bd.Cylinder(9.5, 2.5)).translate((sp.yaw_x, sp.yaw_y, -body_h / 2.0 - 0.1))
        )

    # Kose M3 Vida Boslari (Daraltilan dome_w ile hizali, kablo kanallarindan ayri Y=+-36.5)
    lid_bolt_y = 36.5 if not is_pi5 else 40.5
    lid_bolt_xy = [
        (cfg.bay_length_mm * 0.43, lid_bolt_y),
        (cfg.bay_length_mm * 0.43, -lid_bolt_y),
        (-cfg.bay_length_mm * 0.43, lid_bolt_y),
        (-cfg.bay_length_mm * 0.43, -lid_bolt_y),
    ]
    # Hizalama trapezleri (lid_bolt_xy ile ayni Y=+-36.5 saglam duvar hizasinda -> 100% govdeye kaynar!)
    trap_pts = [(+26.0, +lid_bolt_y), (+26.0, -lid_bolt_y), (-26.0, +lid_bolt_y)]

    hollow_hull = _safe_cut(hull_solid, bd.Compound(pocket_cutters))
    lower_splitter = bd.Box(tot_l + 60.0, tot_w + 60.0, 140.0).translate((0.0, 0.0, split_z + 70.0))
    upper_splitter = bd.Box(tot_l + 60.0, tot_w + 60.0, 140.0).translate((0.0, 0.0, split_z - 70.0))

    chassis_lower = _safe_cut(hollow_hull, lower_splitter)
    chassis_top = _safe_cut(hollow_hull, upper_splitter)

    # M3 hibrit somun/insert bosslari + cevre lamba-zivana dudagi + trapez kilitler + kapak vida sutunlari
    bosses_lower: List[bd.Shape] = []
    bosses_top: List[bd.Shape] = []
    lower_holes: List[bd.Shape] = []
    top_holes: List[bd.Shape] = list(top_wing_cutters)
    lid_fasteners: List[bd.Shape] = []
    brass_inserts_lower: List[bd.Shape] = []
    brass_inserts_visor: List[bd.Shape] = []
    brass_inserts_tray: List[bd.Shape] = []
    brass_inserts_shelf: List[bd.Shape] = []
    fasteners_tray: List[bd.Shape] = []
    fasteners_shelf: List[bd.Shape] = []
    m3_insert_proto = build_brass_heat_set_insert(outer_d=4.10, inner_d=2.50, length=4.0)
    m25_insert_proto = build_brass_heat_set_insert(outer_d=3.45, inner_d=2.05, length=4.0)
    m25_insert_short = build_brass_heat_set_insert(outer_d=3.45, inner_d=2.05, length=2.3)
    m3_lid_screw = build_din912_screw(nominal_d=3.0, length=25.0)
    m25_sled_screw = build_din912_screw(nominal_d=2.5, length=6.0, head_h_override=1.8)
    m25_shelf_screw = build_din912_screw(nominal_d=2.5, length=12.0, head_h_override=1.8)
    pillar_h = canopy_outer_z - split_z - 0.6
    pillar_z_mid = split_z + pillar_h / 2.0
    for side_v in (-1.0, 1.0):
        # 02_VISOR_POD yanlarinda ince tutucu yanak duvarlari + dikey tik-oturma kizak kanali (Y=+-30.9..+-32.5 -> L1 temiz!)
        cheek = _chamfer_safe(
            bd.Box(6.8, 1.6, 28.0), 0.35
        ).translate((nose_x - 5.8, side_v * (61.2 / 2.0 + 1.1), -0.5))
        bosses_lower.append(cheek)
        lower_holes.append(
            bd.Box(5.6, 2.6, 28.5).translate((nose_x - 6.2, side_v * (61.2 / 2.0 + 0.8), +2.0))
        )
        # On kenarda 0.8 mm tik-kilitleme tirnagi (vizorun one kaymasini onler)
        snap_nib = _chamfer_safe(bd.Box(1.4, 0.9, 6.0), 0.25).translate(
            (nose_x - 2.6, side_v * (61.2 / 2.0 + 0.15), +1.0)
        )
        bosses_lower.append(snap_nib)

    for bx, by in lid_bolt_xy:
        bosses_lower.append(bd.Cylinder(4.6, 22.0).translate((bx, by, split_z - 11.0)))
        lower_holes.append(bd.Cylinder(PRINT_FIT.m3_insert_bore_d_mm / 2.0, 10.0).translate((bx, by, split_z - 4.0)))

        # Ust kapak ici vida sutunu (vidayi sikinca kubbe ezilmez!) + ust havsa cebi (taban Z = canopy_outer_z - 3.4)
        bosses_top.append(bd.Cylinder(4.4, pillar_h).translate((bx, by, pillar_z_mid)))
        top_holes.append(bd.Cylinder(PRINT_FIT.m3_clearance_d_mm / 2.0, pillar_h + 6.0).translate((bx, by, pillar_z_mid + 1.0)))
        top_holes.append(bd.Cylinder(3.15, 4.0).translate((bx, by, canopy_outer_z - 1.4)))
        lid_fasteners.append(m3_lid_screw.translate((bx, by, canopy_outer_z - 3.4)))
        brass_inserts_lower.append(m3_insert_proto.translate((bx, by, split_z - 0.1)))

    # 6x Yaw STS3215 govde sabitleme (her servo cebinin ic arka duvarinda govdeye gomulu M2.5 vida bossu - disari tasan cikinti YOK!)
    top_wing_cutters: List[bd.Shape] = []
    for sp in specs:
        # L3/R3 arka-ic boss'unu (-76.8, +-8.9) KCD1-101 anahtar odasindan kurtarip dis yan duvara (-80.0, +-14.8) tasi
        if sp.name in ("L3", "R3"):
            yaw_world_pts = [(-80.0, sp.side_sign * 14.8), (-51.2, sp.side_sign * 8.9)]
            for wx, wy in yaw_world_pts:
                bosses_lower.append(bd.Cylinder(3.0, 11.0).translate((wx, wy, split_z - 5.5)))
                lower_holes.append(bd.Cylinder(PRINT_FIT.m25_insert_bore_d_mm / 2.0, 7.0).translate((wx, wy, split_z - 3.0)))
                brass_inserts_lower.append(m25_insert_proto.translate((wx, wy, split_z - 0.1)))
        else:
            yaw_boss_pts = [(-37.6, -12.8), (-37.6, +12.8)]
            for lx, ly in yaw_boss_pts:
                boss = (
                    bd.Cylinder(3.0, 11.0)
                    .translate((lx, ly, split_z - 5.5))
                    .rotate(bd.Axis.Z, sp.servo_orient_deg)
                    .translate((sp.yaw_x, sp.yaw_y, 0.0))
                )
                pilot = (
                    bd.Cylinder(PRINT_FIT.m25_insert_bore_d_mm / 2.0, 7.0)
                    .translate((lx, ly, split_z - 3.0))
                    .rotate(bd.Axis.Z, sp.servo_orient_deg)
                    .translate((sp.yaw_x, sp.yaw_y, 0.0))
                )
                bosses_lower.append(boss)
                lower_holes.append(pilot)
                brass_inserts_lower.append(
                    m25_insert_proto.translate((lx, ly, split_z - 0.1))
                    .rotate(bd.Axis.Z, sp.servo_orient_deg)
                    .translate((sp.yaw_x, sp.yaw_y, 0.0))
                )
        # Servo arka fis koridoru icindeki M3 boss etegini temizle (M3 insert Y=36.5'e dokunmaz)
        lower_holes.append(
            bd.Box(PRINT_FIT.servo_rear_plug_clear_mm + 2.0, 19.0, 28.0)
            .translate((-33.95 - (PRINT_FIT.servo_rear_plug_clear_mm + 2.0) / 2.0, 0.0, -2.0))
            .rotate(bd.Axis.Z, sp.servo_orient_deg)
            .translate((sp.yaw_x, sp.yaw_y, 0.0))
        )

    # 03_BRAIN_SLED taban sabitleme kuleleri (4x M2.5, kizagin tam dolu kosesinde (+-42.0, +-18.0)) + 02_VISOR_POD alt kilit delikleri
    sled_bot_z_pre = bay_floor_z + cfg.lipo_size_mm[2] + 1.5
    sled_mount_pts = [(-42.0, -18.0), (+42.0, -18.0), (-42.0, +18.0), (+42.0, +18.0)]
    sled_pillar_h = sled_bot_z_pre - bay_floor_z
    for sx, sy in sled_mount_pts:
        bosses_lower.append(bd.Cylinder(3.6, sled_pillar_h).translate((sx, sy, bay_floor_z + sled_pillar_h / 2.0)))
        lower_holes.append(bd.Cylinder(PRINT_FIT.m25_insert_bore_d_mm / 2.0, 7.0).translate((sx, sy, sled_bot_z_pre - 3.0)))
        brass_inserts_lower.append(m25_insert_proto.translate((sx, sy, sled_bot_z_pre - 0.05)))
        fasteners_tray.append(m25_sled_screw.translate((sx, sy, sled_bot_z_pre + 2.4)))
    # 02_VISOR_POD alt kilit kulaklari (X<=90.0 dis ayak izi degismez, 180mm tabla uyumlu, M2.5 cevre %100 dolu!)
    visor_mount_x = nose_x - 3.8  # 86.2 mm: +X kenara 2.43 mm et, 02_VISOR_POD arkaya 2.95 mm et!
    for vy in (-24.0, +24.0):
        vy_sign = 1.0 if vy > 0 else -1.0
        ear_y_mid = vy_sign * 23.6
        visor_ear = bd.Box(8.2, 8.0, 2.6).translate((nose_x - 4.1, ear_y_mid, -19.1))
        # Dis +X<=90.0, |Y|<=27.4 govde omuz siniri icinde tut; kose pahi (90.0, +-27.4) dis kenarda temiz
        ear_clip = bd.Box(9.0, 9.0, 4.0).translate((nose_x - 4.5, vy_sign * 22.9, -19.1))
        bosses_lower.append(visor_ear & ear_clip)
        lower_holes.append(bd.Cylinder(PRINT_FIT.m25_clearance_d_mm / 2.0, 8.0).translate((visor_mount_x, vy, -18.5)))
        brass_inserts_visor.append(m25_insert_proto.rotate(bd.Axis.X, 180.0).translate((visor_mount_x, vy, -17.55)))

    # Ortalanmis arka USB-C girinti cebi (KCD1 altinda 1.2 mm temiz bar!) + 2x M2x6mm vidali TPU esnek kapak montaj delikleri
    lower_holes.append(bd.Box(4.0, 18.0, 14.5).translate((tail_x + 2.0, 0.0, usbc_z + 2.25)))
    for sy_m2 in (-5.0, +5.0):
        lower_holes.append(
            bd.Cylinder(0.825, 7.0, rotation=(0, 90, 0)).translate((tail_x + 7.0, sy_m2, usbc_flange_z))
        )

    chassis_lower = _safe_cut(chassis_lower + bd.Compound(bosses_lower), bd.Compound(lower_holes))

    # LiPo 4-pin JST-XH denge kablosu yan tutucu klipsi (alt kasa ici sol yan duvar)
    jst_clip = bd.Box(7.0, 4.2, 5.5).translate((-18.0, +cfg.bay_width_mm / 2.0 - 2.1, -6.0))
    jst_slot = bd.Box(8.0, 2.2, 3.0).translate((-18.0, +cfg.bay_width_mm / 2.0 - 2.6, -5.0))
    chassis_lower = _safe_cut(chassis_lower + jst_clip, jst_slot)

    # Cevre lamba-zivana (Lip & Groove) + 2mm TPU sızdırmazlık conta kanalı
    lip_outer = _octagonal_prism(dome_len - 3.0, dome_w - 3.6, 2.2, bevel_xy=9.0)
    lip_inner = _octagonal_prism(dome_len - 6.6, dome_w - 7.2, 3.4, bevel_xy=8.0)
    lip_ring_raw = _safe_cut(lip_outer, lip_inner).translate((0.0, 0.0, split_z + 1.0))
    # Lamba-zivanayi sadece saglam yan/arka/on ceperlerde tut (servo/vizor/boss bolgelerini kes)
    lip_keep_mask = bd.Compound([
        bd.Box(44.0, 12.0, 8.0).translate((0.0, +(dome_w / 2.0 - 3.2), split_z + 1.0)),
        bd.Box(44.0, 12.0, 8.0).translate((0.0, -(dome_w / 2.0 - 3.2), split_z + 1.0)),
        bd.Box(10.0, 44.0, 8.0).translate((-(dome_len / 2.0 - 3.0), 0.0, split_z + 1.0)),
    ])
    lip_ring = lip_ring_raw & lip_keep_mask
    lip_ring = _safe_cut(lip_ring, bd.Compound(pocket_cutters + bosses_lower))
    chassis_lower = chassis_lower + lip_ring

    groove_outer = _octagonal_prism(dome_len - 2.3, dome_w - 2.9, 3.0, bevel_xy=9.0)
    groove_inner = _octagonal_prism(dome_len - 7.3, dome_w - 7.9, 3.8, bevel_xy=8.0)
    groove_ring = (_safe_cut(groove_outer, groove_inner).translate((0.0, 0.0, split_z + 1.2))) & lip_keep_mask
    top_holes.append(groove_ring)

    # Saha koruma (IP54): acik yan havalandirma yariklari yerine yalniz ESP32-S3 BOOT/RESET + LED isik borusu delikleri
    if not is_pi5:
        top_holes.append(bd.Cylinder(1.2, 8.0).translate((-40.0, -6.0, canopy_outer_z - 1.0)))  # BOOT/RESET pin erisimi
        top_holes.append(bd.Cylinder(1.4, 8.0).translate((-9.0, -6.0, canopy_outer_z - 1.0)))   # RGB durum LED penceresi

    for tx, ty in trap_pts:
        chassis_lower = chassis_lower + build_trapezoid_key(9.0, 4.4, 3.0, clear=0.0).translate((tx, ty, split_z - 0.5))
        top_holes.append(build_trapezoid_key(9.0, 4.4, 3.0, clear=PRINT_FIT.dovetail_clear_mm).translate((tx, ty, split_z - 0.6)))

    # Yan ToF Sensor Yuvalari (04_CH_TOP_LID ust kaporta X=+28mm L1-L2 bacak arasi acik koridor!)
    side_eaves: List[bd.Shape] = []
    side_tof_bezels: List[bd.Shape] = []
    side_tof_lenses: List[bd.Shape] = []
    side_tof_x = 28.0
    side_tof_z = split_z + 7.2
    for side in (-1.0, 1.0):
        # 1. Kaporta yan duvarina gomulu sleek sensor yuvasi (bacak plakalarinin ustunde Z=20.2..27.8!)
        eave = _chamfer_safe(bd.Box(19.2, 4.4, 12.6), 0.7).translate(
            (side_tof_x, side * (dome_w / 2.0 + 0.2), side_tof_z - 0.1)
        )
        side_eaves.append(eave)
        # 2. Sensor PCB + header cebi + ic I2C kablo gecis kanali (top_holes icine eklenerek kaportadan oyulur)
        side_pcb_cut = bd.Box(16.4, 8.6, 13.4).translate(
            (side_tof_x, side * (dome_w / 2.0 - 0.6), side_tof_z)
        )
        side_wire_cut = bd.Box(8.5, 10.0, 9.0).translate(
            (side_tof_x, side * (dome_w / 2.0 - 4.0), side_tof_z - 0.5)
        )
        top_holes.extend([side_pcb_cut, side_wire_cut])
        # 3. Ince yatay titanyum cerceve (bezel) ve cyan VL53L8CX optik pencere (Z=24.0 -> bacak ustu!)
        s_bezel = (
            bd.Box(16.0, 1.6, 7.6) - bd.Box(13.0, 3.6, 5.2)
        ).translate((side_tof_x, side * (dome_w / 2.0 + 2.0), side_tof_z + 0.8))
        s_lens = bd.Box(12.8, 1.2, 5.0).translate(
            (side_tof_x, side * (dome_w / 2.0 + 2.2), side_tof_z + 0.8)
        )
        side_tof_bezels.append(s_bezel)
        side_tof_lenses.append(s_lens)

    # Ust Kapak On-Orta Yukari Bakan ST VL53L8CX Tavan ToF Penceresi (X=+36mm) + On Alinda MLX90640 Termal Kamera Podu (X=+70mm)
    top_tof_x = 36.0
    top_tof_pcb_cut = bd.Box(13.0, 16.2, 5.5).translate((top_tof_x, 0.0, canopy_outer_z - 3.5))
    top_tof_opt_cut = bd.Box(9.8, 12.8, 8.0).translate((top_tof_x, 0.0, canopy_outer_z - 1.5))
    top_tof_wire_groove = bd.Box(16.0, 4.6, 3.2).rotate(bd.Axis.Z, -38.0).translate((29.5, +8.0, canopy_inner_z - 0.6))
    top_holes.extend([top_tof_pcb_cut, top_tof_opt_cut, top_tof_wire_groove])

    # On Alinda MLX90640 Termal Kamera Yuvasi (Gercek Adafruit 4469 STEP 25.4x17.8x11.7 mm sigar, tavan >= 2.4 mm & Waveshare >= 2.5 mm!)
    mlx_boss_x = dome_len / 2.0 - 1.5  # +69.5 mm
    mlx_boss_z = 28.5
    mlx_lens_z = 27.15
    with bd.BuildPart() as p_mlx_boss:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(
                (mlx_boss_x - 6.0, 17.3),
                (mlx_boss_x + 4.5, 20.5),
                (mlx_boss_x + 4.5, 36.2),
                (mlx_boss_x - 6.0, 37.3),
                align=None,
            )
        bd.extrude(amount=14.8, both=True)
    mlx_lid_boss = _chamfer_safe(p_mlx_boss.part, 0.8)
    side_eaves.append(mlx_lid_boss)
    mlx_lid_pcb_cut = bd.Box(6.6, 26.2, 18.8).translate((65.8, 0.0, 27.5))       # X[62.5..69.1], gercek STEP + CI proxy 0.00 mm3!
    mlx_lid_lens_cut = bd.Cylinder(5.8, 14.0, rotation=(0, 90, 0)).translate((mlx_boss_x + 1.5, 0.0, 27.8))  # Z[22.0..33.6]
    mlx_lid_wire_cut = bd.Box(7.0, 25.4, 8.0).translate((63.5, 0.0, 27.5))
    top_holes.extend([mlx_lid_pcb_cut, mlx_lid_lens_cut, mlx_lid_wire_cut])
    # Aerospace V-chevron top-lid cooling grooves + dorsal center spine channel + dual diagnostic LED light-pipes
    for cx in (+16.0, +4.0, -8.0):
        for side_g in (-1.0, 1.0):
            top_holes.append(
                _chamfer_safe(bd.Box(16.0, 2.2, 1.4), 0.25)
                .rotate(bd.Axis.Z, side_g * 28.0)
                .translate((cx, side_g * 22.5, canopy_outer_z - 0.35))
            )
    top_holes.append(
        _chamfer_safe(bd.Box(38.0, 10.4, 1.2), 0.25).translate((+6.0, 0.0, canopy_outer_z - 0.35))
    )
    # SYS (sol +Y) ve WARN (sag -Y) cift ikaz durum LED isik kanallari (X=-4.0, Y=+-4.2)
    for dy_led in (+4.2, -4.2):
        top_holes.append(bd.Cylinder(0.9, 6.0).translate((-4.0, dy_led, canopy_outer_z - 1.5)))
    # Transverse rear armor grooves (yalnizca gercek 4x lid_bolt_xy deligi birakildi)
    for gx in (-22.0, -27.5):
        top_holes.append(
            _chamfer_safe(bd.Box(2.0, 32.0, 1.4), 0.25).translate((gx, 0.0, canopy_outer_z - 0.35))
        )
    # Rear low-profile finger-grip recess for safe lifting without stressing servos
    top_holes.append(
        _chamfer_safe(bd.Box(8.0, 26.0, 3.0), 0.8).translate((-45.0, 0.0, canopy_outer_z - 0.8))
    )

    chassis_top = _safe_cut(chassis_top + bd.Compound(side_eaves + bosses_top), bd.Compound(top_holes))

    # Parca kodlari kabartmasi (01-CH-BOT & 04-CH-TOP)
    chassis_lower = _apply_deboss(chassis_lower, "01-CH-BOT  ▲FWD", (0.0, 0.0, bay_floor_z + 0.35), font_size=4.5, depth=0.6)
    chassis_lower = _apply_deboss(chassis_lower, "CH1-L", (0.0, cfg.bay_width_mm / 2.0 + 4.8, split_z - 0.35), font_size=3.2, depth=0.6)
    chassis_lower = _apply_deboss(chassis_lower, "CH2-R", (0.0, -(cfg.bay_width_mm / 2.0 + 4.8), split_z - 0.35), font_size=3.2, depth=0.6)
    chassis_top = _apply_deboss(chassis_top, "SPIDER-LAB 04-TOP", (-cfg.bay_length_mm * 0.25, 0.0, canopy_outer_z - 0.35), font_size=3.8, depth=0.6)

    # 4. 02_VISOR_POD (Arka duz yuzeyde desteksiz baski! Cam sifir bosluk + 18x LED arka destek + OV2640 FPC acik + ToF 45x45 temiz + pozitif sensor tutucu!)
    bezel_pln = bd.Plane(origin=(0.0, 0.0, 0.0), x_dir=(0, 1, 0), z_dir=(1, 0, 0))
    pod_raw = bd.Box(17.0, 61.2, 33.2).translate((nose_x, 0.0, -1.0))
    # Baski tabaninda (X=81.5) 0.45 mm elephant's-foot pahi; on/yan kenarlarda 1.4 mm pah (overhang 0!)
    pod_front_edges = [e for e in pod_raw.edges() if e.bounding_box().min.X > nose_x + 8.4]
    pod_rear_edges = [e for e in pod_raw.edges() if e.bounding_box().max.X < nose_x - 8.4]
    pod_block = pod_raw
    try:
        pod_block = bd.chamfer(pod_front_edges, length=1.4)
    except Exception:
        pass
    try:
        pod_block = bd.chamfer(pod_rear_edges, length=PRINT_FIT.elephants_foot_chamfer_mm)
    except Exception:
        pass
    f1_slices: List[bd.Shape] = [
        bd.Box(8.0, 66.0, 6.0).rotate(bd.Axis.Y, sz * 42.0).translate((nose_x + 9.2, 0.0, sz * 17.5 - 1.0))
        for sz in (-1.0, 1.0)
    ]
    fwd_guard = bd.Box(30.0, 80.0, 50.0).translate((nose_x + 16.0, 0.0, 0.0))
    tof_y = 19.2 if not is_pi5 else 23.2
    tof_yaw = 10.0
    for side in (-1.0, 1.0):
        # Yan pah yalnizca F1 cercevenin (Y=+-28.6) disinda baslar; cerceve ve cam 360 deg tam oturur!
        f1_slices.append(
            (bd.Box(12.0, 10.0, 42.0).translate((+6.0, side * 5.0, 0.0)).rotate(bd.Axis.Z, side * 32.0).translate((nose_x + 5.8, side * 29.2, -1.0)))
            & fwd_guard
        )
    pod_base = _safe_cut(pod_block, bd.Compound(f1_slices))

    # Yan gecme kizak raylari + ust kapak kilitleme dudagi (arka yuzey X=81.5 tabla ile tam duz -> 0 overhang!)
    pod_rail_l = _chamfer_safe(bd.Box(4.6, 2.2, 25.0).translate((nose_x - 6.2, +(61.2 / 2.0 + 0.7), +1.5)), 0.30)
    pod_rail_r = _chamfer_safe(bd.Box(4.6, 2.2, 25.0).translate((nose_x - 6.2, -(61.2 / 2.0 + 0.7), +1.5)), 0.30)
    pod_top_lip = _chamfer_safe(bd.Box(6.9, 52.0, 1.8).translate((nose_x - 5.05, 0.0, +15.1)), 0.35)
    pod_shell = pod_base + pod_rail_l + pod_rail_r + pod_top_lip

    # Gercek Cam Oturma Basamagi (Glass Rebate): raf tam X=97.50 -> f1_front_glass (97.50..98.40) 0.00 mm sifir bosluk!
    with bd.BuildPart() as p_rebate_cut:
        with bd.BuildSketch(bezel_pln.offset(nose_x + 7.5)):
            with bd.Locations((0.0, -0.5)):
                bd.RectangleRounded(55.8, 23.8, radius=3.3)
        bd.extrude(amount=4.0)
    with bd.BuildPart() as p_inner_win:
        with bd.BuildSketch(bezel_pln.offset(nose_x + 5.8)):
            with bd.Locations((0.0, -0.5)):
                bd.RectangleRounded(51.4, 19.4, radius=2.5)
        bd.extrude(amount=1.8)

    # Merkez OV2640 RGB Kamera Cebi + FPC Serit Kanali (40 deg uclu) + 37 deg Desteksiz Optik Huni (arka-asagi baskida 0 overhang!)
    cam_hole = bd.Cylinder(4.7, 9.0, rotation=(0, 90, 0)).translate((nose_x + 3.8, 0.0, +1.0))
    cam_pcb_pocket = bd.Box(6.05, 15.6, 14.4).translate((nose_x - 5.675, 0.0, +1.0))  # X[81.3..87.35]
    with bd.BuildPart() as p_fpc_slot:
        with bd.BuildSketch(bezel_pln.offset(nose_x - 8.9)):
            with bd.Locations((0.0, -7.7)):
                bd.Rectangle(10.0, 5.4)
        with bd.BuildSketch(bezel_pln.offset(nose_x - 3.7)):
            with bd.Locations((0.0, -7.7)):
                bd.Rectangle(10.0, 5.4)
        with bd.BuildSketch(bezel_pln.offset(nose_x - 2.6)):
            with bd.Locations((0.0, -5.8)):
                bd.Rectangle(9.6, 1.8)
        bd.loft(ruled=True)
    cam_fpc_slot = p_fpc_slot.part  # X[81.1..86.3..87.4], arka-alt acik, on yuzu 30 deg egimli -> 0 overhang!
    with bd.BuildPart() as p_cam_funnel:
        with bd.BuildSketch(bezel_pln.offset(nose_x - 2.75)):
            with bd.Locations((0.0, +1.0)):
                bd.Rectangle(15.6, 14.4)
        with bd.BuildSketch(bezel_pln.offset(nose_x + 1.55)):
            with bd.Locations((0.0, +1.0)):
                bd.Rectangle(9.4, 9.4)
        bd.loft()
    with bd.BuildPart() as p_cam_flare:
        with bd.BuildSketch(bezel_pln.offset(nose_x + 4.4)):
            with bd.Locations((0.0, +1.0)):
                bd.Circle(4.7)
        with bd.BuildSketch(bezel_pln.offset(nose_x + 6.0)):
            with bd.Locations((0.0, +1.0)):
                bd.Circle(5.6)
        bd.loft()

    visor_cutters = [
        p_rebate_cut.part, p_inner_win.part,
        cam_hole, cam_pcb_pocket, cam_fpc_slot, p_cam_funnel.part, p_cam_flare.part,
    ]
    # M2.5 yatay insert delikleri (baski yonunde +X tepe noktalı damla profili -> 0 overhang!)
    m25_r = PRINT_FIT.m25_insert_bore_d_mm / 2.0
    s45 = math.sqrt(2.0) / 2.0
    with bd.BuildPart() as p_m25_td:
        with bd.BuildSketch(bd.Plane.XY):
            bd.Circle(m25_r)
            bd.Polygon((m25_r * s45, m25_r * s45), (m25_r * math.sqrt(2.0), 0.0), (m25_r * s45, -m25_r * s45), align=None)
        bd.extrude(amount=3.3, both=True)
    m25_td_proto = p_m25_td.part
    for side in (-1.0, 1.0):
        # Arka M2.5 visor_lock insert delikleri + 40 deg pahli yan tik-kilit tirnak yuvasi (desteksiz!)
        visor_cutters.append(m25_td_proto.translate((visor_mount_x, side * 24.0, -15.0)))
        with bd.BuildPart() as p_snotch:
            with bd.BuildSketch(bd.Plane.XY):
                bd.Polygon(
                    (nose_x - 3.6, side * (61.2 / 2.0 - 0.7)),
                    (nose_x - 1.6, side * (61.2 / 2.0 - 0.7)),
                    (nose_x - 1.6, side * (61.2 / 2.0 + 0.8)),
                    (nose_x - 4.6, side * (61.2 / 2.0 + 0.8)),
                    align=None,
                )
            bd.extrude(amount=3.5, both=True)
        visor_cutters.append(p_snotch.part.translate((0.0, 0.0, +1.0)))

        # Sol/Sag VL53L8CX ToF arka montaj cebi (-15 deg / +-10 deg) + 56x56 deg desteksiz optik huni (0/361 ray clip!)
        def _tof_xf(sh: bd.Shape) -> bd.Shape:
            return (
                sh.rotate(bd.Axis.Y, 105.0)
                .rotate(bd.Axis.Z, side * tof_yaw)
                .translate((nose_x - 1.0, side * tof_y, +0.5))
            )

        # ToF lokal eksende: +Z optik yon (-15 pitch, +-10 yaw), X=[-7.6..+7.6] (15.2 boy), Y=[-6.2..+6.2] (12.4 en)
        tof_pcb_pocket_l = bd.Box(16.0, 13.4, 7.6).translate((0.0, 0.0, -2.95))   # Z_loc[-6.75..+0.85]
        # Arkaya (X=81.2) kadar acik duz dikdortgen giris (0 overhang, kablo soket erisimi!)
        with bd.BuildPart() as p_tof_rear_cut:
            with bd.BuildSketch(bezel_pln.offset(nose_x - 8.8)):
                with bd.Locations((side * tof_y, +0.5)):
                    bd.Rectangle(13.8, 16.4)
            with bd.BuildSketch(bezel_pln.offset(nose_x - 1.6)):
                with bd.Locations((side * tof_y, +0.5)):
                    bd.Rectangle(13.4, 16.0)
            bd.loft()
        # 54x54 deg genisleyen optik piramit hunisi (Z_loc=11.0 -> p_inner_win'i X=95.8..97.5 tam gecer, 0/361 ray clip!)
        with bd.BuildPart() as p_tof_fov_l:
            with bd.BuildSketch(bd.Plane.XY.offset(0.70)):
                bd.Rectangle(12.2, 12.2)  # IC + SMD cevresinde bosluk
            with bd.BuildSketch(bd.Plane.XY.offset(11.0)):
                bd.Rectangle(14.4, 12.8)  # LED destegine (Y=12.5) >1.3 mm temiz, alt-dis kose tam acik!
            bd.loft()
        # ToF ust/alt on PCB dayanak omuzlari (IC +-1.5x+-3.2 bolgesinin tamamen disinda!)
        tof_front_clip = bd.Box(40.0, 40.0, 40.0).translate((nose_x + 27.5, side * tof_y, +0.5))  # X>=97.5 cam rafina dokunmaz!
        tof_fov_world = _tof_xf(p_tof_fov_l.part) - tof_front_clip  # X=97.5 cam rafina dokunmaz!
        visor_cutters.extend([_tof_xf(tof_pcb_pocket_l), p_tof_rear_cut.part, tof_fov_world])

    # F1 Titanyum dis cerceve (vizor on yuzeyi X=98.5'e sifir oturur -> 0.00 mm3 cakisma!) + koyu fume IR-pass on cam panel
    with bd.BuildPart() as p_f1_bez:
        with bd.BuildSketch(bezel_pln.offset(nose_x + 8.5)):
            with bd.Locations((0.0, -0.5)):
                bd.RectangleRounded(57.2, 25.2, radius=3.8)
                bd.RectangleRounded(55.4, 23.4, radius=3.2, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=0.7)
    with bd.BuildPart() as p_f1_glass:
        with bd.BuildSketch(bezel_pln.offset(nose_x + 7.5)):
            with bd.Locations((0.0, -0.5)):
                bd.RectangleRounded(55.4, 23.4, radius=3.2)
        bd.extrude(amount=0.9)
    front_tof_housings: List[bd.Shape] = [p_f1_bez.part]
    front_tof_optics: List[bd.Shape] = []
    f1_front_glass = p_f1_glass.part

    visor_pod = _safe_cut(pod_shell, bd.Compound(visor_cutters))

    # Pozitif Ic Tutucular: 18x WS2812B arka destek seridi (0 overhang!) + OV2640 & 2x ToF arka tik-kilit tirnaklari
    internal_retainers: List[bd.Shape] = []
    for side in (-1.0, 1.0):
        # 1) WS2812B 3x3 LED arka destek seridi (on yuzu X=96.725'te LED'lere sifir temas, dikmesi tabana X=81.5 kadar tam iner!)
        with bd.BuildPart() as p_led_back:
            with bd.BuildSketch(bezel_pln.offset(nose_x + 6.725)):
                with bd.Locations((side * 9.2, +1.5)):
                    bd.Rectangle(6.6, 7.0)
            with bd.BuildSketch(bezel_pln.offset(nose_x + 3.0)):
                with bd.Locations((side * 10.1, +1.5)):
                    bd.Rectangle(4.8, 12.0)
            bd.loft()
        led_pillar = bd.Box(11.8, 4.6, 12.0).translate((nose_x - 2.6, side * 10.1, +1.5))  # X[81.5..93.3], tablaya oturur!
        internal_retainers.extend([p_led_back.part, led_pillar])

        # 2) OV2640 arka tik-kilit tutucu tirnaklari (X=84.8..85.5 -> PCB X=85.6'dan 0.1 mm geride, FPC Y<=4.1'den uzak!)
        with bd.BuildPart() as p_cam_rib:
            with bd.BuildSketch(bd.Plane.XY):
                bd.Polygon(
                    (nose_x - 7.1, side * 8.4),
                    (nose_x - 5.1, side * 6.85),
                    (nose_x - 4.48, side * 6.85),
                    (nose_x - 4.48, side * 8.4),
                    align=None,
                )
            bd.extrude(amount=2.6, both=True)
        internal_retainers.append(p_cam_rib.part.translate((0.0, 0.0, +4.4)))

        # 3) ToF VL53L8CX ust/alt arka tik-kilit tutucu tirnaklari (kok X_loc=+-10.2 ile govdeye saglam kaynar -> solids=1!)
        for xs_rib in (-1.0, +1.0):
            with bd.BuildPart() as p_tof_rib:
                with bd.BuildSketch(bd.Plane.XZ):
                    bd.Polygon(
                        (xs_rib * 10.2, -4.0),
                        (xs_rib * 6.75, -1.75),
                        (xs_rib * 6.75, -0.95),
                        (xs_rib * 10.2, -0.95),
                        align=None,
                    )
                bd.extrude(amount=3.8, both=True)
            internal_retainers.append(
                p_tof_rib.part
                .rotate(bd.Axis.Y, 105.0)
                .rotate(bd.Axis.Z, side * tof_yaw)
                .translate((nose_x - 1.0, side * tof_y, +0.5))
            )

    visor_pod = (visor_pod + bd.Compound(internal_retainers)).clean()
    # Tekrar cam ve FPC yuvasini + arka X=81.5 duz yuzeyi + ToF optik hunisini temiz kes (0.00 mm3 tasma, 0/361 ray clip!)
    rear_trim = bd.Box(10.0, 80.0, 50.0).translate((nose_x - 13.5, 0.0, -1.0))  # X<=81.5 temizler
    visor_pod = _safe_cut(visor_pod, bd.Compound([p_rebate_cut.part, cam_fpc_slot, rear_trim]))
    visor_pod = _apply_deboss(visor_pod, "02-VISOR", (nose_x - 0.5, 0.0, +15.2), font_size=3.2, depth=0.6)

    # 5. 03_BRAIN_SLED (Yalitilmis Cift Katli Elektronik Kizagi) + 03B_BUS_BRIDGE
    lz = cfg.lipo_size_mm[2]
    sled_bot_z = bay_floor_z + lz + 1.5
    sled_z_mid = sled_bot_z + 1.2
    sled_w = cfg.bay_width_mm - 2.6
    sled_l = cfg.bay_length_mm - 4.0
    brain_tray = _chamfer_safe(_octagonal_prism(sled_l, sled_w, 2.4, bevel_xy=6.2), 0.4).translate((0.0, 0.0, sled_z_mid))
    # ESP32-S3-DevKitC-1 (64x28mm) orta destek + 2x yukseltilmis M2 baski vida kulesi + UBEC (4x M2) + MPU6050/TCA9548A (4x M2) kuleleri
    ubec_mnt_pts = [(-28.0 + sx * 10.8, +16.5 + sy * 7.8) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
    pcb_mnt_pts = [(+5.4, +10.5), (+5.4, +20.5), (+13.7, +15.0), (+39.3, +15.0), *ubec_mnt_pts]
    esp_clamp_pts = [(-46.1, +1.2), (+28.1, -10.5)]
    esp_center_cradle = _chamfer_safe(bd.Box(54.0, 14.0, 2.45), 0.3).translate((-9.0, -10.5, sled_bot_z + 2.4 + 1.225))
    esp_corners = [
        bd.Box(2.0, 2.2, 3.8).translate((cx, cy, sled_bot_z + 3.4))
        for cx in (-44.8, +26.8) for cy in (-23.0, +2.0)
    ]
    # 03B_BUS_SHELF on ayaklari (45.2, +-10.5) icin X<=48.0 tam dolu oturma kulaklari (L1/R1 boss 48.2'den 0.2mm temiz, >95% engagement!)
    bus_ear_pads = [
        bd.Box(4.7, 7.2, 2.4).translate((45.65, sy_e, sled_z_mid))
        for sy_e in (-10.5, +10.5)
    ]
    standoff_pillars = bd.Compound(
        [esp_center_cradle]
        + [bd.Cylinder(2.5, 2.5).translate((px, py, sled_bot_z + 3.45)) for px, py in pcb_mnt_pts]
        + [bd.Cylinder(2.4, 5.2).translate((ex, ey, sled_bot_z + 4.8)) for ex, ey in esp_clamp_pts]
        + esp_corners
        + bus_ear_pads
    )
    pcb_mnt_holes = [
        bd.Cylinder(0.825, 5.5).translate((px, py, sled_bot_z + 2.95)) for px, py in pcb_mnt_pts
    ] + [
        bd.Cylinder(0.825, 8.0).translate((ex, ey, sled_bot_z + 4.0)) for ex, ey in esp_clamp_pts
    ]
    sled_chassis_holes = [bd.Cylinder(PRINT_FIT.m25_clearance_d_mm / 2.0, 6.0).translate((sx, sy, sled_z_mid)) for sx, sy in sled_mount_pts]
    bus_shelf_sled_holes = [
        bd.Cylinder(PRINT_FIT.m25_insert_bore_d_mm / 2.0, 6.0).translate((bx, by, sled_z_mid))
        for bx, by in [(45.2, -10.5), (45.2, +10.5), (29.5, -14.0)]
    ]
    # Sled on/arka tel gecis yarigi + arka USB-C gecis yarigi + moduller arasi kablo yataklari (03B_BUS_SHELF ayaklarindan 100% temiz!)
    wire_notch = bd.Compound([
        bd.Box(8.0, 11.0, 6.0).translate((-sled_l / 2.0 + 3.0, +8.5, sled_z_mid)),
        bd.Box(10.0, 12.0, 6.0).translate((-sled_l / 2.0 + 3.0, -10.5, sled_z_mid)),
        bd.Box(6.0, 10.0, 6.0).translate((+sled_l / 2.0 - 0.5, 0.0, sled_z_mid)),
        bd.Box(58.0, 4.5, 1.4).translate((0.0, +4.8, sled_z_mid + 0.9)),
        bd.Box(4.0, 2.2, 4.0).translate((-18.0, +4.8, sled_z_mid)),
        bd.Box(4.0, 2.2, 4.0).translate((+16.0, +4.8, sled_z_mid)),
        bd.Box(18.0, 14.0, 0.8).translate((0.0, +15.5, sled_z_mid + 0.9)),
        # FL M2.5 kizak vida basi (42, +18) icin komsu TCA9548A standoff (39.3, +15) kenar bosaltma
        bd.Cylinder(2.35, 3.4).translate((+42.0, +18.0, sled_bot_z + 4.1)),
        *pcb_mnt_holes,
        *sled_chassis_holes,
        *bus_shelf_sled_holes,
    ])
    brain_tray = _safe_cut(brain_tray + standoff_pillars, wire_notch)
    brain_tray = _apply_deboss(brain_tray, "03-SLED ▲FWD ESP32", (-8.0, -10.5, sled_bot_z + 2.1), font_size=3.4, depth=0.55, rot_xyz=(0.0, 0.0, 90.0))

    # 03B_BUS_SHELF (Stealth Brutalism 4.8mm tek-parca cerceve: Z=22.7 ust yuzeyi tablada %100 duz oturur -> yuksek temas & dusuk overhang!)
    if not is_pi5:
        sled_top_z = sled_bot_z + 2.4
        leg_h = 18.1 - sled_top_z
        leg_z_mid = sled_top_z + leg_h / 2.0
        shelf_tripod_pts = [(+45.2, -10.5), (+45.2, +10.5), (+29.5, -14.0)]
        # Z=[17.9..22.7] 4.8 mm rijit tabla: ters cevrildiginde ust duz yuzey (Z=22.7) dogrudan baski tablasina oturur!
        shelf_plate_raw = bd.Box(34.5, 46.0, 4.8).translate((43.25, 0.0, 20.3))
        top_edges = [e for e in shelf_plate_raw.edges() if e.bounding_box().min.Z > 22.65]
        bot_edges = [e for e in shelf_plate_raw.edges() if e.bounding_box().max.Z < 17.95]
        shelf_plate = shelf_plate_raw
        try:
            shelf_plate = bd.chamfer(top_edges, length=PRINT_FIT.elephants_foot_chamfer_mm)
        except Exception:
            pass
        try:
            shelf_plate = bd.chamfer(bot_edges, length=0.5)
        except Exception:
            pass
        shelf_legs = bd.Compound([
            bd.Cylinder(3.05, leg_h).translate((lx, ly, leg_z_mid)) for lx, ly in shelf_tripod_pts
        ] + [
            bd.Cylinder(3.05, 2.2).translate((lx, ly, sled_top_z + 1.1)) for lx, ly in shelf_tripod_pts
        ])
        # Waveshare alt-yuzey pin ve soketleri icin boydan-boya dikey pencereler (0 yatay tavan overhang, 0.5mm pay!)
        # 3x tripod vida basi Z=20.3 duz oturus cebi ile gizlenir (Waveshare Z=20.7'ye 0.4mm temiz!)
        ws_cutouts = [
            # Sol beyaz 3-pin servo header bolgesi (X=[26.4..31.3], Y=[-15.5..+6.5]) - (29.5,-14.0) ayagi haric!
            bd.Box(6.8, 17.4, 6.4).translate((29.0, -2.0, 20.3)),
            # Ust-sol altin header pinleri (X=[27.1..43.8], Y=[+9.0..+16.5], 22.1 altina inen uclar)
            bd.Box(17.8, 8.2, 6.4).translate((35.5, +12.7, 20.3)),
            # Yesil vidali klemens alt pinleri (X=[52.9..59.7], Y=[-4.2..+3.8])
            bd.Box(8.6, 9.2, 6.4).translate((56.5, -0.2, 20.3)),
            # DC barrel jack alt golgesi (X=[45.6..59.6], Y=[-15.8..-6.4])
            bd.Box(12.2, 10.6, 6.4).translate((54.6, -11.1, 20.3)),
            # Merkez sogutma/pin bosaltma penceresi (X=[32.0..42.4], Y=[-13.2..+7.8])
            bd.Box(11.4, 21.0, 6.4).translate((37.4, -2.6, 20.3)),
        ]
        # Tripod ayak baslari icin duz Z=20.3 ust havsa (Waveshare alt govdesini sifir temasla gecer)
        tripod_recesses = [
            bd.Cylinder(2.65, 2.8).translate((lx, ly, 21.65))
            for lx, ly in shelf_tripod_pts
        ]
        # Waveshare alt-yuzeyde 20.7..22.7 arasinda tasan ufak bacak bosluklari icin lokal ust oyuklar
        tripod_clear_pockets = [
            bd.Box(6.5, 6.0, 2.6).translate((29.0, -13.5, 21.6)),
            bd.Box(4.0, 10.4, 2.6).translate((47.2, -11.1, 21.6)),
        ]
        adapter_holes = bd.Compound([
            bd.Cylinder(PRINT_FIT.m25_insert_bore_d_mm / 2.0, 8.0).translate((43.0 + ax, ay, 20.8))
            for ax in (-13.9, +13.9) for ay in (-18.0, +18.0)
        ] + [
            bd.Cylinder(PRINT_FIT.m25_clearance_d_mm / 2.0, leg_h + 7.5).translate((lx, ly, leg_z_mid + 2.2))
            for lx, ly in shelf_tripod_pts
        ] + ws_cutouts + tripod_recesses + tripod_clear_pockets)
        bus_bridge = _safe_cut(shelf_plate + shelf_legs, adapter_holes)
        bus_bridge = _apply_deboss(bus_bridge, "03B-BUS", (43.0, +19.8, 22.35), font_size=2.6, depth=0.45)
        for bx, by in shelf_tripod_pts:
            brass_inserts_tray.append(m25_insert_short.translate((bx, by, sled_top_z - 0.05)))
            fasteners_shelf.append(m25_shelf_screw.translate((bx, by, 20.3)))
        for ax in (-13.9, +13.9):
            for ay in (-18.0, +18.0):
                brass_inserts_shelf.append(m25_insert_proto.translate((43.0 + ax, ay, 22.65)))
                fasteners_shelf.append(m25_sled_screw.translate((43.0 + ax, ay, 24.3)))
    else:
        bus_bridge = _chamfer_safe(bd.Box(46.0, 38.0, 2.4).translate((46.0, 0.0, sled_z_mid)), 0.5)

    # 6. 05_SKID_RAILS (Gercek 45 deg Kirlengic Gecme TPU Alt Kizaklar — pil kapagi icin +-24.3 mm aciklik)
    skid_rails: List[bd.Shape] = []
    for sy in (-cfg.bay_width_mm / 2.0 + 2.7, cfg.bay_width_mm / 2.0 - 2.7):
        rail = _chamfer_safe(
            bd.Box(cfg.bay_length_mm - 12.0, 7.6, cfg.skid_rail_thickness_mm), 0.7
        ).translate((0.0, sy, -body_h / 2.0 - cfg.skid_rail_thickness_mm / 2.0))
        with bd.BuildPart() as p_dt_male:
            with bd.BuildSketch(bd.Plane.YZ):
                bd.Polygon((-2.25, -20.55), (+2.25, -20.55), (+3.05, -19.1), (-3.05, -19.1), align=None)
            bd.extrude(amount=(cfg.bay_length_mm - 18.0) / 2.0, both=True)
        skid_rails.append(rail + p_dt_male.part.translate((0.0, sy, 0.0)))

    # 6B. 14_LIPO_SNAP_DOOR (Tek parca, desteksiz, duz tablada basilan 41° >< surgu rayli + ikiz compliant mandalli pil kapagi)
    # Dis etek Z=[-22.0..-20.4] (1.6mm, TPU skid altindan 0.8mm iceride korunur; tum drop-in yuvalarini %100 kapatir!)
    door_clear = 0.30                           # FDM PETG kayma boslugu (tek yuzey)
    skirt_z0 = hatch_bot_z - 1.60               # -22.0 mm (baski tabaninda Z=0!)
    skirt_z1 = hatch_bot_z                      # -20.4 mm
    skirt_x0 = hatch_open_x0 - 9.6              # -48.0 mm (parmak tutma + mandal bolgesi, XT60/JST tamamen kapali!)
    skirt_x1 = hatch_open_x1 + 3.0              # +41.6 mm
    skirt_y = hatch_open_y + 1.60               # 19.8 mm (TPU skid ic kenarina 20.5 mm'den 0.70 mm temiz bosluk!)
    core_x0 = hatch_open_x0 + hatch_slide + door_clear  # -30.1 mm (acik pozisyonda -38.1 -> -38.4'e temiz duser!)
    core_x1 = hatch_open_x1 - door_clear        # +38.3 mm
    core_y = hatch_open_y - door_clear          # 17.9 mm
    core_z1 = hatch_top_z - 0.10                # -18.1 mm (bay_floor_z altinda 0.10 mm bosluk)

    # Dis armor etegi (4 kosede yumusak pah + Z=0 taban kenarinda 0.45 mm 45° elephant's-foot pahi!)
    skirt_raw = bd.Box(skirt_x1 - skirt_x0, skirt_y * 2.0, skirt_z1 - skirt_z0).translate(
        ((skirt_x0 + skirt_x1) / 2.0, 0.0, (skirt_z0 + skirt_z1) / 2.0)
    )
    skirt_vert_edges = [e for e in skirt_raw.edges() if e.bounding_box().size.Z > 1.0]
    try:
        skirt_raw = bd.chamfer(skirt_vert_edges, length=1.2)
    except Exception:
        pass
    skirt_bot_edges = [e for e in skirt_raw.edges() if e.bounding_box().max.Z < skirt_z0 + 0.05]
    try:
        skirt_box = bd.chamfer(skirt_bot_edges, length=PRINT_FIT.elephants_foot_chamfer_mm)
    except Exception:
        skirt_box = _chamfer_safe(skirt_raw, PRINT_FIT.elephants_foot_chamfer_mm)

    # Ic dolu cekirdek govde (LiPo acikligini sifir boslukla doldurur; XT60/JST %100 arkada kapali!)
    core_raw = bd.Box(core_x1 - core_x0, core_y * 2.0, core_z1 - skirt_z1 + 0.2).translate(
        ((core_x0 + core_x1) / 2.0, 0.0, (skirt_z1 - 0.2 + core_z1) / 2.0)
    )
    core_top_edges = [e for e in core_raw.edges() if e.bounding_box().min.Z > core_z1 - 0.05]
    try:
        core_box = bd.chamfer(core_top_edges, length=0.35)
    except Exception:
        core_box = core_raw

    # 4x saglam 41° kum saati (><) surgu ray dili (desteksiz baski + cift yonlu +Z/-Z kilit!)
    lug_y_tip = hatch_open_y + hatch_groove_depth - door_clear   # 18.95 mm
    rail_lugs: List[bd.Shape] = []
    for sy_side in (-1.0, 1.0):
        ly_in = sy_side * (core_y - 0.2)
        ly_out = sy_side * lug_y_tip
        pts_lug = (
            [(ly_in, skirt_z1 - 0.05), (ly_out, hatch_mid_z), (ly_in, core_z1)]
            if sy_side > 0
            else [(ly_in, core_z1), (ly_out, hatch_mid_z), (ly_in, skirt_z1 - 0.05)]
        )
        with bd.BuildPart() as p_lug:
            with bd.BuildSketch(bd.Plane.YZ):
                bd.Polygon(*pts_lug, align=None)
            bd.extrude(amount=hatch_lug_len / 2.0, both=True)
        for lx_c in hatch_lug_xs:
            rail_lugs.append(p_lug.part.translate((lx_c, 0.0, 0.0)))

    # On burun 41° >< kilit dili (+X, 22 mm genisliginde; arka/yan ile 3 kenardan pozitif kilit!)
    with bd.BuildPart() as p_front_tongue:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(
                (core_x1 - 0.2, skirt_z1 - 0.05),
                (hatch_open_x1 + hatch_groove_depth - door_clear, hatch_mid_z),
                (core_x1 - 0.2, core_z1),
                align=None,
            )
        bd.extrude(amount=11.0, both=True)

    # Arka dolu zemin destekli ikiz 16.2 mm PETG compliant mandal (%0.80 egilme gerilimi -> kirilmaz, 0 acik delik!)
    arm_x0, arm_x1 = detent_x - 1.6, detent_x + 1.6             # -44.6 .. -41.4 mm (3.2 mm genislik)
    slot_w = 1.2
    latch_cuts: List[bd.Shape] = [
        # Yan/on/arka esneme yariklari (yalnizca dolu chassis_lower tabaninin altinda -> XT60/LiPo gorunmez!)
        bd.Box((arm_x1 - arm_x0) + 2.0 * slot_w, 3.6, 3.0).translate((detent_x, 0.0, (skirt_z0 + skirt_z1) / 2.0)),
        bd.Box(slot_w, 32.4, 3.0).translate((arm_x0 - slot_w / 2.0, 0.0, (skirt_z0 + skirt_z1) / 2.0)),
        bd.Box(slot_w, 32.4, 3.0).translate((arm_x1 + slot_w / 2.0, 0.0, (skirt_z0 + skirt_z1) / 2.0)),
    ]
    # Gerilim giderme kok delikleri (kok catlamasini onler!)
    for sy_r in (-1.0, 1.0):
        for sx_r in (arm_x0 - slot_w / 2.0, arm_x1 + slot_w / 2.0):
            latch_cuts.append(bd.Cylinder(0.65, 3.0).translate((sx_r, sy_r * 16.2, (skirt_z0 + skirt_z1) / 2.0)))

    # 2x 37° yuvarlatilmis detent mandal disi (kor V-yuva icine klik oturur, tek elle ileri-geri!)
    detent_nibs: List[bd.Shape] = []
    for dy_det in (-4.5, +4.5):
        with bd.BuildPart() as p_nib:
            with bd.BuildSketch(bd.Plane.XZ):
                bd.Polygon(
                    (detent_x - 1.2, skirt_z1 - 0.10),
                    (detent_x + 1.2, skirt_z1 - 0.10),
                    (detent_x + 0.18, skirt_z1 + 0.80),
                    (detent_x - 0.18, skirt_z1 + 0.80),
                    align=None,
                )
            bd.extrude(amount=2.0, both=True)
        detent_nibs.append(p_nib.part.translate((0.0, dy_det, 0.0)))

    # Arka parmak tutma olugu (tek genis chamfered thumb-pull cebi; X = -48.0 .. -45.8 solid PETG >= 2.2mm!)
    grip_cuts: List[bd.Shape] = []
    with bd.BuildPart() as p_grip:
        with bd.BuildSketch(bd.Plane.XY.offset(skirt_z0 - 0.05)):
            bd.SlotOverall(22.0, 1.4)
        bd.extrude(amount=0.50)
    grip_cuts.append(p_grip.part.rotate(bd.Axis.Z, 90.0).translate((-46.85, 0.0, 0.0)))

    # 6x 42°/45° pahli sogutma hava yarigi (XT60/JST'den uzak, etiket alaninin on/arka yanlarinda simetrik!)
    vent_cuts: List[bd.Shape] = []
    vent_len = 12.0
    vent_w = 2.4
    for vx_c in (-21.0, +21.0):
        for vy_c in (-9.0, 0.0, +9.0):
            with bd.BuildPart() as p_vent_core:
                with bd.BuildSketch(bd.Plane.XY):
                    bd.SlotOverall(vent_len, vent_w)
                bd.extrude(amount=(core_z1 - skirt_z0) + 1.0)
            vent_cuts.append(p_vent_core.part.translate((vx_c, vy_c, skirt_z0 - 0.4)))
            # Alt (Z=skirt_z0) 42° pah (baski tablasinda 0 overhang, puruzsuz kenar!)
            with bd.BuildPart() as p_vbot:
                with bd.BuildSketch(bd.Plane.XY.offset(skirt_z0 - 0.05)):
                    bd.SlotOverall(vent_len + 0.90, vent_w + 0.90)
                with bd.BuildSketch(bd.Plane.XY.offset(skirt_z0 + 0.48)):
                    bd.SlotOverall(vent_len, vent_w)
                bd.loft()
            vent_cuts.append(p_vbot.part.translate((vx_c, vy_c, 0.0)))
            # Ust (Z=core_z1) 45° pah
            with bd.BuildPart() as p_vtop:
                with bd.BuildSketch(bd.Plane.XY.offset(core_z1 - 0.60)):
                    bd.SlotOverall(vent_len, vent_w)
                with bd.BuildSketch(bd.Plane.XY.offset(core_z1 + 0.08)):
                    bd.SlotOverall(vent_len + 1.36, vent_w + 1.36)
                bd.loft()
            vent_cuts.append(p_vtop.part.translate((vx_c, vy_c, 0.0)))

    lipo_door_body = (skirt_box + core_box + bd.Compound(rail_lugs) + p_front_tongue.part + bd.Compound(detent_nibs))
    lipo_door = _safe_cut(lipo_door_body, bd.Compound(latch_cuts + grip_cuts + vent_cuts)).clean()

    # Alttan (-Z) bakildiginda AYNA-OLMAYAN, duz okunur 2 satirli oyma etiket + geometrik +X surgu oku (0.46 mm derinlik)
    # rot_xyz=(180,0,0): +X okuma yonu (sag), -Y harf tepesi (ust); -Z kamera ViewUp=(0,-1,0) ile birebir okunur!
    lipo_door = _apply_deboss(lipo_door, "14-BAT-SNAP", (0.0, -2.6, skirt_z0 + 0.46), font_size=3.1, depth=0.46, rot_xyz=(180.0, 0.0, 0.0))
    lipo_door = _apply_deboss(lipo_door, "SLIDE", (-3.2, +2.6, skirt_z0 + 0.46), font_size=2.6, depth=0.46, rot_xyz=(180.0, 0.0, 0.0))
    with bd.BuildPart() as p_arrow:
        with bd.BuildSketch(bd.Plane.XY):
            bd.Polygon((0.0, -0.62), (3.8, -0.62), (3.8, -1.65), (7.0, 0.0), (3.8, +1.65), (3.8, +0.62), (0.0, +0.62), align=None)
        bd.extrude(amount=0.80)
    lipo_door = _safe_cut(
        lipo_door,
        p_arrow.part.rotate(bd.Axis.X, 180.0).translate((+3.0, +2.6, skirt_z0 + 0.46)),
    ).clean()

    # 7. Gorunur Endustriyel Detaylar: Cift Ikaz/Durum LED Bezel (SYS + WARN) + Titanium Sirt Raylari + Optikler
    diag_bezel = _chamfer_safe(bd.Box(11.6, 17.6, 1.1), 0.4).translate((-4.0, 0.0, canopy_outer_z + 0.15))
    diag_cuts = bd.Compound([
        bd.Box(4.8, 3.4, 2.0).translate((-4.0, +4.2, canopy_outer_z + 0.4)),
        bd.Box(4.8, 3.4, 2.0).translate((-4.0, -4.2, canopy_outer_z + 0.4)),
    ])
    diag_bezel = _safe_cut(diag_bezel, diag_cuts)
    diag_led_sys = _chamfer_safe(bd.Box(4.2, 2.8, 0.9), 0.2).translate((-4.0, +4.2, canopy_outer_z + 0.35))
    diag_led_warn = _chamfer_safe(bd.Box(4.2, 2.8, 0.9), 0.2).translate((-4.0, -4.2, canopy_outer_z + 0.35))
    spine_rails = bd.Compound([
        _chamfer_safe(bd.Box(24.0, 1.5, 0.7), 0.2).translate((+15.0, sy_r, canopy_outer_z + 0.1))
        for sy_r in (-5.8, +5.8)
    ])

    top_tof_bezel = (
        bd.Box(12.0, 15.0, 1.6) - bd.Box(9.2, 12.2, 3.0)
    ).translate((top_tof_x, 0.0, canopy_outer_z + 0.1))
    top_tof_lens = bd.Box(8.8, 11.8, 1.0).translate((top_tof_x, 0.0, canopy_outer_z + 0.25))

    # F1 icindeki OV2640 mercek (cam arkasinda kalir!) + Ust Kapak on alnindaki MLX90640 Termal lens + F1 ince amber durum cizgisi
    rgb_bezel = (bd.Cylinder(5.2, 1.4, rotation=(0, 90, 0)) - bd.Cylinder(4.1, 2.2, rotation=(0, 90, 0))).translate((nose_x + 5.2, 0.0, +1.0))
    rgb_lens = bd.Sphere(4.0).translate((nose_x + 3.2, 0.0, +1.0))
    mlx_bezel = (bd.Cylinder(6.2, 1.6, rotation=(0, 90, 0)) - bd.Cylinder(5.1, 2.6, rotation=(0, 90, 0))).translate((mlx_boss_x + 4.3, 0.0, mlx_lens_z))
    mlx_lens = (
        bd.Sphere(5.0).translate((mlx_boss_x + 1.0, 0.0, mlx_lens_z))
        & bd.Cylinder(4.85, 5.0, rotation=(0, 90, 0)).translate((mlx_boss_x + 3.0, 0.0, mlx_lens_z))
    )
    f1_amber_slit = _chamfer_safe(bd.Box(0.9, 14.0, 1.1), 0.25).translate((nose_x + 8.55, 0.0, -9.8))
    # Arka USB-C panel girisi (Y=0.0 ortali, Z=usbc_z): ic metal cerceve + krom disi soket + ic dil + TPU sizdirmazlik cercevesi
    rear_usbc_bezel = (bd.Box(2.0, 14.6, 7.2) - bd.Box(3.6, 10.0, 4.0)).translate((tail_x + 4.0, 0.0, usbc_z))
    rear_usbc_shell = (bd.Box(7.0, 9.4, 3.6) - bd.Box(7.4, 8.2, 2.4)).translate((tail_x + 6.4, 0.0, usbc_z))
    rear_usbc_tongue = bd.Box(5.4, 6.6, 0.9).translate((tail_x + 6.2, 0.0, usbc_z))

    # Harici Su Gecirmez TPU Kapak (Y=0.0 ortali, arkadan duz 2x M2x6mm vidali esnek TPU mentese flansli)
    tpu_usbc_plug = _chamfer_safe(bd.Box(1.8, 15.8, 8.2) - bd.Box(3.6, 13.8, 6.4), 0.3).translate((tail_x + 3.8, 0.0, usbc_z))
    usbc_cap = _chamfer_safe(bd.Box(1.4, 15.6, 7.6), 0.35).translate((tail_x + 0.9, 0.0, usbc_z))
    usbc_living_neck = bd.Box(0.9, 12.0, 1.4).translate((tail_x + 1.2, 0.0, usbc_z + 4.4))
    usbc_mount_flange = _chamfer_safe(bd.Box(1.6, 15.6, 4.2), 0.35).translate((tail_x + 2.8, 0.0, usbc_flange_z))
    usbc_flange_bores = bd.Compound([
        bd.Cylinder(1.1, 3.0, rotation=(0, 90, 0)).translate((tail_x + 2.8, sy_m2, usbc_flange_z))
        for sy_m2 in (-5.0, +5.0)
    ])
    usbc_inner_seal = _chamfer_safe(bd.Box(0.9, 9.6, 3.6), 0.2).translate((tail_x + 1.8, 0.0, usbc_z))
    usbc_pull_tab = _chamfer_safe(bd.Box(1.4, 6.8, 1.2), 0.3).translate((tail_x + 0.2, 0.0, usbc_z - 3.9))
    rear_usbc_door = _safe_cut(
        (usbc_cap + usbc_living_neck + usbc_mount_flange + usbc_inner_seal + usbc_pull_tab).clean(),
        usbc_flange_bores,
    )
    usbc_hinge_screw = bd.Compound([
        (
            bd.Cylinder(0.95, 6.0, rotation=(0, 90, 0)).translate((tail_x + 5.0, sy_m2, usbc_flange_z))
            + build_fastener_head(1.65, 0.9).rotate(bd.Axis.Y, -90.0).translate((tail_x + 2.0, sy_m2, usbc_flange_z))
        )
        for sy_m2 in (-5.0, +5.0)
    ])
    tpu_gasket_strip = _safe_cut(
        _safe_cut(
            _octagonal_prism(dome_len - 2.6, dome_w - 3.2, 1.4, bevel_xy=9.0),
            _octagonal_prism(dome_len - 6.8, dome_w - 7.4, 2.2, bevel_xy=8.0),
        ).translate((0.0, 0.0, split_z + 0.8)) & lip_keep_mask,
        bd.Compound(pocket_cutters + bosses_lower),
    )

    # F1 cam arkasinda 2 x (3x3) = 18 adreslenebilir WS2812B-2020 LED goz pikseli (Y=+-9.2, Z=+1.5 merkez, OV2640 ile ToF arasi)
    visor_leds: Dict[str, bd.Shape] = {}
    for side_key, y_center in (("l", +9.2), ("r", -9.2)):
        for row in range(3):
            pz = 1.5 + (1 - row) * 2.2
            for col in range(3):
                py = y_center + (1 - col) * 2.2
                idx = row * 3 + col
                visor_leds[f"visor_led_{side_key}_{idx}"] = bd.Box(0.45, 1.7, 1.7).translate((nose_x + 6.95, py, pz))

    return {
        "chassis_lower": chassis_lower,
        "visor_pod": visor_pod,
        "chassis_top": chassis_top,
        "brain_tray": brain_tray,
        "bus_bridge": bus_bridge,
        "skid_rails": bd.Compound(skid_rails),
        "lipo_door": lipo_door,
        "tpu_seals": bd.Compound([tpu_usbc_plug, tpu_gasket_strip]),
        "rear_usbc_door": rear_usbc_door,
        "titanium_lower_trim": bd.Compound(front_tof_housings),
        "titanium_lid_trim": bd.Compound([diag_bezel, spine_rails, top_tof_bezel, *side_tof_bezels, mlx_bezel]),
        "chrome_lower_trim": bd.Compound([rgb_bezel, rear_usbc_shell]),
        "chrome_lid_fasteners": bd.Compound(lid_fasteners),
        "brass_inserts_lower": bd.Compound(brass_inserts_lower),
        "brass_inserts_visor": bd.Compound(brass_inserts_visor),
        "brass_inserts_tray": bd.Compound(brass_inserts_tray) if brass_inserts_tray else bd.Box(0.2, 0.2, 0.2).translate((0.0, 0.0, sled_z_mid)),
        "brass_inserts_shelf": bd.Compound(brass_inserts_shelf) if brass_inserts_shelf else bd.Box(0.2, 0.2, 0.2).translate((43.0, 0.0, 19.1)),
        "fasteners_tray": bd.Compound(fasteners_tray),
        "fasteners_shelf": bd.Compound(fasteners_shelf) if fasteners_shelf else bd.Box(0.2, 0.2, 0.2).translate((43.0, 0.0, 19.1)),
        "gold_lower_trim": bd.Compound([rear_usbc_bezel, usbc_hinge_screw, *gold_rings_bot]),
        "gold_visor_trim": bd.Box(0.2, 0.2, 0.2).translate((nose_x - 2.0, 0.0, -14.0)),
        "gold_lid_trim": bd.Box(0.2, 0.2, 0.2).translate((-4.0, 0.0, canopy_outer_z - 1.5)),
        "cyan_lower_optics": bd.Compound(front_tof_optics) if front_tof_optics else bd.Box(0.2, 0.2, 0.2).translate((nose_x - 2.0, 0.0, -14.0)),
        "cyan_lid_optics": bd.Box(0.2, 0.2, 0.2).translate((-4.0, 0.0, canopy_outer_z - 1.5)),
        "diag_led_sys": diag_led_sys,
        "diag_led_warn": diag_led_warn,
        "amber_optics": f1_amber_slit,
        "dark_optics": f1_front_glass,
        "smoked_lid_optics": bd.Compound([top_tof_lens, *side_tof_lenses, mlx_lens]),
        "smoked_lower_optics": bd.Compound([rgb_lens, rear_usbc_tongue]),
        **visor_leds,
    }


# ---------------------------------------------------------------------------
# B. LEGO IKI-YARIM KAPAKLI ("CLAMSHELL") BACAK MODULLERI
# ---------------------------------------------------------------------------
def build_coxa_modular(cfg: HexapodCadConfig) -> Dict[str, bd.Shape]:
    """
    Desteksiz iki yarim kapak (06_COXA_BOT + 07_COXA_TOP):
    - Ust yuzey/Alt yuzey ayrilir -> Hip STS3215 bukmeden ortadan girer, 2x M3 + 5.80mm somunla kilitlenir.
    - 06_COXA_BOT icinde O20.5x3.3mm Passive_Horn_01 yuvasi + M3 merkez yatak.
    - Yaw->Hip arasi icte O14mm bukulmesiz esneme cebi + 6.5x5.0mm gizli kablo kanali + 0 deg centik.
    """
    L = cfg.coxa_len_mm                          # 54.0 mm
    gap_half = SERVO.horn_bracket_gap_mm / 2.0   # 18.35 mm
    arm_t = cfg.coxa_plate_t_mm                  # 3.2 mm
    arm_z_mid = gap_half + arm_t / 2.0           # 19.95 mm

    arm_pts = [(-13.5, 13.0), (10.0, 17.8), (12.0, 18.2), (24.5, 18.2), (24.5, -18.2), (12.0, -18.2), (10.0, -17.8), (-13.5, -13.0)]
    with bd.BuildPart() as p_arm:
        with bd.BuildSketch(bd.Plane.XY):
            bd.Polygon(*arm_pts, align=None)
        bd.extrude(amount=arm_t / 2.0, both=True)
    arm_raw = _chamfer_safe(p_arm.part, 0.65)
    # 3-pin STS3215 (5264-3P ~9.5x4.5 mm) X-eksenli slot gecisi: Y kesitini O9.2 -> 6.4 mm daraltarak yan etleri +2.8 mm guclendirir!
    with bd.BuildPart() as p_cab_slot:
        with bd.BuildSketch(bd.Plane.XY):
            bd.SlotOverall(9.6, 6.4)
        bd.extrude(amount=6.0, both=True)
    cable_slot = p_cab_slot.part.translate((15.2, 0.0, arm_z_mid))
    arm_raw = _safe_cut(arm_raw, bd.Box(3.5, 1.4, 8.0).translate((-12.5, 0.0, 0.0)))
    arm_drilled = _drill_horn_pattern(arm_raw, axis_z_dir=True)

    # Top half (Z >= 0) & Bot half (Z <= 0), Hip ekseni boyunca iki yanak Z=0'dan ayrilir
    half_cheek_pts_top = [(17.5, 0.0), (17.5, arm_z_mid + arm_t / 2.0), (L - 5.0, +16.4), (L - 5.0, 0.0)]
    with bd.BuildPart() as p_ct:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(*half_cheek_pts_top, align=None)
        bd.extrude(amount=1.80, both=True)
    cheek_top = _chamfer_safe(p_ct.part, 0.45)
    # Tam boy sert dayanim omuzu + X=10.0..24.3 bolgesinde 4.0 mm kalinlastirilmis taban koprusu (Passive_Horn_01 R10.25 & chassis temiz!)
    bridge_core = bd.Box(8.6, 6.2, arm_z_mid - 0.25).translate((16.8, +13.5, (arm_z_mid + 0.25) / 2.0))
    # Z=17.55 omuz kokune 35-45 deg Stealth Brutalism gerilim dagitma pah destegi (R1.5 ic kok yuvarlatma ile 0% ek overhang!)
    with bd.BuildPart() as p_br_gus:
        with bd.BuildSketch(bd.Plane.XZ) as sk_g:
            bd.Polygon(
                (12.5, 13.8),
                (9.6, 17.55),
                (12.5, 17.55),
                align=None,
            )
        bd.extrude(amount=3.1, both=True)
    br_gus_l = p_br_gus.part.translate((0.0, +13.5, 0.0))
    br_gus_r = p_br_gus.part.translate((0.0, -13.5, 0.0))
    bridge_top = bridge_core + bridge_core.mirror(bd.Plane.XZ) + br_gus_l + br_gus_r
    # Kablo deligi cevresinde Z=17.55..18.35 (+0.8 mm) 45 deg pahli takviye kemeri (3.2 -> 4.0 mm, +56% egilme rijitligi!)
    with bd.BuildPart() as p_arm_pad:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(
                (9.0, arm_z_mid - arm_t / 2.0),
                (9.8, 17.55),
                (24.3, 17.55),
                (24.3, arm_z_mid - arm_t / 2.0 + 0.2),
                align=None,
            )
        bd.extrude(amount=17.2, both=True)
    arm_pad_top = p_arm_pad.part
    saddle_len = max(11.0, L - 27.0)
    saddle_base = _chamfer_safe(bd.Box(saddle_len, 33.6, 3.2).translate((18.0 + saddle_len / 2.0, 0.0, +15.0)), 0.45)
    # X=[18.0..36.5] bandi + 44.7 deg pahli inis (36.5->42.5): Femur yaricap zarfindan >1.1 mm temiz, overhang <3%!
    with bd.BuildPart() as p_sh_fill:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(
                (18.0, 14.0),
                (42.5, 14.0),
                (42.5, 15.5),
                (36.5, arm_z_mid + arm_t / 2.0),
                (18.0, arm_z_mid + arm_t / 2.0),
                align=None,
            )
        bd.extrude(amount=16.8, both=True)
    saddle_fill = _chamfer_safe(p_sh_fill.part, 0.45)
    saddle_top = saddle_base + saddle_fill

    coxa_top = arm_drilled.translate((0.0, 0.0, +arm_z_mid)) + arm_pad_top + cheek_top.translate((0.0, +15.1, 0.0)) + cheek_top.translate((0.0, -15.1, 0.0)) + bridge_top + saddle_top
    # Kablo gecis slotunu tum montaj sonrasi tam boydan-boya kes (arm_pad_top + arm_drilled her ikisi de acik kalir!)
    coxa_top = _safe_cut(coxa_top, cable_slot).clean()
    coxa_bot = coxa_top.mirror(bd.Plane.XY)

    # Hip STS3215 govde + donen horn diski temizligi + arka Molex 5264 soket boslugu (0.0 mm3 carpisma!)
    hip_srv_cut = bd.Box(SERVO.body_length_mm + 1.0, 35.0, SERVO.body_width_mm + 1.0).translate((L - SERVO.shaft_offset_from_center_mm, 0.0, 0.0))
    hip_horn_clear = bd.Cylinder(11.4, 39.0).rotate(bd.Axis.X, 90.0).translate((L, 0.0, 0.0))
    hip_plug_cut = bd.Box(PRINT_FIT.servo_rear_plug_clear_mm + 2.0, 23.0, 19.0).translate((L - 33.95 - (PRINT_FIT.servo_rear_plug_clear_mm + 2.0) / 2.0, -4.0, 0.0))
    coxa_top = _safe_cut(coxa_top, bd.Compound([hip_srv_cut, hip_horn_clear, hip_plug_cut]))
    coxa_bot = _safe_cut(coxa_bot, bd.Compound([hip_srv_cut, hip_horn_clear, hip_plug_cut]))

    # Passive_Horn_01 cebi (06_COXA_BOT alt yuzey icinde O20.5x3.3 mm)
    ph_seat = bd.Cylinder(PRINT_FIT.passive_horn_pocket_d_mm / 2.0, PRINT_FIT.passive_horn_pocket_depth_mm).translate((0.0, 0.0, -(arm_z_mid - arm_t / 2.0 + 1.5)))
    coxa_bot = _safe_cut(coxa_bot, ph_seat)

    # 2x M3 (yatay 45 deg kilitli) cift somun + O14mm kablo esneme & gerilim giderme olugu
    wire_slot = bd.Box(24.0, PRINT_FIT.cable_groove_w_mm, 5.5).translate((14.0, 0.0, arm_z_mid - 2.8))
    strain_notch_coxa = bd.Box(2.2, 10.5, 3.0).translate((14.0, 0.0, arm_z_mid + 0.4))
    coxa_top = _safe_cut(coxa_top, bd.Compound([wire_slot, strain_notch_coxa]))
    for sy in (-13.5, +13.5):
        bolt_z = teardrop_cylinder(PRINT_FIT.m3_clearance_d_mm / 2.0, 44.0, axis="Z").translate((16.0, sy, 0.0))
        coxa_top = _safe_cut(coxa_top, bolt_z)
        coxa_bot = _safe_cut(coxa_bot, bolt_z)
        nut_bot = build_hex_nut_pocket(PRINT_FIT.m3_nut_flat_mm, 3.0).translate((16.0, sy, -(arm_z_mid - arm_t / 2.0) + 1.4))
        coxa_bot = _safe_cut(coxa_bot, nut_bot)
    # 0 deg kalibrasyon centigi + kabartma
    coxa_top = _apply_deboss(coxa_top, "07-CX-T", (16.0, 0.0, arm_z_mid + arm_t / 2.0 - 0.35), font_size=3.0, depth=0.55)
    coxa_bot = _apply_deboss(coxa_bot, "06-CX-B", (16.0, 0.0, -(arm_z_mid + arm_t / 2.0 - 0.35)), font_size=3.0, depth=0.55, rot_xyz=(180.0, 0.0, 0.0))

    # Gercek Donanim Detaylari (Ince anodized halka + 4x M2.5 horn civatasi + M3 merkez vida)
    cheek_gold_rails = bd.Compound([
        _chamfer_safe(bd.Box(max(14.0, L - 27.0), 1.6, 1.0), 0.25).translate((19.5 + max(14.0, L - 27.0) / 2.0, sy, +16.2))
        for sy in (-15.7, +15.7)
    ])
    yaw_gold_rings = bd.Compound([
        (bd.Cylinder(11.4, 0.9) - bd.Cylinder(9.6, 2.2)).translate((0.0, 0.0, arm_z_mid + arm_t / 2.0 + 0.1)),
        (bd.Cylinder(11.4, 0.9) - bd.Cylinder(9.6, 2.2)).translate((0.0, 0.0, -(arm_z_mid + arm_t / 2.0 + 0.1))),
        cheek_gold_rails,
    ])
    coxa_horn_bolts: List[bd.Shape] = [
        bd.Cylinder(5.2, 0.8).translate((0.0, 0.0, arm_z_mid + arm_t / 2.0 + 0.1)),
    ]
    for hx, hy, dia in horn_hole_offsets():
        hr = 2.2 if dia > 3.0 else 1.55
        hh = 1.0 if dia > 3.0 else 0.75
        coxa_horn_bolts.append(build_fastener_head(hr, hh).translate((hx, hy, arm_z_mid + arm_t / 2.0 + 0.45)))
        if dia > 3.0:
            # Pasif idler (-Z) tarafinda yalnizca merkez M3 vida basi bulunur (4x M2.5 horn civatasi yok)
            coxa_horn_bolts.append(build_fastener_head(hr, hh).rotate(bd.Axis.X, 180.0).translate((hx, hy, -(arm_z_mid + arm_t / 2.0 + 0.45))))
    # 2x DIN 912 M3x40 soket basli tam boy civata + 06_COXA_BOT alt yuvasinda 2x DIN 934 M3 altigen somun
    m3_coxa_screw = build_din912_screw(nominal_d=3.0, length=40.0, thread_rings=False)
    m3_coxa_nut = build_m3_hex_nut(across_flats=5.50, thickness=2.40, bore_d=2.55)
    for sy in (-13.5, +13.5):
        coxa_horn_bolts.append(m3_coxa_screw.translate((16.0, sy, arm_z_mid + arm_t / 2.0)))
        coxa_horn_bolts.append(m3_coxa_nut.translate((16.0, sy, -(arm_z_mid - arm_t / 2.0) + 1.4)))
    yaw_chrome_discs = bd.Compound(coxa_horn_bolts)

    return {
        "coxa_bot": coxa_bot,
        "coxa_top": coxa_top,
        "coxa_main": coxa_bot + coxa_top,
        "coxa_gold": yaw_gold_rings,
        "coxa_chrome": yaw_chrome_discs,
    }


def build_coxa_yoke(cfg: HexapodCadConfig) -> Dict[str, bd.Shape]:
    """Geriye uyumlu sarmalayici."""
    return build_coxa_modular(cfg)


def build_femur_modular(cfg: HexapodCadConfig) -> Dict[str, bd.Shape]:
    """
    Desteksiz iki yarim plaka (08_FEMUR_L + 09_FEMUR_R) + vidasiz citcit kablo kapagi (10_FEMUR_SPINE_SNAP):
    - Her iki yan plaka tam boy entegre kopru omuzlari ile ortada opuser (gevsek standoff YOK!).
    - 3x M3x40 cift somun cebi (5.80 mm) + trapez hizalama kilidi (Z-pim yok).
    - Ust sirtinda 6.5x5.0 mm boydan boya kablo kanali + citcit kapak + Hip/Knee sogutma boslugu.
    """
    L = cfg.femur_len_mm                         # 70.0 mm
    t = cfg.femur_plate_t_mm                     # 3.2 mm
    gap_half = SERVO.horn_bracket_gap_mm / 2.0   # 18.35 mm
    plate_end_x = L - 32.0                       # 38.0 mm (Tibia -115 deg bukulumunde tam bosluk!)
    sx_end = L - 36.5                            # 33.5 mm

    hip_plate_pts = [
        (-15.5, 9.5), (-6.0, 16.8), (18.0, 16.8), (plate_end_x, 15.8),
        (plate_end_x, -15.8), (18.0, -16.8), (-6.0, -16.8), (-15.5, -9.5),
    ]
    with bd.BuildPart() as p_fp:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(*hip_plate_pts, align=None)
        bd.extrude(amount=t / 2.0, both=True)
    fp = _chamfer_safe(p_fp.part, 0.55)
    fp = _drill_horn_pattern(fp, axis_z_dir=False)

    # FEA-optimize hafifletme delikleri (proksimal Z egilme kesitini korumak icin O8.0 -> O5.2 mm) + sığ Stealth Brutalism panel olugu
    femur_holes = [(19.5, 2.6), (plate_end_x - 8.0, 2.6)] if L < 76.0 else [(18.5, 3.2), ((18.5 + plate_end_x - 8.5) / 2.0, 3.2), (plate_end_x - 8.5, 3.0)]
    for hx, hr in femur_holes:
        fp = _safe_cut(fp, bd.Cylinder(hr, 14.0, rotation=(90, 0, 0)).translate((hx, 0.0, 0.0)))
    # Yalnizca 08-FM-L stencil icin kucuk sig panel (12x6x0.45 mm) -> proksimal govde tam 3.2 mm kalir, Z_bed=0 tertemiz C3D10!
    outer_pocket = _chamfer_safe(bd.Box(12.0, 0.55, 6.0), 0.15).translate((23.5, +t / 2.0 + 0.1, 0.0))
    fp = _safe_cut(fp, outer_pocket)

    y_mid = gap_half + t / 2.0
    # Her yari plaka icinde Knee besik rayi (Z=+-12.7..+-15.6 -> knee_srv_cut +-12.6 centik acmaz!) + kalin yanak + Stealth Brutalism gusset
    cradle_start, cradle_end = min(44.0, L - 34.5), L - 7.5
    cradle_mid, cradle_len = (cradle_start + cradle_end) / 2.0, cradle_end - cradle_start
    cradle_end_b = L - 21.0
    cradle_mid_b, cradle_len_b = (cradle_start + cradle_end_b) / 2.0, cradle_end_b - cradle_start
    knee_rail_t = bd.Box(cradle_len, gap_half, 2.9).translate((cradle_mid, gap_half / 2.0, +14.15))
    knee_rail_b = bd.Box(cradle_len_b, gap_half, 2.9).translate((cradle_mid_b, gap_half / 2.0, -14.15))
    cradle_cheek = _chamfer_safe(bd.Box(9.0, 2.8, 28.4).translate((plate_end_x - 1.5, +17.4, 0.0)), 0.35)
    # Distal ray kokunde (X=37.5..47.0, Y=16.0..21.55, Z=+-12.7..+-15.6) + X-Z kok takviye payandasi (|Z|=9.6..15.6, Y=16.85..21.55 -> 2x derinlik, 0.00 mm3 servo/tibia/spine!)
    with bd.BuildPart() as p_k_gus:
        with bd.BuildSketch(bd.Plane.XY):
            bd.Polygon(
                (plate_end_x - 0.5, 15.8),
                (plate_end_x - 0.5, gap_half + t),
                (plate_end_x + 2.6, gap_half + t),
                (plate_end_x + 9.0, 15.8),
                align=None,
            )
        bd.extrude(amount=1.45, both=True)
    knee_gusset_t = p_k_gus.part.translate((0.0, 0.0, +14.15))
    knee_gusset_b = p_k_gus.part.translate((0.0, 0.0, -14.15))
    # X-Z kok ucgen payandasi (|Z|=9.6..12.8, X=40.5..47.5, Y=16.85..21.55) -> dof=2 90-deg kok stresini keser!
    with bd.BuildPart() as p_xz_gus:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(
                (plate_end_x + 1.5, +9.6),
                (plate_end_x + 1.5, +12.9),
                (plate_end_x + 9.5, +12.9),
                align=None,
            )
        bd.extrude(amount=(gap_half + t - 16.85))
    xz_gus_t = p_xz_gus.part.translate((0.0, gap_half + t, 0.0))
    xz_gus_b = xz_gus_t.mirror(bd.Plane.XY)
    # Ray-yanak ic kosesinde (X=40.5..46.8, Y=11.2..16.5, Z=+-12.7..+-15.6) stres dagitma koprusu (knee_srv_cut +-12.6 disinda!)
    with bd.BuildPart() as p_in_fil:
        with bd.BuildSketch(bd.Plane.XY):
            bd.Polygon(
                (plate_end_x + 2.5, 16.5),
                (plate_end_x + 2.5, 11.2),
                (plate_end_x + 8.8, 16.5),
                align=None,
            )
        bd.extrude(amount=1.45, both=True)
    knee_inner_fil_t = p_in_fil.part.translate((0.0, 0.0, +14.15))
    knee_inner_fil_b = p_in_fil.part.translate((0.0, 0.0, -14.15))
    # Proksimal boss'lar arasi surekli ic kaburga (tab_wall Z=12.6 altinda surekli Z=9.2..12.2, 3.0 mm kalin kiris!)
    prox_rib_b = bd.Box(22.0, 3.0, 5.8).translate((25.0, gap_half - 1.5, -13.0))
    prox_rib_t_rear = bd.Box(5.8, 3.0, 5.4).translate((16.8, gap_half - 1.5, +12.9))
    prox_rib_t_fwd = bd.Box(9.2, 3.0, 5.4).translate((33.4, gap_half - 1.5, +12.9))
    prox_rib_t_bridge = bd.Box(20.0, 3.0, 3.0).translate((24.8, gap_half - 1.5, +10.7))
    prox_ribs = prox_rib_b + prox_rib_t_rear + prox_rib_t_fwd + prox_rib_t_bridge

    boss_pts = [(14.5, +13.4), (sx_end, +13.0), (14.5, -13.4)]
    half_towers = bd.Compound([bd.Cylinder(4.8, gap_half).rotate(bd.Axis.X, 90.0).translate((bx, gap_half / 2.0, bz)) for bx, bz in boss_pts])

    side_l = (
        fp.translate((0.0, +y_mid, 0.0))
        + knee_rail_t
        + knee_rail_b
        + cradle_cheek
        + knee_gusset_t
        + knee_gusset_b
        + xz_gus_t
        + xz_gus_b
        + knee_inner_fil_t
        + knee_inner_fil_b
        + prox_ribs
        + half_towers
    ).clean()
    side_r = side_l.mirror(bd.Plane.XZ)

    # M3 gecis & 5.80 mm altigen somun cepleri + kizak/kablo kanali
    for bx, bz in boss_pts:
        m3_bore = bd.Cylinder(PRINT_FIT.m3_clearance_d_mm / 2.0, (y_mid + t) * 2.2).rotate(bd.Axis.X, 90.0).translate((bx, 0.0, bz))
        nut_r = build_hex_nut_pocket(PRINT_FIT.m3_nut_flat_mm, 3.0).rotate(bd.Axis.X, 90.0).translate((bx, -(y_mid + t / 2.0) + 1.2, bz))
        side_l = _safe_cut(side_l, m3_bore)
        side_r = _safe_cut(side_r, bd.Compound([m3_bore, nut_r]))

    # Trapez kilit (sag erkek / sol disi) - asla ters kapanmaz
    t_key_pos = (sx_end, 0.0, -13.0)
    side_r = side_r + build_trapezoid_key(5.0, 4.0, 2.5, clear=0.0).rotate(bd.Axis.X, -90.0).translate(t_key_pos)
    side_l = _safe_cut(side_l, build_trapezoid_key(5.0, 4.0, 2.5, clear=PRINT_FIT.dovetail_clear_mm).rotate(bd.Axis.X, -90.0).translate((sx_end, -0.2, -13.0)))

    # 10_FEMUR_SPINE_SNAP (0.00 mm3 cakismali, boss-yuvali, 45 deg citcit kollu dorsal kablo kapagi!)
    spine_x0, spine_x1 = 13.0, L - 15.5
    spine_mid, spine_len = (spine_x0 + spine_x1) / 2.0, spine_x1 - spine_x0
    wire_groove_cut = bd.Box(spine_len + 6.0, PRINT_FIT.cable_groove_w_mm, PRINT_FIT.cable_groove_d_mm).translate((spine_mid, 0.0, +14.8))
    strain_notch_femur = bd.Box(2.4, 10.0, 3.2).translate((spine_x0 + 2.0, 0.0, +14.6))
    knee_srv_cut = bd.Box(SERVO.body_length_mm + 1.0, 33.6, SERVO.body_width_mm + 0.4).translate((L - SERVO.shaft_offset_from_center_mm, 0.0, 0.0))
    knee_horn_clear = bd.Cylinder(11.4, 39.0).rotate(bd.Axis.X, 90.0).translate((L, 0.0, 0.0))
    knee_plug_cut = bd.Box(PRINT_FIT.servo_rear_plug_clear_mm + 2.0, 23.0, 19.0).translate((L - 33.95 - (PRINT_FIT.servo_rear_plug_clear_mm + 2.0) / 2.0, -4.0, 0.0))
    side_l = _safe_cut(side_l, bd.Compound([wire_groove_cut, strain_notch_femur, knee_srv_cut, knee_horn_clear, knee_plug_cut]))
    side_r = _safe_cut(side_r, bd.Compound([wire_groove_cut, strain_notch_femur, knee_srv_cut, knee_horn_clear, knee_plug_cut]))

    # Genislik 36.3 mm (Y=+-18.15 -> fp ic duvari +-18.35'e 0.20 mm temiz pay!), alt yuzey Z=15.8 (knee_rail_t Z=15.6'ya 0.20 mm pay!)
    spine_base = _chamfer_safe(bd.Box(spine_len, 36.3, 4.0), 0.55).translate((spine_mid, 0.0, +17.8))
    # Iki M3 kopru kulesi icin tam oturan r=5.05 mm (+0.25 mm pay) yuva bosluklari (0.00 mm3!)
    boss_relief_cuts = [
        bd.Cylinder(5.05, 38.0).rotate(bd.Axis.X, 90.0).translate((bx, 0.0, bz))
        for bx, bz in boss_pts if bz > 0
    ]
    # Acik orta cepte (X=[20.2..27.8]) 45 deg pahli cift cantilever citcit kol & dis kilit tirnagi (knee_rail_t'den tamamen uzak!)
    tab_x0, tab_x1 = 20.2, 27.8
    tab_mid, tab_len = (tab_x0 + tab_x1) / 2.0, tab_x1 - tab_x0
    snap_parts: List[bd.Shape] = []
    for sy_sign in (-1.0, 1.0):
        tab_wall = bd.Box(tab_len, 1.35, 3.4).translate((tab_mid, sy_sign * 17.15, +14.3))
        with bd.BuildPart() as p_barb:
            with bd.BuildSketch(bd.Plane.YZ):
                bd.Polygon(
                    (sy_sign * 17.65, 12.6),
                    (sy_sign * 18.55, 13.5),
                    (sy_sign * 17.65, 14.4),
                    align=None,
                ) if sy_sign > 0 else bd.Polygon(
                    (sy_sign * 17.65, 14.4),
                    (sy_sign * 18.55, 13.5),
                    (sy_sign * 17.65, 12.6),
                    align=None,
                )
            bd.extrude(amount=(tab_len - 1.2) / 2.0, both=True)
        snap_parts.extend([tab_wall, p_barb.part.translate((tab_mid, 0.0, 0.0))])
    snap_groove_l = bd.Box(tab_len + 0.6, 1.0, 2.2).translate((tab_mid, +18.65, +13.5))
    snap_groove_r = bd.Box(tab_len + 0.6, 1.0, 2.2).translate((tab_mid, -18.65, +13.5))
    side_l = _safe_cut(side_l, snap_groove_l)
    side_r = _safe_cut(side_r, snap_groove_r)

    spine_groove_under = bd.Box(spine_len - 4.0, PRINT_FIT.cable_groove_w_mm, 2.0).translate((spine_mid, 0.0, +16.6))
    cyan_len = max(24.0, spine_len - 10.0)
    spine_top_cut = bd.Box(cyan_len + 2.0, 4.4, 1.0).translate((spine_mid, 0.0, +19.55))
    femur_spine = _safe_cut(spine_base + bd.Compound(snap_parts), bd.Compound([spine_groove_under, spine_top_cut, *boss_relief_cuts]))

    # Temiz C3D10 meshi icin deboss'u dis baski duzlemi (Z_bed=0) yerine 0.5 mm gomme panel icinde konumla!
    side_l = _apply_deboss(side_l, "08-FM-L", (23.5, y_mid + t / 2.0 - 0.5 - 0.20, 0.0), font_size=2.4, depth=0.35, rot_xyz=(-90.0, 0.0, 0.0)).clean()
    side_r = _apply_deboss(side_r, "09-FM-R", (23.5, -(y_mid + t / 2.0 - 0.5 - 0.20), 0.0), font_size=2.4, depth=0.35, rot_xyz=(+90.0, 0.0, 0.0)).clean()
    femur_spine = _apply_deboss(femur_spine, "10-CAP", (spine_mid, -12.0, +19.5), font_size=2.8, depth=0.50)

    # Gercek Donanim Detaylari (4x M2.5 horn civatasi + M3 merkez vida + gomme kablo kanali kapagi)
    cyan_bar = _chamfer_safe(bd.Box(cyan_len, 3.6, 0.7), 0.18).translate((spine_mid, 0.0, +19.45))
    femur_gold_rails = bd.Compound([_chamfer_safe(bd.Box(max(18.0, spine_len - 5.0), 1.5, 0.7), 0.2).translate((spine_mid, sy, +19.55)) for sy in (-16.0, +16.0)])
    hip_bolt_list: List[bd.Shape] = [
        bd.Cylinder(5.4, 0.8).rotate(bd.Axis.X, 90.0).translate((0.0, sy, 0.0)) for sy in (-(gap_half + t + 0.1), +(gap_half + t + 0.1))
    ]
    for hx, hy, dia in horn_hole_offsets():
        hr = 2.3 if dia > 3.0 else 1.55
        hh = 1.0 if dia > 3.0 else 0.75
        for sy in (-(gap_half + t + 0.45), +(gap_half + t + 0.45)):
            hip_bolt_list.append(build_fastener_head(hr, hh).rotate(bd.Axis.X, -90.0 if sy > 0 else 90.0).translate((hx, sy, hy)))
    hip_chrome_discs = bd.Compound(hip_bolt_list)
    hip_gold_bezels = bd.Compound([
        (bd.Cylinder(13.2, 1.0) - bd.Cylinder(11.0, 2.4)).rotate(bd.Axis.X, 90.0).translate((0.0, sy, 0.0)) for sy in (-(gap_half + t + 0.15), +(gap_half + t + 0.15))
    ])
    m3_fem_screw = build_din912_screw(nominal_d=3.0, length=45.0, head_h_override=2.2, thread_rings=False)
    m3_fem_nut = build_m3_hex_nut(across_flats=5.50, thickness=2.40, bore_d=2.55)
    bolts = bd.Compound([
        m3_fem_screw.rotate(bd.Axis.X, -90.0).translate((bx, +(y_mid + t / 2.0), bz))
        for bx, bz in boss_pts
    ] + [
        m3_fem_nut.rotate(bd.Axis.X, 90.0).translate((bx, -(y_mid + t / 2.0) + 1.2, bz))
        for bx, bz in boss_pts
    ])

    return {
        "femur_l": side_l,
        "femur_r": side_r,
        "femur_plates": side_l + side_r,
        "femur_spine": femur_spine,
        "femur_standoffs": hip_gold_bezels,
        "femur_chrome": bolts + hip_chrome_discs,
        "femur_cyan": cyan_bar + femur_gold_rails,
    }


def build_femur_assembly(cfg: HexapodCadConfig) -> Dict[str, bd.Shape]:
    """Geriye uyumlu sarmalayici."""
    return build_femur_modular(cfg)


def build_tibia_modular(cfg: HexapodCadConfig) -> Dict[str, bd.Shape]:
    """
    Harici metal mil GEREKTİRMEYEN iki duz yarim kabuklu Tibia (11_TIBIA_L + 12_TIBIA_R)
    + bastirmali 12 mm altigen bayonet kilitli konik 3-tirnakli TPU Ayak (13_FOOT_TPU_CLAW - TOP AYAK YOK!).
    """
    L = cfg.tibia_len_mm                         # 92.0 mm
    t = cfg.tibia_plate_t_mm                     # 3.2 mm
    gap_half = SERVO.horn_bracket_gap_mm / 2.0   # 18.35 mm
    foot_r = cfg.foot_max_radius_mm              # 10.5 mm
    clamp_end_x = 51.5

    in_y0, out_y0 = gap_half, gap_half + t
    in_y1, out_y1 = 9.5, 9.5 + t

    def _build_ribbon_cheek(sign_y: float) -> bd.Shape:
        # FEA-guclendirilmis Stealth Brutalism zirhli boyun (5.3-6.2 mm kalinlik + R1.8 ic/dis stres radyusu!):
        # Ic yuzey X=23.4'e kadar Y=18.35'te kalarak diz servo (-110..-40 deg, max X=22.70) carpisma payini korur.
        # Dis yuzey X=29.0'a kadar Y=21.55 (baski tablasinda 0 overhang!) duz uzanip X=30.5'te M3 civata duzlugune iner.
        pts_xy = [
            (-14.5, sign_y * in_y0), (23.4, sign_y * in_y0), (25.2, sign_y * in_y1), (clamp_end_x, sign_y * in_y1),
            (clamp_end_x, sign_y * out_y1), (30.5, sign_y * out_y1), (28.8, sign_y * out_y0), (-14.5, sign_y * out_y0),
        ]
        if sign_y < 0:
            pts_xy = list(reversed(pts_xy))
        with bd.BuildPart() as p_rib:
            with bd.BuildSketch(bd.Plane.XY) as sk:
                bd.Polygon(*pts_xy, align=None)
                fil_verts = [v for v in sk.vertices() if 22.8 < v.X < 29.5]
                if fil_verts:
                    try:
                        bd.fillet(fil_verts, radius=1.8)
                    except Exception:
                        pass
            bd.extrude(amount=16.0, both=True)
        # Ikiz dis ucgen Stealth Brutalism payandalari (M3 X=34.0 civata yuvasini |Z|<=4.6 acik birakarak Y=12.7..21.55 arasini kilitler!)
        with bd.BuildPart() as p_buttress:
            with bd.BuildSketch(bd.Plane.XY):
                b_pts = [
                    (27.0, sign_y * out_y0),
                    (29.8, sign_y * out_y0),
                    (40.2, sign_y * out_y1),
                    (27.0, sign_y * out_y1),
                ]
                if sign_y < 0:
                    b_pts = list(reversed(b_pts))
                bd.Polygon(*b_pts, align=None)
            bd.extrude(amount=14.0, both=True)
        # Civata koridoru (|Z| <= 4.7 mm) kesimi: X=34.0 M3 soket bas %100 duz ve alyan anahtari acik!
        bolt_corridor = bd.Box(16.0, 12.0, 9.4).translate((35.5, sign_y * 17.5, 0.0))
        buttresses = _safe_cut(p_buttress.part, bolt_corridor)
        return (p_rib.part + buttresses).clean()

    side_profile_pts = [
        (-14.5, 9.0), (-5.5, 15.2), (18.0, 15.0), (30.2, 12.0), (40.5, 8.2), (clamp_end_x, 6.2),
        (clamp_end_x, -6.2), (40.5, -8.2), (30.2, -12.0), (18.0, -15.0), (-5.5, -15.2), (-14.5, -9.0),
    ]
    with bd.BuildPart() as p_mask:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(*side_profile_pts, align=None)
        bd.extrude(amount=26.0, both=True)

    cheek_l = _chamfer_safe(_build_ribbon_cheek(+1.0) & p_mask.part, 0.45)
    cheek_r = _chamfer_safe(_build_ribbon_cheek(-1.0) & p_mask.part, 0.45)
    cheek_l = _drill_horn_pattern(cheek_l, axis_z_dir=False)
    cheek_r = _drill_horn_pattern(cheek_r, axis_z_dir=False)

    # Passive_Horn_01 yuvasi sag (-Y) yanakta
    ph_seat_r = bd.Cylinder(PRINT_FIT.passive_horn_pocket_d_mm / 2.0, PRINT_FIT.passive_horn_pocket_depth_mm).rotate(bd.Axis.X, 90.0).translate((0.0, -(in_y0 + 1.2), 0.0))
    cheek_r = _safe_cut(cheek_r, ph_seat_r)

    # Sekillendirilmis V-daralan Y-kopru + M3 somun cepleri etrafinda 1.85 mm et kalinlikli O10.4 mm bosslar + ince Raptor Blade govde
    with bd.BuildPart() as p_yoke:
        with bd.BuildSketch(bd.Plane.XY):
            bd.Polygon(
                (25.0, -9.6), (29.0, -9.6), (clamp_end_x, -5.2),
                (clamp_end_x, +5.2), (29.0, +9.6), (25.0, +9.6),
                align=None,
            )
        bd.extrude(amount=5.8, both=True)
    y_bridge_full = _chamfer_safe(p_yoke.part, 0.55)
    m3_pads = bd.Compound([
        _chamfer_safe(bd.Cylinder(5.2, in_y1 * 2.0 + 0.4).rotate(bd.Axis.X, 90.0).translate((bx, 0.0, 0.0)), 0.3)
        for bx in (34.0, 48.5)
    ])
    with bd.BuildPart() as p_blade:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(
                (42.0, +5.8), (58.0, +5.6), (L - 10.5, +4.8),
                (L - 10.5, -4.8), (54.0, -6.8), (42.0, -5.8),
                align=None,
            )
        bd.extrude(amount=4.6, both=True)
    blade_body = _chamfer_safe(p_blade.part, 0.5)
    # 10 mm altigen anti-donus bayonet ucu + merkez M3 somun/vida kilit kanali
    with bd.BuildPart() as p_hex_tip:
        with bd.BuildSketch(bd.Plane.YZ):
            bd.RegularPolygon(radius=10.0 / math.sqrt(3.0), side_count=6)
        bd.extrude(amount=6.5, both=True)
    hex_bayonet = p_hex_tip.part.translate((L - 10.5, 0.0, 0.0))

    full_core = y_bridge_full + m3_pads + blade_body + hex_bayonet
    split_box_r = bd.Box(L + 40.0, 60.0, 60.0).translate((L / 2.0 - 10.0, -30.0, 0.0))
    split_box_l = bd.Box(L + 40.0, 60.0, 60.0).translate((L / 2.0 - 10.0, +30.0, 0.0))
    half_core_l = _safe_cut(full_core, split_box_r)
    half_core_r = _safe_cut(full_core, split_box_l)

    tibia_l = cheek_l + half_core_l
    tibia_r = cheek_r + half_core_r

    # 2x M3 birlesim deligi (duz yan duvarda: 34.0 ve 48.5) + 5.80mm somun cepleri
    for bx, bz in [(34.0, 0.0), (48.5, 0.0)]:
        bore = bd.Cylinder(PRINT_FIT.m3_clearance_d_mm / 2.0, 32.0).rotate(bd.Axis.X, 90.0).translate((bx, 0.0, bz))
        nut_pocket = build_hex_nut_pocket(PRINT_FIT.m3_nut_flat_mm, 3.0).rotate(bd.Axis.X, 90.0).translate((bx, -7.2, bz))
        tibia_l = _safe_cut(tibia_l, bore)
        tibia_r = _safe_cut(tibia_r, bd.Compound([bore, nut_pocket]))

    # Ayak ucu eksenel M3 vida kilitlemesi + GERCEK eksenel M3 somun cebi (yandan dusmeli!)
    tip_m3_bore = bd.Cylinder(PRINT_FIT.m3_clearance_d_mm / 2.0, 20.0, rotation=(0, 90, 0)).translate((L - 12.0, 0.0, 0.0))
    tip_nut_pocket = build_hex_nut_pocket(PRINT_FIT.m3_nut_flat_mm, 3.2).rotate(bd.Axis.Y, 90.0).translate((L - 16.0, 0.0, 0.0))
    tip_nut_slot = bd.Box(3.4, 9.0, PRINT_FIT.m3_nut_flat_mm + 0.2).translate((L - 16.0, -3.5, 0.0))
    tibia_l = _safe_cut(tibia_l, bd.Compound([tip_m3_bore, tip_nut_pocket]))
    tibia_r = _safe_cut(tibia_r, bd.Compound([tip_m3_bore, tip_nut_pocket, tip_nut_slot]))

    tibia_l = _apply_deboss(tibia_l, "11-TB-L", (41.2, +in_y1 + t - 0.35, 0.0), font_size=2.4, depth=0.45, rot_xyz=(-90.0, 0.0, 0.0)).clean()
    tibia_r = _apply_deboss(tibia_r, "12-TB-R", (41.2, -(in_y1 + t - 0.35), 0.0), font_size=2.4, depth=0.45, rot_xyz=(+90.0, 0.0, 0.0)).clean()

    # 13_FOOT_TPU_CLAW: 10.25 mm altigen bayonet yuvali ince konik TPU ayak botu (watertight tek parca)
    dx_tip = max(6.0, (foot_r - 2.8 * 0.4695) / 0.8829)
    main_end_x = dx_tip - 2.4
    boot_start_x = L - 13.0
    boot_collar = bd.Cylinder(7.4, 11.0, rotation=(0, 90, 0)).translate((L - 7.5, 0.0, 0.0))
    boot_cone = bd.Cone(7.4, 4.0, (L + main_end_x) - boot_start_x).rotate(bd.Axis.Y, 90.0).translate(((boot_start_x + L + main_end_x) / 2.0, 0.0, 0.0))
    boot_tip = bd.Cone(4.15, 2.6, 3.2).rotate(bd.Axis.Y, 90.0).translate((L + (main_end_x + dx_tip) / 2.0 - 0.8, 0.0, 0.0))
    tpu_body = (boot_collar + boot_cone + boot_tip).clean()
    with bd.BuildPart() as p_hex_sock:
        with bd.BuildSketch(bd.Plane.YZ):
            bd.RegularPolygon(radius=10.25 / math.sqrt(3.0), side_count=6)
        bd.extrude(amount=6.8, both=True)
    foot_socket_cut = p_hex_sock.part.translate((L - 10.2, 0.0, 0.0))
    foot_lock_hole = bd.Cylinder(PRINT_FIT.m3_clearance_d_mm / 2.0, 16.0, rotation=(0, 90, 0)).translate((L - 5.5, 0.0, 0.0))
    tpu_foot = _safe_cut(tpu_body, bd.Compound([foot_socket_cut, foot_lock_hole])).clean()

    # Gercek Donanim Detaylari (Ince anodized halka + 4x M2.5 horn civatasi + M3 merkez vida)
    tibia_cyan = _chamfer_safe(bd.Box(8.0, 9.6, 1.4).translate((58.0, 0.0, 0.0)), 0.2)
    knee_gold_bezels = bd.Compound([
        (bd.Cylinder(13.2, 1.0) - bd.Cylinder(11.0, 2.4)).rotate(bd.Axis.X, 90.0).translate((0.0, sy, 0.0))
        for sy in (-(gap_half + t + 0.15), +(gap_half + t + 0.15))
    ])
    knee_bolt_list: List[bd.Shape] = [
        bd.Cylinder(5.4, 0.8).rotate(bd.Axis.X, 90.0).translate((0.0, +(gap_half + t + 0.1), 0.0)),
    ]
    for hx, hy, dia in horn_hole_offsets():
        hr = 2.3 if dia > 3.0 else 1.55
        hh = 1.0 if dia > 3.0 else 0.75
        for sy in (-(gap_half + t + 0.45), +(gap_half + t + 0.45)):
            if sy < 0 and dia <= 3.0:
                # Pasif idler (-Y) tarafinda yalnizca merkez M3 vida basi bulunur (4x M2.5 horn civatasi yok)
                continue
            knee_bolt_list.append(build_fastener_head(hr, hh).rotate(bd.Axis.X, -90.0 if sy > 0 else 90.0).translate((hx, sy, hy)))
    m3_tib_screw = build_din912_screw(nominal_d=3.0, length=22.0, head_h_override=2.2, thread_rings=False)
    m3_tib_nut = build_m3_hex_nut(across_flats=5.50, thickness=2.40, bore_d=2.55)
    for bx in (34.0, 48.5):
        knee_bolt_list.append(m3_tib_screw.rotate(bd.Axis.X, -90.0).translate((bx, +(in_y1 + t), 0.0)))
        knee_bolt_list.append(m3_tib_nut.rotate(bd.Axis.X, 90.0).translate((bx, -7.2, 0.0)))
    knee_chrome_discs = bd.Compound(knee_bolt_list)
    ankle_gold_collar = _chamfer_safe(bd.Cylinder(7.6, 1.4, rotation=(0, 90, 0)).translate((L - 13.7, 0.0, 0.0)), 0.25)

    return {
        "tibia_l": tibia_l,
        "tibia_r": tibia_r,
        "tibia_carbon": tibia_l + tibia_r,
        "tibia_titanium": _chamfer_safe(bd.Cylinder(7.0, 5.0, rotation=(0, 90, 0)).translate((L - 8.0, 0.0, 0.0)), 0.35),
        "tibia_gold": knee_gold_bezels + ankle_gold_collar,
        "tibia_chrome": knee_chrome_discs,
        "tibia_cyan": tibia_cyan,
        "tpu_foot": tpu_foot,
    }


def build_tibia_and_foot(cfg: HexapodCadConfig) -> Dict[str, bd.Shape]:
    """Geriye uyumlu sarmalayici."""
    return build_tibia_modular(cfg)


# ---------------------------------------------------------------------------
# C. HER PARCA AYRI DUZ Z=0 BASKI ZEMININDE (print_parts/)
# ---------------------------------------------------------------------------
def build_modular_print_parts(cfg: HexapodCadConfig) -> Dict[str, bd.Shape]:
    """
    Tum uretim parcalarini baskiya hazir halde Z_min == 0.0 mm ve XY merkezde dondurur.
    Her dosya destek gerektirmeden tek tek tablaya oturtulabilir.
    """
    chassis = build_chassis_parts(cfg)
    coxa = build_coxa_modular(cfg)
    femur = build_femur_modular(cfg)
    tibia = build_tibia_modular(cfg)

    parts: Dict[str, bd.Shape] = {
        "00_TEST_COUPON": build_test_coupon(cfg),
        "01_CH_LOWER": orient_for_print_bed(chassis["chassis_lower"]),
        "02_VISOR_POD": orient_for_print_bed(chassis["visor_pod"], rot_xyz=(0.0, -90.0, 0.0)),   # Arka duz yuzu zeminde (desteksiz!)
        "03_BRAIN_SLED": orient_for_print_bed(chassis["brain_tray"]),
        "03B_BUS_SHELF": orient_for_print_bed(chassis["bus_bridge"], rot_xyz=(180.0, 0.0, 0.0)),  # Ust duz yuzu zeminde!
        "04_CH_TOP_LID": orient_for_print_bed(chassis["chassis_top"], rot_xyz=(180.0, 0.0, 0.0)), # Duz tavan zeminde!
        "05_SKID_RAILS": orient_for_print_bed(chassis["skid_rails"]),
        "06_COXA_BOT": orient_for_print_bed(coxa["coxa_bot"]),                                      # Alt horn duz yuzu zeminde!
        "07_COXA_TOP": orient_for_print_bed(coxa["coxa_top"], rot_xyz=(180.0, 0.0, 0.0)),           # Ust horn duz yuzu zeminde!
        "08_FEMUR_L": orient_for_print_bed(femur["femur_l"], rot_xyz=(-90.0, 0.0, 0.0)),           # Dis yan plaka zeminde!
        "09_FEMUR_R": orient_for_print_bed(femur["femur_r"], rot_xyz=(+90.0, 0.0, 0.0)),           # Dis yan plaka zeminde!
        "10_FEMUR_SPINE_SNAP": orient_for_print_bed(femur["femur_spine"], rot_xyz=(180.0, 0.0, 0.0)), # Ust kapak yuzu zeminde!
        "11_TIBIA_L": orient_for_print_bed(tibia["tibia_l"], rot_xyz=(-90.0, 0.0, 0.0)),           # Genis dis yanak zeminde!
        "12_TIBIA_R": orient_for_print_bed(tibia["tibia_r"], rot_xyz=(+90.0, 0.0, 0.0)),           # Genis dis yanak zeminde!
        "13_FOOT_TPU_CLAW": orient_for_print_bed(tibia["tpu_foot"], rot_xyz=(0.0, -90.0, 0.0)),    # Genis altigen yakasi zeminde, uc yukari!
        "14_LIPO_SNAP_DOOR": orient_for_print_bed(chassis["lipo_door"]),                           # Dis duz yuzeyi zeminde (0 destek, tam yapışma)!
    }
    return parts
