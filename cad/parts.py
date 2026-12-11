"""Gercek uretilebilir (DfAM 3D baski LEGO clamshell + kablo kanalli) parametrik CAD parcalari."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import build123d as bd

from .components import (
    PRINT_FIT,
    SERVO,
    build_embossed_tag,
    build_fastener_head,
    build_hex_nut_pocket,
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
    xt60_pocket = bd.Box(14.0, 24.0, 16.0).translate((-cfg.lipo_size_mm[0] / 2.0 - 6.0, 0.0, bay_floor_z + 8.5))
    upper_cav_h = canopy_inner_z - 15.5
    upper_cav = _octagonal_prism(dome_len - 2.0 * cfg.wall_mm - 4.0, dome_w - 2.0 * cfg.wall_mm - 6.0, upper_cav_h, bevel_xy=8.0).translate(
        (0.0, 0.0, 15.5 + upper_cav_h / 2.0)
    )
    pocket_cutters: List[bd.Shape] = [lower_cav, xt60_pocket, upper_cav]

    # Alttan LiPo cirt-cirt (Velcro) yuvasi + USB-C & Harici KCD1 Guc Salteri (arka kuyruk)
    for vx in (-20.0, +20.0):
        pocket_cutters.append(bd.Box(16.0, 3.4, 8.0).translate((vx, -20.5, bay_floor_z - 1.2)))
        pocket_cutters.append(bd.Box(16.0, 3.4, 8.0).translate((vx, +20.5, bay_floor_z - 1.2)))
    # Alt kat arka duvar (Z=-6.5): Sagda 2x USB-C (Y=-10.5) ve Solda kompakt KCD1-11 guc anahtari (Y=+10.5)
    pocket_cutters.append(bd.Box(14.0, 15.0, 7.5).translate((tail_x + 2.0, -10.5, -6.5)))
    pocket_cutters.append(bd.Box(14.0, 15.0, 10.5).translate((tail_x + 2.0, +10.5, -6.5)))

    # Ust kat arka duvar (Z=+8.5): Merkez ToF sensor yuvasi (split_z=+16.0 altinda saglam kopru ile)
    rear_tof_pocket = bd.Box(8.0, 12.0, 9.0).translate((tail_x + 2.0, 0.0, +8.5))
    pocket_cutters.append(rear_tof_pocket)
    # On 02_VISOR_POD surme kartusu yuvasi + Yan Kilitleme Kanallari + On/Arka Merkez Kablo & Soket Koridoru
    pod_slot_cut = bd.Box(20.0, 64.0, 34.0).translate((nose_x - 2.0, 0.0, -1.0))
    pod_rail_cut_l = bd.Box(5.0, 3.6, 28.0).translate((nose_x - 4.2, +(63.2 / 2.0 + 1.2), +2.0))
    pod_rail_cut_r = bd.Box(5.0, 3.6, 28.0).translate((nose_x - 4.2, -(63.2 / 2.0 + 1.2), +2.0))
    front_wire_corridor = bd.Box(42.0, 22.0, 22.0).translate((nose_x - 25.0, 0.0, +4.5))
    rear_wire_corridor = bd.Box(30.0, 18.0, 18.0).translate((tail_x + 27.0, 0.0, +5.0))
    pocket_cutters.extend([pod_slot_cut, pod_rail_cut_l, pod_rail_cut_r, front_wire_corridor, rear_wire_corridor])

    # 05_SKID_RAILS alt kirlangic (45 deg dovetail) disi kanallari (bay_floor_z = -18.0 altinda guvenli pay; 3S LiPo alt kapak icin +-22.5 mm aciklik!)
    for sy in (-cfg.bay_width_mm / 2.0 + 4.5, cfg.bay_width_mm / 2.0 - 4.5):
        with bd.BuildPart() as p_dt_cut:
            with bd.BuildSketch(bd.Plane.YZ):
                bd.Polygon((-2.65, -20.8), (+2.65, -20.8), (+3.45, -18.85), (-3.45, -18.85), align=None)
            bd.extrude(amount=(cfg.bay_length_mm - 16.0) / 2.0, both=True)
        pocket_cutters.append(p_dt_cut.part.translate((0.0, sy, 0.0)))

    # Alttan vidasiz surgu + RAM citcit mandalli 3S LiPo pil kapagi acikligi (36.4x80 mm -> 76x36 LiPo rahat duser!)
    lipo_hatch_cut = bd.Box(80.0, 36.4, 5.0).translate((-1.0, 0.0, -19.2))
    lipo_front_lip_slot = bd.Box(5.0, 21.0, 1.4).translate((+40.0, 0.0, -18.6))
    pocket_cutters.extend([lipo_hatch_cut, lipo_front_lip_slot])
    for sy_side in (-1.0, 1.0):
        pocket_cutters.append(bd.Box(72.0, 2.2, 1.4).translate((+2.0, sy_side * 19.1, -18.6)))
        pocket_cutters.append(bd.Box(16.0, 2.4, 4.0).translate((-30.0, sy_side * 19.1, -19.2)))
    pocket_cutters.append(bd.Box(3.0, 12.0, 2.6).translate((-40.0, 0.0, -19.3)))

    # Sol/Sag CH1-L ve CH2-R kablo kanallari + Yaw Servo Yuvalari + Sogutma Yarigi
    gold_rings_bot: List[bd.Shape] = []
    for sp in specs:
        # Yaw drop-in cep (STS3215 govde Z=-18.2..+18.2 icin Z=-18.3..+20.0 cep + Z=+4.8..+20.0 kulak genisletmesi)
        servo_pocket = (
            bd.Box(SERVO.body_length_mm + 0.6, SERVO.body_width_mm + 0.6, 38.3)
            .translate((-11.25, 0.0, 0.85))
            .rotate(bd.Axis.Z, sp.servo_orient_deg)
            .translate((sp.yaw_x, sp.yaw_y, 0.0))
        )
        servo_flange_pocket = (
            bd.Box(SERVO.body_length_mm + 2.2, SERVO.body_width_mm + 1.6, 15.2)
            .translate((-11.25, 0.0, 12.4))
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
        yaw_c_clearance = bd.Cylinder(17.5, body_h + 6.0).translate((sp.yaw_x, sp.yaw_y, 0.0))
        wing_slot = (
            bd.Box(32.0, 34.0, body_h + 6.0)
            .translate((18.0, 0.0, 0.0))
            .rotate(bd.Axis.Z, sp.base_yaw_deg)
            .translate((sp.yaw_x, sp.yaw_y, 0.0))
        )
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
    top_holes: List[bd.Shape] = []
    lid_fasteners: List[bd.Shape] = []
    pillar_h = canopy_outer_z - split_z - 0.6
    pillar_z_mid = split_z + pillar_h / 2.0
    for bx, by in lid_bolt_xy:
        bosses_lower.append(bd.Cylinder(4.6, 22.0).translate((bx, by, split_z - 11.0)))
        lower_holes.append(bd.Cylinder(PRINT_FIT.m3_insert_bore_d_mm / 2.0, 10.0).translate((bx, by, split_z - 4.0)))
        lower_holes.append(build_hex_nut_pocket(PRINT_FIT.m3_nut_flat_mm, 3.2).translate((bx, by, split_z - 6.0)))
        # Yandan somun sokma yarigi (baski sonrasi somun takilabilsin)
        side_dir = 1.0 if by > 0 else -1.0
        lower_holes.append(bd.Box(6.2, 6.4, 3.1).translate((bx, by + side_dir * 3.4, split_z - 6.0)))

        # Ust kapak ici vida sutunu (vidayi sikinca kubbe ezilmez!) + ust havsa cebi
        bosses_top.append(bd.Cylinder(4.4, pillar_h).translate((bx, by, pillar_z_mid)))
        top_holes.append(bd.Cylinder(PRINT_FIT.m3_clearance_d_mm / 2.0, pillar_h + 6.0).translate((bx, by, pillar_z_mid + 1.0)))
        top_holes.append(bd.Cylinder(3.15, 4.0).translate((bx, by, canopy_outer_z - 1.4)))
        lid_fasteners.append(build_fastener_head(2.4, 1.1).translate((bx, by, canopy_outer_z - 1.5)))

    # 6x Yaw STS3215 govde sabitleme (her servo cebinin arka/yan duvarinda govdeye kaynayan M2.5 vida bossu + pilot delik)
    for sp in specs:
        yaw_boss_pts = [(-37.6, -12.8), (-37.6, +12.8)] if abs(sp.servo_orient_deg) < 1.0 else [(-24.0, sp.side_sign * 15.8), (-37.6, -sp.side_sign * 12.8)]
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
        # Servo arka fis koridoru icindeki M3 boss etegini temizle (M3 insert Y=36.5'e dokunmaz)
        lower_holes.append(
            bd.Box(PRINT_FIT.servo_rear_plug_clear_mm + 2.0, 19.0, 28.0)
            .translate((-33.95 - (PRINT_FIT.servo_rear_plug_clear_mm + 2.0) / 2.0, 0.0, -2.0))
            .rotate(bd.Axis.Z, sp.servo_orient_deg)
            .translate((sp.yaw_x, sp.yaw_y, 0.0))
        )

    # 03_BRAIN_SLED taban sabitleme kuleleri (4x M2.5, tum PCB ve LiPo disinda (+-44.5, +-21.5)) + 02_VISOR_POD alt kilit delikleri
    sled_bot_z_pre = bay_floor_z + cfg.lipo_size_mm[2] + 1.5
    sled_mount_pts = [(-44.5, -18.5), (+44.5, -18.5), (-44.5, +18.5), (+44.5, +18.5)]
    sled_pillar_h = sled_bot_z_pre - bay_floor_z
    for sx, sy in sled_mount_pts:
        bosses_lower.append(bd.Cylinder(3.6, sled_pillar_h).translate((sx, sy, bay_floor_z + sled_pillar_h / 2.0)))
        lower_holes.append(bd.Cylinder(PRINT_FIT.m25_insert_bore_d_mm / 2.0, 7.0).translate((sx, sy, sled_bot_z_pre - 3.0)))
    for vy in (-24.0, +24.0):
        lower_holes.append(bd.Cylinder(PRINT_FIT.m25_clearance_d_mm / 2.0, 8.0).translate((nose_x - 2.0, vy, -18.5)))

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
    side_tof_z = split_z + 10.5
    for side in (-1.0, 1.0):
        # 1. Kaporta yan duvarina entegre dis koruyucu sensor yuvasi (housing boss)
        eave = _chamfer_safe(bd.Box(16.8, 6.4, 12.2), 0.8).translate(
            (side_tof_x, side * (dome_w / 2.0 + 0.6), side_tof_z)
        )
        side_eaves.append(eave)
        # 2. Sensor PCB cebi + ic I2C kablo gecis kanali (top_holes icine eklenerek kaportadan oyulur)
        side_pcb_cut = bd.Box(12.8, 6.2, 9.2).translate(
            (side_tof_x, side * (dome_w / 2.0 + 1.2), side_tof_z)
        )
        side_wire_cut = bd.Box(6.5, 10.0, 12.0).translate(
            (side_tof_x, side * (dome_w / 2.0 - 3.5), side_tof_z - 3.0)
        )
        top_holes.extend([side_pcb_cut, side_wire_cut])
        # 3. Titanyum cerceve (bezel) ve cyan VL53L8CX optik pencere
        s_bezel = (
            bd.Box(14.6, 2.0, 10.4) - bd.Box(11.2, 4.0, 7.4)
        ).translate((side_tof_x, side * (dome_w / 2.0 + 3.4), side_tof_z))
        s_lens = bd.Box(11.0, 1.4, 7.2).translate(
            (side_tof_x, side * (dome_w / 2.0 + 3.6), side_tof_z)
        )
        side_tof_bezels.append(s_bezel)
        side_tof_lenses.append(s_lens)

    # Ust Kapak On-Orta Yukari Bakan ST VL53L8CX Tavan ToF Penceresi (X=+36mm, Y=0, Z=canopy_outer_z) + I2C Kablo Yatağı
    top_tof_x = 36.0
    top_tof_pcb_cut = bd.Box(13.0, 16.2, 5.5).translate((top_tof_x, 0.0, canopy_outer_z - 3.5))
    top_tof_opt_cut = bd.Box(9.8, 12.8, 8.0).translate((top_tof_x, 0.0, canopy_outer_z - 1.5))
    top_tof_wire_groove = bd.Box(16.0, 4.6, 3.2).rotate(bd.Axis.Z, -38.0).translate((29.5, +8.0, canopy_inner_z - 0.6))
    top_holes.extend([top_tof_pcb_cut, top_tof_opt_cut, top_tof_wire_groove])
    # Industrial top-lid cooling louver grooves (clear of OLED/USB & top ToF)
    for vy in (-26.0, -20.5, +20.5, +26.0):
        top_holes.append(
            _chamfer_safe(bd.Box(34.0, 2.6, 1.8), 0.25).translate((-6.0, vy, canopy_outer_z - 0.3))
        )
    # Transverse rear armor grooves (yalnizca gercek 4x lid_bolt_xy deligi birakildi — sahte kose delikleri kaldirildi)
    for gx in (-26.0, -31.0):
        top_holes.append(
            _chamfer_safe(bd.Box(2.4, 34.0, 1.6), 0.25).translate((gx, 0.0, canopy_outer_z - 0.3))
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

    # 4. 02_VISOR_POD (4-Yuvasi Ayrilmis Tak-Cikar On Sensor Kartusu: Tachikoma 3-Pod + OV2640 + MLX90640 + 2x VL53L8CX ToF)
    pod_base = _chamfer_safe(bd.Box(16.0, 63.2, 33.2).translate((nose_x - 0.5, 0.0, -1.0)), 1.6)
    # Yan gecme kizak raylari + ust kapak kilitleme dudagi (vizor one dusmez!)
    pod_rail_l = _chamfer_safe(bd.Box(4.2, 2.8, 25.0).translate((nose_x - 4.2, +(63.2 / 2.0 + 1.0), +1.5)), 0.4)
    pod_rail_r = _chamfer_safe(bd.Box(4.2, 2.8, 25.0).translate((nose_x - 4.2, -(63.2 / 2.0 + 1.0), +1.5)), 0.4)
    pod_top_lip = _chamfer_safe(bd.Box(4.8, 52.0, 1.8).translate((nose_x - 4.0, 0.0, +15.1)), 0.4)
    # Tachikoma 3-pod optik cikintilar (alt merkez buyuk + ust yanlar 2 kucuk) + yuvarlatilmis cene tamponu
    tachikoma_main_boss = bd.Cylinder(6.1, 4.4, rotation=(0, 90, 0)).translate((nose_x + 6.4, 0.0, -7.8))
    tachikoma_side_bosses: List[bd.Shape] = [
        bd.Cylinder(2.9, 3.6, rotation=(0, 90, 0)).translate((nose_x + 6.4, side * 8.2, +10.2))
        for side in (-1.0, 1.0)
    ]
    chin_bumper = _chamfer_safe(bd.Box(4.2, 52.0, 2.8), 1.0).translate((nose_x + 7.2, 0.0, -15.8))
    brow_hood = _chamfer_safe(bd.Box(4.4, 54.0, 2.2), 0.7).translate((nose_x + 7.2, 0.0, +13.8))
    tof_y = 19.8 if not is_pi5 else 23.5
    tof_bosses: List[bd.Shape] = []
    for side in (-1.0, 1.0):
        # On yuzde simetrik, -15 deg asagi egik ve +6/-6 deg disari koridor acili tam cikintili ToF yuva cercevesi (alt kose gomulmez!)
        t_boss = (
            _chamfer_safe(bd.Box(7.8, 15.6, 18.4), 0.85)
            .rotate(bd.Axis.Y, 15.0)
            .rotate(bd.Axis.Z, side * 6.0)
            .translate((nose_x + 5.6, side * tof_y, +1.5))
        )
        tof_bosses.append(t_boss)
    pod_shell = (
        pod_base
        + pod_rail_l
        + pod_rail_r
        + pod_top_lip
        + tachikoma_main_boss
        + bd.Compound(tachikoma_side_bosses)
        + brow_hood
        + chin_bumper
        + bd.Compound(tof_bosses)
    )

    # Ust RGB kamera yuvasi (Z=+6.2 -> tavan Z=+15.6'yi ASLA delmez, 02-VISOR yazisi tam korunur!)
    cam_hole = bd.Cylinder(4.6, 20.0, rotation=(0, 90, 0)).translate((nose_x + 3.0, 0.0, +6.2))
    cam_pcb_pocket = bd.Box(9.5, 15.6, 14.4).translate((nose_x - 3.5, 0.0, +6.2))
    # Alt MLX90640 termal kamera yuvasi (Z=-7.8 -> ust kamera ile arasinda 2.0mm tam duvar)
    mlx_hole = bd.Cylinder(4.4, 20.0, rotation=(0, 90, 0)).translate((nose_x + 3.0, 0.0, -7.8))
    mlx_pcb_pocket = bd.Box(9.5, 17.6, 13.6).translate((nose_x - 3.5, 0.0, -7.8))
    # Merkez arka I2C/kamera kablo cikis tuneli
    pod_wire_tunnel = bd.Box(14.0, 14.5, 11.0).translate((nose_x - 5.0, 0.0, +1.5))
    visor_cutters = [cam_hole, cam_pcb_pocket, mlx_hole, mlx_pcb_pocket, pod_wire_tunnel]
    for side in (-1.0, 1.0):
        # Tachikoma ust yan optik cepleri + isik kilavuzu (light-pipe) kanali + agirlik dengeleme arka cepleri + alt M2.5 kilit deligi
        visor_cutters.append(bd.Cylinder(1.9, 2.0, rotation=(0, 90, 0)).translate((nose_x + 7.5, side * 8.2, +10.2)))
        visor_cutters.append(bd.Cylinder(1.1, 14.0, rotation=(0, 90, 0)).translate((nose_x + 2.5, side * 8.2, +10.2)))
        visor_cutters.append(bd.Box(5.5, 12.5, 7.5).translate((nose_x - 4.8, side * 19.0, -10.0)))
        visor_cutters.append(bd.Cylinder(PRINT_FIT.m25_insert_bore_d_mm / 2.0, 6.5).translate((nose_x - 2.0, side * 24.0, -15.0)))

    front_tof_housings: List[bd.Shape] = []
    front_tof_optics: List[bd.Shape] = []
    for side in (-1.0, 1.0):
        # ToF PCB ic yuvasi (-15 deg asagi pitch) + on optik pencere oyugu + merkez kablo kanali
        tof_pcb_cut = (
            bd.Box(9.0, 12.8, 15.6)
            .rotate(bd.Axis.Y, 15.0)
            .rotate(bd.Axis.Z, side * 6.0)
            .translate((nose_x + 2.4, side * tof_y, +1.5))
        )
        tof_win_cut = (
            bd.Box(7.5, 10.2, 12.8)
            .rotate(bd.Axis.Y, 15.0)
            .rotate(bd.Axis.Z, side * 6.0)
            .translate((nose_x + 7.2, side * tof_y, +1.5))
        )
        tof_duct_cut = bd.Box(8.5, 14.0, 7.5).translate((nose_x - 4.2, side * (tof_y * 0.55), +1.5))
        visor_cutters.extend([tof_pcb_cut, tof_win_cut, tof_duct_cut])

        # Yuva agzinda titanyum sensor cercevesi (bezel) ve -15 deg egik cyan VL53L8CX optik lens
        f_bezel = (
            (bd.Box(2.0, 13.4, 16.2) - bd.Box(3.6, 10.0, 12.6))
            .rotate(bd.Axis.Y, 15.0)
            .rotate(bd.Axis.Z, side * 6.0)
            .translate((nose_x + 8.3, side * tof_y, +1.5))
        )
        f_optic = (
            bd.Box(1.4, 9.8, 12.4)
            .rotate(bd.Axis.Y, 15.0)
            .rotate(bd.Axis.Z, side * 6.0)
            .translate((nose_x + 8.5, side * tof_y, +1.5))
        )
        front_tof_housings.append(f_bezel)
        front_tof_optics.append(f_optic)

    visor_pod = _safe_cut(pod_shell, bd.Compound(visor_cutters))
    visor_pod = _apply_deboss(visor_pod, "02-VISOR", (nose_x - 0.5, 0.0, +15.2), font_size=3.2, depth=0.6)

    # 5. 03_BRAIN_SLED (Yalitilmis Cift Katli Elektronik Kizagi) + 03B_BUS_BRIDGE
    lz = cfg.lipo_size_mm[2]
    sled_bot_z = bay_floor_z + lz + 1.5
    sled_z_mid = sled_bot_z + 1.2
    sled_w = cfg.bay_width_mm - 2.6
    sled_l = cfg.bay_length_mm - 4.0
    brain_tray = _chamfer_safe(_octagonal_prism(sled_l, sled_w, 2.4, bevel_xy=6.2), 0.4).translate((0.0, 0.0, sled_z_mid))
    # ESP32-S3 (board_x=-9.0 -> -40.0..+22.0, -23..+1.5) kuleleri + M2.5 insert delikleri + 4x kizak + 2x BUS_SHELF (+46,+-10.5)
    esp_pts = [(-40.0, -23.0), (+22.0, -23.0), (-40.0, +1.5), (+22.0, +1.5)]
    standoff_pillars = bd.Compound([bd.Cylinder(3.2, 2.7).translate((hx, hy, sled_bot_z + 3.55)) for hx, hy in esp_pts])
    esp_holes = [bd.Cylinder(PRINT_FIT.m25_insert_bore_d_mm / 2.0, 6.0).translate((hx, hy, sled_bot_z + 2.6)) for hx, hy in esp_pts]
    sled_chassis_holes = [bd.Cylinder(PRINT_FIT.m25_clearance_d_mm / 2.0, 6.0).translate((sx, sy, sled_z_mid)) for sx, sy in sled_mount_pts]
    bus_shelf_sled_holes = [
        bd.Cylinder(PRINT_FIT.m25_insert_bore_d_mm / 2.0, 6.0).translate((bx, by, sled_z_mid))
        for bx, by in [(45.1, -10.5), (45.1, +10.5), (29.5, -14.0)]
    ]
    # Sled on/arka tel gecis yarigi + moduller arasi kablo yataklari (03B_BUS_SHELF ayaklarindan tamamen ayri!)
    wire_notch = bd.Compound([
        bd.Box(8.0, 11.0, 6.0).translate((-sled_l / 2.0 + 3.0, +8.5, sled_z_mid)),
        bd.Box(8.0, 10.0, 6.0).translate((+sled_l / 2.0 - 2.5, 0.0, sled_z_mid)),
        bd.Box(58.0, 4.5, 1.4).translate((0.0, +4.8, sled_z_mid + 0.9)),
        bd.Box(4.0, 2.2, 4.0).translate((-18.0, +4.8, sled_z_mid)),
        bd.Box(4.0, 2.2, 4.0).translate((+16.0, +4.8, sled_z_mid)),
        bd.Box(18.0, 14.0, 0.8).translate((0.0, +15.5, sled_z_mid + 0.9)),
        *esp_holes,
        *sled_chassis_holes,
        *bus_shelf_sled_holes,
    ])
    brain_tray = _safe_cut(brain_tray + standoff_pillars, wire_notch)
    brain_tray = _apply_deboss(brain_tray, "03-SLED ▲FWD ESP32", (-4.0, -10.5, sled_bot_z + 2.1), font_size=3.6, depth=0.55)

    # 03B_BUS_SHELF (Waveshare Bus Adapter A rafi - X=27.5..62.5, 3-noktali tripod ayaklari (+45.5,+-10.5) ve (+29.5,-14.0) 100% dolu sled ustunde!)
    if not is_pi5:
        sled_top_z = sled_bot_z + 2.4
        leg_h = 20.3 - sled_top_z
        leg_z_mid = sled_top_z + leg_h / 2.0
        shelf_tripod_pts = [(+45.1, -10.5), (+45.1, +10.5), (+29.5, -14.0)]
        shelf_plate = _chamfer_safe(bd.Box(35.0, 46.0, 2.4).translate((45.0, 0.0, 21.3)), 0.5)
        shelf_legs = bd.Compound([
            bd.Cylinder(3.05, leg_h).translate((lx, ly, leg_z_mid)) for lx, ly in shelf_tripod_pts
        ] + [
            bd.Cylinder(3.05, 2.2).translate((lx, ly, sled_top_z + 1.1)) for lx, ly in shelf_tripod_pts
        ])
        adapter_holes = bd.Compound([
            bd.Cylinder(PRINT_FIT.m25_insert_bore_d_mm / 2.0, 6.0).translate((45.0 + ax, ay, 21.3))
            for ax in (-14.0, +14.0) for ay in (-18.5, +18.5)
        ] + [
            bd.Cylinder(PRINT_FIT.m25_clearance_d_mm / 2.0, leg_h + 6.0).translate((lx, ly, leg_z_mid + 1.5))
            for lx, ly in shelf_tripod_pts
        ])
        bus_bridge = _safe_cut(shelf_plate + shelf_legs, adapter_holes)
        bus_bridge = _apply_deboss(bus_bridge, "03B-BUS-28x37", (43.0, 0.0, 22.2), font_size=2.8, depth=0.5, rot_xyz=(0.0, 0.0, 90.0))
    else:
        bus_bridge = _chamfer_safe(bd.Box(46.0, 38.0, 2.4).translate((46.0, 0.0, sled_z_mid)), 0.5)

    # 6. 05_SKID_RAILS (Gercek 45 deg Kirlengic Gecme TPU Alt Kizaklar — pil kapagi icin +-22.5 mm aciklik)
    skid_rails: List[bd.Shape] = []
    for sy in (-cfg.bay_width_mm / 2.0 + 4.5, cfg.bay_width_mm / 2.0 - 4.5):
        rail = _chamfer_safe(
            bd.Box(cfg.bay_length_mm - 12.0, 7.6, cfg.skid_rail_thickness_mm), 0.7
        ).translate((0.0, sy, -body_h / 2.0 - cfg.skid_rail_thickness_mm / 2.0))
        with bd.BuildPart() as p_dt_male:
            with bd.BuildSketch(bd.Plane.YZ):
                bd.Polygon((-2.25, -20.55), (+2.25, -20.55), (+3.05, -19.1), (-3.05, -19.1), align=None)
            bd.extrude(amount=(cfg.bay_length_mm - 18.0) / 2.0, both=True)
        skid_rails.append(rail + p_dt_male.part.translate((0.0, sy, 0.0)))

    # 6B. 14_LIPO_SNAP_DOOR (PETG Best-Practice: 12mm radiuslu esnek kol + 30/85 deg kilit disi + 45 deg surgu raylari)
    door_base = _chamfer_safe(bd.Box(77.0, 35.8, 2.2), 0.35).translate((-0.5, 0.0, -19.3))
    # Yanlarda 1.2 mm esneme yarigi + kokte O1.6 mm gerilim giderme delikleri (12 mm uzun cantilever kol!)
    latch_relief_cuts = bd.Compound([
        bd.Box(12.5, 1.2, 4.0).translate((-33.0, sy_side * 6.0, -19.3))
        for sy_side in (-1.0, 1.0)
    ] + [
        bd.Cylinder(0.85, 4.0).translate((-26.8, sy_side * 6.0, -19.3))
        for sy_side in (-1.0, 1.0)
    ])
    door_plate = _safe_cut(door_base, latch_relief_cuts)
    door_front_tongue = _chamfer_safe(bd.Box(4.0, 20.0, 0.95), 0.35).translate((+39.2, 0.0, -18.6))
    door_tabs = bd.Compound([
        _chamfer_safe(bd.Box(12.0, 1.85, 0.95), 0.35).translate((tx, sy_side * 18.7, -18.6))
        for tx in (-22.0, +22.0) for sy_side in (-1.0, 1.0)
    ])
    # 30 deg giris rampali / 85 deg kilit tirnakli PETG RAM mandali (kol 1.6 mm kalinlikta!)
    latch_arm = bd.Box(12.5, 10.6, 1.6).translate((-34.5, 0.0, -19.6))
    with bd.BuildPart() as p_hook:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon((-40.5, -19.0), (-38.2, -19.0), (-38.4, -17.8), (-40.4, -18.4), align=None)
        bd.extrude(amount=5.3, both=True)
    latch_tooth = p_hook.part
    latch_grip = _chamfer_safe(bd.Box(3.4, 14.0, 1.6), 0.4).translate((-39.2, 0.0, -19.6))
    lipo_door = (door_plate + door_front_tongue + door_tabs + latch_arm + latch_tooth + latch_grip).clean()
    lipo_door = _apply_deboss(lipo_door, "14-BAT-SNAP ▲SLIDE", (+4.0, 0.0, -20.15), font_size=3.0, depth=0.45, rot_xyz=(180.0, 0.0, 0.0))

    # 7. Gorunur Endustriyel Detaylar (Olculu kapak olugu + optikler)
    strip_x = 0.0
    spine_len_c = min(44.0, cfg.bay_length_mm * 0.42)
    led_len_c = spine_len_c - 12.0
    dorsal_spine_plate = _chamfer_safe(bd.Box(spine_len_c, 12.0, 1.2), 0.4).translate((strip_x, 0.0, canopy_outer_z + 0.1))
    dorsal_spine_plate = _safe_cut(dorsal_spine_plate, bd.Box(led_len_c + 1.6, 3.8, 1.8).translate((strip_x, 0.0, canopy_outer_z + 0.5)))
    top_led_strip = bd.Box(led_len_c, 3.0, 0.9).translate((strip_x, 0.0, canopy_outer_z + 0.35))

    top_tof_bezel = (
        bd.Box(12.0, 15.0, 1.6) - bd.Box(9.2, 12.2, 3.0)
    ).translate((top_tof_x, 0.0, canopy_outer_z + 0.1))
    top_tof_lens = bd.Box(8.8, 11.8, 1.0).translate((top_tof_x, 0.0, canopy_outer_z + 0.25))

    rgb_bezel = (bd.Cylinder(5.4, 1.8, rotation=(0, 90, 0)) - bd.Cylinder(4.3, 3.0, rotation=(0, 90, 0))).translate((nose_x + 6.9, 0.0, +6.2))
    rgb_lens = bd.Sphere(4.1).translate((nose_x + 6.8, 0.0, +6.2))
    mlx_bezel = (bd.Cylinder(6.2, 2.6, rotation=(0, 90, 0)) - bd.Cylinder(4.5, 3.8, rotation=(0, 90, 0))).translate((nose_x + 7.6, 0.0, -7.8))
    mlx_lens = bd.Sphere(4.4).translate((nose_x + 7.7, 0.0, -7.8))
    tachikoma_eye_rings = [
        (bd.Cylinder(3.0, 2.2, rotation=(0, 90, 0)) - bd.Cylinder(1.9, 3.4, rotation=(0, 90, 0))).translate((nose_x + 7.5, side * 8.2, +10.2))
        for side in (-1.0, 1.0)
    ]
    tachikoma_eye_domes = [
        bd.Sphere(1.9).translate((nose_x + 7.6, side * 8.2, +10.2))
        for side in (-1.0, 1.0)
    ]
    rear_tof_bezel = (bd.Box(2.0, 13.4, 10.4) - bd.Box(3.6, 10.0, 7.2)).translate((tail_x - 0.2, 0.0, +8.5))
    rear_tof_opt = bd.Box(1.4, 9.8, 7.0).translate((tail_x - 0.5, 0.0, +8.5))
    heatsink_fins = [bd.Box(3.4, 2.2, 4.4).translate((tail_x - 0.6, f * 5.8, -15.6)) for f in range(-2, 3)]

    # Harici Su Gecirmez TPU Kapaklar (Z=-6.5 alt sirada USB-C tipasi + KCD1 botu + yan conta halkasi)
    tpu_usbc_plug = _chamfer_safe(bd.Box(2.8, 15.8, 8.2), 0.5).translate((tail_x - 0.6, -10.5, -6.5))
    tpu_kcd1_boot = _chamfer_safe(bd.Box(3.0, 15.8, 11.4), 0.6).translate((tail_x - 0.7, +10.5, -6.5))
    tpu_gasket_strip = _safe_cut(
        _octagonal_prism(dome_len - 2.6, dome_w - 3.2, 1.4, bevel_xy=9.0),
        _octagonal_prism(dome_len - 6.8, dome_w - 7.4, 2.2, bevel_xy=8.0),
    ).translate((0.0, 0.0, split_z + 0.8)) & lip_keep_mask

    return {
        "chassis_lower": chassis_lower,
        "visor_pod": visor_pod,
        "chassis_top": chassis_top,
        "brain_tray": brain_tray,
        "bus_bridge": bus_bridge,
        "skid_rails": bd.Compound(skid_rails),
        "lipo_door": lipo_door,
        "tpu_seals": bd.Compound([tpu_usbc_plug, tpu_kcd1_boot, tpu_gasket_strip]),
        "titanium_lower_trim": bd.Compound(front_tof_housings),
        "titanium_lid_trim": bd.Compound([dorsal_spine_plate, top_tof_bezel, *side_tof_bezels]),
        "chrome_lower_trim": rgb_bezel,
        "chrome_lid_fasteners": bd.Compound(lid_fasteners),
        "gold_lower_trim": bd.Compound([rear_tof_bezel, *gold_rings_bot, *heatsink_fins]),
        "gold_visor_trim": bd.Compound([mlx_bezel, *tachikoma_eye_rings]),
        "gold_lid_trim": bd.Box(8.0, 3.6, 0.6).translate((-cfg.bay_length_mm * 0.28, 0.0, canopy_outer_z + 0.1)),
        "cyan_lower_optics": bd.Compound([*front_tof_optics, rear_tof_opt]),
        "cyan_lid_optics": bd.Compound([top_led_strip, top_tof_lens, *side_tof_lenses]),
        "amber_optics": mlx_lens,
        "dark_optics": bd.Compound([rgb_lens, *tachikoma_eye_domes]),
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

    arm_pts = [(-13.5, 13.0), (12.0, 16.4), (24.5, 17.0), (24.5, -17.0), (12.0, -16.4), (-13.5, -13.0)]
    with bd.BuildPart() as p_arm:
        with bd.BuildSketch(bd.Plane.XY):
            bd.Polygon(*arm_pts, align=None)
        bd.extrude(amount=arm_t / 2.0, both=True)
    arm_raw = _chamfer_safe(p_arm.part, 0.65)
    # O14mm esneme kablo halkasi penceresi + 0 deg kalibrasyon centigi
    arm_raw = _safe_cut(arm_raw, bd.Cylinder(4.6, 16.0).translate((15.5, 0.0, 0.0)))
    arm_raw = _safe_cut(arm_raw, bd.Box(3.5, 1.4, 8.0).translate((-12.5, 0.0, 0.0)))
    arm_drilled = _drill_horn_pattern(arm_raw, axis_z_dir=True)

    # Top half (Z >= 0) & Bot half (Z <= 0), Hip ekseni boyunca iki yanak Z=0'dan ayrilir
    half_cheek_pts_top = [(17.5, 0.0), (17.5, arm_z_mid + arm_t / 2.0), (L - 5.0, +16.4), (L - 5.0, 0.0)]
    with bd.BuildPart() as p_ct:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(*half_cheek_pts_top, align=None)
        bd.extrude(amount=1.80, both=True)
    cheek_top = _chamfer_safe(p_ct.part, 0.45)
    # Tam boy sert dayanım omuzu (Hip kablo koridoru icin Y=+-13.5 yan sutunlar halinde; orta X=10..21 acik!)
    bridge_top = _chamfer_safe(bd.Box(7.0, 6.2, arm_z_mid - 0.25).translate((16.0, +13.5, (arm_z_mid + 0.25) / 2.0)), 0.40) + _chamfer_safe(bd.Box(7.0, 6.2, arm_z_mid - 0.25).translate((16.0, -13.5, (arm_z_mid + 0.25) / 2.0)), 0.40)
    saddle_top = _chamfer_safe(bd.Box(max(11.0, L - 27.0), 33.6, 3.2).translate((18.0 + max(11.0, L - 27.0) / 2.0, 0.0, +15.0)), 0.45)

    coxa_top = arm_drilled.translate((0.0, 0.0, +arm_z_mid)) + cheek_top.translate((0.0, +15.1, 0.0)) + cheek_top.translate((0.0, -15.1, 0.0)) + bridge_top + saddle_top
    coxa_bot = coxa_top.mirror(bd.Plane.XY)

    # Hip STS3215 govde + arka Molex 5264 soket boslugu (0.0 mm3 carpisma!)
    hip_srv_cut = bd.Box(SERVO.body_length_mm + 1.0, 32.8, SERVO.body_width_mm + 1.0).translate((L - SERVO.shaft_offset_from_center_mm, 0.0, 0.0))
    hip_plug_cut = bd.Box(PRINT_FIT.servo_rear_plug_clear_mm + 2.0, 23.0, 19.0).translate((L - 33.95 - (PRINT_FIT.servo_rear_plug_clear_mm + 2.0) / 2.0, -4.0, 0.0))
    coxa_top = _safe_cut(coxa_top, bd.Compound([hip_srv_cut, hip_plug_cut]))
    coxa_bot = _safe_cut(coxa_bot, bd.Compound([hip_srv_cut, hip_plug_cut]))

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
        bd.Cylinder(5.2, 0.8).translate((0.0, 0.0, -(arm_z_mid + arm_t / 2.0 + 0.1))),
    ]
    for hx, hy, dia in horn_hole_offsets():
        hr = 2.2 if dia > 3.0 else 1.55
        hh = 1.0 if dia > 3.0 else 0.75
        coxa_horn_bolts.append(build_fastener_head(hr, hh).translate((hx, hy, arm_z_mid + arm_t / 2.0 + 0.45)))
        coxa_horn_bolts.append(build_fastener_head(hr, hh).rotate(bd.Axis.X, 180.0).translate((hx, hy, -(arm_z_mid + arm_t / 2.0 + 0.45))))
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

    femur_holes = [(19.5, 4.0), (plate_end_x - 8.0, 3.8)] if L < 76.0 else [(18.5, 4.2), ((18.5 + plate_end_x - 8.5) / 2.0, 4.2), (plate_end_x - 8.5, 4.0)]
    for hx, hr in femur_holes:
        fp = _safe_cut(fp, bd.Cylinder(hr, 14.0, rotation=(90, 0, 0)).translate((hx, 0.0, 0.0)))
    # CNC-style outer weight-relief pocket (preserves wall thickness around servo horn & bearings)
    outer_pocket = _chamfer_safe(bd.Box(16.0, 2.0, 14.0), 0.35).translate((23.5, +t / 2.0 + 0.1, 0.0))
    fp = _safe_cut(fp, outer_pocket)

    y_mid = gap_half + t / 2.0
    # Her yari plaka icinde Knee besik rayi + yarim kopru omuzu (Y=0 duzleminde birlesir!)
    cradle_start, cradle_end = min(44.0, L - 34.5), L - 7.5
    cradle_mid, cradle_len = (cradle_start + cradle_end) / 2.0, cradle_end - cradle_start
    cradle_end_b = L - 21.0
    cradle_mid_b, cradle_len_b = (cradle_start + cradle_end_b) / 2.0, cradle_end_b - cradle_start
    knee_rail_t = _chamfer_safe(bd.Box(cradle_len, 16.4, 2.8).translate((cradle_mid, +8.2, +14.2)), 0.4)
    knee_rail_b = _chamfer_safe(bd.Box(cradle_len_b, 16.4, 2.8).translate((cradle_mid_b, +8.2, -14.2)), 0.4)
    cradle_cheek = _chamfer_safe(bd.Box(9.0, 2.3, 28.4).translate((plate_end_x - 1.5, +17.2, 0.0)), 0.4)

    boss_pts = [(14.5, +13.4), (sx_end, +13.0), (14.5, -13.4)]
    half_towers = bd.Compound([bd.Cylinder(4.8, gap_half).rotate(bd.Axis.X, 90.0).translate((bx, gap_half / 2.0, bz)) for bx, bz in boss_pts])

    side_l = fp.translate((0.0, +y_mid, 0.0)) + knee_rail_t + knee_rail_b + cradle_cheek + half_towers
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

    # 10_FEMUR_SPINE_SNAP (Vidasiz citcit dorsal kablo kapagi + icinde 6.5x5.0 mm oluk!) + Knee STS3215 & arka Molex 5264 soket boslugu
    spine_x0, spine_x1 = 13.0, L - 15.5
    spine_mid, spine_len = (spine_x0 + spine_x1) / 2.0, spine_x1 - spine_x0
    wire_groove_cut = bd.Box(spine_len + 6.0, PRINT_FIT.cable_groove_w_mm, PRINT_FIT.cable_groove_d_mm).translate((spine_mid, 0.0, +14.8))
    strain_notch_femur = bd.Box(2.4, 10.0, 3.2).translate((spine_x0 + 2.0, 0.0, +14.6))
    knee_srv_cut = bd.Box(SERVO.body_length_mm + 1.0, 32.8, SERVO.body_width_mm + 1.0).translate((L - SERVO.shaft_offset_from_center_mm, 0.0, 0.0))
    knee_plug_cut = bd.Box(PRINT_FIT.servo_rear_plug_clear_mm + 2.0, 23.0, 19.0).translate((L - 33.95 - (PRINT_FIT.servo_rear_plug_clear_mm + 2.0) / 2.0, -4.0, 0.0))
    side_l = _safe_cut(side_l, bd.Compound([wire_groove_cut, strain_notch_femur, knee_srv_cut, knee_plug_cut]))
    side_r = _safe_cut(side_r, bd.Compound([wire_groove_cut, strain_notch_femur, knee_srv_cut, knee_plug_cut]))

    spine_base = _chamfer_safe(bd.Box(spine_len, 38.0, 3.6), 0.65).translate((spine_mid, 0.0, +17.5))
    snap_tabs = bd.Compound([
        bd.Box(spine_len * 0.55, 1.8, 3.2).translate((spine_mid, sy, +15.0))
        for sy in (-10.5, +10.5)
    ])
    # Gercek 45 deg citcit kancalari (cantilever snap barbs) + karsilik oyugu
    snap_barbs = bd.Compound([
        _chamfer_safe(bd.Box(spine_len * 0.42, 1.1, 1.1), 0.35).translate((spine_mid, sy + (0.65 if sy > 0 else -0.65), +13.9))
        for sy in (-10.5, +10.5)
    ])
    snap_groove_l = bd.Box(spine_len * 0.46, 1.5, 1.6).translate((spine_mid, +11.2, +13.9))
    snap_groove_r = bd.Box(spine_len * 0.46, 1.5, 1.6).translate((spine_mid, -11.2, +13.9))
    side_l = _safe_cut(side_l, snap_groove_l)
    side_r = _safe_cut(side_r, snap_groove_r)

    spine_groove_under = bd.Box(spine_len - 4.0, PRINT_FIT.cable_groove_w_mm, 2.2).translate((spine_mid, 0.0, +16.2))
    cyan_len = max(24.0, spine_len - 10.0)
    spine_top_cut = bd.Box(cyan_len + 2.0, 4.4, 2.0).translate((spine_mid, 0.0, +18.7))
    femur_spine = _safe_cut(spine_base + snap_tabs + snap_barbs, bd.Compound([spine_groove_under, spine_top_cut]))

    side_l = _apply_deboss(side_l, "08-FM-L  ▲0", (12.0, y_mid + t / 2.0 - 0.35, +12.0), font_size=3.0, depth=0.55, rot_xyz=(-90.0, 0.0, 0.0))
    side_r = _apply_deboss(side_r, "09-FM-R  ▲0", (12.0, -(y_mid + t / 2.0 - 0.35), +12.0), font_size=3.0, depth=0.55, rot_xyz=(+90.0, 0.0, 0.0))
    femur_spine = _apply_deboss(femur_spine, "10-CAP", (spine_mid, -12.0, +19.0), font_size=2.8, depth=0.55)

    # Gercek Donanim Detaylari (4x M2.5 horn civatasi + M3 merkez vida + gomme kablo kanali kapagi)
    cyan_bar = _chamfer_safe(bd.Box(cyan_len, 3.6, 0.8), 0.2).translate((spine_mid, 0.0, +18.3))
    femur_gold_rails = bd.Compound([_chamfer_safe(bd.Box(max(18.0, spine_len - 5.0), 1.6, 0.9), 0.25).translate((spine_mid, sy, +18.8)) for sy in (-16.0, +16.0)])
    pushrod = bd.Cylinder(2.5, max(8.0, sx_end - 14.5), rotation=(0, 90, 0)).translate(((14.5 + sx_end) / 2.0, 0.0, -13.4))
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
    bolts = bd.Compound([
        build_fastener_head(2.1, 1.0).rotate(bd.Axis.X, -90.0 if sy > 0 else 90.0).translate((bx, sy, bz))
        for bx, bz in boss_pts for sy in (-(y_mid + t / 2.0), +(y_mid + t / 2.0))
    ])

    return {
        "femur_l": side_l,
        "femur_r": side_r,
        "femur_plates": side_l + side_r,
        "femur_spine": femur_spine,
        "femur_standoffs": hip_gold_bezels,
        "femur_chrome": pushrod + bolts + hip_chrome_discs,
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
    armor_end_x = max(44.0, L - foot_r - 29.0)   # 52.5 mm

    in_y0, out_y0 = gap_half, gap_half + t
    in_y1, out_y1 = 9.5, 9.5 + t

    def _build_ribbon_cheek(sign_y: float) -> bd.Shape:
        pts_xy = [
            (-14.5, sign_y * in_y0), (18.0, sign_y * in_y0), (28.5, sign_y * in_y1), (armor_end_x, sign_y * in_y1),
            (armor_end_x, sign_y * out_y1), (27.0, sign_y * out_y1), (16.5, sign_y * out_y0), (-14.5, sign_y * out_y0),
        ]
        if sign_y < 0:
            pts_xy = list(reversed(pts_xy))
        with bd.BuildPart() as p_rib:
            with bd.BuildSketch(bd.Plane.XY):
                bd.Polygon(*pts_xy, align=None)
            bd.extrude(amount=16.0, both=True)
        return p_rib.part

    side_profile_pts = [
        (-14.5, 9.0), (-5.5, 15.2), (18.0, 15.0), (armor_end_x, 10.6),
        (armor_end_x, -10.6), (18.0, -15.0), (-5.5, -15.2), (-14.5, -9.0),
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

    # Entegre baskili Y-omuz + ucgen takviye kaburgalari (gussets) + nervurlu saft + altigen bayonet ucu
    y_bridge_full = _chamfer_safe(_octagonal_prism(10.0, (in_y1 + t) * 2.0, 20.5, bevel_xy=2.2), 0.45).translate((23.5, 0.0, 0.0))
    shank_full = _chamfer_safe(bd.Cylinder(6.8, L - 28.0 - 9.0, rotation=(0, 90, 0)).translate((28.0 + (L - 37.0) / 2.0, 0.0, 0.0)), 0.4)
    # Ucgen takviye kaburgalari (diz yokesinden safta yuk aktarimi) + boyuna sertlestirme kanatları
    with bd.BuildPart() as p_gusset:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon((22.0, +11.0), (54.0, +6.0), (54.0, -6.0), (22.0, -11.0), align=None)
        bd.extrude(amount=1.4, both=True)
    gusset_ribs = _chamfer_safe(p_gusset.part, 0.3)
    flute_ribs = bd.Compound([
        _chamfer_safe(bd.Box(L - 44.0, 2.4, 15.2), 0.3).translate((26.0 + (L - 44.0) / 2.0, 0.0, 0.0)),
        _chamfer_safe(bd.Cylinder(7.6, 9.0, rotation=(0, 90, 0)).translate((L - 16.0, 0.0, 0.0)), 0.4),
        _chamfer_safe(bd.Cylinder(7.8, 3.2, rotation=(0, 90, 0)).translate((40.0, 0.0, 0.0)), 0.35),
        _chamfer_safe(bd.Cylinder(7.8, 3.2, rotation=(0, 90, 0)).translate((56.0, 0.0, 0.0)), 0.35),
    ])
    # 12 mm altigen anti-donus bayonet ucu + merkez M3 somun/vida kilit kanali
    with bd.BuildPart() as p_hex_tip:
        with bd.BuildSketch(bd.Plane.YZ):
            bd.RegularPolygon(radius=12.0 / math.sqrt(3.0), side_count=6)
        bd.extrude(amount=6.5, both=True)
    hex_bayonet = p_hex_tip.part.translate((L - 10.5, 0.0, 0.0))

    full_core = y_bridge_full + shank_full + gusset_ribs + flute_ribs + hex_bayonet
    split_box_r = bd.Box(L + 40.0, 60.0, 60.0).translate((L / 2.0 - 10.0, -30.0, 0.0))
    split_box_l = bd.Box(L + 40.0, 60.0, 60.0).translate((L / 2.0 - 10.0, +30.0, 0.0))
    half_core_l = _safe_cut(full_core, split_box_r)
    half_core_r = _safe_cut(full_core, split_box_l)

    tibia_l = cheek_l + half_core_l
    tibia_r = cheek_r + half_core_r

    # 2x M3 birlesim deligi (duz yan duvarda: 34.0 ve 48.5 -> egimli yanakta yamuk delik YOK!) + 5.80mm somun cepleri
    for bx, bz in [(34.0, 0.0), (armor_end_x - 4.0, 0.0)]:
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

    tibia_l = _apply_deboss(tibia_l, "11-TB-L", (34.0, +in_y1 + t - 0.35, 0.0), font_size=2.8, depth=0.55, rot_xyz=(-90.0, 0.0, 0.0))
    tibia_r = _apply_deboss(tibia_r, "12-TB-R", (34.0, -(in_y1 + t - 0.35), 0.0), font_size=2.8, depth=0.55, rot_xyz=(+90.0, 0.0, 0.0))

    # 13_FOOT_TPU_CLAW: 12.2 mm altigen bayonet yuvali dar konik TPU pence pabucu (watertight tek parca)
    dx_tip = max(6.0, (foot_r - 2.8 * 0.4695) / 0.8829)
    main_end_x = dx_tip - 2.4
    boot_start_x = L - 13.0
    boot_cone = bd.Cone(7.6, 4.4, (L + main_end_x) - boot_start_x).rotate(bd.Axis.Y, 90.0).translate(((boot_start_x + L + main_end_x) / 2.0, 0.0, 0.0))
    boot_tip = bd.Cone(4.45, 2.8, 2.6).rotate(bd.Axis.Y, 90.0).translate((L + (main_end_x + dx_tip) / 2.0 - 0.1, 0.0, 0.0))
    tpu_body = boot_cone + boot_tip
    for phi in (-36.0, 36.0, 180.0):
        claw = bd.Cone(2.4, 0.70, 11.5).rotate(bd.Axis.Y, 90.0).rotate(bd.Axis.Y, -12.0).translate((L - 0.2, 0.0, +6.2)).rotate(bd.Axis.X, phi)
        tpu_body = tpu_body + claw
    with bd.BuildPart() as p_hex_sock:
        with bd.BuildSketch(bd.Plane.YZ):
            bd.RegularPolygon(radius=12.35 / math.sqrt(3.0), side_count=6)
        bd.extrude(amount=6.8, both=True)
    foot_socket_cut = p_hex_sock.part.translate((L - 10.2, 0.0, 0.0))
    foot_lock_hole = bd.Cylinder(PRINT_FIT.m3_clearance_d_mm / 2.0, 16.0, rotation=(0, 90, 0)).translate((L - 5.5, 0.0, 0.0))
    tpu_foot = _safe_cut(tpu_body, bd.Compound([foot_socket_cut, foot_lock_hole])).clean()

    # Gercek Donanim Detaylari (Ince anodized halka + 4x M2.5 horn civatasi + M3 merkez vida)
    hood_mid = (19.0 + armor_end_x) / 2.0
    hood_len = max(24.0, armor_end_x - 19.0)
    tibia_cyan = _chamfer_safe(bd.Box(max(14.0, hood_len - 12.0), 2.4, 1.0), 0.25).translate((hood_mid, 0.0, +10.2))
    knee_gold_bezels = bd.Compound([
        (bd.Cylinder(13.2, 1.0) - bd.Cylinder(11.0, 2.4)).rotate(bd.Axis.X, 90.0).translate((0.0, sy, 0.0))
        for sy in (-(gap_half + t + 0.15), +(gap_half + t + 0.15))
    ])
    knee_bolt_list: List[bd.Shape] = [
        bd.Cylinder(5.4, 0.8).rotate(bd.Axis.X, 90.0).translate((0.0, sy, 0.0))
        for sy in (-(gap_half + t + 0.1), +(gap_half + t + 0.1))
    ]
    for hx, hy, dia in horn_hole_offsets():
        hr = 2.3 if dia > 3.0 else 1.55
        hh = 1.0 if dia > 3.0 else 0.75
        for sy in (-(gap_half + t + 0.45), +(gap_half + t + 0.45)):
            knee_bolt_list.append(build_fastener_head(hr, hh).rotate(bd.Axis.X, -90.0 if sy > 0 else 90.0).translate((hx, sy, hy)))
    knee_chrome_discs = bd.Compound(knee_bolt_list)
    ankle_gold_collar = _chamfer_safe(bd.Cylinder(8.2, 2.8, rotation=(0, 90, 0)).translate((L - 11.8, 0.0, 0.0)), 0.45)
    claws_gold = bd.Compound([
        bd.Cone(2.1, 0.60, 11.0).rotate(bd.Axis.Y, 90.0).rotate(bd.Axis.Y, -12.0).translate((L + 0.2, 0.0, +7.3)).rotate(bd.Axis.X, phi)
        for phi in (-36.0, 36.0, 180.0)
    ])

    return {
        "tibia_l": tibia_l,
        "tibia_r": tibia_r,
        "tibia_carbon": tibia_l + tibia_r,
        "tibia_titanium": _chamfer_safe(bd.Cylinder(7.6, 5.5, rotation=(0, 90, 0)).translate((L - 8.0, 0.0, 0.0)), 0.4),
        "tibia_gold": knee_gold_bezels + ankle_gold_collar + claws_gold,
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
        "02_VISOR_POD": orient_for_print_bed(chassis["visor_pod"], rot_xyz=(0.0, +90.0, 0.0)),   # On duz yuzu zeminde!
        "03_BRAIN_SLED": orient_for_print_bed(chassis["brain_tray"]),
        "03B_BUS_SHELF": orient_for_print_bed(chassis["bus_bridge"], rot_xyz=(180.0, 0.0, 0.0)),  # Ust duz yuzu zeminde!
        "04_CH_TOP_LID": orient_for_print_bed(chassis["chassis_top"], rot_xyz=(180.0, 0.0, 0.0)), # Duz tavan zeminde!
        "05_SKID_RAILS": orient_for_print_bed(chassis["skid_rails"]),
        "06_COXA_BOT": orient_for_print_bed(coxa["coxa_bot"]),                                      # Alt horn duz yuzu zeminde!
        "07_COXA_TOP": orient_for_print_bed(coxa["coxa_top"], rot_xyz=(180.0, 0.0, 0.0)),           # Ust horn duz yuzu zeminde!
        "08_FEMUR_L": orient_for_print_bed(femur["femur_l"], rot_xyz=(-90.0, 0.0, 0.0)),           # Dis yan plaka zeminde!
        "09_FEMUR_R": orient_for_print_bed(femur["femur_r"], rot_xyz=(+90.0, 0.0, 0.0)),           # Dis yan plaka zeminde!
        "10_FEMUR_SPINE_SNAP": orient_for_print_bed(femur["femur_spine"], rot_xyz=(180.0, 0.0, 0.0)), # Ust kapak yuzu zeminde!
        "11_TIBIA_L": orient_for_print_bed(tibia["tibia_l"], rot_xyz=(-90.0, 0.0, 0.0)),           # Duz kesim yuzu zeminde!
        "12_TIBIA_R": orient_for_print_bed(tibia["tibia_r"], rot_xyz=(+90.0, 0.0, 0.0)),           # Duz kesim yuzu zeminde!
        "13_FOOT_TPU_CLAW": orient_for_print_bed(tibia["tpu_foot"], rot_xyz=(0.0, -90.0, 0.0)),    # Genis altigen yakasi zeminde, uc yukari!
        "14_LIPO_SNAP_DOOR": orient_for_print_bed(chassis["lipo_door"], rot_xyz=(180.0, 0.0, 0.0)), # Dis yuzeyi zeminde!
    }
    return parts
