"""
Web Demo icin Birebir (1:1) MuJoCo Uyumlu Gercek CAD "Skin" Disa Aktarici
------------------------------------------------------------------------
Web demosundaki fizik modeli (`apps/web_demo/public/assets/hexapod/model.xml`) ile
MILIMETRI MILIMETRINE (1:1, sifir bosluk, sifir sanal olcekleme bozulmasi) kilitleyen
moduler CAD parcalarini GLB + meta JSON olarak uretir.

Koordinat donusumu:
  - build123d icinde tum parcalar MuJoCo yerel ekseninde (+X disari/ileri, +Y sol/mentese, +Z yukari) uretilir.
  - GLB export sirasinda Three.js dunya eksenine (x=-simY, y=+simZ, z=+simX) birebir donusturulup
    yuzey normalleri disa bakacak sekilde duzeltilir (det=+1 matrislerle backface culling hatasi sifirlanir).

Node isimleri: "<segment>__<materyal>".
Segmentler:
  torso        : Torso merkezi orijinli zirh + 6x Yaw titanium hub + dahili STS3215 + vizor/sensorler
  coxa_front_l : L1/R3 icin Yaw(0,0)->Hip(+22,+8) monolitik C-yoke + gomulu Hip STS3215
  coxa_front_r : R1/L3 icin Yaw(0,0)->Hip(+22,-8) monolitik C-yoke + gomulu Hip STS3215
  coxa_mid     : L2/R2 icin Yaw(0,0)->Hip(+22,0)  monolitik C-yoke + gomulu Hip STS3215
  femur        : Hip(0,0)->Knee(+68.007,0) ikiz kafes femur + omurga/biyel + gomulu Knee STS3215
  tibia        : Knee(0,0)->Foot(+103.236,0) diz catali + V-bicak alt bacak + TPU kaya pencesi

Kullanim:
  python -m cad.export_web_skin --preset all --preview-stand
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import build123d as bd
import numpy as np
import trimesh
import vtk
from trimesh.visual.material import PBRMaterial
from vtk.util.numpy_support import vtk_to_numpy

from .build_hexapod import PALETTE, RENDERS_DIR, _render_vtk_scene
from .components import (
    SERVO,
    build_fastener_head,
    build_standoff_hex,
    load_normalized_sts3215,
    load_passive_horn,
)
from .config import BrainPresetName

CAD_ROOT = Path(__file__).resolve().parent
REPO_ROOT = CAD_ROOT.parent
WEB_MODELS_DIR = REPO_ROOT / "apps" / "web_demo" / "public" / "assets" / "models"

# --- model.xml Birebir Kinematik Sabitler (mm) ---
YAW_FR_X = 58.0
YAW_FR_Y = 40.0
YAW_MID_Y = 43.0

COXA_FR_DX = 22.0
COXA_FR_DY = 8.0
COXA_MID_DX = 22.0

FEMUR_DX = 65.0
FEMUR_DZ = 20.0
FEMUR_LEN = math.hypot(FEMUR_DX, FEMUR_DZ)  # 68.00735 mm

TIBIA_DX = 40.0
TIBIA_DZ = -82.0
FOOT_SPHERE_R = 12.0
TIBIA_LINK_LEN = math.hypot(TIBIA_DX, TIBIA_DZ)         # 91.23596 mm
TIBIA_TIP_LEN = TIBIA_LINK_LEN + FOOT_SPHERE_R          # 103.23596 mm

# Tum eklemler ve servo horn/gobek arayuzleri icin tek esolcekli (1:1:1) STS3215 olcegi
SERVO_SCALE = 0.56
HORN_HALF = SERVO.horn_face_half_span_mm * SERVO_SCALE  # 10.192 mm
CASE_HALF = SERVO.case_shoulder_half_z_mm * SERVO_SCALE  # 8.960 mm

WEB_COLOR_OVERRIDE: Dict[str, Tuple[float, float, float]] = {
    "carbon": (0.13, 0.15, 0.18),
    "servo_dark": (0.20, 0.22, 0.26),
    "tpu": (0.08, 0.09, 0.10),
}


def _chamfer_safe(shape: bd.Shape, amount: float) -> bd.Shape:
    try:
        return bd.chamfer(shape.edges(), length=amount)
    except Exception:
        try:
            return bd.chamfer(shape.edges(), length=amount * 0.5)
        except Exception:
            return shape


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


def _scaled_sts_hip_at(cx: float, cy: float, rear_limit_x: float) -> bd.Shape:
    """STS3215'i uniform SERVO_SCALE ile olcekleyip (+Y) hip eksenine cevirir, arka kuyrugu kirpar."""
    raw = load_normalized_sts3215().scale(SERVO_SCALE).rotate(bd.Axis.X, -90.0)
    # Uniform X uzunlugunda arka kisim (-19.01..+6.41); rear_limit_x ile Yaw gobegine carpmayi keser
    crop_min_x = rear_limit_x
    crop_max_x = 12.0
    cutter = bd.Box(crop_max_x - crop_min_x, 30.0, 24.0).translate(
        ((crop_min_x + crop_max_x) / 2.0, 0.0, 0.0)
    )
    trimmed = raw & cutter
    return trimmed.translate((cx, cy, 0.0))


# Gercek Mat PETG + Anodize/Paslanmaz Donanim Paleti (VTK Studio ile uyumlu)
_WEB_SRGB_OVERRIDES = {
    "carbon":     ((0.09, 0.10, 0.12), 0.06, 0.72, (0.0, 0.0, 0.0)),
    "titanium":   ((0.50, 0.55, 0.62), 0.65, 0.30, (0.0, 0.0, 0.0)),
    "chrome":     ((0.86, 0.89, 0.93), 0.85, 0.20, (0.0, 0.0, 0.0)),
    "gold":       ((0.133, 0.153, 0.188), 0.58, 0.38, (0.0, 0.0, 0.0)),
    "servo_dark": ((0.14, 0.15, 0.18), 0.08, 0.50, (0.0, 0.0, 0.0)),
    "tpu":        ((0.08, 0.09, 0.10), 0.02, 0.88, (0.0, 0.0, 0.0)),
    "cyan":       ((0.06, 0.65, 0.78), 0.12, 0.18, (0.01, 0.22, 0.28)),
    "pcb_black":  ((0.08, 0.10, 0.11), 0.16, 0.42, (0.0, 0.0, 0.0)),
    "pcb_purple": ((0.38, 0.16, 0.54), 0.18, 0.36, (0.0, 0.0, 0.0)),
    "pcb_red":    ((0.68, 0.12, 0.14), 0.18, 0.36, (0.0, 0.0, 0.0)),
    "metal_alu":  ((0.76, 0.78, 0.82), 0.85, 0.22, (0.0, 0.0, 0.0)),
    "xt60_yellow":((0.95, 0.72, 0.06), 0.06, 0.40, (0.0, 0.0, 0.0)),
    "jst_white":  ((0.92, 0.92, 0.90), 0.04, 0.45, (0.0, 0.0, 0.0)),
    "wire_blue":  ((0.10, 0.65, 1.00), 0.05, 0.35, (0.0, 0.0, 0.0)),
    "wire_gold":  ((1.00, 0.78, 0.10), 0.05, 0.35, (0.0, 0.0, 0.0)),
    "wire_red":   ((0.95, 0.18, 0.16), 0.05, 0.35, (0.0, 0.0, 0.0)),
    "wire_black": ((0.08, 0.09, 0.10), 0.04, 0.50, (0.0, 0.0, 0.0)),
    "wire_green": ((0.16, 0.86, 0.42), 0.05, 0.35, (0.0, 0.0, 0.0)),
    "wire_uart":  ((0.72, 0.35, 0.96), 0.05, 0.35, (0.0, 0.0, 0.0)),
    "amber":      ((0.92, 0.56, 0.08), 0.22, 0.18, (0.28, 0.14, 0.02)),
    "dark_glass": ((0.015, 0.02, 0.03), 0.08, 0.05, (0.0, 0.0, 0.0)),
    "smoked_glass": ((0.065, 0.085, 0.115), 0.38, 0.06, (0.0, 0.0, 0.0)),
}


def _pbr(mat_key: str) -> PBRMaterial:
    if mat_key.startswith("visor_led_") or mat_key.startswith("diag_led_"):
        is_warn = mat_key == "diag_led_warn"
        return PBRMaterial(
            name=mat_key,
            baseColorFactor=[0.95, 0.65, 0.05, 1.0] if is_warn else [0.04, 0.85, 0.55, 1.0],
            metallicFactor=0.05,
            roughnessFactor=0.12,
            emissiveFactor=[0.95, 0.60, 0.04] if is_warn else [0.06, 0.88, 0.55],
            doubleSided=False,
        )
    if mat_key in _WEB_SRGB_OVERRIDES:
        srgb, metal, rough, emissive = _WEB_SRGB_OVERRIDES[mat_key]
        lin_rgb = [round(max(0.0, min(1.0, c)) ** 2.2, 5) for c in srgb]
        alpha = 0.86 if mat_key == "dark_glass" else 1.0
        return PBRMaterial(
            name=mat_key,
            baseColorFactor=lin_rgb + [alpha],
            metallicFactor=float(metal),
            roughnessFactor=float(rough),
            emissiveFactor=list(emissive),
            alphaMode="BLEND" if mat_key == "dark_glass" else "OPAQUE",
            doubleSided=False,
        )
    rgb, metal, rough = PALETTE[mat_key]
    rgb = WEB_COLOR_OVERRIDE.get(mat_key, rgb)
    lin_rgb = [round(max(0.0, min(1.0, c)) ** 2.2, 5) for c in rgb]
    return PBRMaterial(
        name=mat_key,
        baseColorFactor=lin_rgb + [1.0],
        metallicFactor=float(metal),
        roughnessFactor=float(rough),
        emissiveFactor=[0.0, 0.0, 0.0],
        doubleSided=False,
    )


def _to_web_mesh(shape: bd.Shape, tmp: Path, tol: float, ang_tol: float) -> trimesh.Trimesh:
    bd.export_stl(shape, str(tmp), tolerance=tol, angular_tolerance=ang_tol)
    rd = vtk.vtkSTLReader()
    rd.SetFileName(str(tmp))
    nm = vtk.vtkPolyDataNormals()
    nm.SetInputConnection(rd.GetOutputPort())
    # VTK Studio renderlariyla birebir ayni 35 deg kenar ayrimi: duz plakalar keskin, silindirler puruzsuz!
    nm.SetFeatureAngle(35.0)
    nm.SplittingOn()
    nm.ConsistencyOn()
    nm.ComputePointNormalsOn()
    nm.ComputeCellNormalsOff()
    nm.Update()
    pd = nm.GetOutput()

    pts = vtk_to_numpy(pd.GetPoints().GetData()).astype(np.float64) * 0.001  # mm -> m
    nrm = vtk_to_numpy(pd.GetPointData().GetNormals()).astype(np.float64)
    polys = vtk_to_numpy(pd.GetPolys().GetConnectivityArray()).reshape(-1, 3)

    # MuJoCo (+X ileri, +Y sol, +Z yukari) -> Three.js (-simY, +simZ, +simX)
    # Bu donusumun determinanti -1 oldugu icin ucgen sargisi [0, 2, 1] ile disa cevrilir.
    verts = np.column_stack([-pts[:, 1], pts[:, 2], pts[:, 0]])
    norms = np.column_stack([-nrm[:, 1], nrm[:, 2], nrm[:, 0]])
    n_len = np.linalg.norm(norms, axis=1, keepdims=True)
    norms = np.divide(norms, np.maximum(n_len, 1e-8))
    faces = polys[:, [0, 2, 1]]
    return trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=norms, process=False)


def _build_web_torso(preset: BrainPresetName) -> List[Tuple[bd.Shape, str]]:
    is_pi5 = preset == "pi5"
    body_h = 19.6               # Z = -9.8 .. +9.8 mm -> Coxa kollari (±10.2 mm) altindan/ustunden 0.4 mm boslukla gecer
    nose_x = 73.0
    tail_x = -73.0

    # Tum 6 Yaw merkezi ((±58, ±40), (0, ±43)) govde kenariyla bosluksuz opusecek sekilde stealth poligon
    pts_hull = [
        (nose_x, 14.5),
        (nose_x - 10.0, 25.0),
        (58.5, 39.2),
        (46.0, 38.0),
        (24.0, 31.5),
        (5.5, 42.2),
        (-5.5, 42.2),
        (-24.0, 31.5),
        (-46.0, 38.0),
        (-58.5, 39.2),
        (tail_x + 10.0, 25.0),
        (tail_x, 14.5),
        (tail_x, -14.5),
        (tail_x + 10.0, -25.0),
        (-58.5, -39.2),
        (-46.0, -38.0),
        (-24.0, -31.5),
        (-5.5, -42.2),
        (5.5, -42.2),
        (24.0, -31.5),
        (46.0, -38.0),
        (58.5, -39.2),
        (nose_x - 10.0, -25.0),
        (nose_x, -14.5),
    ]
    with bd.BuildPart() as p_hull:
        with bd.BuildSketch(bd.Plane.XY):
            bd.Polygon(*pts_hull, align=None)
        bd.extrude(amount=body_h / 2.0, both=True)
    hull = _chamfer_safe(p_hull.part, 1.3)

    # Merkezi stealth dorsal kubbe (Pi 5 surumunde daha genis & yuksek aktif sogutma kubbesi)
    dome_len = 104.0
    dome_w = 56.0 if is_pi5 else 48.0
    dome_h = 11.5 if is_pi5 else 7.2
    dome_z_mid = body_h / 2.0 + dome_h / 2.0 - 0.8
    dome_outer_z = dome_z_mid + dome_h / 2.0

    dome = _chamfer_safe(
        _octagonal_prism(dome_len, dome_w, dome_h, bevel_xy=10.5),
        min(2.6, dome_h * 0.32),
    ).translate((-2.0, 0.0, dome_z_mid))

    brow_visor = _chamfer_safe(
        _octagonal_prism(22.0, dome_w - 6.0, 4.6, bevel_xy=5.5),
        0.9,
    ).translate((nose_x - 8.5, 0.0, body_h / 2.0 - 0.4))

    body_carbon = hull + dome + brow_visor

    # Pi 5 veya Compact ust sogutma kanallari + RF pencere oyuklari
    cutters: List[bd.Shape] = []
    vent_xs = (-24.0, -10.0, 4.0, 18.0) if is_pi5 else (-18.0, -4.0, 10.0)
    for vx in vent_xs:
        for side in (-1.0, 1.0):
            cutters.append(
                bd.Box(2.4, 9.5, 3.0)
                .rotate(bd.Axis.Y, 22.0)
                .translate((vx, side * (dome_w * 0.29), dome_outer_z - 0.5))
            )
    body_carbon = body_carbon - bd.Compound(cutters)

    # 6 adet tam katmanli Yaw Titanyum Gobek + Karbon Yatak Bilezigi + Altin Rulman Bilezikleri + STS3215
    yaw_coords = [
        (YAW_FR_X, +YAW_FR_Y, +30.0),
        (YAW_FR_X, -YAW_FR_Y, -30.0),
        (0.0, +YAW_MID_Y, +90.0),
        (0.0, -YAW_MID_Y, -90.0),
        (-YAW_FR_X, +YAW_FR_Y, +150.0),
        (-YAW_FR_X, -YAW_FR_Y, -150.0),
    ]
    sts_yaw_base = load_normalized_sts3215().scale(SERVO_SCALE)
    yaw_sockets: List[bd.Shape] = []
    yaw_hubs: List[bd.Shape] = []
    yaw_gold_rings: List[bd.Shape] = []
    yaw_servos: List[bd.Shape] = []
    for yx, yy, orient_deg in yaw_coords:
        yaw_sockets.append(
            _chamfer_safe(bd.Cylinder(7.6, body_h), 0.9).translate((yx, yy, 0.0))
        )
        yaw_hubs.append(bd.Cylinder(6.0, HORN_HALF * 2.0 + 0.08).translate((yx, yy, 0.0)))
        for sz in (-HORN_HALF, +HORN_HALF):
            yaw_gold_rings.append(
                (bd.Cylinder(7.0, 0.8) - bd.Cylinder(5.1, 1.6)).translate((yx, yy, sz))
            )
        yaw_servos.append(sts_yaw_base.rotate(bd.Axis.Z, orient_deg).translate((yx, yy, 0.0)))

    body_carbon = body_carbon + bd.Compound(yaw_sockets)

    # On / Yan / Arka Sensor Paketi + Titanyum Omurga + TPU Alt Kizak
    dorsal_spine = _chamfer_safe(
        bd.Box(46.0, 13.5 if is_pi5 else 11.5, 1.8), 0.5
    ).translate((8.0, 0.0, dome_outer_z + 0.35))
    dorsal_spine = dorsal_spine - bd.Box(38.0, 3.8, 1.6).translate((8.0, 0.0, dome_outer_z + 0.8))
    top_led_strip = bd.Box(36.0, 3.0, 1.2).translate((8.0, 0.0, dome_outer_z + 0.75))

    rf_patch = bd.Box(13.0, 13.0, 0.8).translate((-32.0, 0.0, dome_outer_z - 0.1))

    # RGB Genis Aci Kamera + MLX90640 Termal + 2x On ToF + 2x Yan Koridor ToF (X=+28mm L1-L2 arasi) + Arka ToF
    rgb_bezel = (
        (bd.Cylinder(5.2, 3.2, rotation=(0, 90, 0)) - bd.Cylinder(3.6, 4.6, rotation=(0, 90, 0)))
        .translate((nose_x + 0.8, 0.0, 5.2))
    )
    rgb_lens = bd.Sphere(3.4).translate((nose_x + 1.3, 0.0, 5.2))
    mlx_bezel = (
        (bd.Cylinder(4.8, 3.2, rotation=(0, 90, 0)) - bd.Cylinder(3.4, 4.6, rotation=(0, 90, 0)))
        .translate((nose_x + 0.8, 0.0, -5.4))
    )
    mlx_lens = bd.Sphere(3.2).translate((nose_x + 1.2, 0.0, -5.4))

    front_tof_housings: List[bd.Shape] = []
    front_tof_optics: List[bd.Shape] = []
    side_eaves: List[bd.Shape] = []
    side_tof_lenses: List[bd.Shape] = []
    for side in (-1.0, 1.0):
        front_tof_housings.append(
            _chamfer_safe(bd.Box(4.0, 12.0, 14.0), 0.65)
            .rotate(bd.Axis.Z, side * 6.0)
            .translate((nose_x - 0.5, side * 18.5, 1.2))
        )
        front_tof_optics.append(
            bd.Box(1.5, 9.2, 10.8)
            .rotate(bd.Axis.Z, side * 6.0)
            .translate((nose_x + 0.8, side * 18.5, 1.2))
        )
        side_eaves.append(
            _chamfer_safe(bd.Box(15.6, 5.4, 10.6), 0.7)
            .translate((28.0, side * (dome_w / 2.0 + 0.8), body_h / 2.0 + 5.5))
        )
        side_tof_lenses.append(
            bd.Box(11.0, 1.6, 7.2)
            .translate((28.0, side * (dome_w / 2.0 + 2.8), body_h / 2.0 + 5.5))
        )

    skid_rails = [
        _chamfer_safe(bd.Box(96.0, 5.2, 2.2), 0.65).translate((0.0, sy, -body_h / 2.0 - 0.8))
        for sy in (-16.0, 16.0)
    ]

    fasteners: List[bd.Shape] = []
    for fx in (-38.0, 0.0, 38.0):
        for fy in (-24.0, +24.0):
            fasteners.append(build_fastener_head(1.5, 0.8).translate((fx, fy, body_h / 2.0 + 0.1)))
    for fx in (-34.0, 34.0):
        for fy in (-dome_w * 0.34, dome_w * 0.34):
            fasteners.append(build_fastener_head(1.3, 0.7).translate((fx, fy, dome_outer_z - 0.15)))

    return [
        (body_carbon, "carbon"),
        (bd.Compound([*yaw_hubs, dorsal_spine, *front_tof_housings, *side_eaves]), "titanium"),
        (bd.Compound([rgb_bezel, *fasteners]), "chrome"),
        (bd.Compound([mlx_bezel, rf_patch, *yaw_gold_rings]), "gold"),
        (bd.Compound([top_led_strip, *front_tof_optics, *side_tof_lenses]), "cyan"),
        (mlx_lens, "amber"),
        (rgb_lens, "dark_glass"),
        (bd.Compound(skid_rails), "tpu"),
        (bd.Compound(yaw_servos), "servo_dark"),
    ]


def _build_web_coxa(hip_dx: float, hip_dy: float) -> List[Tuple[bd.Shape, str]]:
    """
    Yaw(0,0,0) -> Hip(hip_dx, hip_dy, 0) arasini eksiksiz kopruleyen temiz C-Yoke + dahili Hip STS3215.
    Ust/Alt kollar Yaw ekseninde simetrik dairesel gobekle baslar ve Hip servo kasasina (+16.8 mm)
    suzulerek sifir cikintili, bosluksuz kapali yanaklarla birlesir.
    """
    arm_t = 2.0
    arm_z_mid = HORN_HALF + arm_t / 2.0  # 11.192 mm

    # Kollar Hip ekseninin (+22 mm) arkasinda (x_arm_end = +16.8 mm) durur; Femur donuslerine asla carpmaz!
    x_arm_start = 0.0
    x_arm_end = hip_dx - 5.2   # +16.8 mm
    y_hi = hip_dy + 9.55
    y_lo = hip_dy - 9.55

    yaw_boss = _chamfer_safe(bd.Cylinder(7.4, arm_t), 0.4)
    arm_bridge_pts = [
        (x_arm_start, +7.0),
        (x_arm_end, y_hi),
        (x_arm_end, y_lo),
        (x_arm_start, -7.0),
    ]
    with bd.BuildPart() as p_arm:
        with bd.BuildSketch(bd.Plane.XY):
            bd.Polygon(*arm_bridge_pts, align=None)
        bd.extrude(amount=arm_t / 2.0, both=True)
    arm_raw = yaw_boss + _chamfer_safe(p_arm.part, 0.42)

    arm_top = arm_raw.translate((0.0, 0.0, +arm_z_mid))
    arm_bot = arm_raw.translate((0.0, 0.0, -arm_z_mid))

    # Hip yanaklari: arka omuz (x_arm_start + 8.5 .. hip_dx) + yuvarlatilmis dairesel servo kavrama ucuna (R=7.4 mm) sahip
    x_cheek_back = hip_dx - 13.0  # +9.0 mm
    cheek_rect_pts = [
        (x_cheek_back, -(arm_z_mid + arm_t / 2.0)),
        (x_cheek_back, +(arm_z_mid + arm_t / 2.0)),
        (x_arm_end + 0.5, +(arm_z_mid + arm_t / 2.0)),
        (hip_dx, +7.4),
        (hip_dx, -7.4),
        (x_arm_end + 0.5, -(arm_z_mid + arm_t / 2.0)),
    ]
    with bd.BuildPart() as p_cheek:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(*cheek_rect_pts, align=None)
        bd.extrude(amount=0.80, both=True)
    cheek_front_disk = bd.Cylinder(7.4, 1.60, rotation=(90, 0, 0)).translate((hip_dx, 0.0, 0.0))
    cheek = _chamfer_safe(p_cheek.part + cheek_front_disk, 0.30)

    cheek_l = cheek.translate((0.0, hip_dy + 8.75, 0.0))
    cheek_r = cheek.translate((0.0, hip_dy - 8.75, 0.0))

    # Yanaklar arasi ust/alt kopru blogu: kol ucu ile yanak arkasini tek parca kapali duvar yapar
    saddle_top = _chamfer_safe(bd.Box(8.6, 19.0, 3.8), 0.35).translate((x_cheek_back + 4.0, hip_dy, +9.4))
    saddle_bot = _chamfer_safe(bd.Box(8.6, 19.0, 3.8), 0.35).translate((x_cheek_back + 4.0, hip_dy, -9.4))

    yoke_solid = arm_top + arm_bot + cheek_l + cheek_r + saddle_top + saddle_bot

    yaw_gold = bd.Compound([
        (bd.Cylinder(6.9, 0.8) - bd.Cylinder(5.0, 1.6)).translate((0.0, 0.0, arm_z_mid + arm_t / 2.0 + 0.05)),
        (bd.Cylinder(6.9, 0.8) - bd.Cylinder(5.0, 1.6)).translate((0.0, 0.0, -(arm_z_mid + arm_t / 2.0 + 0.05))),
    ])
    hip_gold = bd.Compound([
        (bd.Cylinder(6.1, 0.7) - bd.Cylinder(4.6, 1.5)).rotate(bd.Axis.X, 90.0).translate((hip_dx, hip_dy + sy, 0.0))
        for sy in (-9.85, +9.85)
    ])

    hip_servo = _scaled_sts_hip_at(hip_dx, hip_dy, rear_limit_x=-12.8)

    return [
        (yoke_solid, "titanium"),
        (yaw_gold + hip_gold, "gold"),
        (hip_servo, "servo_dark"),
    ]


def _build_web_femur() -> List[Tuple[bd.Shape, str]]:
    """
    Hip(0,0,0) -> Knee(FEMUR_LEN=68.007, 0, 0) arasindaki ikiz karbon kafes femur + gomulu Knee STS3215.
    Hip tarafinda plaka ic yuzeyi Y = ±10.18 mm (Hip horn'a sifir flush),
    Knee tarafinda kelepce Y = ±7.8..±9.5 mm iceri kademeli gecis yapar -> Tibia catalina (±10.18) surtunmeden sarar!
    """
    t = 1.80
    y_plate_mid = HORN_HALF + t / 2.0 - 0.02  # 11.07 mm (ic yuzey 10.17 mm -> HORN_HALF=10.19 mm'ye tam opur!)

    plate_pts = [
        (-7.4, 4.8),
        (-3.2, 9.2),
        (12.0, 10.2),
        (45.5, 9.8),
        (45.5, -9.8),
        (12.0, -10.2),
        (-3.2, -9.2),
        (-7.4, -4.8),
    ]
    with bd.BuildPart() as p_fp:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(*plate_pts, align=None)
        bd.extrude(amount=t / 2.0, both=True)
    fp = _chamfer_safe(p_fp.part, 0.40)

    w1 = _chamfer_safe(bd.Box(9.6, 8.0, 9.6).rotate(bd.Axis.Y, 45.0), 0.3).translate((15.5, 0.0, 0.0))
    w2 = _chamfer_safe(bd.Box(9.4, 8.0, 9.4).rotate(bd.Axis.Y, 45.0), 0.3).translate((31.0, 0.0, 0.0))
    fp = fp - w1 - w2

    step_bridge_t = _chamfer_safe(bd.Box(15.0, 3.0, 2.2), 0.35).translate((44.0, 0.0, +8.4))
    step_bridge_b = _chamfer_safe(bd.Box(15.0, 3.0, 2.2), 0.35).translate((44.0, 0.0, -8.4))
    clasp_t = _chamfer_safe(bd.Box(19.5, 1.7, 2.2), 0.35).translate((57.0, 0.0, +8.0))
    clasp_b = _chamfer_safe(bd.Box(19.5, 1.7, 2.2), 0.35).translate((57.0, 0.0, -8.0))

    side_l = (
        fp.translate((0.0, +y_plate_mid, 0.0))
        + (step_bridge_t + step_bridge_b).translate((0.0, +9.8, 0.0))
        + (clasp_t + clasp_b).translate((0.0, +8.70, 0.0))
    )
    side_r = (
        fp.translate((0.0, -y_plate_mid, 0.0))
        + (step_bridge_t + step_bridge_b).translate((0.0, -9.8, 0.0))
        + (clasp_t + clasp_b).translate((0.0, -8.70, 0.0))
    )

    spine = _chamfer_safe(bd.Box(42.0, 10.5, 2.0), 0.45).translate((26.0, 0.0, +10.2))
    spine = spine - bd.Box(34.0, 3.2, 1.4).translate((26.0, 0.0, +10.9))
    cyan_bar = bd.Box(33.0, 2.6, 1.0).translate((26.0, 0.0, +10.85))

    standoffs = bd.Compound([
        build_standoff_hex(1.6, (HORN_HALF + 0.1) * 2.0).rotate(bd.Axis.X, 90.0).translate((sx, 0.0, sz))
        for sx, sz in [(10.5, +8.2), (24.0, +8.2), (38.0, +8.2), (10.5, -8.2), (38.0, -8.2)]
    ])
    bolts = bd.Compound([
        build_fastener_head(1.25, 0.6).rotate(bd.Axis.X, -90.0 if sy > 0 else 90.0).translate((sx, sy, sz))
        for sx, sz in [(10.5, +8.2), (24.0, +8.2), (38.0, +8.2), (10.5, -8.2), (38.0, -8.2)]
        for sy in (-(HORN_HALF + t), +(HORN_HALF + t))
    ])

    pushrod = bd.Cylinder(1.4, 28.0, rotation=(0, 90, 0)).translate((24.25, 0.0, -8.2))
    pushrod_ends = bd.Compound([
        bd.Cylinder(2.1, 3.2, rotation=(90, 0, 0)).translate((10.5, 0.0, -8.2)),
        bd.Cylinder(2.1, 3.2, rotation=(90, 0, 0)).translate((38.0, 0.0, -8.2)),
    ])

    hip_gold = bd.Compound([
        (bd.Cylinder(6.2, 0.75) - bd.Cylinder(4.7, 1.5)).rotate(bd.Axis.X, 90.0).translate((0.0, sy, 0.0))
        for sy in (-(HORN_HALF + t + 0.02), +(HORN_HALF + t + 0.02))
    ])

    knee_servo = _scaled_sts_hip_at(FEMUR_LEN, 0.0, rear_limit_x=-19.2)

    return [
        (side_l + side_r, "carbon"),
        (spine, "titanium"),
        (standoffs + hip_gold, "gold"),
        (pushrod + pushrod_ends + bolts, "chrome"),
        (cyan_bar, "cyan"),
        (knee_servo, "servo_dark"),
    ]


def _build_web_tibia() -> List[Tuple[bd.Shape, str]]:
    """
    Knee(0,0,0) -> Foot Tip(TIBIA_TIP_LEN=103.236, 0, 0) ince ikiz V-kanatli karbon alt bacak + zarif TPU pence.
    Knee catali ic yuzeyi Y = ±10.17 mm -> Knee horn (±10.19 mm) uzerine sifir boslukla kilitlenir.
    """
    L = TIBIA_TIP_LEN
    t = 1.65
    y_fork_mid = HORN_HALF + t / 2.0 - 0.02  # 11.00 mm (ic yuzey 10.175 mm)

    plate_pts = [
        (-7.2, 4.4),
        (-3.0, 8.0),
        (17.5, 7.2),
        (17.5, -6.8),
        (-3.0, -8.0),
        (-7.2, -4.4),
    ]
    with bd.BuildPart() as p_tp:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(*plate_pts, align=None)
        bd.extrude(amount=t / 2.0, both=True)
    tp = _chamfer_safe(p_tp.part, 0.35)

    fork_l = tp.translate((0.0, +y_fork_mid, 0.0))
    fork_r = tp.translate((0.0, -y_fork_mid, 0.0))

    # Knee catalindan bilege kesintisiz suzulen dar V-kanatli karbon bicaklar
    blade_start_x = 14.0
    blade_end_x = L - 12.5  # 90.74 mm
    blade_pts = [
        (blade_start_x, +6.6),
        (blade_end_x, +3.6),
        (blade_end_x, -3.6),
        (blade_start_x, -6.6),
    ]
    with bd.BuildPart() as p_blade:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(*blade_pts, align=None)
        bd.extrude(amount=1.20, both=True)
    blade = _chamfer_safe(p_blade.part, 0.30)
    for wx, ws in [(29.0, 3.8), (44.0, 3.3), (59.0, 2.8), (74.0, 2.3)]:
        blade = blade - bd.Cylinder(ws / 1.4, 6.0, rotation=(90, 0, 0)).translate((wx, 0.0, 0.0))

    v_deg = math.degrees(math.atan2(7.0, blade_end_x - blade_start_x))
    blade_l = blade.rotate(bd.Axis.Z, -v_deg).translate((0.0, +10.2, 0.0))
    blade_r = blade.rotate(bd.Axis.Z, +v_deg).translate((0.0, -10.2, 0.0))

    # Katisiz yumusak pahli Y-omuz koprusu (catal + V-bicak arasi tam dolgu)
    y_bridge = _chamfer_safe(
        _octagonal_prism(6.4, (HORN_HALF + t) * 2.0, 11.4, bevel_xy=2.4), 0.55
    ).translate((16.5, 0.0, 0.0))

    shank_collar = _chamfer_safe(
        _octagonal_prism(6.8, 12.4, 7.8, bevel_xy=1.8), 0.40
    ).translate((50.0, 0.0, 0.0))

    dorsal_web = _chamfer_safe(bd.Box(38.0, 3.8, 1.7), 0.35).translate((48.0, 0.0, +4.9))
    dorsal_web = dorsal_web - bd.Box(32.0, 2.2, 1.3).translate((48.0, 0.0, +5.4))
    tibia_cyan = bd.Box(30.0, 1.9, 1.0).translate((48.0, 0.0, +5.4))

    knee_gold = bd.Compound([
        (bd.Cylinder(6.1, 0.75) - bd.Cylinder(4.6, 1.5)).rotate(bd.Axis.X, 90.0).translate((0.0, sy, 0.0))
        for sy in (-(HORN_HALF + t + 0.02), +(HORN_HALF + t + 0.02))
    ])

    # Zarif konik bilek + TPU 95A pence ayak (L = 103.236 mm uca tam sifir!)
    foot_r_max = 4.6
    ankle_collar = _chamfer_safe(
        bd.Cylinder(foot_r_max + 0.45, 5.2, rotation=(0, 90, 0)), 0.4
    ).translate((L - 12.0, 0.0, 0.0))
    ankle_gold_band = bd.Cylinder(foot_r_max + 0.75, 1.8, rotation=(0, 90, 0)).translate((L - 9.6, 0.0, 0.0))

    tip_r = 2.7
    cone_len = 6.2
    cone_start_x = L - tip_r - cone_len
    tpu_cone = (
        bd.Cone(foot_r_max, tip_r, cone_len, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        .rotate(bd.Axis.Y, 90.0)
        .translate((cone_start_x, 0.0, 0.0))
    )
    tpu_tip = bd.Sphere(tip_r).translate((L - tip_r, 0.0, 0.0))
    tread_rings = bd.Compound([
        bd.Cylinder(foot_r_max - i * 0.55, 0.85, rotation=(0, 90, 0)).translate((cone_start_x + 1.2 + i * 1.6, 0.0, 0.0))
        for i in range(3)
    ])
    tpu_foot = tpu_cone + tpu_tip + tread_rings

    claws = []
    for ang_deg in (-55.0, 55.0, 180.0):
        ang = math.radians(ang_deg)
        claws.append(
            bd.Cone(1.15, 0.22, 6.0, rotation=(0, 90, 0))
            .rotate(bd.Axis.Y, -16.0)
            .rotate(bd.Axis.X, ang_deg)
            .translate((L - 5.5, math.sin(ang) * 4.3, math.cos(ang) * 4.3))
        )

    return [
        (fork_l + fork_r + blade_l + blade_r + dorsal_web, "carbon"),
        (y_bridge + shank_collar + ankle_collar, "titanium"),
        (knee_gold + ankle_gold_band + bd.Compound(claws), "gold"),
        (tibia_cyan, "cyan"),
        (tpu_foot, "tpu"),
    ]


def build_skin_segments(preset: BrainPresetName) -> Dict[str, List[Tuple[bd.Shape, str]]]:
    return {
        "torso": _build_web_torso(preset),
        "coxa_front_l": _build_web_coxa(COXA_FR_DX, +COXA_FR_DY),
        "coxa_front_r": _build_web_coxa(COXA_FR_DX, -COXA_FR_DY),
        "coxa_mid": _build_web_coxa(COXA_MID_DX, 0.0),
        "femur": _build_web_femur(),
        "tibia": _build_web_tibia(),
    }


def export_web_skin(preset: BrainPresetName, tol: float = 0.045, ang_tol: float = 0.18) -> Path:
    segments = build_skin_segments(preset)
    scene = trimesh.Scene()
    tri_count = 0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "seg.stl"
        for seg_name, items in segments.items():
            for shape, mat_key in items:
                mesh = _to_web_mesh(shape, tmp, tol, ang_tol)
                mesh.visual = trimesh.visual.TextureVisuals(material=_pbr(mat_key))
                node = f"{seg_name}__{mat_key}"
                scene.add_geometry(mesh, node_name=node, geom_name=node)
                tri_count += len(mesh.faces)

    WEB_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out = WEB_MODELS_DIR / f"hexapod_cad_skin_{preset}.glb"
    scene.export(str(out))

    meta = {
        "preset": preset,
        "units": "m",
        "frame": "Three.js (+X sol-yansima=-simY, +Y yukari=+simZ, +Z ileri=+simX)",
        "servo_scale": SERVO_SCALE,
        "horn_half_m": HORN_HALF / 1000.0,
        "coxa_len_m": COXA_MID_DX / 1000.0,
        "femur_len_m": FEMUR_LEN / 1000.0,
        "tibia_len_m": TIBIA_TIP_LEN / 1000.0,
        "yaw_front_rear_x_m": YAW_FR_X / 1000.0,
        "yaw_front_rear_y_m": YAW_FR_Y / 1000.0,
        "yaw_mid_y_m": YAW_MID_Y / 1000.0,
        "triangles": tri_count,
    }
    (WEB_MODELS_DIR / f"hexapod_cad_skin_{preset}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Web skin GLB: {out} ({out.stat().st_size / 1e6:.2f} MB, {tri_count} tri)")
    return out


def render_web_skin_preview(preset: BrainPresetName = "compact") -> Path:
    """
    model.xml eklem agaciyla 1:1 ayni durus pozunda tum 6 bacagi monte edip VTK ile
    eklem/birlesim yerlerini yakin cekim ve tam aci olarak PNG'ye basar.
    """
    segs = build_skin_segments(preset)

    # Gercekci ayakta orumcek durus acilari: femur hafif yukari (+9 deg), tibia yere hafif acili (-75 deg)
    hip_up_deg = +8.0
    knee_down_deg = +11.0

    # Exact Zemine Oturma Yuksekligi Hesabi (mm)
    femur_world_rad = math.radians(math.degrees(math.atan2(FEMUR_DZ, FEMUR_DX)) - hip_up_deg)
    tibia_world_rad = math.radians(
        math.degrees(math.atan2(TIBIA_DZ, TIBIA_DX)) - hip_up_deg - knee_down_deg
    )
    dz_total = FEMUR_LEN * math.sin(femur_world_rad) + TIBIA_TIP_LEN * math.sin(tibia_world_rad)
    stand_z = abs(dz_total)

    assembled: List[Tuple[str, bd.Shape, str]] = []
    for i, (sh, mat) in enumerate(segs["torso"]):
        assembled.append((f"torso_{i}_{mat}", sh.translate((0.0, 0.0, stand_z)), mat))

    # 6 Bacak Tanimi: (isim, yaw_x, yaw_y, yaw_q, extra_z_deg, hip_dx, hip_dy, coxa_key)
    legs = [
        ("L1", +YAW_FR_X, +YAW_FR_Y, +12.0, 0.0, +COXA_FR_DX, +COXA_FR_DY, "coxa_front_l"),
        ("R1", +YAW_FR_X, -YAW_FR_Y, -12.0, 0.0, +COXA_FR_DX, -COXA_FR_DY, "coxa_front_r"),
        ("L2", 0.0, +YAW_MID_Y, 0.0, +90.0, +COXA_MID_DX, 0.0, "coxa_mid"),
        ("R2", 0.0, -YAW_MID_Y, 0.0, -90.0, +COXA_MID_DX, 0.0, "coxa_mid"),
        ("L3", -YAW_FR_X, +YAW_FR_Y, -12.0, 180.0, +COXA_FR_DX, -COXA_FR_DY, "coxa_front_r"),
        ("R3", -YAW_FR_X, -YAW_FR_Y, +12.0, 180.0, +COXA_FR_DX, +COXA_FR_DY, "coxa_front_l"),
    ]

    femur_zero_deg = math.degrees(math.atan2(FEMUR_DZ, FEMUR_DX))
    tibia_zero_deg = math.degrees(math.atan2(TIBIA_DZ, TIBIA_DX))

    for name, yx, yy, yaw_q, extra_z, hdx, hdy, ckey in legs:
        tot_yaw = extra_z + yaw_q
        for idx, (sh, mat) in enumerate(segs[ckey]):
            placed = sh.rotate(bd.Axis.Z, tot_yaw).translate((yx, yy, stand_z))
            assembled.append((f"{name}_coxa_{idx}_{mat}", placed, mat))

        f_angle_deg = -(femur_zero_deg - hip_up_deg)  # build123d +Y etrafinda + aci +X'i -Z'ye cevirir
        t_angle_deg = -(tibia_zero_deg - hip_up_deg - knee_down_deg)

        for idx, (sh, mat) in enumerate(segs["femur"]):
            placed = (
                sh.rotate(bd.Axis.Y, f_angle_deg)
                .translate((hdx, hdy, 0.0))
                .rotate(bd.Axis.Z, tot_yaw)
                .translate((yx, yy, stand_z))
            )
            assembled.append((f"{name}_femur_{idx}_{mat}", placed, mat))

        # Knee noktasiyerel (hdx + FEMUR_LEN * cos(fem), hdy, FEMUR_LEN * sin(fem))
        kx = hdx + FEMUR_LEN * math.cos(femur_world_rad)
        ky = hdy
        kz = FEMUR_LEN * math.sin(femur_world_rad)
        for idx, (sh, mat) in enumerate(segs["tibia"]):
            placed = (
                sh.rotate(bd.Axis.Y, t_angle_deg)
                .translate((kx, ky, kz))
                .rotate(bd.Axis.Z, tot_yaw)
                .translate((yx, yy, stand_z))
            )
            assembled.append((f"{name}_tibia_{idx}_{mat}", placed, mat))

    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    out_overview = RENDERS_DIR / f"web_skin_{preset}_overview.png"
    out_seam = RENDERS_DIR / f"web_skin_{preset}_seam_zoom.png"
    _render_vtk_scene(
        assembled,
        out_overview,
        cam_pos=(330.0, -300.0, 210.0),
        focal=(5.0, 0.0, stand_z * 0.65),
        size=(1400, 960),
        floor_half=300.0,
    )
    _render_vtk_scene(
        assembled,
        out_seam,
        cam_pos=(165.0, 175.0, stand_z + 68.0),
        focal=(28.0, 48.0, stand_z * 0.72),
        size=(1400, 960),
        floor_half=300.0,
    )
    print(f"Preview renders: {out_overview}, {out_seam}")
    return out_overview


# ---------------------------------------------------------------------------
# 1:1 URETIM CAD PAKETI (GLB + MJCF XML + YAML) — 204/208 mm, 56/96/120 mm
# ---------------------------------------------------------------------------
WEB_CAD_SIM_DIR = Path(__file__).resolve().parent.parent / "apps" / "web_demo" / "public" / "assets" / "hexapod_cad"


def build_full_cad_segments(preset: BrainPresetName) -> Dict[str, List[Tuple[bd.Shape, str]]]:
    """Uretim CAD parcalarini birebir MuJoCo link lokal koordinatlarinda gruplar (mm).

    Donen anahtarlar (`torso`, `coxa`, `femur`, `tibia`) `model_cad_<preset>.xml` govdelerinin
    lokal frame'leri ile 0.00 mm hatasiz ortusur (`+X` ileri/link ekseni, `+Y` sol, `+Z` yukari).
    """
    from .config import PRESETS
    from .parts import (
        get_leg_specs,
        build_chassis_parts,
        build_coxa_yoke,
        build_femur_assembly,
        build_tibia_and_foot,
    )
    from .components import build_electronics_proxies

    cfg = PRESETS[preset]
    sts_norm = load_normalized_sts3215()
    passive_horn = load_passive_horn()
    chassis = build_chassis_parts(cfg)
    coxa_parts = build_coxa_yoke(cfg)
    femur_parts = build_femur_assembly(cfg)
    tibia_parts = build_tibia_and_foot(cfg)
    electronics = build_electronics_proxies(cfg)

    torso_parts: List[Tuple[bd.Shape, str]] = [
        (chassis["chassis_lower"], "carbon"),
        (chassis["visor_pod"], "carbon"),
        (chassis["chassis_top"], "carbon"),
        (chassis["skid_rails"], "tpu"),
        (chassis["tpu_seals"], "tpu"),
        (chassis["rear_usbc_door"], "tpu"),
        (chassis["titanium_lower_trim"], "titanium"),
        (chassis["titanium_lid_trim"], "titanium"),
        (chassis["chrome_lower_trim"], "chrome"),
        (chassis["chrome_lid_fasteners"], "chrome"),
        (chassis["gold_lower_trim"], "gold"),
        (chassis["gold_lid_trim"], "gold"),
        (chassis["cyan_lower_optics"], "cyan"),
        (chassis["cyan_lid_optics"], "cyan"),
        (chassis["amber_optics"], "amber"),
        (chassis["dark_optics"], "dark_glass"),
        (chassis["smoked_lid_optics"], "smoked_glass"),
        (chassis["smoked_lower_optics"], "smoked_glass"),
        (chassis["brain_tray"], "titanium"),
        (chassis["bus_bridge"], "titanium"),
    ]
    if "gold_visor_trim" in chassis:
        torso_parts.append((chassis["gold_visor_trim"], "gold"))
    for k, sh in chassis.items():
        if k.startswith("visor_led_") or k.startswith("diag_led_"):
            torso_parts.append((sh, k))
    vis_layers = electronics.get("_visual_layers")
    if vis_layers:
        for _vname, vsh, vmat, _lgrp in vis_layers:  # type: ignore[misc]
            torso_parts.append((vsh, vmat))
    else:
        torso_parts.extend([
            (electronics["lipo_3s"], "lipo_blue"),
            (electronics["brain_pcb"], "pcb_green"),
        ])
    for k, sh in electronics.items():
        if k in ("lipo_3s", "brain_pcb", "_visual_layers"):
            continue
        if vis_layers and k in ("ubec_5v", "imu_mpu6050", "tca9548a_mux", "waveshare_bus_adapter", "tof_front_l", "tof_front_r"):
            continue
        mat = "chrome" if "cooler" in k else ("pcb_green" if "adapter" in k or "mux" in k else "titanium")
        torso_parts.append((sh, mat))

    # 6 adet Yaw STS3215 servosu + alt Passive_Horn_01 yataklari govde icinde sabittir
    specs = get_leg_specs(cfg)
    yaw_servos = [
        sts_norm.rotate(bd.Axis.Z, sp.servo_orient_deg).translate((sp.yaw_x, sp.yaw_y, 0.0))
        for sp in specs
    ]
    yaw_passive_horns = [
        passive_horn.rotate(bd.Axis.X, 180.0).translate((sp.yaw_x, sp.yaw_y, -SERVO.horn_face_half_span_mm))
        for sp in specs
    ]
    torso_parts.append((bd.Compound(yaw_servos), "servo_dark"))
    torso_parts.append((bd.Compound(yaw_passive_horns), "chrome"))

    coxa_seg: List[Tuple[bd.Shape, str]] = [
        (coxa_parts["coxa_main"], "carbon"),
        (coxa_parts["coxa_gold"], "gold"),
        (coxa_parts["coxa_chrome"], "chrome"),
        (sts_norm.rotate(bd.Axis.X, -90.0).translate((cfg.coxa_len_mm, 0.0, 0.0)), "servo_dark"),
    ]

    knee_passive_horn = (
        passive_horn.rotate(bd.Axis.X, 90.0).translate((cfg.femur_len_mm, -SERVO.horn_face_half_span_mm, 0.0))
    )
    femur_seg: List[Tuple[bd.Shape, str]] = [
        (femur_parts["femur_plates"], "carbon"),
        (femur_parts["femur_spine"], "carbon"),
        (femur_parts["femur_standoffs"], "gold"),
        (femur_parts["femur_chrome"] + knee_passive_horn, "chrome"),
        (femur_parts["femur_cyan"], "titanium"),
        (sts_norm.rotate(bd.Axis.X, -90.0).translate((cfg.femur_len_mm, 0.0, 0.0)), "servo_dark"),
    ]

    tibia_seg: List[Tuple[bd.Shape, str]] = [
        (tibia_parts["tibia_carbon"], "carbon"),
        (tibia_parts["tibia_titanium"], "titanium"),
        (tibia_parts["tibia_gold"], "gold"),
        (tibia_parts["tibia_chrome"], "chrome"),
        (tibia_parts["tibia_cyan"], "titanium"),
        (tibia_parts["tpu_foot"], "tpu"),
    ]

    return {
        "torso": torso_parts,
        "coxa": coxa_seg,
        "femur": femur_seg,
        "tibia": tibia_seg,
    }


def generate_full_cad_mjcf(preset: BrainPresetName) -> str:
    """1:1 uretim CAD olcusunde MuJoCo XML uretir (metre/radyan)."""
    from .config import PRESETS
    from .parts import get_leg_specs
    from .build_hexapod import _compute_stand_height_mm

    cfg = PRESETS[preset]
    specs = get_leg_specs(cfg)
    stand_m = _compute_stand_height_mm(cfg) / 1000.0
    spawn_z_m = stand_m + 0.002

    coxa_m = cfg.coxa_len_mm / 1000.0
    femur_m = cfg.femur_len_mm / 1000.0
    foot_r_m = cfg.foot_max_radius_mm / 1000.0
    foot_center_m = cfg.tibia_len_mm / 1000.0

    nose_m = cfg.chassis_total_length_mm / 2000.0
    half_x = nose_m - 0.006
    half_y = max(0.036, (cfg.yaw_mid_y_mm - 11.0) / 1000.0)
    side_m = (cfg.yaw_mid_y_mm + cfg.wing_outer_y_margin_mm) / 1000.0
    front_tof_y_m = 0.0205 if preset != "pi5" else 0.024
    torso_mass = 0.98 if preset == "pi5" else 0.88
    dome_z = 0.024 if preset == "pi5" else 0.026

    leg_bodies: List[str] = []
    excludes: List[str] = []
    actuators: List[str] = []

    for idx, sp in enumerate(specs):
        ang = math.radians(sp.base_yaw_deg)
        qw = math.cos(ang / 2.0)
        qz = math.sin(ang / 2.0)
        yx = sp.yaw_x / 1000.0
        yy = sp.yaw_y / 1000.0
        leg_bodies.append(
            f"""      <body name="{sp.name}_yaw_link" pos="{yx:.5f} {yy:.5f} 0" quat="{qw:.6f} 0 0 {qz:.6f}">
        <joint name="{sp.name}_yaw" type="hinge" axis="0 0 1" range="-0.78 0.78"/>
        <geom name="{sp.name}_coxa_col" type="capsule" fromto="0.006 0 0 {coxa_m:.5f} 0 0" size="0.014" mass="0.068" rgba="0.32 0.36 0.42 0.85"/>
        <body name="{sp.name}_hip_link" pos="{coxa_m:.5f} 0 0">
          <joint name="{sp.name}_hip" type="hinge" axis="0 1 0" range="-1.75 1.75"/>
          <geom name="{sp.name}_femur_col" type="capsule" fromto="0.008 0 0 {femur_m:.5f} 0 0" size="0.014" mass="0.072" rgba="0.20 0.24 0.30 0.85"/>
          <body name="{sp.name}_knee_link" pos="{femur_m:.5f} 0 0">
            <joint name="{sp.name}_knee" type="hinge" axis="0 1 0" range="-2.25 2.45"/>
            <geom name="{sp.name}_tibia_col" type="capsule" fromto="0.010 0 0 {foot_center_m - 0.006:.5f} 0 0" size="0.010" mass="0.016" rgba="0.24 0.28 0.34 0.85"/>
            <body name="{sp.name}_foot_body" pos="{foot_center_m:.5f} 0 0">
              <geom name="{sp.name}_foot" type="sphere" pos="0 0 0" size="{foot_r_m:.4f}" condim="4" friction="1.25 0.03 0.006" mass="0.010" rgba="0.10 0.12 0.15 1"/>
            </body>
          </body>
        </body>
      </body>"""
        )
        excludes.extend([
            f'    <exclude body1="torso" body2="{sp.name}_yaw_link"/>',
            f'    <exclude body1="torso" body2="{sp.name}_hip_link"/>',
            f'    <exclude body1="{sp.name}_yaw_link" body2="{sp.name}_hip_link"/>',
            f'    <exclude body1="{sp.name}_hip_link" body2="{sp.name}_knee_link"/>',
            f'    <exclude body1="{sp.name}_knee_link" body2="{sp.name}_foot_body"/>',
            f'    <exclude body1="{sp.name}_yaw_link" body2="{sp.name}_knee_link"/>',
        ])
        actuators.extend([
            f'    <motor name="{sp.name}_yaw_motor" joint="{sp.name}_yaw"/>',
            f'    <motor name="{sp.name}_hip_motor" joint="{sp.name}_hip"/>',
            f'    <motor name="{sp.name}_knee_motor" joint="{sp.name}_knee"/>',
        ])

    # Komsu bacaklar arasi kisa salinimda kendi kendine takilmayi onle
    for a, b in [("L1", "L2"), ("L2", "L3"), ("R1", "R2"), ("R2", "R3")]:
        excludes.append(f'    <exclude body1="{a}_yaw_link" body2="{b}_yaw_link"/>')
        excludes.append(f'    <exclude body1="{a}_hip_link" body2="{b}_hip_link"/>')

    return "\n".join([
        f'<mujoco model="hexapod_cad_{preset}">',
        '  <compiler angle="radian" inertiafromgeom="auto"/>',
        '  <option timestep="0.005" gravity="0 0 -9.81" iterations="50" tolerance="1e-10" integrator="implicitfast"/>',
        '  <default>',
        '    <joint armature="0.022" damping="0.45" limited="true"/>',
        '    <geom contype="1" conaffinity="1" condim="4" friction="1.20 0.025 0.006" solref="0.015 1.0" solimp="0.9 0.95 0.001"/>',
        '    <motor ctrlrange="-4.2 4.2" ctrllimited="true"/>',
        '  </default>',
        '  <asset>',
        '    <texture type="2d" name="texplane" builtin="checker" rgb1="0.2 0.24 0.3" rgb2="0.14 0.16 0.22" width="512" height="512"/>',
        '    <material name="matplane" texture="texplane" texrepeat="15 15" texuniform="true" reflectance="0.1"/>',
        '  </asset>',
        '  <worldbody>',
        '    <light pos="0 0 2" dir="0 0 -1" directional="true"/>',
        '    <geom name="floor" pos="0 0 0" size="0 0 1" type="plane" material="matplane" friction="1.2 0.02 0.005"/>',
        f'    <body name="torso" pos="0 0 {spawn_z_m:.5f}">',
        '      <freejoint name="root"/>',
        f'      <geom name="torso_geom" type="box" pos="0 0 -0.003" size="{half_x:.4f} {half_y:.4f} 0.017" mass="{torso_mass * 0.72:.3f}" rgba="0.14 0.16 0.19 1"/>',
        f'      <geom name="torso_canopy_col" type="box" pos="0 0 {dome_z:.4f}" size="{half_x * 0.78:.4f} {half_y * 0.72:.4f} 0.011" mass="{torso_mass * 0.28:.3f}" rgba="0.18 0.20 0.24 1"/>',
        '      <site name="imu_com" pos="0 0 0" size="0.01"/>',
        f'      <site name="internal_pcb_antenna" pos="0.030 0 {dome_z + 0.006:.4f}" size="0.012 0.008 0.002" type="box" rgba="0.12 0.45 0.25 0.9"/>',
        f'      <site name="tof_front_l" pos="{nose_m + 0.001:.4f} {front_tof_y_m:.4f} 0.000" size="0.006"/>',
        f'      <site name="tof_front_r" pos="{nose_m + 0.001:.4f} -{front_tof_y_m:.4f} 0.000" size="0.006"/>',
        f'      <site name="cam_rgb_wide" pos="{nose_m + 0.002:.4f} 0.000 0.006" size="0.007" rgba="0.15 0.75 0.95 1"/>',
        f'      <site name="cam_mlx90640" pos="{nose_m + 0.001:.4f} 0.000 -0.006" size="0.006" rgba="0.95 0.45 0.12 1"/>',
        f'      <site name="tof_side_l" pos="0.000 {side_m + 0.001:.4f} 0.000" size="0.006"/>',
        f'      <site name="tof_side_r" pos="0.000 -{side_m + 0.001:.4f} 0.000" size="0.006"/>',
        f'      <site name="tof_rear" pos="-{nose_m + 0.001:.4f} 0.000 0.002" size="0.006"/>',
        '      <site name="tof_top_ceil" pos="0.0360 0.000 0.0394" size="0.006"/>',
        *leg_bodies,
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


def generate_full_cad_yaml(preset: BrainPresetName) -> str:
    """`physics.ts` parser'iyla tam uyumlu STS3215 1:1 CAD YAML yapilandirmasi."""
    from .config import PRESETS
    from .parts import get_leg_specs

    cfg = PRESETS[preset]
    specs = get_leg_specs(cfg)
    hip_q = -math.radians(cfg.hip_pitch_deg)
    knee_q = -math.radians(cfg.knee_pitch_deg)

    # physics.ts stallLimit = (effortMax / 18.857) * (vEff * 1.65 / 1.05) -> 39.0 => ~3.25 N*m
    lines = [
        f"name: hexapod_cad_{preset}",
        "schema_version: 1",
        "units: SI",
        "frame:",
        "  up: +Z",
        "  forward: +X",
        "joints:",
    ]
    pose_lines: List[str] = ["default_pose:"]
    feet_lines: List[str] = ["feet:"]
    for sp in specs:
        bus = "uart1_left" if sp.name.startswith("L") else "uart2_right"
        for kind, lim, kp, kd, eff, q0 in [
            ("yaw", "[-0.78, 0.78]", 32.0, 1.8, 36.0, 0.0),
            ("hip", "[-1.75, 1.75]", 42.0, 2.2, 42.0, hip_q),
            ("knee", "[-2.25, 2.45]", 36.0, 2.0, 38.0, knee_q),
        ]:
            lines.extend([
                f"- name: {sp.name}_{kind}",
                f"  limit: {lim}",
                f"  kp: {kp:.1f}",
                f"  kd: {kd:.1f}",
                f"  effort_max: {eff:.1f}",
                f"  bus: {bus}",
                "  actuator_model: STS3215_12V",
            ])
            pose_lines.append(f"- {q0:.6f}")
        feet_lines.append(f"- {sp.name}_foot")

    lines.extend(pose_lines)
    lines.extend(feet_lines)
    lines.extend([
        "control:",
        "  physics_dt: 0.005",
        "  decimation: 4",
        "",
    ])
    return "\n".join(lines)


def export_full_cad_package(preset: BrainPresetName) -> Path:
    """1:1 CAD GLB + MuJoCo XML + YAML + meta JSON dosyalarini Web Demo'ya aktarir."""
    import json
    from .config import PRESETS
    from .parts import get_leg_specs
    from .build_hexapod import _compute_stand_height_mm

    cfg = PRESETS[preset]
    segments = build_full_cad_segments(preset)
    scene = trimesh.Scene()
    pbr_cache: Dict[str, PBRMaterial] = {}

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        for seg_name, part_list in segments.items():
            # Cizim cagrisini azaltmak icin ayni materyalli parcalari tek mesh'te birlestir
            by_mat: Dict[str, List[trimesh.Trimesh]] = {}
            for idx, (shape, mat_key) in enumerate(part_list):
                if mat_key == "servo_dark":
                    tol, ang_tol = 0.14, 0.24
                elif mat_key in ("chrome", "gold", "amber", "dark_glass", "tpu"):
                    tol, ang_tol = 0.07, 0.18
                else:
                    tol, ang_tol = 0.06, 0.16
                tmp_stl = tmp_path / f"{seg_name}_{idx}_{mat_key}.stl"
                mesh = _to_web_mesh(shape, tmp_stl, tol=tol, ang_tol=ang_tol)
                by_mat.setdefault(mat_key, []).append(mesh)

            for mat_key, meshes in by_mat.items():
                merged = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
                if mat_key not in pbr_cache:
                    pbr_cache[mat_key] = _pbr(mat_key)
                merged.visual = trimesh.visual.TextureVisuals(material=pbr_cache[mat_key])
                scene.add_geometry(
                    merged,
                    node_name=f"{seg_name}__{mat_key}",
                    geom_name=f"{seg_name}__{mat_key}",
                )

    WEB_CAD_SIM_DIR.mkdir(parents=True, exist_ok=True)
    glb_out = WEB_CAD_SIM_DIR / f"hexapod_cad_{preset}.glb"
    glb_out.write_bytes(scene.export(file_type="glb"))

    xml_out = WEB_CAD_SIM_DIR / f"model_cad_{preset}.xml"
    xml_out.write_text(generate_full_cad_mjcf(preset), encoding="utf-8")

    yaml_out = WEB_CAD_SIM_DIR / f"robot_cad_{preset}.yaml"
    yaml_out.write_text(generate_full_cad_yaml(preset), encoding="utf-8")

    specs = get_leg_specs(cfg)
    stand_mm = _compute_stand_height_mm(cfg)
    hip_rad = math.radians(cfg.hip_pitch_deg)
    tw_rad = math.radians(cfg.hip_pitch_deg + cfg.knee_pitch_deg)
    r_nominal_m = (
        cfg.coxa_len_mm + cfg.femur_len_mm * math.cos(hip_rad) + cfg.tibia_len_mm * math.cos(tw_rad)
    ) / 1000.0
    meta = {
        "preset": preset,
        "chassis_length_mm": cfg.chassis_total_length_mm,
        "coxa_len_m": cfg.coxa_len_mm / 1000.0,
        "femur_len_m": cfg.femur_len_mm / 1000.0,
        "tibia_len_m": cfg.tibia_len_mm / 1000.0,
        "foot_radius_m": cfg.foot_max_radius_mm / 1000.0,
        "stand_height_m": stand_mm / 1000.0,
        "hip_pitch_deg": cfg.hip_pitch_deg,
        "knee_pitch_deg": cfg.knee_pitch_deg,
        "r_nominal_m": r_nominal_m,
        "nose_x_m": cfg.chassis_total_length_mm / 2000.0,
        "legs": [
            {
                "name": sp.name,
                "yaw_x_m": sp.yaw_x / 1000.0,
                "yaw_y_m": sp.yaw_y / 1000.0,
                "base_yaw_rad": math.radians(sp.base_yaw_deg),
                "side_sign": sp.side_sign,
            }
            for sp in specs
        ],
    }
    meta_out = WEB_CAD_SIM_DIR / f"hexapod_cad_{preset}.json"
    meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported 1:1 CAD package ({preset}): {glb_out} ({glb_out.stat().st_size / 1024:.1f} KB)")
    return glb_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 1:1 MuJoCo-matched CAD packages for web demo")
    parser.add_argument("--preset", choices=["compact", "pi5", "all"], default="all")
    parser.add_argument("--mode", choices=["sim", "full", "both"], default="full")
    parser.add_argument("--preview-stand", action="store_true", help="VTK ile durus & eklem yakin cekim PNG uret")
    args = parser.parse_args()

    targets: List[BrainPresetName] = ["compact", "pi5"] if args.preset == "all" else [args.preset]  # type: ignore[list-item]
    for preset in targets:
        if args.mode in ("sim", "both"):
            export_web_skin(preset)
            if args.preview_stand:
                render_web_skin_preview(preset)
        if args.mode in ("full", "both"):
            export_full_cad_package(preset)


if __name__ == "__main__":
    main()
