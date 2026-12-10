"""Render a 16-second (480 frames @ 30 fps) step-by-step CAD screw-tightening assembly video."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import build123d as bd
import vtk

from .build_hexapod import PALETTE
from .components import (
    SERVO,
    build_electronics_proxies,
    build_fastener_head,
    horn_hole_offsets,
    load_normalized_sts3215,
)
from .config import PRESETS
from .parts import (
    build_chassis_parts,
    build_coxa_modular,
    build_femur_modular,
    build_tibia_modular,
    get_leg_specs,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_MP4 = REPO_ROOT / "cad" / "renders" / "compact_screw_assembly_16s.mp4"


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _window(t: float, t0: float, t1: float) -> float:
    if t <= t0:
        return 0.0
    if t >= t1:
        return 1.0
    return _smoothstep((t - t0) / (t1 - t0))


def _lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def _shape_to_actor(sh: bd.Shape, mat_key: str, tmp_stl: Path) -> vtk.vtkActor:
    bd.export_stl(sh, str(tmp_stl), tolerance=0.08, angular_tolerance=0.2)
    rd = vtk.vtkSTLReader()
    rd.SetFileName(str(tmp_stl))
    rd.Update()
    pd = vtk.vtkPolyData()
    pd.DeepCopy(rd.GetOutput())
    nm = vtk.vtkPolyDataNormals()
    nm.SetInputData(pd)
    nm.SetFeatureAngle(35.0)
    nm.SplittingOn()
    mp = vtk.vtkPolyDataMapper()
    mp.SetInputConnection(nm.GetOutputPort())
    ac = vtk.vtkActor()
    ac.SetMapper(mp)
    rgb, metal, rough = PALETTE[mat_key]
    prop = ac.GetProperty()
    prop.SetColor(*rgb)
    prop.SetInterpolationToPBR()
    prop.SetMetallic(metal)
    prop.SetRoughness(rough)
    if mat_key in ("cyan", "amber"):
        prop.SetEmissiveFactor(*rgb)
    return ac


def _make_screw_shape(head_r: float = 2.1, shaft_r: float = 1.2, shaft_len: float = 8.0) -> bd.Shape:
    """Create a realistic hex-socket screw centered with head at Z=0 and shaft going -Z."""
    head = build_fastener_head(head_r, 1.8).translate((0.0, 0.0, 0.9))
    shaft = bd.Cylinder(shaft_r, shaft_len).translate((0.0, 0.0, -shaft_len / 2.0))
    return head + shaft


def _add_grid_floor(ren: vtk.vtkRenderer, floor_half: float = 520.0) -> None:
    pl = vtk.vtkPlaneSource()
    pl.SetOrigin(-floor_half, -floor_half, -40.0)
    pl.SetPoint1(floor_half, -floor_half, -40.0)
    pl.SetPoint2(-floor_half, floor_half, -40.0)
    res = max(18, int(round(floor_half / 20.0)))
    pl.SetXResolution(res)
    pl.SetYResolution(res)
    pm = vtk.vtkPolyDataMapper()
    pm.SetInputConnection(pl.GetOutputPort())
    pa = vtk.vtkActor()
    pa.SetMapper(pm)
    pa.GetProperty().SetColor(0.11, 0.14, 0.19)
    pa.GetProperty().SetEdgeVisibility(1)
    pa.GetProperty().SetEdgeColor(0.20, 0.28, 0.38)
    pa.GetProperty().SetLineWidth(1.0)
    pa.GetProperty().SetRoughness(0.92)
    ren.AddActor(pa)


def render_screw_animation() -> None:
    cfg = PRESETS["compact"]
    specs = get_leg_specs(cfg)
    chassis = build_chassis_parts(cfg)
    coxa_parts = build_coxa_modular(cfg)
    femur_parts = build_femur_modular(cfg)
    tibia_parts = build_tibia_modular(cfg)
    elec = build_electronics_proxies(cfg)
    sts = load_normalized_sts3215()

    body_h = cfg.wing_body_height_mm
    split_z = 16.0
    bay_floor_z = -(body_h / 2.0 - cfg.deck_plate_mm)
    canopy_outer_z = body_h / 2.0 + cfg.canopy_dome_extra_z_mm
    nose_x = cfg.chassis_total_length_mm / 2.0
    sled_bot_z = bay_floor_z + cfg.lipo_size_mm[2] + 1.5
    sled_top_z = sled_bot_z + 2.4

    hip_rot_y = -cfg.hip_pitch_deg
    knee_rot_y = -(cfg.hip_pitch_deg + cfg.knee_pitch_deg)
    hip_rad = math.radians(cfg.hip_pitch_deg)
    knee_x_in_yaw = cfg.coxa_len_mm + cfg.femur_len_mm * math.cos(hip_rad)
    knee_z_in_yaw = cfg.femur_len_mm * math.sin(hip_rad)

    w, h = 1280, 720
    fps = 30
    dur = 16.0
    n_frames = int(round(dur * fps))

    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg") or r"C:\Users\hucks\AppData\Local\Programs\Python\Python310\Scripts\ffmpeg.exe"

    with tempfile.TemporaryDirectory(prefix="cad_screw_anim_") as tmp_str:
        tmp = Path(tmp_str)
        stl_idx = 0

        def mk(sh: bd.Shape, mat: str) -> vtk.vtkActor:
            nonlocal stl_idx
            stl_idx += 1
            return _shape_to_actor(sh, mat, tmp / f"m_{stl_idx}.stl")

        rw = vtk.vtkRenderWindow()
        rw.SetOffScreenRendering(1)
        rw.SetSize(w, h)
        rw.SetMultiSamples(4)

        ren = vtk.vtkRenderer()
        ren.SetBackground(0.08, 0.095, 0.12)
        ren.SetBackground2(0.18, 0.21, 0.27)
        ren.GradientBackgroundOn()
        ren.AutomaticLightCreationOff()
        ren.UseFXAAOn()
        rw.AddRenderer(ren)

        for lpos, lcol, lint in [
            ((360, -320, 460), (1.0, 0.98, 0.94), 2.1),
            ((-340, 320, 320), (0.72, 0.88, 1.0), 1.4),
            ((0, -350, -80), (0.95, 0.78, 0.56), 0.75),
            ((0, 0, 560), (0.92, 0.95, 1.0), 0.95),
        ]:
            lt = vtk.vtkLight()
            lt.SetPosition(*lpos)
            lt.SetFocalPoint(0, 0, 0)
            lt.SetColor(*lcol)
            lt.SetIntensity(lint)
            ren.AddLight(lt)
        _add_grid_floor(ren)

        # Base torso
        ch_lower_act = mk(chassis["chassis_lower"], "carbon")
        skid_act = mk(chassis["skid_rails"], "tpu")
        ren.AddActor(ch_lower_act)
        ren.AddActor(skid_act)

        # 6x Yaw servos + 12x M2.5 Yaw screws
        yaw_srv_acts: List[vtk.vtkActor] = []
        yaw_screws: List[Tuple[vtk.vtkActor, Tuple[float, float, float]]] = []
        m25_screw = _make_screw_shape(head_r=2.1, shaft_r=1.15, shaft_len=8.0)
        m3_screw = _make_screw_shape(head_r=2.4, shaft_r=1.5, shaft_len=10.0)
        m3_long = _make_screw_shape(head_r=2.4, shaft_r=1.5, shaft_len=36.0)

        for sp in specs:
            y_srv = sts.rotate(bd.Axis.Z, sp.servo_orient_deg).translate((sp.yaw_x, sp.yaw_y, 0.0))
            a_srv = mk(y_srv, "servo_dark")
            ren.AddActor(a_srv)
            yaw_srv_acts.append(a_srv)

            yaw_boss_pts = [(-35.8, -10.5), (-35.8, +10.5)] if abs(sp.servo_orient_deg) < 1.0 else [(-24.0, sp.side_sign * 15.2), (-35.8, -sp.side_sign * 10.5)]
            ang = math.radians(sp.servo_orient_deg)
            ca, sa = math.cos(ang), math.sin(ang)
            for lx, ly in yaw_boss_pts:
                wx = sp.yaw_x + lx * ca - ly * sa
                wy = sp.yaw_y + lx * sa + ly * ca
                sc = mk(m25_screw, "chrome")
                ren.AddActor(sc)
                yaw_screws.append((sc, (wx, wy, split_z)))

        # Electronics & Sled & Bus Shelf
        lipo_act = mk(elec["lipo_3s"], "lipo_blue")
        sled_act = mk(chassis["brain_tray"], "titanium")
        esp_act = mk(elec["brain_pcb"], "pcb_green")
        bus_shelf_act = mk(chassis["bus_bridge"], "titanium")
        bus_pcb_act = mk(elec["bus_adapter"], "pcb_purple") if "bus_adapter" in elec else None
        ren.AddActor(lipo_act)
        ren.AddActor(sled_act)
        ren.AddActor(esp_act)
        ren.AddActor(bus_shelf_act)
        if bus_pcb_act:
            ren.AddActor(bus_pcb_act)

        sled_screws = [(mk(m25_screw, "chrome"), (sx, sy, sled_top_z)) for sx in (-44.0, 44.0) for sy in (-21.5, 21.5)]
        esp_screws = [(mk(m25_screw, "chrome"), (hx, hy, sled_bot_z + 6.5)) for hx, hy in [(-44.0, -23.0), (18.0, -23.0), (-44.0, 1.5), (18.0, 1.5)]]
        shelf_screws = [(mk(m25_screw, "chrome"), (27.0, sy, sled_top_z + 2.2)) for sy in (-16.0, 16.0)]
        wave_screws = [(mk(m25_screw, "chrome"), (43.0 + ax, ay, 22.8)) for ax in (-14.0, 14.0) for ay in (-18.5, 18.5)]
        for sc, _ in sled_screws + esp_screws + shelf_screws + wave_screws:
            ren.AddActor(sc)

        # Visor + 2x bottom lock screws + Top Lid + 4x corner M3 screws
        visor_acts = [mk(chassis["visor_pod"], "carbon"), mk(chassis["gold_visor_trim"], "gold"), mk(chassis["cyan_lower_optics"], "cyan"), mk(chassis["amber_optics"], "amber"), mk(chassis["dark_optics"], "dark_glass")]
        for va in visor_acts:
            ren.AddActor(va)
        visor_screws = [(mk(m25_screw, "chrome"), (nose_x - 2.0, vy, -20.4)) for vy in (-24.0, 24.0)]
        for sc, _ in visor_screws:
            ren.AddActor(sc)

        lid_acts = [mk(chassis["chassis_top"], "carbon"), mk(chassis["titanium_lid_trim"], "titanium"), mk(chassis["cyan_lid_optics"], "cyan")]
        for la in lid_acts:
            ren.AddActor(la)
        lid_screws = [(mk(_make_screw_shape(head_r=2.4, shaft_r=1.5, shaft_len=34.0), "chrome"), (bx, by, canopy_outer_z - 0.5)) for bx in (-cfg.bay_length_mm * 0.43, cfg.bay_length_mm * 0.43) for by in (-36.5, 36.5)]
        for sc, _ in lid_screws:
            ren.AddActor(sc)

        # Phase 3: L2 leg macro (yaw_x=0, yaw_y=49.0, base_yaw_deg=90 -> +Y outward!)
        sp_l2 = [s for s in specs if s.name == "L2"][0]

        def place_l2(sh: bd.Shape, px: float = 0.0, pz: float = 0.0, ry: float = 0.0) -> bd.Shape:
            return sh.rotate(bd.Axis.Y, ry).translate((px, 0.0, pz)).rotate(bd.Axis.Z, sp_l2.base_yaw_deg).translate((sp_l2.yaw_x, sp_l2.yaw_y, 0.0))

        coxa_bot_act = mk(place_l2(coxa_parts["coxa_bot"]), "carbon")
        coxa_top_act = mk(place_l2(coxa_parts["coxa_top"]), "carbon")
        hip_srv_act = mk(place_l2(sts.rotate(bd.Axis.X, -90.0), px=cfg.coxa_len_mm), "servo_dark")
        femur_l_act = mk(place_l2(femur_parts["femur_l"], cfg.coxa_len_mm, 0.0, hip_rot_y), "carbon")
        femur_r_act = mk(place_l2(femur_parts["femur_r"], cfg.coxa_len_mm, 0.0, hip_rot_y), "carbon")
        femur_spine_act = mk(place_l2(femur_parts["femur_spine"], cfg.coxa_len_mm, 0.0, hip_rot_y), "carbon")
        knee_srv_act = mk(place_l2(sts.rotate(bd.Axis.X, -90.0), knee_x_in_yaw, knee_z_in_yaw, hip_rot_y), "servo_dark")
        tibia_l_act = mk(place_l2(tibia_parts["tibia_l"], knee_x_in_yaw, knee_z_in_yaw, knee_rot_y), "carbon")
        tibia_r_act = mk(place_l2(tibia_parts["tibia_r"], knee_x_in_yaw, knee_z_in_yaw, knee_rot_y), "carbon")
        foot_act = mk(place_l2(tibia_parts["tpu_foot"], knee_x_in_yaw, knee_z_in_yaw, knee_rot_y), "tpu")

        for a in (coxa_bot_act, coxa_top_act, hip_srv_act, femur_l_act, femur_r_act, femur_spine_act, knee_srv_act, tibia_l_act, tibia_r_act, foot_act):
            ren.AddActor(a)

        # Leg screws (Coxa 2x M3 + Horn bolts, Femur 3x M3, Tibia 2x M3, Foot axial M3)
        coxa_bolts = [(mk(m3_long, "chrome"), (sy, sp_l2.yaw_y + 16.0, 21.5)) for sy in (-13.5, 13.5)]
        yaw_horn_bolts = [(mk(m25_screw, "chrome"), (sp_l2.yaw_x - hy, sp_l2.yaw_y + hx, 21.5)) for hx, hy, _ in horn_hole_offsets()]
        # Femur 3x M3 bolts (along leg local Y -> world X on L2!)
        femur_boss_pts = [(14.5, +13.4), (cfg.femur_len_mm - 36.5, +13.0), (14.5, -13.4)]
        femur_bolts: List[Tuple[vtk.vtkActor, Tuple[float, float, float]]] = []
        for bx, bz in femur_boss_pts:
            # In L2 frame (base_yaw=90): local +X -> +Y, local +Y -> -X
            ang_h = math.radians(cfg.hip_pitch_deg)
            lx = cfg.coxa_len_mm + bx * math.cos(ang_h) - bz * math.sin(ang_h)
            lz = bx * math.sin(ang_h) + bz * math.cos(ang_h)
            wx, wy = -(21.5), sp_l2.yaw_y + lx
            sc = mk(m3_long.rotate(bd.Axis.Y, -90.0), "chrome")
            ren.AddActor(sc)
            femur_bolts.append((sc, (wx, wy, lz)))

        tibia_bolts: List[Tuple[vtk.vtkActor, Tuple[float, float, float]]] = []
        ang_k = math.radians(cfg.hip_pitch_deg + cfg.knee_pitch_deg)
        for bx, bz in [(25.0, +6.5), (48.5, 0.0)]:
            lx = knee_x_in_yaw + bx * math.cos(ang_k) - bz * math.sin(ang_k)
            lz = knee_z_in_yaw + bx * math.sin(ang_k) + bz * math.cos(ang_k)
            wx, wy = -13.0, sp_l2.yaw_y + lx
            sc = mk(m3_screw.rotate(bd.Axis.Y, -90.0), "chrome")
            ren.AddActor(sc)
            tibia_bolts.append((sc, (wx, wy, lz)))

        # Foot axial M3 screw
        fx = knee_x_in_yaw + (cfg.tibia_len_mm - 4.0) * math.cos(ang_k)
        fz = knee_z_in_yaw + (cfg.tibia_len_mm - 4.0) * math.sin(ang_k)
        foot_screw_act = mk(m3_screw.rotate(bd.Axis.X, -90.0).rotate(bd.Axis.X, - (cfg.hip_pitch_deg + cfg.knee_pitch_deg)), "chrome")
        ren.AddActor(foot_screw_act)

        for sc, _ in coxa_bolts + yaw_horn_bolts:
            ren.AddActor(sc)

        def set_screw(act: vtk.vtkActor, pos: Tuple[float, float, float], u: float, axis: str = "Z", travel: float = 22.0) -> None:
            if u <= 0.001:
                act.SetVisibility(0)
                return
            act.SetVisibility(1)
            px, py, pz = pos
            d = travel * (1.0 - u)
            spin = 720.0 * u
            act.SetOrientation(0, 0, 0)
            if axis == "Z":
                act.SetPosition(px, py, pz + d)
                act.RotateZ(spin)
            elif axis == "-Z":
                act.SetPosition(px, py, pz - d)
                act.RotateX(180)
                act.RotateZ(spin)
            elif axis == "X":
                act.SetPosition(px - d, py, pz)
                act.RotateX(spin)

        cam = ren.GetActiveCamera()
        cam.SetViewUp(0, 0, 1)

        cmd = [
            ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
            "-vf", "vflip",
            "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
            str(OUT_MP4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        w2if = vtk.vtkWindowToImageFilter()
        w2if.SetInput(rw)
        w2if.SetInputBufferTypeToRGB()
        w2if.ReadFrontBufferOff()

        for fi in range(n_frames):
            t = fi / fps

            # Camera rig
            if t < 4.5:
                u = _window(t, 0.0, 4.5)
                cam.SetPosition(_lerp(135, 145, u), _lerp(-140, -115, u), _lerp(175, 150, u))
                cam.SetFocalPoint(_lerp(0, 18, u), 0, _lerp(5, 12, u))
            elif t < 8.5:
                u = _window(t, 4.5, 8.5)
                cam.SetPosition(_lerp(145, 165, u), _lerp(-115, -125, u), _lerp(150, 115, u))
                cam.SetFocalPoint(_lerp(18, 25, u), 0, _lerp(12, 8, u))
            else:
                u = _window(t, 8.5, 10.0)
                u2 = _window(t, 10.0, 15.6)
                cam.SetPosition(_lerp(165, -130, u), _lerp(-125, 130, u) + _lerp(0, 45, u2), _lerp(115, 78, u) + _lerp(0, -20, u2))
                cam.SetFocalPoint(_lerp(25, 0, u), _lerp(0, 105, u) + _lerp(0, 65, u2), _lerp(8, 5, u) + _lerp(0, -18, u2))

            # Phase 1: Yaw servos -> Yaw M2.5 -> LiPo -> Sled -> Sled M2.5
            u_yaw = _window(t, 0.2, 1.3)
            for a in yaw_srv_acts:
                a.SetVisibility(1 if u_yaw > 0.01 else 0)
                a.SetPosition(0, 0, 45.0 * (1.0 - u_yaw))

            u_yaw_sc = _window(t, 1.3, 2.7)
            for sc, pos in yaw_screws:
                set_screw(sc, pos, u_yaw_sc, "Z", 22.0)

            u_lipo = _window(t, 2.7, 3.4)
            lipo_act.SetVisibility(1 if u_lipo > 0.01 else 0)
            lipo_act.SetPosition(0, 0, 50.0 * (1.0 - u_lipo))

            u_sled = _window(t, 3.4, 4.0)
            sled_act.SetVisibility(1 if u_sled > 0.01 else 0)
            sled_act.SetPosition(0, 0, 45.0 * (1.0 - u_sled))

            u_sled_sc = _window(t, 3.9, 4.5)
            for sc, pos in sled_screws:
                set_screw(sc, pos, u_sled_sc, "Z", 18.0)

            # Phase 2: ESP32 -> Bus Shelf -> Waveshare -> Visor -> Top Lid
            u_esp = _window(t, 4.5, 5.0)
            esp_act.SetVisibility(1 if u_esp > 0.01 else 0)
            esp_act.SetPosition(0, 0, 40.0 * (1.0 - u_esp))
            u_esp_sc = _window(t, 4.9, 5.4)
            for sc, pos in esp_screws:
                set_screw(sc, pos, u_esp_sc, "Z", 16.0)

            u_bus = _window(t, 5.4, 5.9)
            bus_shelf_act.SetVisibility(1 if u_bus > 0.01 else 0)
            bus_shelf_act.SetPosition(0, 0, 40.0 * (1.0 - u_bus))
            u_bus_sc = _window(t, 5.8, 6.2)
            for sc, pos in shelf_screws:
                set_screw(sc, pos, u_bus_sc, "Z", 16.0)

            if bus_pcb_act:
                u_wp = _window(t, 5.9, 6.2)
                bus_pcb_act.SetVisibility(1 if u_wp > 0.01 else 0)
                bus_pcb_act.SetPosition(0, 0, 32.0 * (1.0 - u_wp))
            u_w_sc = _window(t, 6.1, 6.5)
            for sc, pos in wave_screws:
                set_screw(sc, pos, u_w_sc, "Z", 14.0)

            u_vis = _window(t, 6.5, 7.1)
            for va in visor_acts:
                va.SetVisibility(1 if u_vis > 0.01 else 0)
                va.SetPosition(42.0 * (1.0 - u_vis), 0, 0)
            u_vis_sc = _window(t, 7.0, 7.4)
            for sc, pos in visor_screws:
                set_screw(sc, pos, u_vis_sc, "-Z", 16.0)

            u_lid = _window(t, 7.4, 8.0)
            for la in lid_acts:
                la.SetVisibility(1 if u_lid > 0.01 else 0)
                la.SetPosition(0, 0, 55.0 * (1.0 - u_lid))
            u_lid_sc = _window(t, 7.9, 8.5)
            for sc, pos in lid_screws:
                set_screw(sc, pos, u_lid_sc, "Z", 20.0)

            # Phase 3: L2 Leg Clamshell + Screws
            u_cx = _window(t, 8.8, 9.6)
            coxa_bot_act.SetVisibility(1 if u_cx > 0.01 else 0)
            coxa_top_act.SetVisibility(1 if u_cx > 0.01 else 0)
            hip_srv_act.SetVisibility(1 if u_cx > 0.01 else 0)
            coxa_bot_act.SetPosition(0, 0, -24.0 * (1.0 - u_cx))
            coxa_top_act.SetPosition(0, 0, 24.0 * (1.0 - u_cx))
            hip_srv_act.SetPosition(0, 35.0 * (1.0 - u_cx), 0)

            u_cx_sc = _window(t, 9.5, 10.3)
            for sc, pos in coxa_bolts + yaw_horn_bolts:
                set_screw(sc, pos, u_cx_sc, "Z", 18.0)

            u_fm = _window(t, 10.3, 11.1)
            femur_l_act.SetVisibility(1 if u_fm > 0.01 else 0)
            femur_r_act.SetVisibility(1 if u_fm > 0.01 else 0)
            knee_srv_act.SetVisibility(1 if u_fm > 0.01 else 0)
            femur_l_act.SetPosition(-24.0 * (1.0 - u_fm), 0, 0)
            femur_r_act.SetPosition(24.0 * (1.0 - u_fm), 0, 0)
            knee_srv_act.SetPosition(0, 30.0 * (1.0 - u_fm), 0)

            u_fm_sc = _window(t, 11.0, 11.8)
            for sc, pos in femur_bolts:
                set_screw(sc, pos, u_fm_sc, "X", 22.0)

            u_sp = _window(t, 11.8, 12.3)
            femur_spine_act.SetVisibility(1 if u_sp > 0.01 else 0)
            femur_spine_act.SetPosition(0, 0, 22.0 * (1.0 - u_sp))

            u_tb = _window(t, 12.3, 13.2)
            tibia_l_act.SetVisibility(1 if u_tb > 0.01 else 0)
            tibia_r_act.SetVisibility(1 if u_tb > 0.01 else 0)
            tibia_l_act.SetPosition(-22.0 * (1.0 - u_tb), 0, 0)
            tibia_r_act.SetPosition(22.0 * (1.0 - u_tb), 0, 0)

            u_tb_sc = _window(t, 13.2, 14.1)
            for sc, pos in tibia_bolts:
                set_screw(sc, pos, u_tb_sc, "X", 18.0)

            u_ft = _window(t, 14.1, 14.9)
            foot_act.SetVisibility(1 if u_ft > 0.01 else 0)
            foot_act.SetPosition(0, 26.0 * (1.0 - u_ft) * math.cos(ang_k), 26.0 * (1.0 - u_ft) * math.sin(ang_k))

            u_ft_sc = _window(t, 14.8, 15.6)
            if u_ft_sc <= 0.001:
                foot_screw_act.SetVisibility(0)
            else:
                foot_screw_act.SetVisibility(1)
                d_ft = 18.0 * (1.0 - u_ft_sc)
                foot_screw_act.SetPosition(0, sp_l2.yaw_y + fx + d_ft * math.cos(ang_k), fz + d_ft * math.sin(ang_k))

            rw.Render()
            w2if.Modified()
            w2if.Update()
            img = w2if.GetOutput()
            raw = memoryview(img.GetPointData().GetScalars()).tobytes()
            proc.stdin.write(raw)

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with {ret}")

    print("Saved 16s screw-assembly video to:", OUT_MP4)


if __name__ == "__main__":
    render_screw_animation()
