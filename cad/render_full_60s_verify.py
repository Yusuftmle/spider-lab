"""Render a 60-second (1800 frames @ 30 fps) full CAD fastener, snap-latch, wiring & kinematic verification video."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple

import build123d as bd
import vtk

from .build_hexapod import PALETTE
from .components import (
    SERVO,
    build_electronics_proxies,
    build_fastener_head,
    build_wiring_harness_tubes,
    horn_hole_offsets,
    load_normalized_sts3215,
    load_passive_horn,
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
OUT_MP4 = REPO_ROOT / "cad" / "renders" / "compact_full_60s_cad_verify.mp4"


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
    bd.export_stl(sh, str(tmp_stl), tolerance=0.09, angular_tolerance=0.22)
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


def _make_screw_shape(head_r: float = 2.1, shaft_r: float = 1.15, shaft_len: float = 8.0) -> bd.Shape:
    head = build_fastener_head(head_r, 1.8).translate((0.0, 0.0, 0.9))
    shaft = bd.Cylinder(shaft_r, shaft_len).translate((0.0, 0.0, -shaft_len / 2.0))
    return head + shaft


def _make_hex_nut(flat_mm: float = 5.5, depth: float = 2.4, bore_r: float = 1.5) -> bd.Shape:
    with bd.BuildPart() as p:
        with bd.BuildSketch(bd.Plane.XY):
            bd.RegularPolygon(radius=flat_mm / math.sqrt(3.0), side_count=6)
        bd.extrude(amount=depth / 2.0, both=True)
    return p.part - bd.Cylinder(bore_r, depth + 2.0)


def _make_insert(outer_r: float = 1.75, depth: float = 4.5) -> bd.Shape:
    return bd.Cylinder(outer_r, depth) - bd.Cylinder(1.2, depth + 1.0)


def _add_grid_floor(ren: vtk.vtkRenderer, z_floor: float = -76.0, floor_half: float = 520.0) -> vtk.vtkActor:
    pl = vtk.vtkPlaneSource()
    pl.SetOrigin(-floor_half, -floor_half, z_floor)
    pl.SetPoint1(floor_half, -floor_half, z_floor)
    pl.SetPoint2(-floor_half, floor_half, z_floor)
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
    return pa


def render_full_60s() -> None:
    cfg = PRESETS["compact"]
    specs = get_leg_specs(cfg)
    chassis = build_chassis_parts(cfg)
    coxa_parts = build_coxa_modular(cfg)
    femur_parts = build_femur_modular(cfg)
    tibia_parts = build_tibia_modular(cfg)
    elec = build_electronics_proxies(cfg)
    wires = build_wiring_harness_tubes(cfg)
    sts = load_normalized_sts3215()
    ph_horn = load_passive_horn()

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
    dur = 60.0
    n_frames = int(round(dur * fps))

    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg") or r"C:\Users\hucks\AppData\Local\Programs\Python\Python310\Scripts\ffmpeg.exe"

    with tempfile.TemporaryDirectory(prefix="cad_60s_verify_") as tmp_str:
        tmp = Path(tmp_str)
        stl_idx = 0

        def mk(sh: bd.Shape, mat: str) -> vtk.vtkActor:
            nonlocal stl_idx
            stl_idx += 1
            return _shape_to_actor(sh, mat, tmp / f"v_{stl_idx}.stl")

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
            ((0, -350, -180), (0.95, 0.78, 0.56), 0.95),
            ((-160, -140, -190), (0.92, 0.95, 1.0), 1.55),
            ((0, 0, 560), (0.92, 0.95, 1.0), 0.95),
        ]:
            lt = vtk.vtkLight()
            lt.SetPosition(*lpos)
            lt.SetFocalPoint(0, 0, 0)
            lt.SetColor(*lcol)
            lt.SetIntensity(lint)
            ren.AddLight(lt)
        floor_act = _add_grid_floor(ren)

        m25_screw = _make_screw_shape(1.55, 1.15, 6.0)
        m3_lid_screw = _make_screw_shape(2.4, 1.5, 34.0)
        m3_leg_screw = _make_screw_shape(2.4, 1.5, 36.0)
        m3_tibia_screw = _make_screw_shape(2.4, 1.5, 16.0)
        brass_ins = _make_insert(1.75, 4.5)
        m3_nut = _make_hex_nut(5.5, 2.4, 1.5)

        # Base chassis + skid rails + LiPo + LiPo snap door
        ch_lower_act = mk(chassis["chassis_lower"], "carbon")
        skid_act = mk(chassis["skid_rails"], "tpu")
        lipo_act = mk(elec["lipo_3s"], "lipo_blue")
        lipo_door_act = mk(chassis["lipo_door"], "titanium")
        for a in (ch_lower_act, skid_act, lipo_act, lipo_door_act):
            ren.AddActor(a)

        # Yaw servos + brass inserts + M2.5 screws
        yaw_srv_acts: List[vtk.vtkActor] = []
        yaw_inserts: List[Tuple[vtk.vtkActor, Tuple[float, float, float]]] = []
        yaw_screws: List[Tuple[vtk.vtkActor, Tuple[float, float, float]]] = []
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
                ins = mk(brass_ins, "gold")
                sc = mk(m25_screw, "chrome")
                ren.AddActor(ins)
                ren.AddActor(sc)
                yaw_inserts.append((ins, (wx, wy, split_z - 2.2)))
                yaw_screws.append((sc, (wx, wy, split_z)))

        # Electronics + sled + bus shelf + wiring harness
        sled_act = mk(chassis["brain_tray"], "titanium")
        esp_act = mk(elec["brain_pcb"], "pcb_green")
        bus_shelf_act = mk(chassis["bus_bridge"], "titanium")
        bus_pcb_act = mk(elec["bus_adapter"], "pcb_purple") if "bus_adapter" in elec else None
        wire_acts = [
            mk(wires["wire_ch1_left"], "wire_blue"),
            mk(wires["wire_ch2_right"], "wire_gold"),
            mk(wires["wire_power"], "wire_red"),
            mk(wires["wire_i2c"], "wire_green"),
        ]
        if "wire_gnd" in wires:
            wire_acts.append(mk(wires["wire_gnd"], "wire_black"))
        if "wire_uart" in wires:
            wire_acts.append(mk(wires["wire_uart"], "wire_uart"))
        for a in [sled_act, esp_act, bus_shelf_act, *wire_acts] + ([bus_pcb_act] if bus_pcb_act else []):
            ren.AddActor(a)

        sled_screws = [(mk(m25_screw, "chrome"), (sx, sy, sled_top_z)) for sx in (-45.5, 45.5) for sy in (-21.5, 21.5)]
        esp_screws = [(mk(m25_screw, "chrome"), (hx, hy, sled_bot_z + 6.5)) for hx, hy in [(-40.0, -23.0), (22.0, -23.0), (-40.0, 1.5), (22.0, 1.5)]]
        shelf_screws = [(mk(m25_screw, "chrome"), (46.0, sy, sled_top_z + 2.2)) for sy in (-10.5, 10.5)]
        wave_screws = [(mk(m25_screw, "chrome"), (45.0 + ax, ay, 22.8)) for ax in (-14.0, 14.0) for ay in (-18.5, 18.5)]
        for sc, _ in sled_screws + esp_screws + shelf_screws + wave_screws:
            ren.AddActor(sc)

        # Visor + Top Lid + M3x35 bolts
        visor_acts = [mk(chassis["visor_pod"], "carbon"), mk(chassis["gold_visor_trim"], "gold"), mk(chassis["cyan_lower_optics"], "cyan"), mk(chassis["amber_optics"], "amber"), mk(chassis["dark_optics"], "dark_glass")]
        for va in visor_acts:
            ren.AddActor(va)
        visor_screws = [(mk(m25_screw, "chrome"), (nose_x - 2.0, vy, -20.4)) for vy in (-24.0, 24.0)]
        for sc, _ in visor_screws:
            ren.AddActor(sc)

        lid_acts = [mk(chassis["chassis_top"], "carbon"), mk(chassis["titanium_lid_trim"], "titanium"), mk(chassis["cyan_lid_optics"], "cyan")]
        for la in lid_acts:
            ren.AddActor(la)
        lid_screws = [(mk(m3_lid_screw, "chrome"), (bx, by, canopy_outer_z - 0.5)) for bx in (-cfg.bay_length_mm * 0.43, cfg.bay_length_mm * 0.43) for by in (-36.5, 36.5)]
        for sc, _ in lid_screws:
            ren.AddActor(sc)

        # Act 3: L2 macro fasteners (nuts + bolts + horn)
        sp_l2 = [s for s in specs if s.name == "L2"][0]
        l2_coxa_nuts = [(mk(m3_nut, "gold"), (sy, sp_l2.yaw_y + 16.0, -18.3)) for sy in (-13.5, 13.5)]
        l2_coxa_bolts = [(mk(m3_leg_screw, "chrome"), (sy, sp_l2.yaw_y + 16.0, 21.5)) for sy in (-13.5, 13.5)]
        l2_horn_bolts = [(mk(m25_screw, "chrome"), (sp_l2.yaw_x - hy, sp_l2.yaw_y + hx, 21.5)) for hx, hy, _ in horn_hole_offsets()]
        l2_ph_act = mk(ph_horn.rotate(bd.Axis.X, 180.0).translate((sp_l2.yaw_x, sp_l2.yaw_y, -SERVO.horn_face_half_span_mm)), "chrome")
        ren.AddActor(l2_ph_act)

        ang_h = math.radians(cfg.hip_pitch_deg)
        ang_k = math.radians(cfg.hip_pitch_deg + cfg.knee_pitch_deg)
        femur_boss_pts = [(14.5, +13.4), (cfg.femur_len_mm - 36.5, +13.0), (14.5, -13.4)]
        l2_femur_nuts: List[Tuple[vtk.vtkActor, Tuple[float, float, float]]] = []
        l2_femur_bolts: List[Tuple[vtk.vtkActor, Tuple[float, float, float]]] = []
        for bx, bz in femur_boss_pts:
            lx = cfg.coxa_len_mm + bx * math.cos(ang_h) - bz * math.sin(ang_h)
            lz = bx * math.sin(ang_h) + bz * math.cos(ang_h)
            wy = sp_l2.yaw_y + lx
            nt = mk(m3_nut.rotate(bd.Axis.Y, 90.0), "gold")
            sc = mk(m3_leg_screw.rotate(bd.Axis.Y, -90.0), "chrome")
            ren.AddActor(nt)
            ren.AddActor(sc)
            l2_femur_nuts.append((nt, (20.3, wy, lz)))
            l2_femur_bolts.append((sc, (-21.5, wy, lz)))

        l2_tibia_nuts: List[Tuple[vtk.vtkActor, Tuple[float, float, float]]] = []
        l2_tibia_bolts: List[Tuple[vtk.vtkActor, Tuple[float, float, float]]] = []
        for bx, bz in [(34.0, 0.0), (48.5, 0.0)]:
            lx = knee_x_in_yaw + bx * math.cos(ang_k) - bz * math.sin(ang_k)
            lz = knee_z_in_yaw + bx * math.sin(ang_k) + bz * math.cos(ang_k)
            wy = sp_l2.yaw_y + lx
            nt = mk(m3_nut.rotate(bd.Axis.Y, 90.0), "gold")
            sc = mk(m3_tibia_screw.rotate(bd.Axis.Y, -90.0), "chrome")
            ren.AddActor(nt)
            ren.AddActor(sc)
            l2_tibia_nuts.append((nt, (7.2, wy, lz)))
            l2_tibia_bolts.append((sc, (-13.0, wy, lz)))

        fx = knee_x_in_yaw + (cfg.tibia_len_mm - 4.0) * math.cos(ang_k)
        fz = knee_z_in_yaw + (cfg.tibia_len_mm - 4.0) * math.sin(ang_k)
        l2_foot_screw = mk(m3_tibia_screw.rotate(bd.Axis.X, -90.0).rotate(bd.Axis.X, -(cfg.hip_pitch_deg + cfg.knee_pitch_deg)), "chrome")
        ren.AddActor(l2_foot_screw)
        for sc, _ in l2_coxa_nuts + l2_coxa_bolts + l2_horn_bolts:
            ren.AddActor(sc)

        # Articulated 6-leg hierarchy for Act 3 (L2) + Act 4 (All 6 legs moving!)
        leg_rigs = []
        for sp in specs:
            def _mk_grp(items: List[Tuple[bd.Shape, str]]) -> vtk.vtkAssembly:
                asm = vtk.vtkAssembly()
                for sh, mkey in items:
                    asm.AddPart(mk(sh, mkey))
                return asm

            coxa_asm = _mk_grp([
                (coxa_parts["coxa_bot"], "carbon"), (coxa_parts["coxa_top"], "carbon"),
                (coxa_parts["coxa_gold"], "gold"), (coxa_parts["coxa_chrome"], "chrome"),
                (sts.rotate(bd.Axis.X, -90.0).translate((cfg.coxa_len_mm, 0.0, 0.0)), "servo_dark"),
            ])
            femur_asm = _mk_grp([
                (femur_parts["femur_l"], "carbon"), (femur_parts["femur_r"], "carbon"),
                (femur_parts["femur_standoffs"], "gold"), (femur_parts["femur_chrome"], "chrome"),
                (sts.rotate(bd.Axis.X, -90.0).translate((cfg.femur_len_mm, 0.0, 0.0)), "servo_dark"),
            ])
            spine_asm = _mk_grp([(femur_parts["femur_spine"], "carbon"), (femur_parts["femur_cyan"], "cyan")])
            tibia_asm = _mk_grp([
                (tibia_parts["tibia_l"], "carbon"), (tibia_parts["tibia_r"], "carbon"),
                (tibia_parts["tibia_titanium"], "titanium"), (tibia_parts["tibia_gold"], "gold"),
                (tibia_parts["tibia_chrome"], "chrome"), (tibia_parts["tibia_cyan"], "cyan"),
            ])
            foot_asm = _mk_grp([(tibia_parts["tpu_foot"], "tpu")])

            # Build nested assembly: yaw_root -> coxa -> hip_pivot -> femur(+spine) -> knee_pivot -> tibia(+foot)
            knee_piv = vtk.vtkAssembly()
            knee_piv.SetPosition(cfg.femur_len_mm, 0.0, 0.0)
            knee_piv.AddPart(tibia_asm)
            knee_piv.AddPart(foot_asm)

            hip_piv = vtk.vtkAssembly()
            hip_piv.SetPosition(cfg.coxa_len_mm, 0.0, 0.0)
            hip_piv.AddPart(femur_asm)
            hip_piv.AddPart(spine_asm)
            hip_piv.AddPart(knee_piv)

            yaw_piv = vtk.vtkAssembly()
            yaw_piv.SetPosition(sp.yaw_x, sp.yaw_y, 0.0)
            yaw_piv.RotateZ(sp.base_yaw_deg)
            yaw_piv.AddPart(coxa_asm)
            yaw_piv.AddPart(hip_piv)
            ren.AddActor(yaw_piv)

            leg_rigs.append({
                "spec": sp, "yaw": yaw_piv, "hip": hip_piv, "knee": knee_piv,
                "coxa_asm": coxa_asm, "femur_asm": femur_asm, "spine_asm": spine_asm,
                "tibia_asm": tibia_asm, "foot_asm": foot_asm,
            })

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
            elif axis == "-X":
                act.SetPosition(px + d, py, pz)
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
            floor_act.SetVisibility(0 if t < 8.8 else 1)

            # Camera Choreography (4 Acts)
            if t < 7.5:
                # Act 1A: Under-belly view for Skid Rails + LiPo + Sliding Snap Door!
                u = _window(t, 0.0, 7.5)
                cam.SetPosition(_lerp(-110, -135, u), _lerp(-115, -85, u), _lerp(-125, -95, u))
                cam.SetFocalPoint(_lerp(-5, -15, u), 0, -16)
            elif t < 12.5:
                # Act 1B: Smooth orbit UP over chassis for Yaw servos + brass inserts + M2.5 screws
                u = _window(t, 7.5, 9.5)
                cam.SetPosition(_lerp(-135, 135, u), _lerp(-85, -140, u), _lerp(-95, 175, u))
                cam.SetFocalPoint(_lerp(-15, 0, u), 0, _lerp(-16, 6, u))
            elif t < 27.5:
                # Act 2: Internals, Wiring, Visor & Top Lid M3x35
                u = _window(t, 12.5, 27.5)
                cam.SetPosition(_lerp(135, 165, u), _lerp(-140, -125, u), _lerp(175, 118, u))
                cam.SetFocalPoint(_lerp(0, 22, u), 0, _lerp(6, 12, u))
            elif t < 45.0:
                # Act 3: Tight macro on L2 leg (nuts, bolts, snap spine, TPU foot)
                u = _window(t, 27.5, 29.5)
                u2 = _window(t, 33.0, 44.5)
                cam.SetPosition(_lerp(165, -125, u), _lerp(-125, 125, u) + _lerp(0, 50, u2), _lerp(118, 75, u) + _lerp(0, -15, u2))
                cam.SetFocalPoint(_lerp(22, 0, u), _lerp(0, 105, u) + _lerp(0, 60, u2), _lerp(12, 2, u) + _lerp(0, -18, u2))
            else:
                # Act 4: Full 6-leg hero pullback + 18-DOF articulation & R1 wave!
                u = _window(t, 45.0, 48.0)
                ang_orb = _window(t, 48.0, 60.0) * 0.45
                cx = _lerp(-125, 260 * math.cos(-0.75 + ang_orb), u)
                cy = _lerp(175, 260 * math.sin(-0.75 + ang_orb), u)
                cz = _lerp(60, 165, u)
                cam.SetPosition(cx, cy, cz)
                cam.SetFocalPoint(0, _lerp(165, 0, u), _lerp(-16, -8, u))

            # Act 1A: Skid rails -> LiPo -> Sliding Snap Door (slide +6mm & click!)
            u_skid = _window(t, 0.3, 2.0)
            skid_act.SetPosition(85.0 * (1.0 - u_skid), 0, 0)

            u_lipo = _window(t, 2.0, 3.6)
            lipo_act.SetVisibility(1 if u_lipo > 0.01 else 0)
            lipo_act.SetPosition(0, 0, -55.0 * (1.0 - u_lipo))

            u_door_drop = _window(t, 3.8, 5.2)
            u_door_slide = _window(t, 5.2, 6.8)
            lipo_door_act.SetVisibility(1 if u_door_drop > 0.01 else 0)
            lipo_door_act.SetPosition(-6.0 * (1.0 - u_door_slide), 0, -35.0 * (1.0 - u_door_drop))

            # Act 1B: Yaw servos -> Brass inserts -> M2.5 screws
            u_yaw = _window(t, 8.8, 10.0)
            for a in yaw_srv_acts:
                a.SetVisibility(1 if u_yaw > 0.01 else 0)
                a.SetPosition(0, 0, 45.0 * (1.0 - u_yaw))

            u_ins = _window(t, 10.0, 11.0)
            for ins, pos in yaw_inserts:
                set_screw(ins, pos, u_ins, "Z", 16.0)
            u_yaw_sc = _window(t, 11.0, 12.4)
            for sc, pos in yaw_screws:
                set_screw(sc, pos, u_yaw_sc, "Z", 22.0)

            # Act 2: Sled -> ESP32 -> Bus Shelf -> Waveshare -> Wires -> Visor -> Top Lid
            u_sled = _window(t, 12.6, 13.8)
            sled_act.SetVisibility(1 if u_sled > 0.01 else 0)
            sled_act.SetPosition(0, 0, 48.0 * (1.0 - u_sled))
            u_sled_sc = _window(t, 13.8, 15.2)
            for sc, pos in sled_screws:
                set_screw(sc, pos, u_sled_sc, "Z", 18.0)

            u_esp = _window(t, 15.2, 16.2)
            esp_act.SetVisibility(1 if u_esp > 0.01 else 0)
            esp_act.SetPosition(0, 0, 42.0 * (1.0 - u_esp))
            u_esp_sc = _window(t, 16.2, 17.4)
            for sc, pos in esp_screws:
                set_screw(sc, pos, u_esp_sc, "Z", 16.0)

            u_bus = _window(t, 17.5, 18.6)
            bus_shelf_act.SetVisibility(1 if u_bus > 0.01 else 0)
            bus_shelf_act.SetPosition(0, 0, 42.0 * (1.0 - u_bus))
            u_bus_sc = _window(t, 18.6, 19.6)
            for sc, pos in shelf_screws:
                set_screw(sc, pos, u_bus_sc, "Z", 16.0)

            if bus_pcb_act:
                u_wp = _window(t, 19.6, 20.4)
                bus_pcb_act.SetVisibility(1 if u_wp > 0.01 else 0)
                bus_pcb_act.SetPosition(0, 0, 34.0 * (1.0 - u_wp))
            u_w_sc = _window(t, 20.4, 21.4)
            for sc, pos in wave_screws:
                set_screw(sc, pos, u_w_sc, "Z", 14.0)

            u_wires = _window(t, 21.4, 22.4)
            for wa in wire_acts:
                wa.SetVisibility(1 if u_wires > 0.05 else 0)
                wa.SetPosition(0, 0, 22.0 * (1.0 - u_wires))

            u_vis = _window(t, 22.4, 23.6)
            for va in visor_acts:
                va.SetVisibility(1 if u_vis > 0.01 else 0)
                va.SetPosition(42.0 * (1.0 - u_vis), 0, 0)
            u_vis_sc = _window(t, 23.6, 24.5)
            for sc, pos in visor_screws:
                set_screw(sc, pos, u_vis_sc, "-Z", 16.0)

            u_lid = _window(t, 24.6, 25.8)
            for la in lid_acts:
                la.SetVisibility(1 if u_lid > 0.01 else 0)
                la.SetPosition(0, 0, 58.0 * (1.0 - u_lid))
            u_lid_sc = _window(t, 25.8, 27.4)
            for sc, pos in lid_screws:
                set_screw(sc, pos, u_lid_sc, "Z", 26.0)

            # Act 3 (L2 macro fasteners) & Leg Assemblies (Act 3 + Act 4!)
            u_ph = _window(t, 28.0, 29.0)
            l2_ph_act.SetVisibility(1 if u_ph > 0.01 else 0)
            l2_ph_act.SetPosition(0, 0, -18.0 * (1.0 - u_ph))

            u_cx = _window(t, 28.4, 30.2)
            u_cx_nut = _window(t, 30.2, 31.2)
            u_cx_sc = _window(t, 31.2, 32.8)
            for nt, pos in l2_coxa_nuts:
                set_screw(nt, pos, u_cx_nut, "-Z", 14.0)
            for sc, pos in l2_coxa_bolts + l2_horn_bolts:
                set_screw(sc, pos, u_cx_sc, "Z", 20.0)

            u_fm = _window(t, 33.0, 34.8)
            u_fm_nut = _window(t, 34.8, 35.8)
            u_fm_sc = _window(t, 35.8, 37.5)
            u_sp = _window(t, 37.6, 39.2)
            for nt, pos in l2_femur_nuts:
                set_screw(nt, pos, u_fm_nut, "-X", 14.0)
            for sc, pos in l2_femur_bolts:
                set_screw(sc, pos, u_fm_sc, "X", 22.0)

            u_tb = _window(t, 39.4, 41.0)
            u_tb_nut = _window(t, 41.0, 42.0)
            u_tb_sc = _window(t, 42.0, 43.2)
            for nt, pos in l2_tibia_nuts:
                set_screw(nt, pos, u_tb_nut, "-X", 14.0)
            for sc, pos in l2_tibia_bolts:
                set_screw(sc, pos, u_tb_sc, "X", 18.0)

            u_ft = _window(t, 43.2, 44.2)
            u_ft_sc = _window(t, 44.2, 45.2)
            if u_ft_sc <= 0.001 or t >= 47.0:
                l2_foot_screw.SetVisibility(0)
            else:
                l2_foot_screw.SetVisibility(1)
                d_ft = 18.0 * (1.0 - u_ft_sc)
                l2_foot_screw.SetPosition(0, sp_l2.yaw_y + fx + d_ft * math.cos(ang_k), fz + d_ft * math.sin(ang_k))

            # Hide static Act 3 fasteners during Act 4 motion
            if t >= 47.0:
                l2_ph_act.SetVisibility(0)
                for sc, _ in l2_coxa_nuts + l2_coxa_bolts + l2_horn_bolts + l2_femur_nuts + l2_femur_bolts + l2_tibia_nuts + l2_tibia_bolts:
                    sc.SetVisibility(0)

            # Update all 6 leg assemblies
            u_other_legs = _window(t, 45.2, 47.5)
            for rig in leg_rigs:
                sp = rig["spec"]
                if sp.name == "L2":
                    vis = 1 if u_cx > 0.01 else 0
                    rig["yaw"].SetVisibility(vis)
                    rig["coxa_asm"].SetPosition(0, 0, 16.0 * (1.0 - u_cx) if t < 45.0 else 0.0)
                    rig["femur_asm"].SetVisibility(1 if u_fm > 0.01 else 0)
                    rig["femur_asm"].SetPosition(0, 18.0 * (1.0 - u_fm) if t < 45.0 else 0.0, 0)
                    rig["spine_asm"].SetVisibility(1 if u_sp > 0.01 else 0)
                    rig["spine_asm"].SetPosition(0, 0, 22.0 * (1.0 - u_sp) if t < 45.0 else 0.0)
                    rig["tibia_asm"].SetVisibility(1 if u_tb > 0.01 else 0)
                    rig["tibia_asm"].SetPosition(0, 16.0 * (1.0 - u_tb) if t < 45.0 else 0.0, 0)
                    rig["foot_asm"].SetVisibility(1 if u_ft > 0.01 else 0)
                    rig["foot_asm"].SetPosition(24.0 * (1.0 - u_ft) if t < 45.0 else 0.0, 0, 0)
                else:
                    rig["yaw"].SetVisibility(1 if u_other_legs > 0.01 else 0)
                    for part in (rig["coxa_asm"], rig["femur_asm"], rig["spine_asm"], rig["tibia_asm"], rig["foot_asm"]):
                        part.SetVisibility(1 if u_other_legs > 0.01 else 0)
                        part.SetPosition(0, 0, 0)
                    rig["yaw"].SetPosition(sp.yaw_x, sp.yaw_y, 32.0 * (1.0 - u_other_legs))

                # Act 4 (48.0 - 60.0s): Live 18-DOF Tripod Walk + R1 Wave!
                dyaw, dhip, dknee = 0.0, 0.0, 0.0
                if t >= 48.0:
                    tm = t - 48.0
                    phase = 0.0 if sp.name in ("L1", "R2", "L3") else math.pi
                    if tm < 6.0:
                        # Tripod walk gait cycle
                        cyc = tm * 3.8 + phase
                        dyaw = 18.0 * math.sin(cyc)
                        lift = max(0.0, math.cos(cyc))
                        dhip = 16.0 * lift
                        dknee = -14.0 * lift
                    else:
                        # R1 raises front-right leg and waves!
                        if sp.name == "R1":
                            uw = _window(tm, 6.0, 7.2) * (1.0 - _window(tm, 11.0, 12.0))
                            dyaw = uw * 22.0 * math.sin((tm - 6.0) * 6.0)
                            dhip = uw * 42.0
                            dknee = uw * 36.0
                        else:
                            # Subtle breathing on other 5 legs
                            br = math.sin((tm - 6.0) * 2.5) * 3.0
                            dhip = br
                            dknee = -br

                rig["yaw"].SetOrientation(0, 0, sp.base_yaw_deg + dyaw)
                rig["hip"].SetOrientation(0, hip_rot_y - dhip, 0)
                rig["knee"].SetOrientation(0, -(cfg.knee_pitch_deg + dknee), 0)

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

    print("Saved 60s full verification video to:", OUT_MP4)


if __name__ == "__main__":
    render_full_60s()
