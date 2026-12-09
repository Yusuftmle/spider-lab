"""Render a 10-second (150 frames @ 15 fps) CAD assembly + Tachikoma R1 wave animation."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import build123d as bd
import vtk

from .build_hexapod import PALETTE, _compute_stand_height_mm
from .components import (
    SERVO,
    build_electronics_proxies,
    build_wiring_harness_tubes,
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
OUT_MP4 = REPO_ROOT / "cad" / "renders" / "compact_assemble_wave_10s.mp4"
OUT_GIF = REPO_ROOT / "docs" / "media" / "spider_lab_cad_greeting_exploded.gif"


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
    bd.export_stl(sh, str(tmp_stl))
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


def _add_grid_floor(ren: vtk.vtkRenderer, floor_half: float = 520.0) -> None:
    pl = vtk.vtkPlaneSource()
    pl.SetOrigin(-floor_half, -floor_half, -0.4)
    pl.SetPoint1(floor_half, -floor_half, -0.4)
    pl.SetPoint2(-floor_half, floor_half, -0.4)
    res = max(18, int(round(floor_half / 20.0)))
    pl.SetXResolution(res)
    pl.SetYResolution(res)
    pm = vtk.vtkPolyDataMapper()
    pm.SetInputConnection(pl.GetOutputPort())
    pa = vtk.vtkActor()
    pa.SetMapper(pm)
    pa.GetProperty().SetColor(0.14, 0.16, 0.19)
    pa.GetProperty().SetEdgeVisibility(True)
    pa.GetProperty().SetEdgeColor(0.22, 0.25, 0.30)
    pa.GetProperty().SetOpacity(0.95)
    ren.AddActor(pa)


def main() -> None:
    cfg = PRESETS["compact"]
    stand_z = _compute_stand_height_mm(cfg)
    specs = get_leg_specs(cfg)

    chassis = build_chassis_parts(cfg)
    electronics = build_electronics_proxies(cfg)
    wires = build_wiring_harness_tubes(cfg)
    coxa_parts = build_coxa_modular(cfg)
    femur_parts = build_femur_modular(cfg)
    tibia_parts = build_tibia_modular(cfg)
    sts_norm = load_normalized_sts3215()
    passive_horn = load_passive_horn()

    tmp_dir = Path(tempfile.mkdtemp(prefix="spider_anim_"))
    tmp_stl = tmp_dir / "_part.stl"

    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(960, 540)
    rw.SetMultiSamples(4)

    ren = vtk.vtkRenderer()
    ren.SetBackground(0.08, 0.095, 0.12)
    ren.SetBackground2(0.18, 0.21, 0.27)
    ren.GradientBackgroundOn()
    ren.AutomaticLightCreationOff()
    ren.UseFXAAOn()
    rw.AddRenderer(ren)

    lights_cfg = [
        ((380, -320, 480), (1.0, 0.98, 0.94), 2.1),
        ((-360, 320, 320), (0.72, 0.88, 1.0), 1.4),
        ((0, -350, -60), (0.95, 0.78, 0.56), 0.75),
        ((0, 0, 560), (0.92, 0.95, 1.0), 0.95),
    ]
    lights: List[vtk.vtkLight] = []
    for lpos, lcol, lint in lights_cfg:
        lt = vtk.vtkLight()
        lt.SetPosition(*lpos)
        lt.SetFocalPoint(12.0, 0.0, 48.0)
        lt.SetColor(*lcol)
        lt.SetIntensity(lint)
        ren.AddLight(lt)
        lights.append(lt)

    _add_grid_floor(ren)

    # Helper to register staged actors
    # Each entry: (actor, stage_kind, meta)
    stage_actors: List[Tuple[vtk.vtkActor, str, Dict[str, object]]] = []

    def add_staged(sh: bd.Shape, mat: str, kind: str, z_off: float = stand_z, **meta: object) -> None:
        ac = _shape_to_actor(sh.translate((0.0, 0.0, z_off)), mat, tmp_stl)
        ren.AddActor(ac)
        stage_actors.append((ac, kind, dict(meta)))

    # Stage 1 (0.0-1.0s): Lower chassis + skid rails + seals
    for k, m in [
        ("chassis_lower", "carbon"),
        ("gold_lower_trim", "gold"),
        ("skid_rails", "tpu"),
        ("tpu_seals", "tpu"),
    ]:
        if k in chassis:
            add_staged(chassis[k], m, "lower")

    # Stage 2 (0.8-2.1s): Internal electronics + trays + wiring
    add_staged(electronics["lipo_3s"], "lipo_blue", "elec", idx=0)
    add_staged(chassis["brain_tray"], "titanium", "elec", idx=1)
    vis_layers = electronics.get("_visual_layers") or []
    for i, (_, vsh, vmat, lgrp) in enumerate(vis_layers):
        if lgrp == "visor":
            continue
        add_staged(vsh, vmat, "elec", idx=2 + (i % 4))
    if not vis_layers:
        add_staged(electronics["brain_pcb"], "pcb_green", "elec", idx=2)
    add_staged(chassis["bus_bridge"], "titanium", "elec", idx=3)
    for k, m in [
        ("wire_power", "wire_red"),
        ("wire_gnd", "wire_black"),
        ("wire_i2c", "wire_green"),
        ("wire_uart", "wire_uart"),
        ("wire_ch1_left", "wire_blue"),
        ("wire_ch2_right", "wire_gold"),
    ]:
        if k in wires:
            add_staged(wires[k], m, "wires", idx=4)

    # Stage 3 (1.6-3.0s): 6 modular legs (L1/R1, L2/R2, L3/R3)
    hip_world_rot_y = -cfg.hip_pitch_deg
    knee_world_rot_y = -(cfg.hip_pitch_deg + cfg.knee_pitch_deg)
    hip_rad = math.radians(cfg.hip_pitch_deg)
    knee_x_in_yaw = cfg.coxa_len_mm + cfg.femur_len_mm * math.cos(hip_rad)
    knee_z_in_yaw = cfg.femur_len_mm * math.sin(hip_rad)
    pair_order = {"L1": 0, "R1": 0, "L2": 1, "R2": 1, "L3": 2, "R3": 2}

    for sp in specs:
        def place_yaw(sh: bd.Shape, px: float = 0.0, pz: float = 0.0, ry: float = 0.0) -> bd.Shape:
            return (
                sh.rotate(bd.Axis.Y, ry)
                .translate((px, 0.0, pz))
                .rotate(bd.Axis.Z, sp.base_yaw_deg)
                .translate((sp.yaw_x, sp.yaw_y, stand_z))
            )

        leg_meta = {
            "leg": sp.name,
            "pair": pair_order[sp.name],
            "yaw_deg": sp.base_yaw_deg,
            "yaw_x": sp.yaw_x,
            "yaw_y": sp.yaw_y,
        }
        # Proximal parts (yaw servo + coxa + hip servo)
        add_staged(sts_norm.rotate(bd.Axis.Z, sp.servo_orient_deg).translate((sp.yaw_x, sp.yaw_y, stand_z)), "servo_dark", "leg_prox", z_off=0.0, **leg_meta)
        add_staged(passive_horn.rotate(bd.Axis.X, 180.0).translate((sp.yaw_x, sp.yaw_y, stand_z - SERVO.horn_face_half_span_mm)), "chrome", "leg_prox", z_off=0.0, **leg_meta)
        for ck, cm in [("coxa_bot", "carbon"), ("coxa_top", "carbon"), ("coxa_gold", "gold"), ("coxa_chrome", "chrome")]:
            add_staged(place_yaw(coxa_parts[ck]), cm, "leg_prox", z_off=0.0, **leg_meta)
        add_staged(place_yaw(sts_norm.rotate(bd.Axis.X, -90.0), px=cfg.coxa_len_mm), "servo_dark", "leg_prox", z_off=0.0, **leg_meta)

        # Distal parts (femur + knee servo + tibia + tpu foot)
        for fk, fm in [
            ("femur_l", "carbon"),
            ("femur_r", "carbon"),
            ("femur_spine", "carbon"),
            ("femur_standoffs", "gold"),
            ("femur_chrome", "chrome"),
            ("femur_cyan", "titanium"),
        ]:
            add_staged(place_yaw(femur_parts[fk], cfg.coxa_len_mm, 0.0, hip_world_rot_y), fm, "leg_dist", z_off=0.0, **leg_meta)
        add_staged(
            place_yaw(sts_norm.rotate(bd.Axis.X, -90.0).translate((cfg.femur_len_mm, 0.0, 0.0)), cfg.coxa_len_mm, 0.0, hip_world_rot_y),
            "servo_dark",
            "leg_dist",
            z_off=0.0,
            **leg_meta,
        )
        add_staged(
            place_yaw(passive_horn.rotate(bd.Axis.X, 90.0).translate((0.0, -SERVO.horn_face_half_span_mm, 0.0)), knee_x_in_yaw, knee_z_in_yaw, knee_world_rot_y),
            "chrome",
            "leg_dist",
            z_off=0.0,
            **leg_meta,
        )
        for tk, tm in [
            ("tibia_l", "carbon"),
            ("tibia_r", "carbon"),
            ("tibia_titanium", "titanium"),
            ("tibia_gold", "gold"),
            ("tibia_chrome", "chrome"),
            ("tibia_cyan", "titanium"),
            ("tpu_foot", "tpu"),
        ]:
            add_staged(place_yaw(tibia_parts[tk], knee_x_in_yaw, knee_z_in_yaw, knee_world_rot_y), tm, "leg_dist", z_off=0.0, **leg_meta)

    # Stage 4 (2.7-3.7s): Tachikoma 02_VISOR_POD slides down into front cartridge rails
    for k, m in [
        ("visor_pod", "carbon"),
        ("gold_visor_trim", "gold"),
        ("chrome_lower_trim", "chrome"),
        ("titanium_lower_trim", "titanium"),
        ("cyan_lower_optics", "cyan"),
        ("amber_optics", "amber"),
        ("dark_optics", "dark_glass"),
    ]:
        if k in chassis:
            add_staged(chassis[k], m, "visor")

    # Stage 5 (3.5-4.6s): 04_CH_TOP_LID locks everything in place
    for k, m in [
        ("chassis_top", "carbon"),
        ("titanium_lid_trim", "titanium"),
        ("gold_lid_trim", "gold"),
        ("cyan_lid_optics", "cyan"),
        ("chrome_lid_fasteners", "chrome"),
    ]:
        if k in chassis:
            add_staged(chassis[k], m, "lid")

    fps = 15
    total_frames = 150  # 10.0 s
    frames_dir = tmp_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.SetInputBufferTypeToRGB()
    w2i.ReadFrontBufferOff()

    cam = ren.GetActiveCamera()
    cam.SetViewAngle(32.0)
    cam.SetViewUp(0, 0, 1)

    for frame_idx in range(total_frames):
        t = frame_idx / float(fps)

        # Wake-up bounce (4.6 - 5.4s)
        wake_u = _window(t, 4.6, 5.4)
        wake_dip_z = -5.5 * math.sin(math.pi * wake_u) if 4.6 <= t <= 5.4 else 0.0

        # Friendly R1 wave (5.4 - 8.9s)
        raise_u = _window(t, 5.3, 6.0) * (1.0 - _window(t, 8.3, 9.1))
        hip_lift_deg = -64.0 * raise_u
        wave_env = _window(t, 5.8, 6.2) * (1.0 - _window(t, 8.1, 8.6))
        yaw_wave_deg = 22.0 * wave_env * math.sin(2.0 * math.pi * 1.35 * max(0.0, t - 5.8))

        for ac, kind, meta in stage_actors:
            tr = vtk.vtkTransform()
            tr.PostMultiply()
            vis = True

            if kind == "lower":
                u = _window(t, 0.0, 1.0)
                tr.Translate(0.0, 0.0, (1.0 - u) * 95.0 + wake_dip_z)
            elif kind in ("elec", "wires"):
                idx = int(meta.get("idx", 0))
                t0 = 0.75 + idx * 0.16
                u = _window(t, t0, t0 + 0.75)
                vis = t >= t0 - 0.05
                tr.Translate(0.0, 0.0, (1.0 - u) * 125.0 + wake_dip_z)
            elif kind in ("leg_prox", "leg_dist"):
                pair = int(meta["pair"])
                t0 = 1.55 + pair * 0.25
                u = _window(t, t0, t0 + 0.85)
                vis = t >= t0 - 0.05
                yaw_rad = math.radians(float(meta["yaw_deg"]))
                slide = (1.0 - u) * 115.0
                if meta["leg"] == "R1" and raise_u > 1e-4:
                    yx = float(meta["yaw_x"])
                    yy = float(meta["yaw_y"])
                    ydeg = float(meta["yaw_deg"])
                    if kind == "leg_dist":
                        tr.Translate(-yx, -yy, -stand_z)
                        tr.RotateZ(-ydeg)
                        tr.Translate(-cfg.coxa_len_mm, 0.0, 0.0)
                        tr.RotateY(hip_lift_deg)
                        tr.Translate(cfg.coxa_len_mm, 0.0, 0.0)
                        tr.RotateZ(ydeg + yaw_wave_deg)
                        tr.Translate(yx, yy, stand_z)
                    else:
                        tr.Translate(-yx, -yy, -stand_z)
                        tr.RotateZ(yaw_wave_deg)
                        tr.Translate(yx, yy, stand_z)
                tr.Translate(slide * math.cos(yaw_rad), slide * math.sin(yaw_rad), (1.0 - u) * 20.0 + wake_dip_z)
            elif kind == "visor":
                u = _window(t, 2.75, 3.70)
                vis = t >= 2.70
                tr.Translate(0.0, 0.0, (1.0 - u) * 95.0 + wake_dip_z)
            elif kind == "lid":
                u = _window(t, 3.55, 4.55)
                vis = t >= 3.50
                tr.Translate(0.0, 0.0, (1.0 - u) * 105.0 + wake_dip_z)

            ac.SetVisibility(1 if vis else 0)
            ac.SetUserTransform(tr)

        # Smooth camera orbit: wide 3/4 during assembly -> warm front-right closeup during wave -> hero hold
        zoom_u = _window(t, 4.4, 5.8) * (1.0 - _window(t, 8.4, 9.6))
        orbit = 0.25 * math.sin(0.6 * t)
        cx = _lerp(505.0, 390.0, zoom_u)
        cy = _lerp(-360.0 + 40.0 * orbit, -155.0, zoom_u)
        cz = _lerp(285.0, 125.0, zoom_u)
        fx = _lerp(8.0, 46.0, zoom_u)
        fz = _lerp(48.0, 52.0, zoom_u)
        cam.SetPosition(cx, cy, cz)
        cam.SetFocalPoint(fx, 0.0, fz)
        for lt in lights:
            lt.SetFocalPoint(fx, 0.0, fz)
        ren.ResetCameraClippingRange()
        rw.Render()

        w2i.Modified()
        w2i.Update()
        wr = vtk.vtkPNGWriter()
        wr.SetFileName(str(frames_dir / f"f_{frame_idx:04d}.png"))
        wr.SetInputConnection(w2i.GetOutputPort())
        wr.Write()

    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frames_dir / "f_%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "19",
            str(OUT_MP4),
        ],
        check=True,
    )
    palette = tmp_dir / "palette.png"
    vf_scale = f"fps={fps},scale=800:-1:flags=lanczos"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(OUT_MP4), "-vf", f"{vf_scale},palettegen=stats_mode=diff", str(palette)],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(OUT_MP4),
            "-i",
            str(palette),
            "-lavfi",
            f"{vf_scale} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=4",
            str(OUT_GIF),
        ],
        check=True,
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Saved MP4: {OUT_MP4} ({OUT_MP4.stat().st_size / 1024:.1f} KB)")
    print(f"Saved GIF: {OUT_GIF} ({OUT_GIF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
