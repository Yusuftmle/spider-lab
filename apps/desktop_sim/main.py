"""
Spider Robot - Profesyonel Masaüstü Fizik Simülatörü & Ar-Ge Konsolu
MuJoCo Native C++ (OpenGL Donanım Hızlandırmalı) + Saf PPO RL + Dinamik Moloz Sahası

Özellikler:
- Dear PyGui Donanım Hızlandırmalı Cyberpunk Telemetri & Kontrol HUD'ı
- 6 Canlı Yetenek Butonu (Walk, Prowl, Threat, Recover, Climb, Crouch)
- 6-Bacak Canlı Ayak Zemin Temas Kartları (L1..L3, R1..R3) & Adım Saati
- Kırmızı Hedef Takip Topu (Red Waypoint Orb) & Canlı Hedefe Yönelme
- 16-Işınlı LiDAR + 63-Noktalı ToF Engel Algılama & Otomatik Kaçınma
- Canlı FPV Örümcek Gözü Kamerası (First-Person View)
- Serbest Fiziksel Molozlar (Tuğlalar, Çakıllar, Devrilebilir Variller, Kirişler)
- BAM M6 Elektromekanik Aktüatör & Batarya Çökmesi ($V_{drop}$)
"""

from __future__ import annotations
import argparse
import math
from pathlib import Path
import sys
import time
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import mujoco
import mujoco.viewer
from rich.console import Console
from rich.panel import Panel

from apps.desktop_sim.arenas import build_arena_xml
from apps.desktop_sim.controller import DesktopRobotBrain
from apps.desktop_sim.navigator import LidarNavigator
from apps.desktop_sim.hud import DesktopHud


console = Console()


class DesktopSimulator:
    def __init__(self, arena_preset: str = "debris_field", robot_name: str = "hexapod_6leg"):
        self.arena_preset = arena_preset
        self.robot_name = robot_name

        self.robot_xml_path = WORKSPACE_ROOT / "robots" / robot_name / "model.xml"
        self.brain = DesktopRobotBrain(WORKSPACE_ROOT, robot_name=robot_name)
        self.navigator = LidarNavigator(num_rays=16, max_range=2.5)

        # Hedef Takip Koordinatları (Red Orb)
        self.target_pos = (3.50, 0.00)
        self.mocap_target_id = -1
        self.foot_geom_ids: List[int] = []

        # Komutlar
        self.cmd_vx = 0.50
        self.cmd_vy = 0.00
        self.cmd_wz = 0.00

        # Durum Değişkenleri
        self.is_paused = False
        self.follow_camera = True
        self.sim_time = 0.0
        self.fps = 60.0
        self.v_eff = 12.0
        self.step_counter = 0

        # MuJoCo Model & Data
        self.reload_model(self.arena_preset)

        # Dear PyGui HUD Arayüzü
        self.hud = DesktopHud(
            on_skill_change=self.set_skill,
            on_arena_change=self.reload_model,
            on_target_change=self.set_target_pos,
            on_mode_toggle=lambda: self.brain.toggle_control_mode(),
            on_autopilot_toggle=self.toggle_autopilot,
            on_reset=self.reset_robot,
            on_impulse=lambda: self.apply_impulse(1.4),
        )

    def set_skill(self, skill_name: str) -> None:
        self.brain.set_skill(skill_name)
        console.print(f"[bold cyan]🧠 Beyin Değiştirildi:[/] [{skill_name.upper()}]")

    def toggle_autopilot(self) -> bool:
        self.navigator.auto_pilot = not self.navigator.auto_pilot
        st = "AÇIK" if self.navigator.auto_pilot else "KAPALI"
        console.print(f"[bold yellow]🧭 Otonom Kaçınma:[/] {st}")
        return self.navigator.auto_pilot

    def set_target_pos(self, tx: float, ty: float) -> None:
        self.target_pos = (tx, ty)
        if self.mocap_target_id >= 0 and self.data:
            self.data.mocap_pos[self.mocap_target_id] = [tx, ty, 0.14]

    def reload_model(self, arena_preset: str) -> None:
        self.arena_preset = arena_preset
        xml_str = build_arena_xml(self.robot_xml_path, arena_preset=self.arena_preset)
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.data = mujoco.MjData(self.model)

        # Torso body ID
        self.torso_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")

        # Mocap Hedef Topu (Red Orb) ID
        target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_orb")
        self.mocap_target_id = self.model.body_mocapid[target_body_id] if target_body_id >= 0 else -1

        # Ayak Geom ID'leri (Temas tespiti için)
        feet_names = ["L1_foot", "L2_foot", "L3_foot", "R1_foot", "R2_foot", "R3_foot"]
        self.foot_geom_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f) for f in feet_names]

        # FPV Kamera & Offscreen Renderer
        self.fpv_renderer = mujoco.Renderer(self.model, height=135, width=240)
        self.fpv_camera = mujoco.MjvCamera()
        self.fpv_camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.fpv_camera.trackbodyid = self.torso_body_id
        self.fpv_camera.distance = 0.38
        self.fpv_camera.elevation = -12.0
        self.fpv_camera.azimuth = 180.0

        self.reset_robot()

    def reset_robot(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = 0.0
        self.data.qpos[1] = 0.0
        self.data.qpos[2] = 0.16
        self.data.qpos[3] = 1.0
        self.data.qpos[4:7] = 0.0

        for i in range(self.brain.num_dof):
            self.data.qpos[7 + i] = self.brain.default_pose[i]
            self.data.qvel[6 + i] = 0.0

        if self.mocap_target_id >= 0:
            self.data.mocap_pos[self.mocap_target_id] = [self.target_pos[0], self.target_pos[1], 0.14]

        mujoco.mj_forward(self.model, self.data)
        self.brain.last_action.fill(0)
        self.brain.blended_action.fill(0)
        self.sim_time = 0.0
        console.print("[bold green]🔄 Simülasyon Sıfırlandı[/]")

    def apply_impulse(self, mag: float = 1.4) -> None:
        angle = np.random.uniform(0, 2 * math.pi)
        kx = mag * math.cos(angle)
        ky = mag * math.sin(angle)
        self.data.qvel[0] += kx
        self.data.qvel[1] += ky
        console.print(f"[bold yellow]💥 Darbe Uygulandı:[/] {mag:.1f} m/s @ {math.degrees(angle):.0f}°")

    def on_key(self, keycode: int) -> None:
        char = chr(keycode).upper() if 32 <= keycode <= 126 else ""

        if char == "W":
            self.cmd_vx = round(min(1.2, self.cmd_vx + 0.15), 2)
        elif char == "S":
            self.cmd_vx = round(max(-0.8, self.cmd_vx - 0.15), 2)
        elif char == "A":
            self.cmd_wz = round(min(1.2, self.cmd_wz + 0.20), 2)
        elif char == "D":
            self.cmd_wz = round(max(-1.2, self.cmd_wz - 0.20), 2)
        elif char == "Q":
            self.cmd_vy = round(min(0.6, self.cmd_vy + 0.10), 2)
        elif char == "E":
            self.cmd_vy = round(max(-0.6, self.cmd_vy - 0.10), 2)
        elif char == " ":
            self.cmd_vx = 0.0
            self.cmd_vy = 0.0
            self.cmd_wz = 0.0
        elif char == "R":
            self.reset_robot()
        elif char == "P" or char == "I":
            self.apply_impulse(1.4)
        elif char == "1":
            self.set_skill("walk")
        elif char == "2":
            self.set_skill("prowl")
        elif char == "3":
            self.set_skill("threat")
        elif char == "4":
            self.set_skill("righting")
        elif char == "5":
            self.set_skill("climb")
        elif char == "6":
            self.set_skill("crouch")
        elif char == "T":
            mode = self.brain.toggle_control_mode()
            console.print(f"[bold magenta]🎮 Kontrol Modu:[/] [{mode}]")
        elif char == "M":
            presets = ["debris_field", "usar_nist", "flat"]
            next_idx = (presets.index(self.arena_preset) + 1) % len(presets)
            self.reload_model(presets[next_idx])
            console.print(f"[bold green]🏟️ Parkur Değiştirildi:[/] [{self.arena_preset.upper()}]")
        elif char == "O":
            self.toggle_autopilot()
        elif char == "F":
            self.follow_camera = not self.follow_camera

    def print_banner(self) -> None:
        console.print(Panel.fit(
            "[bold cyan]🕷️ SPIDER ROBOT // MASAÜSTÜ AR-GE & FİZİK SİMÜLATÖRÜ[/]\n"
            "[green]C++ Native MuJoCo 3.17 // Saf PPO 20M Sinir Ağı // BAM M6 Aktüatör // 16-Ray LiDAR[/]\n\n"
            "[bold white]Klavye & Arayüz Kontrolleri:[/]\n"
            "  [yellow]W / S[/] : İleri / Geri Hız        [yellow]A / D[/] : Sola / Sağa Dönüş (Yaw)\n"
            "  [yellow]Q / E[/] : Yana Kayma (Strafe)      [yellow]Space[/] : Durdur / Hız Sıfırla\n"
            "  [yellow]O[/]     : Otonom Kaçınma Aç/Kapat  [yellow]M[/]     : Parkuru Değiştir (Moloz / NIST / Düz)\n"
            "  [yellow]1..6[/]  : Canlı Beyin Değişimi     [yellow]R[/]     : Robotu ve Molozları Sıfırla\n"
            "  [yellow]P / I[/] : Robota Darbe Uygula      [yellow]T[/]     : PPO / Kinematik Mod\n"
            "  [yellow]F[/]     : Kamera Takibini Aç / Kapat\n"
            "  [dim]HUD penceresindeki butonlara tıklayabilir, fare ile 3D kamerayı çevirebilirsiniz![/]",
            border_style="cyan"
        ))

    def run(self) -> None:
        self.print_banner()

        policy_hz = 50.0
        dt_policy = 1.0 / policy_hz
        decimation = 4

        with mujoco.viewer.launch_passive(self.model, self.data, key_callback=self.on_key) as viewer:
            # Kamera Başlangıç Ayarı
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = self.torso_body_id
            viewer.cam.distance = 1.9
            viewer.cam.elevation = -22.0
            viewer.cam.azimuth = 135.0

            # Dear PyGui HUD Arayüzünü Başlat
            self.hud.setup()

            last_time = time.perf_counter()
            last_hud_time = time.perf_counter()

            while viewer.is_running():
                now = time.perf_counter()
                elapsed = now - last_time

                if elapsed >= dt_policy:
                    last_time = now
                    self.step_counter += 1

                    # 1. Robot Durumu
                    base_pos = np.array(self.data.qpos[:3])
                    base_quat = np.array(self.data.qpos[3:7])
                    base_lin_vel = np.array(self.data.qvel[:3])
                    base_ang_vel = np.array(self.data.qvel[3:6])
                    joint_pos = np.array(self.data.qpos[7 : 7 + self.brain.num_dof])
                    joint_vel = np.array(self.data.qvel[6 : 6 + self.brain.num_dof])

                    qw, qx, qy, qz = base_quat
                    base_yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))

                    # 2. LiDAR Taraması & Hedef Topu Yönelimi
                    self.navigator.scan(self.model, self.data, self.torso_body_id, base_pos, base_yaw)

                    (
                        auto_vx,
                        auto_vy,
                        auto_wz,
                        target_skill,
                        dist_target,
                        yaw_err,
                    ) = self.navigator.compute_autonomous_command(
                        self.brain.current_skill,
                        target_pos=self.target_pos,
                        base_pos=base_pos,
                        base_yaw=base_yaw,
                    )

                    if self.navigator.auto_pilot:
                        self.cmd_vx = auto_vx
                        self.cmd_vy = auto_vy
                        self.cmd_wz = auto_wz
                        if target_skill != self.brain.current_skill:
                            self.brain.set_skill(target_skill)

                    # 3. Saf PPO Gözlem Vektörü (2.5D ToF Grid Entegre)
                    obs = self.brain.get_obs_vector(
                        base_pos=base_pos,
                        base_quat=base_quat,
                        base_lin_vel=base_lin_vel,
                        base_ang_vel=base_ang_vel,
                        joint_pos=joint_pos,
                        joint_vel=joint_vel,
                        sim_time=self.sim_time,
                        cmd_vx=self.cmd_vx,
                        cmd_vy=self.cmd_vy,
                        cmd_wz=self.cmd_wz,
                        elevation_grid=self.navigator.elevation_grid,
                    )

                    # 4. Politika Çıkarımı
                    pd_targets = self.brain.compute_action(obs, dt=dt_policy)

                    # 5. Decimated Physics Substeps (BAM M6 Aktüatör)
                    for _ in range(decimation):
                        self.v_eff = self.brain.apply_bam_actuator_step(self.model, self.data, pd_targets)
                        mujoco.mj_step(self.model, self.data)

                    self.sim_time += dt_policy

                    # Kamera Takip Durumu
                    if self.follow_camera:
                        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                        viewer.cam.trackbodyid = self.torso_body_id

                    # 6. OpenGL 3D Lazer Işınlarını Çiz
                    sensor_origin = np.array([
                        base_pos[0] + 0.12 * math.cos(base_yaw),
                        base_pos[1] + 0.12 * math.sin(base_yaw),
                        base_pos[2] + 0.04,
                    ], dtype=np.float64)
                    self.navigator.render_overlay(viewer, sensor_origin)

                    viewer.sync()

                    # 7. Ayak Temas Tespiti (6 Bacak)
                    feet_contact = [False] * 6
                    ncon = self.data.ncon
                    for c_idx in range(min(ncon, 50)):
                        contact = self.data.contact[c_idx]
                        for f_idx, fid in enumerate(self.foot_geom_ids):
                            if fid >= 0 and (contact.geom1 == fid or contact.geom2 == fid):
                                feet_contact[f_idx] = True
                        if all(feet_contact):
                            break

                    # 8. FPV Kamera Render (Her 2 karede bir 30 FPS)
                    if self.step_counter % 2 == 0:
                        self.fpv_renderer.update_scene(self.data, camera=self.fpv_camera)
                        fpv_img = self.fpv_renderer.render()
                        self.hud.update_fpv_camera(fpv_img)

                    # 9. Canlı HUD & Telemetri Güncellemesi
                    if now - last_hud_time > 0.10:
                        last_hud_time = now
                        self.fps = 1.0 / max(1e-4, elapsed)

                        left_dists = [self.navigator.distances[i] for i in range(0, 6) if self.navigator.hit_types[i] != "ground"]
                        center_dists = [self.navigator.distances[i] for i in range(6, 10) if self.navigator.hit_types[i] != "ground"]
                        right_dists = [self.navigator.distances[i] for i in range(10, 16) if self.navigator.hit_types[i] != "ground"]
                        clearances = (
                            min(left_dists) if left_dists else self.navigator.max_range,
                            min(center_dists) if center_dists else self.navigator.max_range,
                            min(right_dists) if right_dists else self.navigator.max_range,
                        )

                        gait_phase = (self.sim_time * 1.5) % 1.0

                        self.hud.update_telemetry(
                            base_pos=base_pos,
                            base_vel=base_lin_vel,
                            base_yaw_deg=math.degrees(base_yaw),
                            dist_to_target=dist_target,
                            yaw_err_deg=yaw_err,
                            feet_contact=feet_contact,
                            gait_phase=gait_phase,
                            ncon=ncon,
                            v_eff=self.v_eff,
                            fps=self.fps,
                            decision=self.navigator.decision,
                            clearances=clearances,
                            active_skill=self.brain.current_skill,
                        )

                # Dear PyGui Kare Çizimi
                self.hud.render_frame()

        self.hud.close()


def main():
    parser = argparse.ArgumentParser(description="Spider Robot Masaüstü Simülatörü")
    parser.add_argument("--arena", type=str, default="debris_field", choices=["debris_field", "usar_nist", "flat"], help="Başlangıç parkuru")
    parser.add_argument("--robot", type=str, default="hexapod_6leg", help="Robot tipi (hexapod_6leg / octopod_8leg)")
    args = parser.parse_args()

    sim = DesktopSimulator(arena_preset=args.arena, robot_name=args.robot)
    sim.run()


if __name__ == "__main__":
    main()
