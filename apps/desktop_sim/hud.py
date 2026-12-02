"""
Spider Lab // Masaüstü Cyberpunk HUD & Kontrol Paneli
Dear PyGui ile donanım hızlandırmalı, zengin, interaktif masaüstü arayüzü.
Web demomuzdaki tüm butonlar, FPV kamera, ayak temas kartları, faz çarkı ve hedef topu burada!
"""

from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple, Any, Callable
import numpy as np
import dearpygui.dearpygui as dpg


class DesktopHud:
    def __init__(
        self,
        on_skill_change: Callable[[str], None],
        on_arena_change: Callable[[str], None],
        on_target_change: Callable[[float, float], None],
        on_mode_toggle: Callable[[], str],
        on_autopilot_toggle: Callable[[], bool],
        on_reset: Callable[[], None],
        on_impulse: Callable[[], None],
    ):
        self.on_skill_change = on_skill_change
        self.on_arena_change = on_arena_change
        self.on_target_change = on_target_change
        self.on_mode_toggle = on_mode_toggle
        self.on_autopilot_toggle = on_autopilot_toggle
        self.on_reset = on_reset
        self.on_impulse = on_impulse

        self.current_skill = "walk"
        self.current_arena = "debris_field"
        self.control_mode = "POLICY"
        self.autopilot = True

        self.target_x = 3.50
        self.target_y = 0.00

        self.fpv_width = 240
        self.fpv_height = 135
        self.fpv_texture_tag = "fpv_texture_id"
        self._is_setup = False

    def setup(self) -> None:
        if not self._is_setup:
            self._setup_dpg()
            self._is_setup = True

    def _setup_dpg(self) -> None:
        dpg.create_context()
        dpg.create_viewport(title="🕷️ SPIDER LAB // KONTROL MERKEZİ & TELEMETRİ HUD", width=440, height=860, x_pos=20, y_pos=40)

        # FPV Dynamic Texture Kaydı
        with dpg.texture_registry(show=False):
            blank_img = np.zeros(self.fpv_width * self.fpv_height * 4, dtype=np.float32)
            dpg.add_dynamic_texture(
                width=self.fpv_width,
                height=self.fpv_height,
                default_value=blank_img,
                tag=self.fpv_texture_tag,
            )

        # Cyberpunk Neon Tema
        with dpg.theme() as global_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_WindowBg, (15, 23, 42, 245))       # Slate 900
                dpg.add_theme_color(dpg.mvThemeCol_Border, (56, 189, 248, 180))       # Sky 400
                dpg.add_theme_color(dpg.mvThemeCol_TitleBgActive, (2, 132, 199, 255))
                dpg.add_theme_color(dpg.mvThemeCol_Button, (30, 41, 59, 220))         # Slate 800
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (56, 189, 248, 200))# Neon Cyan
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (14, 165, 233, 255))
                dpg.add_theme_color(dpg.mvThemeCol_Text, (241, 245, 249, 255))
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 5)
                dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 8)
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 6, 5)

        dpg.bind_theme(global_theme)

        # Ana HUD Penceresi
        with dpg.window(label="SPIDER LAB // TELEMETRİ & YETENEK PANELİ", width=420, height=820, tag="main_hud_window", no_close=True):
            # 1. Başlık
            dpg.add_text("🕷️ USAR ROBOTİK AR-GE MERKEZİ", color=(56, 189, 248))
            dpg.add_text("C++ Native MuJoCo 3.17 // 20M Pure PPO // 16-Ray LiDAR", color=(148, 163, 184))
            dpg.add_separator()

            # 2. Hızlı Kontrol & Modlar
            with dpg.group(horizontal=True):
                dpg.add_button(label="🔄 SIFIRLA (R)", callback=lambda: self.on_reset(), width=100)
                dpg.add_button(label="💥 DARBE VUR (P)", callback=lambda: self.on_impulse(), width=110)
                dpg.add_button(
                    label="🧠 [POLICY PPO]",
                    tag="btn_ctrl_mode",
                    callback=self._handle_mode_toggle,
                    width=170,
                )

            # Parkur & Otonom Sürüş
            with dpg.group(horizontal=True):
                dpg.add_text("Parkur:", color=(203, 213, 225))
                dpg.add_combo(
                    items=["debris_field", "usar_nist", "flat"],
                    default_value=self.current_arena,
                    callback=lambda s, a: self.on_arena_change(a),
                    width=150,
                    tag="combo_arena",
                )
                dpg.add_button(
                    label="🧭 OTONOM: AÇIK",
                    tag="btn_autopilot",
                    callback=self._handle_autopilot_toggle,
                    width=150,
                )

            dpg.add_separator()

            # 3. YETENEK SEÇİCİ (6 Buton)
            dpg.add_text("⚡ BEYİN YETENEKLERİ (SAF RL HOT-SWAP):", color=(251, 191, 36))
            with dpg.group(horizontal=True):
                dpg.add_button(label="1. WALK", tag="btn_skill_walk", width=62, callback=lambda: self._select_skill("walk"))
                dpg.add_button(label="2. PROWL", tag="btn_skill_prowl", width=62, callback=lambda: self._select_skill("prowl"))
                dpg.add_button(label="3. THREAT", tag="btn_skill_threat", width=62, callback=lambda: self._select_skill("threat"))
                dpg.add_button(label="4. RECOVER", tag="btn_skill_righting", width=62, callback=lambda: self._select_skill("righting"))
                dpg.add_button(label="5. CLIMB", tag="btn_skill_climb", width=62, callback=lambda: self._select_skill("climb"))
                dpg.add_button(label="6. CROUCH", tag="btn_skill_crouch", width=62, callback=lambda: self._select_skill("crouch"))

            dpg.add_separator()

            # 4. HEDEF TAKİP TOPU (WAYPOINT ORB)
            dpg.add_text("🔴 HEDEF TAKİP TOPU (WAYPOINT ORB):", color=(239, 68, 68))
            with dpg.group(horizontal=True):
                dpg.add_slider_float(label="Hedef X (m)", min_value=0.5, max_value=6.0, default_value=self.target_x, tag="slider_target_x", callback=self._update_target_slider, width=140)
                dpg.add_slider_float(label="Hedef Y (m)", min_value=-2.5, max_value=2.5, default_value=self.target_y, tag="slider_target_y", callback=self._update_target_slider, width=140)

            with dpg.group(horizontal=True):
                dpg.add_button(label="📍 İleri 3.5m", width=90, callback=lambda: self._set_target(3.5, 0.0))
                dpg.add_button(label="📍 Sola Kaç", width=90, callback=lambda: self._set_target(2.5, 1.2))
                dpg.add_button(label="📍 Sağa Kaç", width=90, callback=lambda: self._set_target(2.5, -1.2))
                dpg.add_button(label="📍 Merdiven", width=90, callback=lambda: self._set_target(4.5, 0.0))

            dpg.add_text("Hedefe Mesafe: -- m | Açı Hatası: --°", tag="txt_target_info", color=(148, 163, 184))
            dpg.add_separator()

            # 5. 16-RAY LIDAR & KARAR MERKEZİ
            dpg.add_text("📡 16-IŞINLI LiDAR & ENGEL ALGILAMA:", color=(56, 189, 248))
            dpg.add_text("Karar: [CLEAR -> CRUISE]", tag="txt_lidar_decision", color=(234, 179, 8))
            dpg.add_text("Açıklık: Sol=--m | Orta=--m | Sağ=--m", tag="txt_lidar_clearance", color=(148, 163, 184))
            dpg.add_separator()

            # 6. CANLI AYAK TEMAS KARTLARI (L1..L3, R1..R3)
            dpg.add_text("🐾 AYAK ZEMİN TEMASLARI (6-BACAK):", color=(34, 197, 94))
            with dpg.group(horizontal=True):
                dpg.add_button(label="L1: --", tag="card_foot_0", width=62)
                dpg.add_button(label="L2: --", tag="card_foot_1", width=62)
                dpg.add_button(label="L3: --", tag="card_foot_2", width=62)
                dpg.add_button(label="R1: --", tag="card_foot_3", width=62)
                dpg.add_button(label="R2: --", tag="card_foot_4", width=62)
                dpg.add_button(label="R3: --", tag="card_foot_5", width=62)

            dpg.add_text("Adım Saati (Gait Phase 1.5 Hz):", color=(203, 213, 225))
            dpg.add_progress_bar(tag="bar_gait_phase", default_value=0.0, width=380)
            dpg.add_separator()

            # 7. TELEMETRİ BİLGİLERİ
            dpg.add_text("📊 GERÇEK ZAMANLI TELEMETRİ:", color=(168, 85, 247))
            with dpg.group(horizontal=True):
                dpg.add_text("Vx: +0.00 m/s", tag="txt_vx", color=(56, 189, 248))
                dpg.add_spacer(width=20)
                dpg.add_text("Z: +0.00 m", tag="txt_z", color=(56, 189, 248))
                dpg.add_spacer(width=20)
                dpg.add_text("Yaw: +0.0°", tag="txt_yaw", color=(56, 189, 248))

            with dpg.group(horizontal=True):
                dpg.add_text("Kontak (ncon): 0", tag="txt_ncon", color=(234, 179, 8))
                dpg.add_spacer(width=20)
                dpg.add_text("Batarya: 12.0V", tag="txt_battery", color=(236, 72, 153))
                dpg.add_spacer(width=20)
                dpg.add_text("FPS: 60", tag="txt_fps", color=(34, 197, 94))

            dpg.add_separator()

            # 8. FPV ÖRÜMCEK GÖZÜ KAMERASI (FIRST-PERSON VIEW)
            dpg.add_text("📷 FPV ÖRÜMCEK GÖZÜ KAMERASI (CANLI):", color=(234, 179, 8))
            dpg.add_image(self.fpv_texture_tag, width=self.fpv_width, height=self.fpv_height)

        dpg.setup_dearpygui()
        dpg.show_viewport()

    def _select_skill(self, skill: str) -> None:
        self.current_skill = skill
        self.on_skill_change(skill)

    def _handle_mode_toggle(self) -> None:
        mode = self.on_mode_toggle()
        self.control_mode = mode
        if dpg.does_item_exist("btn_ctrl_mode"):
            if mode == "POLICY":
                dpg.set_item_label("btn_ctrl_mode", "🧠 [POLICY PPO]")
            else:
                dpg.set_item_label("btn_ctrl_mode", "🎮 [SCRIPTED]")

    def _handle_autopilot_toggle(self) -> None:
        active = self.on_autopilot_toggle()
        self.autopilot = active
        if dpg.does_item_exist("btn_autopilot"):
            dpg.set_item_label("btn_autopilot", "🧭 OTONOM: AÇIK" if active else "🎮 MANUEL: AÇIK")

    def _update_target_slider(self, sender, app_data) -> None:
        tx = dpg.get_value("slider_target_x")
        ty = dpg.get_value("slider_target_y")
        self.target_x = tx
        self.target_y = ty
        self.on_target_change(tx, ty)

    def _set_target(self, tx: float, ty: float) -> None:
        self.target_x = tx
        self.target_y = ty
        dpg.set_value("slider_target_x", tx)
        dpg.set_value("slider_target_y", ty)
        self.on_target_change(tx, ty)

    def update_telemetry(
        self,
        base_pos: np.ndarray,
        base_vel: np.ndarray,
        base_yaw_deg: float,
        dist_to_target: float,
        yaw_err_deg: float,
        feet_contact: List[bool],
        gait_phase: float,
        ncon: int,
        v_eff: float,
        fps: float,
        decision: str,
        clearances: Tuple[float, float, float],
        active_skill: str,
    ) -> None:
        """Her karede veya telemetri adımında HUD arayüzünü günceller."""
        if not dpg.is_dearpygui_running():
            return

        # Yetenek Buton Vurgusu
        for s in ["walk", "prowl", "threat", "righting", "climb", "crouch"]:
            tag = f"btn_skill_{s}"
            if dpg.does_item_exist(tag):
                if s == active_skill:
                    dpg.bind_item_theme(tag, self._get_active_skill_theme())
                else:
                    dpg.bind_item_theme(tag, 0)

        # Hedef Bilgisi
        dpg.set_value("txt_target_info", f"Hedefe Mesafe: {dist_to_target:.2f}m | Açı Hatası: {yaw_err_deg:+.1f}°")

        # LiDAR Kararı & Açıklık
        c_l, c_c, c_r = clearances
        dpg.set_value("txt_lidar_decision", f"Karar: [{decision}]")
        dpg.set_value("txt_lidar_clearance", f"Açıklık: Sol={c_l:.2f}m | Orta={c_c:.2f}m | Sağ={c_r:.2f}m")

        # Ayak Temas Kartları
        for f in range(min(6, len(feet_contact))):
            card_tag = f"card_foot_{f}"
            is_contact = feet_contact[f]
            label = f"{['L1','L2','L3','R1','R2','R3'][f]}: {'ZEMİN' if is_contact else 'HAVA'}"
            if dpg.does_item_exist(card_tag):
                dpg.set_item_label(card_tag, label)
                dpg.bind_item_theme(card_tag, self._get_foot_theme(is_contact))

        # Adım Faz Saati Barı
        dpg.set_value("bar_gait_phase", gait_phase % 1.0)

        # Sayısal Değerler
        dpg.set_value("txt_vx", f"Vx: {base_vel[0]:+.2f} m/s")
        dpg.set_value("txt_z", f"Z: {base_pos[2]:.2f} m")
        dpg.set_value("txt_yaw", f"Yaw: {base_yaw_deg:+.1f}°")
        dpg.set_value("txt_ncon", f"Kontak (ncon): {ncon}")
        dpg.set_value("txt_battery", f"Batarya: {v_eff:.1f}V")
        dpg.set_value("txt_fps", f"FPS: {fps:.0f}")

    def update_fpv_camera(self, rgb_frame: np.ndarray) -> None:
        """MuJoCo Renderer'dan gelen RGB görüntüyü ekrandaki FPV penceresine aktarır."""
        if not dpg.is_dearpygui_running() or rgb_frame is None:
            return

        # RGBA float32 normalizasyonu
        h, w, c = rgb_frame.shape
        if h != self.fpv_height or w != self.fpv_width:
            return

        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[:, :, :3] = rgb_frame.astype(np.float32) / 255.0
        dpg.set_value(self.fpv_texture_tag, rgba.flatten())

    def render_frame(self) -> None:
        """DPG kare çizimi."""
        if self._is_setup and dpg.is_dearpygui_running():
            dpg.render_dearpygui_frame()

    def close(self) -> None:
        if self._is_setup and dpg.is_dearpygui_running():
            dpg.destroy_context()
            self._is_setup = False

    # Yardımcı Renk Temaları
    _theme_active_skill = None
    _theme_contact_true = None
    _theme_contact_false = None

    def _get_active_skill_theme(self):
        if self._theme_active_skill is None:
            with dpg.theme() as t:
                with dpg.theme_component(dpg.mvButton):
                    dpg.add_theme_color(dpg.mvThemeCol_Button, (16, 185, 129, 220)) # Emerald Green
                    dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (52, 211, 153, 255))
            self._theme_active_skill = t
        return self._theme_active_skill

    def _get_foot_theme(self, contact: bool):
        if contact:
            if self._theme_contact_true is None:
                with dpg.theme() as t:
                    with dpg.theme_component(dpg.mvButton):
                        dpg.add_theme_color(dpg.mvThemeCol_Button, (34, 197, 94, 230)) # Bright Green
                        dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 255, 255, 255))
                self._theme_contact_true = t
            return self._theme_contact_true
        else:
            if self._theme_contact_false is None:
                with dpg.theme() as t:
                    with dpg.theme_component(dpg.mvButton):
                        dpg.add_theme_color(dpg.mvThemeCol_Button, (185, 28, 28, 160)) # Dark Red
                        dpg.add_theme_color(dpg.mvThemeCol_Text, (203, 213, 225, 200))
                self._theme_contact_false = t
            return self._theme_contact_false

