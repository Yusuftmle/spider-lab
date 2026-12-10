"""Parametrik CAD konfigurasyonlari ve datasheet-dogrulamali gercek donanim olcu sabitleri."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Tuple


BrainPresetName = Literal["compact", "pi5"]


@dataclass(frozen=True)
class ServoSpec:
    """Feetech STS3215_03a.step + Waveshare ST3215 datasheet uzerinden dogrulanmis milimetrik zarf."""

    body_length_mm: float = 45.4
    body_width_mm: float = 24.8
    body_height_with_horns_mm: float = 39.6
    shaft_offset_from_center_mm: float = 11.25  # +X yonunde mil merkezi
    horn_outer_radius_mm: float = 10.0
    horn_bolt_offset_xy_mm: float = 4.95       # +-4.95 mm -> O14 mm PCD'de 4x M2.5
    horn_screw_hole_d_mm: float = 2.7           # M2.5 serbest gecis
    center_screw_hole_d_mm: float = 3.2         # M3 merkez vida
    horn_face_half_span_mm: float = 18.20       # Top +18.20 / Bottom -18.20 mm (toplam 36.40 mm)
    case_shoulder_half_z_mm: float = 16.0
    fit_clearance_mm: float = 0.25              # 3D baski gecer toleransi
    horn_bracket_gap_mm: float = 36.70          # C-braket ic-ic araligi (36.4 + 0.30 mm)
    mass_g: float = 55.0
    stall_torque_nm: float = 2.94               # 30 kg.cm @ 12V


@dataclass(frozen=True)
class PrintFitSpec:
    """FDM 3D baski DfAM toleranslari, kablo oluklari ve havyasiz hibrit M3 yuvalari."""

    nozzle_mm: float = 0.40
    m3_clearance_d_mm: float = 3.35             # Yatay/dusey serbest M3 gecisi
    m25_clearance_d_mm: float = 2.75            # M2.5 gecisi
    m25_pilot_d_mm: float = 2.15                # Kendinden dis acan M2.5 kule
    m25_insert_bore_d_mm: float = 3.50          # M2.5x4x3.5 pirinc heat-set insert yuvasi
    m3_nut_flat_mm: float = 5.80                # DIN 934 M3 somun (5.50 + 0.30 mm cekme payi)
    m3_nut_depth_mm: float = 2.70               # M3 somun kalinligi (2.4 + 0.3 mm)
    m3_insert_bore_d_mm: float = 4.20           # Opsiyonel M3x5x4 pirinc heat-set insert
    m3_insert_depth_mm: float = 5.50
    passive_horn_pocket_d_mm: float = 20.50     # Passive_Horn_01.step (20.0 mm + 0.5 mm gecer pay)
    passive_horn_pocket_depth_mm: float = 3.30  # 3.1 + 0.2 mm
    dovetail_clear_mm: float = 0.20             # Kirlengic / trapez gecme tek yuzey boslugu
    lid_lip_clear_mm: float = 0.25              # Ust kapak lamba-zivana boslugu
    elephants_foot_chamfer_mm: float = 0.45     # Z=0 temas kenari 45 deg fil ayagi pahi
    cable_groove_w_mm: float = 6.50             # STS3215 3-pin kablo kanali genisligi
    cable_groove_d_mm: float = 5.00             # Kanal derinligi
    servo_rear_plug_clear_mm: float = 9.50      # Servo -X arka 5264 soket + kablo kivrima payi
    plate_max_xy_mm: float = 180.0              # En kucuk evrensel yazici tablasi siniri (180x180)
    recommended_material: str = "Duz PETG (Karbonsuz!) + Ayaklar TPU 95A"


PRINT_FIT = PrintFitSpec()


@dataclass(frozen=True)
class HexapodCadConfig:
    """Deneme-yanilma ve gercek datasheet olculerine gore tek noktadan ayarlanabilir CAD konfigurasyonu."""

    preset: BrainPresetName = "compact"

    # Merkezi beyin & batarya bolmesi ic olculeri (180x128 mm Datasheet-Dogrulamali Mini-Spider)
    bay_length_mm: float = 98.0
    bay_width_mm: float = 54.0
    wing_body_height_mm: float = 40.8           # 0.4 mm nozul katina yakın (2.4*17) STS3215 eslesmesi
    bay_inner_height_mm: float = 48.0           # 26mm LiPo + Yalitım Kizagi + 12mm ESP32/Bus Adapter
    canopy_dome_extra_z_mm: float = 19.0        # Yaw ustunde (+20.5 mm) Waveshare Bus Adapter rafi (90-deg header/lehim)
    wall_mm: float = 2.4                        # Tam 6x 0.4 mm nozul duvari!
    deck_plate_mm: float = 2.4                  # Tam 6x 0.4 mm katman/duvar!
    chamfer_mm: float = 1.6

    # Yaw eksen yerlesimi (Govde merkezi O=(0,0,0), +X on) — Cat-Morph (On +-24, Orta +-90, Arka +-156)
    yaw_front_rear_x_mm: float = 64.0
    yaw_front_rear_y_mm: float = 46.5           # L1<->R1 arka soket araligi = 25.1 mm!
    yaw_mid_y_mm: float = 49.0                  # L2/R2 icinde CH1-L / CH2-R kablo kanallari + bay=54 mm
    wing_outer_y_margin_mm: float = 15.0        # Toplam genislik (49+15)*2 = 128 mm
    chassis_total_length_mm: float = 180.0      # On ToF + arka guc/USB-C penceresi payli 180 mm
    chassis_nose_chamfer_x_mm: float = 12.0

    # Bacak kinematik uzunluklari (mm) — Web Sim orantisinda STS3215 uyumlu boyutlar
    coxa_len_mm: float = 54.0
    femur_len_mm: float = 70.0
    tibia_len_mm: float = 92.0                  # Diz ekseni -> Konik TPU Ayak+Pence tabani

    # Plaka & braket kalinliklari (0.4 mm nozulun tam katlari!)
    coxa_plate_t_mm: float = 3.2                # 8 duvar
    femur_plate_t_mm: float = 3.2               # 8 duvar
    tibia_plate_t_mm: float = 3.2               # 8 duvar
    foot_max_radius_mm: float = 10.5            # Dar konik TPU pabuc + 3 pence (top ayak YOK!)
    foot_tpu_height_mm: float = 21.0

    # Hero / Stance Acilari (Derece) — Cat-Morph (On +-24, Orta +-90, Arka +-156)
    yaw_angles_deg: Tuple[float, float, float] = (66.0, 0.0, -66.0)
    hip_pitch_deg: float = 32.0
    knee_pitch_deg: float = -100.0

    # Gercek Elektronik Datasheet Olculeri (mm) — ESP32-S3-DevKitC-1 N16R8 + Waveshare Adapter (A)
    brain_board_name: str = "ESP32-S3-DevKitC-1 N16R8 + Waveshare Bus Adapter (A)"
    brain_board_size_mm: Tuple[float, float, float] = (70.0, 30.0, 12.0)   # Espressif 62.74x25.4 / YD 63x28 + USB-C
    needs_waveshare_bus_adapter: bool = True
    needs_active_cooler: bool = False

    # Alt Batarya (3S 1500mAh LiPo XT60) ve Alt Kizak (68-76 x 33-35 x 21-29 mm)
    lipo_size_mm: Tuple[float, float, float] = (76.0, 36.0, 25.0)
    skid_rail_thickness_mm: float = 2.4


PRESETS: Dict[BrainPresetName, HexapodCadConfig] = {
    "compact": HexapodCadConfig(
        preset="compact",
        bay_length_mm=98.0,
        bay_width_mm=54.0,
        wing_body_height_mm=40.8,
        bay_inner_height_mm=48.0,
        canopy_dome_extra_z_mm=19.0,
        wall_mm=2.4,
        deck_plate_mm=2.4,
        yaw_front_rear_x_mm=64.0,
        yaw_front_rear_y_mm=46.5,
        yaw_mid_y_mm=49.0,
        wing_outer_y_margin_mm=15.0,
        chassis_total_length_mm=180.0,
        brain_board_name="ESP32-S3-DevKitC-1 N16R8 + Waveshare Bus Servo Adapter (A)",
        brain_board_size_mm=(70.0, 30.0, 12.0),
        lipo_size_mm=(76.0, 36.0, 25.0),
        needs_waveshare_bus_adapter=True,
        needs_active_cooler=False,
    ),
    "pi5": HexapodCadConfig(
        preset="pi5",
        bay_length_mm=158.0,
        bay_width_mm=86.0,
        wing_body_height_mm=40.8,
        bay_inner_height_mm=48.0,
        canopy_dome_extra_z_mm=17.0,
        wall_mm=2.4,
        deck_plate_mm=2.4,
        yaw_front_rear_x_mm=86.0,
        yaw_front_rear_y_mm=61.0,
        yaw_mid_y_mm=66.0,
        wing_outer_y_margin_mm=14.5,
        chassis_total_length_mm=206.0,
        coxa_len_mm=55.0,
        femur_len_mm=82.0,
        tibia_len_mm=100.0,
        hip_pitch_deg=22.0,
        knee_pitch_deg=-84.0,
        lipo_size_mm=(106.0, 36.0, 24.0),
        brain_board_name="Raspberry Pi 5 + Active Cooler + Waveshare Bus Adapter",
        brain_board_size_mm=(85.0, 56.0, 18.0),
        needs_waveshare_bus_adapter=True,
        needs_active_cooler=True,
    ),
}
