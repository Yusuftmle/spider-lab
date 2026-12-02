"""
Kapı 2-4: Unutunca Baskıyı ve Yayını Bloke Eden Fail-Closed CAD Sözleşme Denetleyicisi.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from cad.lib.dfam import PartDfamRecord, PartSpec, inspect_binary_stl, verify_part_dfam
from cad.lib.material_rules import canonicalize_material, validate_part_material, validate_wall_thickness
from packages.core.contract_errors import (
    BlueprintSchemaError,
    BundleSealError,
    DfamContractError,
    MaterialContractError,
    PhysicsGateError,
    PlateOverflowError,
)
from packages.core.validator import compute_file_sha256, load_robot_spec


@dataclass
class CadContractResult:
    passed: bool
    parts_report: Dict[str, Dict[str, Any]]
    plates_report: Dict[str, Dict[str, Any]]
    manual_images: List[str]
    physics_report: Dict[str, Any]


def _extract_image_refs(html_text: str, md_text: str) -> List[str]:
    html_imgs = re.findall(r'<img\b[^>]*\bsrc=["\']([^"\']+)["\']', html_text, flags=re.IGNORECASE)
    md_imgs = re.findall(r'!\[[^\]]*\]\(([^)]+)\)', md_text)
    seen: List[str] = []
    for ref in [*html_imgs, *md_imgs]:
        cleaned = ref.strip()
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return seen


def _check_plate_fit(
    size_x: float,
    size_y: float,
    bed_max_xy_mm: float,
    allow_diagonal: bool,
    plate_name: str,
) -> bool:
    tol = 0.5
    if size_x <= bed_max_xy_mm + tol and size_y <= bed_max_xy_mm + tol:
        return True
    if allow_diagonal:
        # 45 derece çapraz yerleşim sınır kontrolü: (w + h) / sqrt(2) <= bed_max
        diag_proj = (size_x + size_y) / math.sqrt(2.0)
        if diag_proj <= bed_max_xy_mm + tol:
            return True
    raise PlateOverflowError(
        f"{plate_name} ({size_x:.1f} × {size_y:.1f} mm) seçili {bed_max_xy_mm:.0f} × {bed_max_xy_mm:.0f} mm baskı tablasını aşıyor!",
        remediation=(
            f"Parçaları daha küçük tablalara bölün veya print_bed_max_xy_mm değerini en az "
            f"{math.ceil(max(size_x, size_y))} mm yapın."
        ),
        part=plate_name,
    )


class CadContractValidator:
    """8 zorunlu kontrolle CAD + DfAM + Malzeme + Tabla + Fizik + Kitapçık kapılarını yürütür."""

    def validate_release(
        self,
        blueprint: Dict[str, Any],
        release_dir: str | Path,
        part_specs: List[PartSpec],
        *,
        dfam_records: Optional[Dict[str, PartDfamRecord]] = None,
        require_xml_hash_match: bool = True,
    ) -> CadContractResult:
        rel = Path(release_dir)
        cad_dir = rel / "cad"
        phys_dir = rel / "physics"
        manual_dir = rel / "manual"

        manifest_path = cad_dir / "manifest.json"
        if not manifest_path.exists():
            raise DfamContractError(
                f"CAD manifest.json eksik: {manifest_path}",
                remediation="CAD üretim adımını çalıştırıp manifest.json dosyasını üretin.",
                part=str(manifest_path),
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        cad_cfg = blueprint["cad"]
        dfam_req = blueprint["dfam_requirements"]
        mats = cad_cfg["material_assignments"]
        bed_max_xy = float(cad_cfg["print_bed_max_xy_mm"])
        allow_diag = bool(cad_cfg.get("allow_diagonal_plate_warning", False))

        # 3. Duvar kalınlığı nozul katı kontrolü
        validate_wall_thickness(float(cad_cfg["wall_mm"]), float(cad_cfg["nozzle_mm"]), part="cad.wall_mm")

        # DfAM kayıtlarını yükle (parametre veya manifest)
        records_map: Dict[str, PartDfamRecord] = {}
        if dfam_records is not None:
            records_map = dict(dfam_records)
        elif isinstance(manifest.get("dfam_records"), dict):
            for k, v in manifest["dfam_records"].items():
                records_map[k] = PartDfamRecord(**v)

        # 1, 2, 3, 6: Parça tamlığı, STL watertight, Z=0, malzeme ve DfAM cep kontrolleri
        parts_report: Dict[str, Dict[str, Any]] = {}
        manifest_parts = manifest.get("parts", {})
        print_parts_dir = cad_dir / "print_parts"

        for spec in part_specs:
            if spec.is_test_coupon and not dfam_req.get("require_calibration_coupon", True):
                continue

            if spec.name not in manifest_parts:
                raise DfamContractError(
                    f"Zorunlu parça manifest.json içinde eksik: '{spec.name}'",
                    remediation="Tüm arketip parçalarını (00_TEST_COUPON dahil) print_parts/ altına üretin.",
                    part=spec.name,
                )

            stl_path = print_parts_dir / f"{spec.name}.stl"
            metrics = inspect_binary_stl(stl_path)
            if not metrics.watertight:
                raise DfamContractError(
                    f"{spec.name}.stl su geçirmez (watertight) değil! (açık kenar={metrics.open_edge_count})",
                    remediation="Boolean kesim sonrası non-manifold kenarları onarın ve yeniden STL alın.",
                    part=spec.name,
                )
            if abs(metrics.min_z_mm) > 0.05:
                raise DfamContractError(
                    f"{spec.name}.stl baskı zeminine (Z=0) oturmuyor: min_z={metrics.min_z_mm:.3f} mm",
                    remediation="Parçayı orient_for_print_bed() ile Z_min=0.0 düzlemine yatırın.",
                    part=spec.name,
                )

            # Malzeme seçimi ve doğrulaması
            if spec.flexible_required:
                raw_mat = mats["flexible"]
            elif spec.rf_shield_sensitive:
                raw_mat = mats["rf_lid"]
            elif spec.is_test_coupon:
                raw_mat = mats.get("test_coupon", mats["structural"])
            else:
                raw_mat = mats["structural"]

            canon_mat = validate_part_material(
                spec.name,
                raw_mat,
                load_bearing=spec.load_bearing,
                rf_shield_sensitive=spec.rf_shield_sensitive,
                flexible_required=spec.flexible_required,
                is_test_coupon=spec.is_test_coupon,
            )

            # DfAM cep/kanal doğrulaması
            rec = records_map.get(spec.name)
            verify_part_dfam(spec, rec, dfam_req)
            assert rec is not None

            declared_qty = int(manifest_parts[spec.name].get("qty", -1))
            if declared_qty != spec.qty:
                raise DfamContractError(
                    f"{spec.name}: manifest.json adet sayısı ({declared_qty}) arketip sözleşmesiyle ({spec.qty}) uyuşmuyor!",
                    remediation=f"manifest.json içinde {spec.name} qty değerini {spec.qty} olacak şekilde yeniden build edin.",
                    part=spec.name,
                )

            parts_report[spec.name] = {
                "qty": spec.qty,
                "stl_path": f"cad/print_parts/{spec.name}.stl",
                "stl_sha256": compute_file_sha256(stl_path),
                "watertight": True,
                "min_z_mm": metrics.min_z_mm,
                "declared_material": canon_mat,
                "nut_pockets_verified": rec.m3_nut_pockets_verified,
                "nut_pockets_required": spec.required_m3_nut_pockets if dfam_req.get("require_m3_nut_pockets", True) else 0,
                "passive_horn_verified": rec.passive_horn_pockets_verified >= spec.required_passive_horn_pockets,
                "passive_horn_required": spec.required_passive_horn_pockets > 0 and dfam_req.get("require_passive_horns", True),
                "wire_channels_verified": rec.wire_channels_verified >= spec.required_wire_channels,
                "wire_channels_required": spec.required_wire_channels > 0 and dfam_req.get("require_wire_channels", True),
            }

        # 4. Baskı Tablaları (180x180 mm vb.) sığma, malzeme uyumu & parça tamlığı kontrolü
        plates_dir = cad_dir / "print_plates"
        manifest_plates = manifest.get("plates", {})
        if not manifest_plates:
            raise PlateOverflowError(
                "Hiçbir baskı tablası (print_plates) manifest içinde tanımlanmamış!",
                remediation="Parçaları print_plates/ tablalarına yerleştirin.",
                part="print_plates",
            )

        spec_by_name = {s.name: s for s in part_specs}
        produced_counts: Dict[str, int] = {}
        plates_report: Dict[str, Dict[str, Any]] = {}
        for pl_name, pl_meta in manifest_plates.items():
            pl_stl = plates_dir / f"{pl_name}.stl"
            pl_metrics = inspect_binary_stl(pl_stl)
            if not pl_metrics.watertight:
                raise DfamContractError(
                    f"Tabla {pl_name}.stl watertight değil (açık kenar={pl_metrics.open_edge_count})!",
                    remediation="Tabladaki birleşen parçalardan bozuk olanı düzeltin.",
                    part=pl_name,
                )
            if abs(pl_metrics.min_z_mm) > 0.05:
                raise DfamContractError(
                    f"Tabla {pl_name}.stl Z=0 zeminine oturmuyor (min_z={pl_metrics.min_z_mm:.3f})!",
                    remediation="Tablayı Z_min=0.0 olacak şekilde yerleştirin.",
                    part=pl_name,
                )
            sx, sy, sz = pl_metrics.size_mm
            fit_ok = _check_plate_fit(sx, sy, bed_max_xy, allow_diag, pl_name)

            pl_parts = list(pl_meta.get("parts", []))
            if not pl_parts:
                raise DfamContractError(
                    f"Tabla {pl_name} hiçbir parça içermiyor!",
                    remediation="Her baskı tablası en az bir parça listelemelidir.",
                    part=pl_name,
                )
            pl_repeats = int(pl_meta.get("print_repeats", 1))
            if pl_repeats < 1:
                raise DfamContractError(
                    f"Tabla {pl_name} print_repeats >= 1 olmalıdır (gelen={pl_repeats})!",
                    part=pl_name,
                )
            pl_mat_raw = str(pl_meta.get("material", mats["structural"]))
            pl_mat_canon = canonicalize_material(pl_mat_raw)

            for raw_item in pl_parts:
                base_part = str(raw_item).split("#", 1)[0]
                produced_counts[base_part] = produced_counts.get(base_part, 0) + pl_repeats
                pspec = spec_by_name.get(base_part)
                if pspec is not None:
                    # Tablaya atanan malzeme, tabladaki her bir parçanın malzeme kurallarını sağlamalıdır
                    # (ör. RF kapak 04_CH_TOP_LID asla PETG-CF tablada olamaz, TPU ayak PETG tablada olamaz!)
                    validate_part_material(
                        f"{pl_name}:{base_part}",
                        pl_mat_raw,
                        load_bearing=pspec.load_bearing,
                        rf_shield_sensitive=pspec.rf_shield_sensitive,
                        flexible_required=pspec.flexible_required,
                        is_test_coupon=pspec.is_test_coupon,
                    )
                    if pspec.flexible_required and pl_mat_canon != canonicalize_material(mats["flexible"]):
                        raise MaterialContractError(
                            f"{pl_name} tablosundaki '{base_part}' esnek malzeme ({mats['flexible']}) yerine '{pl_mat_raw}' ile işaretlenmiş!",
                            remediation="Esnek parçaları yalnızca `flexible` malzeme tablasına yerleştirin.",
                            part=pl_name,
                        )
                    if pspec.rf_shield_sensitive and pl_mat_canon != canonicalize_material(mats["rf_lid"]):
                        raise MaterialContractError(
                            f"{pl_name} tablosundaki RF kapak '{base_part}' ({mats['rf_lid']}) yerine '{pl_mat_raw}' tablasına konmuş!",
                            remediation="structural != rf_lid ise 04_CH_TOP_LID parçasını ayrı rf_lid tablasına ayırın.",
                            part=pl_name,
                        )
                    if pspec.is_test_coupon:
                        exp_coupon = canonicalize_material(mats.get("test_coupon", mats["structural"]))
                        if pl_mat_canon != exp_coupon:
                            raise MaterialContractError(
                                f"{pl_name} tablosundaki test kuponu '{base_part}' beklenen '{exp_coupon}' yerine '{pl_mat_raw}' ile işaretlenmiş!",
                                remediation="Test kuponunu `test_coupon` malzemesine uygun tablaya yerleştirin.",
                                part=pl_name,
                            )
                    elif (not pspec.flexible_required) and (not pspec.rf_shield_sensitive) and pl_mat_canon != canonicalize_material(mats["structural"]):
                        raise MaterialContractError(
                            f"{pl_name} tablosundaki yapısal '{base_part}' ({mats['structural']}) yerine '{pl_mat_raw}' ile işaretlenmiş!",
                            remediation="structural != rf_lid ise 04_CH_TOP_LID parçasını ayrı rf_lid tablasına ayırıp yapısal parçaları structural malzemeyle üretin.",
                            part=pl_name,
                        )

            plates_report[pl_name] = {
                "print_repeats": pl_repeats,
                "stl_path": f"cad/print_plates/{pl_name}.stl",
                "stl_sha256": compute_file_sha256(pl_stl),
                "bbox_mm": [round(sx, 2), round(sy, 2), round(sz, 2)],
                "fit_on_bed": fit_ok,
                "bed_max_xy_mm": bed_max_xy,
                "material": pl_mat_raw,
                "parts": pl_parts,
            }

        for spec in part_specs:
            if spec.is_test_coupon:
                if dfam_req.get("require_calibration_coupon", True) and produced_counts.get(spec.name, 0) < 1:
                    raise DfamContractError(
                        f"Kalibrasyon test kuponu '{spec.name}' hiçbir baskı tablasında (print_plates) yer almıyor!",
                        remediation="00_TEST_COUPON parçasını Plate_00_Test_Kuponu içine ekleyin.",
                        part=spec.name,
                    )
                continue
            if spec.qty > 0 and produced_counts.get(spec.name, 0) < spec.qty:
                raise DfamContractError(
                    f"Parça '{spec.name}' baskı tablalarında eksik! (gereken={spec.qty}×, tablalarda={produced_counts.get(spec.name, 0)}×)",
                    remediation=f"Eksik '{spec.name}' parçasını print_plates/ tablalarına ekleyip yeniden build edin.",
                    part=spec.name,
                )

        # 5. BRep iç açıklıklar ve kablo koridorları (zorunlu anahtarlar!)
        checks = manifest.get("checks", {})
        min_elec_gap = float(dfam_req.get("min_electronics_gap_mm", 1.5))
        min_corridor = float(dfam_req.get("min_wiring_corridor_mm", 20.0))

        required_check_keys = [
            "electronics_pairwise_min_gap_mm",
            "brain_to_lid_clearance_mm",
            "lipo_to_brain_tray_mm",
        ]
        if blueprint.get("archetype") == "hexapod":
            required_check_keys.extend(["yaw_L1_R1_wiring_corridor_mm", "yaw_L3_R3_wiring_corridor_mm"])
        for req_k in required_check_keys:
            if req_k not in checks:
                raise DfamContractError(
                    f"Zorunlu BRep boşluk ölçümü manifest.checks içinde eksik: '{req_k}'!",
                    remediation="CAD inşa adımında gerçek BRep distance_to kontrollerini hesaplayıp manifest.checks içine yazın.",
                    part="cad/manifest.json",
                )

        gap = float(checks["electronics_pairwise_min_gap_mm"])
        if gap < min_elec_gap:
            raise DfamContractError(
                f"Elektronik kartlar arası minimum boşluk ({gap:.2f} mm) < {min_elec_gap:.2f} mm!",
                remediation="03_BRAIN_SLED üzerindeki kart konumlarını açın.",
                part="03_BRAIN_SLED",
            )
        if float(checks["lipo_to_brain_tray_mm"]) < 0.8:
            raise DfamContractError(
                f"LiPo pil ile yalıtım kızağı (03_BRAIN_SLED) arası boşluk ({checks['lipo_to_brain_tray_mm']} mm) < 0.8 mm!",
                remediation="Pil ve kızak arası Z payını artırın.",
                part="03_BRAIN_SLED",
            )
        for corr_key in ("yaw_L1_R1_wiring_corridor_mm", "yaw_L3_R3_wiring_corridor_mm"):
            if corr_key in checks and float(checks[corr_key]) < min_corridor:
                raise DfamContractError(
                    f"Servo kablo koridoru {corr_key}={checks[corr_key]} mm < {min_corridor:.1f} mm!",
                    remediation="Karşılıklı Yaw servolar arası mesafeyi açın (min 20-25 mm).",
                    part="01_CH_LOWER",
                )
        if float(checks["brain_to_lid_clearance_mm"]) < 1.5:
            raise DfamContractError(
                f"Üst elektronik ile kapak arası boşluk ({checks['brain_to_lid_clearance_mm']} mm) < 1.5 mm!",
                remediation="chassis_mm.height veya canopy_extra_z değerini artırın.",
                part="04_CH_TOP_LID",
            )

        # 6. robot.yaml <-> blueprint.yaml senkron kontrolü
        robot_yaml_path = phys_dir / "robot.yaml"
        if not robot_yaml_path.exists():
            raise PhysicsGateError(
                f"physics/robot.yaml bulunamadı: {robot_yaml_path}",
                remediation="CAD/fizik üretim adımını yeniden çalıştırın.",
                part=str(robot_yaml_path),
            )
        robot_spec = load_robot_spec(robot_yaml_path)
        expected_dof = sum(int(s["count"]) for s in blueprint["hardware"]["servos"])
        if robot_spec.name != blueprint["id"]:
            raise BlueprintSchemaError(
                f"physics/robot.yaml name ('{robot_spec.name}') != blueprint.id ('{blueprint['id']}')!",
                remediation="robot.yaml dosyasını güncel blueprint ile yeniden üretin.",
                part=str(robot_yaml_path),
            )
        if robot_spec.num_dof != expected_dof:
            raise BlueprintSchemaError(
                f"physics/robot.yaml eklem sayısı ({robot_spec.num_dof}) != blueprint servo adedi ({expected_dof})!",
                remediation="robot.yaml ve blueprint.hardware.servos sayısını eşitleyin.",
                part=str(robot_yaml_path),
            )
        bp_pose = [float(x) for x in blueprint["rl_contract"]["default_pose"]]
        if len(robot_spec.default_pose) != len(bp_pose) or any(
            abs(a - b) > 1e-4 for a, b in zip(robot_spec.default_pose, bp_pose)
        ):
            raise BlueprintSchemaError(
                "physics/robot.yaml default_pose değerleri blueprint.rl_contract.default_pose ile uyuşmuyor!",
                remediation="Paketi yeniden build ederek robot.yaml ve blueprint.yaml'ı senkronlayın.",
                part=str(robot_yaml_path),
            )
        bp_hz = float(blueprint["rl_contract"]["control_hz"])
        if abs(robot_spec.control.policy_hz - bp_hz) > 1e-2:
            raise BlueprintSchemaError(
                f"physics/robot.yaml kontrol frekansı ({robot_spec.control.policy_hz} Hz) != blueprint ({bp_hz} Hz)!",
                remediation="control.physics_dt ve decimation değerlerini blueprint control_hz ile eşitleyin.",
                part=str(robot_yaml_path),
            )

        # 7. 4 Aşamalı MuJoCo + BAM Fizik Doğrulaması
        phys_report_path = phys_dir / "PHYSICS_REPORT.json"
        model_xml_path = phys_dir / "model.xml"
        if not phys_report_path.exists():
            raise PhysicsGateError(
                f"PHYSICS_REPORT.json bulunamadı: {phys_report_path}",
                remediation="MuJoCo + BAM 4 aşamalı fizik doğrulamasını çalıştırın.",
                part=str(phys_report_path),
            )
        if not model_xml_path.exists():
            raise PhysicsGateError(
                f"physics/model.xml bulunamadı: {model_xml_path}",
                remediation="1:1 CAD MJCF üreticisini çalıştırın.",
                part=str(model_xml_path),
            )

        phys = json.loads(phys_report_path.read_text(encoding="utf-8"))
        if phys.get("all_passed") is not True:
            raise PhysicsGateError(
                "PHYSICS_REPORT.json başarısız (all_passed != true) — baskı ve kontrol mührü reddedildi!",
                remediation="Başarısız fizik testini (denge, tork, düşüş veya çarpışma) inceleyip CAD/PD ayarlarını düzeltin.",
                part=str(phys_report_path),
            )

        actual_xml_sha = compute_file_sha256(model_xml_path)
        reported_xml_sha = phys.get("model_xml_sha256")
        if require_xml_hash_match:
            if not reported_xml_sha or reported_xml_sha != actual_xml_sha:
                raise PhysicsGateError(
                    f"PHYSICS_REPORT.json bayat! Rapor farklı bir model.xml ({reported_xml_sha}) için üretilmiş; güncel={actual_xml_sha}",
                    remediation="Güncel model.xml için fizik doğrulamasını yeniden çalıştırın.",
                    part=str(phys_report_path),
                )

        pg = blueprint["physics_gates"]
        tilt_limit = float(pg.get("max_static_tilt_deg", pg.get("min_static_tilt_deg", 2.5)))
        torque_limit = float(pg["torque_limit_nm"])
        req_poses = int(pg["self_collision_poses"])
        step_h_mm = float(pg.get("step_height_mm", 0.0))

        t1 = phys.get("test_1_static_balance", {})
        t2 = phys.get("test_2_sts3215_torque_and_step", {})
        t3 = phys.get("test_3_friction_drop_and_push", {})
        t4 = phys.get("test_4_dynamic_self_collision", {})
        if not t1.get("passed") or float(t1.get("max_tilt_deg", 999.0)) > tilt_limit:
            raise PhysicsGateError(
                f"Statik denge eğim limiti aşıldı: {t1.get('max_tilt_deg')}° > {tilt_limit}°",
                remediation="Varsayılan duruş (default_pose) veya gövde ağırlık merkezini düzeltin.",
                part="test_1_static_balance",
            )
        if not t2.get("passed") or float(t2.get("peak_torque_nm", 999.0)) > torque_limit + 0.02:
            raise PhysicsGateError(
                f"Tepe motor torku ({t2.get('peak_torque_nm')} Nm) sınırı ({torque_limit} Nm) aştı!",
                remediation="Bacak uzunluklarını kısaltın, kütleyi azaltın veya daha güçlü servo seçin.",
                part="test_2_sts3215_torque_and_step",
            )
        if step_h_mm > 0.0:
            min_climb_m = (step_h_mm / 1000.0) * 0.45
            actual_climb = float(t2.get("climb_22mm_step_z_gain_m", 0.0))
            if actual_climb < min_climb_m:
                raise PhysicsGateError(
                    f"Basamak tırmanma ({step_h_mm:.1f} mm) Z kazanımı yetersiz: {actual_climb:.4f} m < {min_climb_m:.4f} m!",
                    remediation="Bacak salınım yüksekliğini veya adım tırmanma fiziğini düzeltip verify_physics çalıştırın.",
                    part="test_2_sts3215_torque_and_step",
                )
        if not t3.get("passed"):
            raise PhysicsGateError(
                "Düşüş & yanal darbe testi (test_3_friction_drop_and_push) başarısız!",
                remediation="Ayak sürtünmesi, PD sönümleme veya ağırlık merkezini iyileştirin.",
                part="test_3_friction_drop_and_push",
            )
        if not t4.get("passed") or len(t4.get("self_collision_pairs", ["x"])) > 0:
            raise PhysicsGateError(
                f"Dinamik kendi kendine çarpışma (self-collision) saptandı: {t4.get('self_collision_pairs')}",
                remediation="Eklem limitlerini veya link/coxa açıklıklarını artırın.",
                part="test_4_dynamic_self_collision",
            )
        if int(t4.get("swept_poses", 0)) < req_poses:
            raise PhysicsGateError(
                f"Self-collision poz taraması yetersiz: {t4.get('swept_poses')} < {req_poses}",
                remediation=f"En az {req_poses} eklem pozunda çarpışma taraması yapın.",
                part="test_4_dynamic_self_collision",
            )

        # 8. Kurulum Kitapçığı, BOM.csv ve Kırık Görsel Linki Kontrolü
        html_path = manual_dir / "KURULUM_KITAPCIGI.html"
        md_path = manual_dir / "KURULUM_KITAPCIGI.md"
        bom_path = manual_dir / "BOM.csv"
        for req_doc, label in [
            (html_path, "KURULUM_KITAPCIGI.html"),
            (md_path, "KURULUM_KITAPCIGI.md"),
            (bom_path, "BOM.csv"),
        ]:
            if not req_doc.exists() or req_doc.stat().st_size == 0:
                raise BundleSealError(
                    f"Zorunlu kurulum dokümanı eksik veya boş: {label}",
                    remediation="manual_generator ile kitapçık ve BOM.csv dosyalarını üretin.",
                    part=str(req_doc),
                )
        bom_lines = [ln for ln in bom_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(bom_lines) < 4:
            raise BundleSealError(
                f"BOM.csv eksik satır içeriyor (satır={len(bom_lines)} < 4)!",
                remediation="generate_bom_csv() ile eksiksiz malzeme listesi üretin.",
                part=str(bom_path),
            )

        html_text = html_path.read_text(encoding="utf-8")
        md_text = md_path.read_text(encoding="utf-8")
        img_refs = _extract_image_refs(html_text, md_text)
        if not img_refs:
            raise BundleSealError(
                "Kurulum kitapçığında hiç görsel bağlantısı bulunamadı (görselsiz kitapçık mühürlenemez)!",
                remediation="render_manual_plates() ile teknik görselleri üretip kitapçığa bağlayın.",
                part=str(html_path),
            )

        verified_images: List[str] = []
        manual_root_resolved = manual_dir.resolve()
        for ref in img_refs:
            img_file = (manual_dir / ref).resolve()
            try:
                img_file.relative_to(manual_root_resolved)
            except ValueError as exc:
                raise BundleSealError(
                    f"Kitapçık görsel yolu manual/ dışına çıkıyor: '{ref}'",
                    remediation="Tüm görselleri manual/manual_images/ altında göreceli referanslayın.",
                    part=ref,
                ) from exc
            if not img_file.exists() or img_file.stat().st_size == 0:
                raise BundleSealError(
                    f"Kitapçıkta referans edilen görsel diskte eksik veya boş: '{ref}'",
                    remediation="Kırık görsel bağlantısını düzeltin veya görseli yeniden oluşturun.",
                    part=ref,
                )
            verified_images.append(f"manual/{ref}")

        return CadContractResult(
            passed=True,
            parts_report=parts_report,
            plates_report=plates_report,
            manual_images=verified_images,
            physics_report=phys,
        )
