"""
Doğrulama ve Checksum Yardımcıları (Validator)
Contract-first mimarinin hash kontrolü ve schema doğrulamalarını yürütür.
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

from .types import RobotSpec, JointSpec, ControlSpec, PolicyManifest, PolicyArtifact, ObsTermSpec, ActionSpec
from .contract_errors import BlueprintSchemaError, BundleSealError, PhysicsGateError


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCHEMAS_DIR = REPO_ROOT / "spec" / "schemas"


def compute_file_sha256(filepath: str | Path) -> str:
    """Dosya içeriğinin SHA256 özetini döner."""
    path = Path(filepath)
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return f"sha256:{hasher.hexdigest()}"


def compute_bytes_sha256(data: bytes) -> str:
    """Byte verisinin SHA256 özetini döner."""
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def compute_dict_sha256(data: Dict[str, Any]) -> str:
    """Deterministik JSON serialization ile dict verisinin SHA256 özetini döner."""
    serialized = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return compute_bytes_sha256(serialized)


def load_robot_spec(filepath: str | Path) -> RobotSpec:
    """robot.yaml dosyasını okur, doğrular ve RobotSpec nesnesi döner."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Robot spec file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    # Temel alan kontrolleri
    required_fields = ["name", "schema_version", "units", "frame", "joints", "default_pose", "feet", "control"]
    for req in required_fields:
        if req not in data:
            raise ValueError(f"Missing required field in robot spec: '{req}'")

    joints = [
        JointSpec(
            name=j["name"],
            limit=(float(j["limit"][0]), float(j["limit"][1])),
            kp=float(j["kp"]),
            kd=float(j["kd"]),
            effort_max=float(j["effort_max"]),
            bus=j.get("bus"),
            actuator_model=j.get("actuator_model"),
            servo_id=int(j["servo_id"]) if j.get("servo_id") is not None else None,
            zero_tick=int(j["zero_tick"]) if j.get("zero_tick") is not None else None,
            direction=int(j["direction"]) if j.get("direction") is not None else 1,
        )
        for j in data["joints"]
    ]

    control = ControlSpec(
        physics_dt=float(data["control"]["physics_dt"]),
        decimation=int(data["control"]["decimation"]),
    )

    return RobotSpec(
        name=data["name"],
        schema_version=int(data["schema_version"]),
        units=data["units"],
        frame=data["frame"],
        joints=joints,
        default_pose=[float(v) for v in data["default_pose"]],
        feet=data["feet"],
        control=control,
    )


def validate_robot_spec(filepath: str | Path, schema_path: Optional[str | Path] = None) -> bool:
    """robot.yaml dosyasını JSON schema'ya veya sözleşmeye göre doğrular."""
    path = Path(filepath)
    spec = load_robot_spec(path)
    if len(spec.default_pose) != spec.num_dof:
        raise ValueError(
            f"default_pose dimension ({len(spec.default_pose)}) does not match num_dof ({spec.num_dof})"
        )

    if schema_path is not None:
        s_path = Path(schema_path)
        if s_path.exists():
            import jsonschema
            schema = json.loads(s_path.read_text(encoding="utf-8"))
            yaml_data = yaml.safe_load(path.read_text(encoding="utf-8"))
            jsonschema.validate(instance=yaml_data, schema=schema)

    return True


def validate_policy_artifact(
    artifact_dict: Dict[str, Any],
    expected_robot_hash: Optional[str] = None,
    schema_path: Optional[str | Path] = None,
) -> bool:
    """Politika artifact manifest ve weights bütünlüğünü doğrular."""
    if "manifest" not in artifact_dict or "weights" not in artifact_dict:
        raise ValueError("Artifact must contain both 'manifest' and 'weights' keys.")

    if schema_path is not None:
        s_path = Path(schema_path)
        if s_path.exists():
            import jsonschema
            schema = json.loads(s_path.read_text(encoding="utf-8"))
            jsonschema.validate(instance=artifact_dict, schema=schema)

    manifest = artifact_dict["manifest"]
    required_manifest_fields = [
        "schema_version",
        "robot",
        "robot_hash",
        "obs_spec",
        "action_spec",
        "normalizer",
        "control",
        "network",
        "weights_sha256",
    ]
    for field in required_manifest_fields:
        if field not in manifest:
            raise ValueError(f"Manifest missing required field: '{field}'")

    if expected_robot_hash and manifest["robot_hash"] != expected_robot_hash:
        raise ValueError(
            f"Robot hash mismatch! Artifact: {manifest['robot_hash']} vs Expected: {expected_robot_hash}"
        )

    # Ağırlık hash kontrolü
    calculated_weights_hash = compute_dict_sha256(artifact_dict["weights"])
    if manifest["weights_sha256"] != calculated_weights_hash:
        raise ValueError(
            f"Weights hash mismatch! Manifest: {manifest['weights_sha256']} vs Computed: {calculated_weights_hash}"
        )

    return True


def load_blueprint(filepath: str | Path) -> Dict[str, Any]:
    """blueprint.yaml dosyasını okur; yoksa veya bozuksa BlueprintSchemaError fırlatır."""
    path = Path(filepath)
    if not path.exists():
        raise BlueprintSchemaError(
            f"Blueprint dosyası bulunamadı: {path}",
            remediation="Önce `python -m apps.robot_cli scaffold --name <robot> --archetype <hexapod|quadruped>` ile blueprint.yaml oluşturun.",
            part=str(path),
        )
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BlueprintSchemaError(
            f"Blueprint YAML okunamadı: {exc}",
            remediation="YAML sözdizimini düzeltin.",
            part=str(path),
        ) from exc
    if not isinstance(data, dict):
        raise BlueprintSchemaError(
            "Blueprint kök yapısı YAML mapping (dict) olmalıdır.",
            remediation="spec/schemas/robot_blueprint.schema.json şemasına uygun bir YAML yazın.",
            part=str(path),
        )
    return data


def validate_blueprint(
    blueprint_or_path: str | Path | Dict[str, Any],
    schema_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Kapı 1: Blueprint şema, donanım kataloğu, filament kuralları ve nozul katı duvar kontrolü.
    Eksik/yanlış bir yapı varsa sessiz geçmez, açıklayıcı sözleşme hatası fırlatır.
    """
    import jsonschema
    from cad.lib.hardware_catalog import validate_blueprint_hardware
    from cad.lib.material_rules import validate_blueprint_materials, validate_wall_thickness

    if isinstance(blueprint_or_path, dict):
        data = blueprint_or_path
        src_label = str(data.get("id", "<dict>"))
    else:
        src_label = str(blueprint_or_path)
        data = load_blueprint(blueprint_or_path)

    s_path = Path(schema_path) if schema_path else (SCHEMAS_DIR / "robot_blueprint.schema.json")
    if not s_path.exists():
        raise BlueprintSchemaError(
            f"Blueprint şeması eksik: {s_path}",
            remediation="spec/schemas/robot_blueprint.schema.json dosyasının mevcut olduğundan emin olun.",
        )

    schema = json.loads(s_path.read_text(encoding="utf-8"))
    try:
        jsonschema.validate(instance=data, schema=schema)
    except jsonschema.ValidationError as exc:
        loc = ".".join(str(p) for p in exc.absolute_path) or "<root>"
        raise BlueprintSchemaError(
            f"Blueprint şema ihlali ({loc}): {exc.message}",
            remediation="Unutulan veya fazla yazılan alanı `spec/schemas/robot_blueprint.schema.json` sözleşmesine göre düzeltin.",
            part=src_label,
        ) from exc

    # Donanım kataloğu ve uyum kontrolü
    validate_blueprint_hardware(data)

    # Filament ve duvar kalınlığı kontrolü
    cad_cfg = data["cad"]
    wall_mm = float(cad_cfg["wall_mm"])
    validate_wall_thickness(wall_mm, float(cad_cfg["nozzle_mm"]), part=f"{src_label}.cad.wall_mm")
    validate_blueprint_materials(data)

    # Gövde iç hacminin seçilen batarya + kontrolcü + yalıtım kızağını fiziksel olarak sığdırdığını doğrula
    from cad.lib.hardware_catalog import get_battery_spec, get_controller_spec

    ctrl = get_controller_spec(data["hardware"]["controller"])
    batt = get_battery_spec(data["hardware"]["battery"])
    ch = cad_cfg["chassis_mm"]
    margin_xy = 14.0 if data.get("archetype") == "quadruped" else 16.0
    bay_l = float(ch.get("bay_length", float(ch["length"]) - margin_xy))
    bay_w = float(ch.get("bay_width", float(ch["width"]) - margin_xy))
    req_l = max(batt.cell_size_mm[0], ctrl.size_mm[0])
    req_w = max(batt.cell_size_mm[1], ctrl.size_mm[1])
    if bay_l < req_l or bay_w < req_w:
        raise BlueprintSchemaError(
            f"Şasi iç haznesi ({bay_l:.1f}×{bay_w:.1f} mm) seçilen pil/kontrolcüyü ({req_l:.1f}×{req_w:.1f} mm) sığdırmıyor!",
            remediation="cad.chassis_mm.length/width veya bay_length/bay_width ölçülerini büyütün.",
            part=f"{src_label}.cad.chassis_mm",
        )
    ctrl_h = (1.8 + ctrl.cooler_size_mm[2]) if ctrl.needs_active_cooler else ctrl.size_mm[2]
    eff_inner_h = float(ch["height"]) - 2.0 * wall_mm + float(ch.get("canopy_extra_z", 0.0))
    req_stack_h = batt.cell_size_mm[2] + 1.5 + 2.4 + ctrl_h + 1.5
    if eff_inner_h < req_stack_h:
        raise BlueprintSchemaError(
            f"Şasi iç yüksekliği ({eff_inner_h:.1f} mm) pil+kızak+kontrolcü+kapak payı ({req_stack_h:.1f} mm) için yetersiz!",
            remediation=f"cad.chassis_mm.height veya canopy_extra_z toplamını en az {req_stack_h + 2.0 * wall_mm:.1f} mm yapın.",
            part=f"{src_label}.cad.chassis_mm.height",
        )

    # RL default_pose uzunluğu ile toplam servo sayısını eşle ve sonlu değer kontrolü yap
    import math

    total_servos = sum(int(s["count"]) for s in data["hardware"]["servos"])
    default_pose = data["rl_contract"]["default_pose"]
    if len(default_pose) != total_servos:
        raise BlueprintSchemaError(
            f"rl_contract.default_pose uzunluğu ({len(default_pose)}) toplam servo sayısı ({total_servos}) ile eşleşmiyor!",
            remediation=f"default_pose dizisini tam {total_servos} elemanlı olacak şekilde güncelleyin.",
            part=src_label,
        )
    if any(not math.isfinite(float(v)) for v in default_pose):
        raise BlueprintSchemaError(
            "rl_contract.default_pose içinde NaN veya Inf değer var!",
            remediation="Tüm varsayılan eklem açılarını sonlu radyan değerleri yapın.",
            part=src_label,
        )

    # Fizik tork limitinin servo stall torkunu aşmadığını doğrula (uyarı değil sert kural!)
    min_servo_torque = min(float(s["min_torque_nm"]) for s in data["hardware"]["servos"])
    if float(data["physics_gates"]["torque_limit_nm"]) > min_servo_torque + 0.05:
        raise BlueprintSchemaError(
            f"physics_gates.torque_limit_nm ({data['physics_gates']['torque_limit_nm']} Nm) seçilen servonun torkundan ({min_servo_torque} Nm) büyük!",
            remediation=f"torque_limit_nm <= {min_servo_torque} Nm olarak ayarlayın veya daha güçlü servo seçin.",
            part=src_label,
        )

    return data


def compute_bundle_seal_hash(seal_payload: Dict[str, Any]) -> str:
    """bundle.seal.json içeriğinin (bundle_sha256 hariç) deterministik SHA-256 özeti."""
    stripped = {k: v for k, v in seal_payload.items() if k != "bundle_sha256"}
    return compute_dict_sha256(stripped)


def validate_bundle_seal(
    release_dir: str | Path,
    *,
    blueprint_path: Optional[str | Path] = None,
    schema_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    bundle.seal.json dosyasını ve mühürlediği tüm dosyaların SHA-256 + robot_hash + fizik bütünlüğünü doğrular.
    """
    import jsonschema

    rel = Path(release_dir)
    seal_path = rel / "bundle.seal.json"
    if not seal_path.exists():
        raise BundleSealError(
            f"Mühür dosyası (bundle.seal.json) eksik: {seal_path}",
            remediation="Önce `python -m apps.robot_cli build --robot <robot>` çalıştırarak paketi mühürleyin.",
            part=str(rel),
        )

    try:
        seal = json.loads(seal_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BundleSealError(
            f"bundle.seal.json JSON olarak okunamadı: {exc}",
            remediation="Bozuk mühür dosyasını yeniden build ederek üretin.",
            part=str(seal_path),
        ) from exc

    s_path = Path(schema_path) if schema_path else (SCHEMAS_DIR / "cad_release_bundle.schema.json")
    if s_path.exists():
        schema = json.loads(s_path.read_text(encoding="utf-8"))
        try:
            jsonschema.validate(instance=seal, schema=schema)
        except jsonschema.ValidationError as exc:
            loc = ".".join(str(p) for p in exc.absolute_path) or "<root>"
            raise BundleSealError(
                f"bundle.seal.json şema ihlali ({loc}): {exc.message}",
                remediation="Paketi yeniden mühürleyin (`apps.robot_cli build`).",
                part=str(seal_path),
            ) from exc

    expected_self_hash = compute_bundle_seal_hash(seal)
    if seal.get("bundle_sha256") != expected_self_hash:
        raise BundleSealError(
            "bundle.seal.json öz-imzası (bundle_sha256) uyuşmuyor — mühür dosyası değiştirilmiş!",
            remediation="Elle müdahaleyi geri alın ve paketi yeniden mühürleyin.",
            part=str(seal_path),
        )

    def _verify_rel_file(rel_file: str, expected_sha: str, label: str) -> Path:
        fpath = rel / rel_file
        if not fpath.exists():
            raise BundleSealError(
                f"Mühürlü {label} dosyası diskte eksik: {rel_file}",
                remediation=f"Eksik dosyayı geri yükleyin veya `apps.robot_cli build` çalıştırın.",
                part=rel_file,
            )
        actual_sha = compute_file_sha256(fpath)
        if actual_sha != expected_sha:
            raise BundleSealError(
                f"{label} SHA-256 mührü bozulmuş: {rel_file} (beklenen {expected_sha}, bulunan {actual_sha})",
                remediation="Dosya mühürlendikten sonra değiştirilmiş; yeniden doğrulayıp mühürleyin.",
                part=rel_file,
            )
        return fpath

    # Blueprint hash kontrolü (explicit verilmişse zorunlu; verilmemişse ebeveyn dizinde varsa doğrula)
    bp_candidate = Path(blueprint_path) if blueprint_path else (rel.parent / "blueprint.yaml")
    if blueprint_path is not None and not bp_candidate.exists():
        raise BundleSealError(
            f"Belirtilen blueprint.yaml dosyası bulunamadı: {bp_candidate}",
            remediation="Geçerli bir blueprint.yaml yolu verin.",
            part=str(bp_candidate),
        )
    if bp_candidate.exists():
        actual_bp_sha = compute_file_sha256(bp_candidate)
        if actual_bp_sha != seal["blueprint_sha256"]:
            raise BundleSealError(
                f"blueprint.yaml değişmiş fakat release yeniden mühürlenmemiş! ({actual_bp_sha} != {seal['blueprint_sha256']})",
                remediation="Değişen blueprint için `python -m apps.robot_cli build` çalıştırın.",
                part=str(bp_candidate),
            )

    robot_yaml_path = _verify_rel_file("physics/robot.yaml", seal["robot_yaml_sha256"], "physics/robot.yaml")
    _verify_rel_file("physics/model.xml", seal["model_xml_sha256"], "physics/model.xml")
    manifest_path = _verify_rel_file("cad/manifest.json", seal["manifest_sha256"], "cad/manifest.json")
    phys_path = _verify_rel_file("physics/PHYSICS_REPORT.json", seal["physics_report_sha256"], "PHYSICS_REPORT.json")

    manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_parts = manifest_obj.get("parts", {})
    manifest_plates = manifest_obj.get("plates", {})
    if set(seal["parts"].keys()) != set(manifest_parts.keys()):
        raise BundleSealError(
            "bundle.seal.json parts listesi cad/manifest.json ile uyuşmuyor!",
            remediation="Paketi yeniden build/seal edin.",
            part="cad/manifest.json",
        )
    if set(seal["plates"].keys()) != set(manifest_plates.keys()):
        raise BundleSealError(
            "bundle.seal.json plates listesi cad/manifest.json ile uyuşmuyor!",
            remediation="Paketi yeniden build/seal edin.",
            part="cad/manifest.json",
        )
    for pname, pinfo in seal["parts"].items():
        if int(pinfo["qty"]) != int(manifest_parts[pname].get("qty", -1)):
            raise BundleSealError(
                f"{pname} adet bilgisi (qty) cad/manifest.json ile uyuşmuyor!",
                remediation="Paketi yeniden build/seal edin.",
                part=pname,
            )

    phys = json.loads(phys_path.read_text(encoding="utf-8"))
    if not (seal.get("physics_all_passed") is True and phys.get("all_passed") is True):
        raise PhysicsGateError(
            "Fizik doğrulama raporu başarısız (all_passed != true) — motor/baskı mührü geçersiz!",
            remediation="4 aşamalı MuJoCo + BAM testlerini geçirip paketi yeniden üretin.",
            part=str(phys_path),
        )

    for pname, pinfo in seal["parts"].items():
        _verify_rel_file(pinfo["stl_path"], pinfo["stl_sha256"], f"STL parçası ({pname})")
        if not pinfo["watertight"]:
            raise BundleSealError(f"{pname} watertight değil!", part=pname)
        if pinfo["nut_pockets_verified"] < pinfo["nut_pockets_required"]:
            raise BundleSealError(f"{pname} somun cebi sayısı yetersiz!", part=pname)
        if pinfo["passive_horn_required"] and not pinfo["passive_horn_verified"]:
            raise BundleSealError(f"{pname} Passive_Horn_01 yatağı doğrulanmamış!", part=pname)
        if pinfo["wire_channels_required"] and not pinfo["wire_channels_verified"]:
            raise BundleSealError(f"{pname} kablo kanalı doğrulanmamış!", part=pname)

    for pl_name, pl_info in seal["plates"].items():
        _verify_rel_file(pl_info["stl_path"], pl_info["stl_sha256"], f"Baskı tablası ({pl_name})")
        if not pl_info["fit_on_bed"]:
            raise BundleSealError(f"{pl_name} baskı tablasına sığmıyor!", part=pl_name)

    manual = seal["manual"]
    _verify_rel_file(manual["html_path"], manual["html_sha256"], "Kurulum Kitapçığı HTML")
    _verify_rel_file(manual["md_path"], manual["md_sha256"], "Kurulum Kitapçığı MD")
    _verify_rel_file(manual["bom_csv_path"], manual["bom_csv_sha256"], "BOM CSV")
    for img in manual["images"]:
        _verify_rel_file(img["path"], img["sha256"], f"Kitapçık Görseli ({img['path']})")

    robot_spec = load_robot_spec(robot_yaml_path)
    if seal["robot_id"] != robot_spec.name:
        raise BundleSealError(
            f"bundle.seal.json robot_id ('{seal['robot_id']}') physics/robot.yaml name ('{robot_spec.name}') ile uyuşmuyor!",
            remediation="Paketi doğru robot.yaml ile yeniden build/seal edin.",
            part="physics/robot.yaml",
        )
    policy_schema_path = SCHEMAS_DIR / "policy_artifact.schema.json"
    seen_slots: set[str] = set()
    for pol in seal["policies"]:
        slot_name = str(pol["slot"])
        if slot_name in seen_slots:
            raise BundleSealError(
                f"Mühürde yinelenen politika slotu tespit edildi: '{slot_name}' ({pol['path']})",
                remediation="Her politika dosyası benzersiz bir `manifest.slot` adına sahip olmalıdır.",
                part=pol["path"],
            )
        seen_slots.add(slot_name)
        pol_path = _verify_rel_file(pol["path"], pol["sha256"], f"Politika ({pol['slot']})")
        pol_dict = json.loads(pol_path.read_text(encoding="utf-8"))
        try:
            validate_policy_artifact(
                pol_dict,
                expected_robot_hash=seal["robot_yaml_sha256"],
                schema_path=policy_schema_path,
            )
        except Exception as exc:
            raise BundleSealError(
                f"Politika doğrulaması başarısız ({pol['path']}): {exc}",
                remediation="Politikayı güncel robot.yaml ile yeniden dışa aktarın ve parity gate çalıştırın.",
                part=pol["path"],
            ) from exc
        if pol["robot_hash"] != seal["robot_yaml_sha256"]:
            raise BundleSealError(
                f"Politika robot_hash uyuşmazlığı: {pol['path']}",
                remediation="Politikayı yeniden export & seal edin.",
                part=pol["path"],
            )
        if pol["action_len"] != robot_spec.num_dof:
            raise BundleSealError(
                f"Politika action_len ({pol['action_len']}) != robot DOF ({robot_spec.num_dof})",
                remediation="Doğru robot için eğitilmiş politikayı kullanın.",
                part=pol["path"],
            )
        if not pol["parity_passed"] or float(pol["max_abs_diff"]) >= 1e-5:
            raise BundleSealError(
                f"Politika Golden Parity geçmemiş ({pol['path']}): max_abs_diff={pol['max_abs_diff']}",
                remediation="Parity gate testinden geçirin (< 1e-5).",
                part=pol["path"],
            )

    return seal
