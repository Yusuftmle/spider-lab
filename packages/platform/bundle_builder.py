"""
Tek Komutlu Birleşik Robot Paketi Oluşturucu ve Mühürleyici (Bundle Builder).
Blueprint -> CAD -> Fizik -> Kitapçık & BOM -> Parity -> bundle.seal.json
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from cad.archetypes import get_archetype
from cad.contracts.gate import CadContractResult, CadContractValidator
from cad.manual_generator import generate_manual_documents
from packages.core.contract_errors import BundleSealError, PhysicsGateError
from packages.core.validator import (
    compute_bundle_seal_hash,
    compute_file_sha256,
    load_robot_spec,
    validate_blueprint,
    validate_bundle_seal,
)

from .parity_gate import export_baseline_policy, verify_policy_parity

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BUNDLES_ROOT = REPO_ROOT / "robots" / "bundles"


def resolve_robot_bundle_dir(robot_id_or_path: str | Path) -> Path:
    p = Path(robot_id_or_path)
    if p.exists() and (p / "blueprint.yaml").exists():
        return p
    return BUNDLES_ROOT / str(robot_id_or_path)


def _assemble_seal_payload(
    *,
    blueprint: Dict[str, Any],
    blueprint_path: Path,
    release_dir: Path,
    cad_res: CadContractResult,
    policy_entries: List[Dict[str, Any]],
) -> Dict[str, Any]:
    robot_yaml_path = release_dir / "physics" / "robot.yaml"
    model_xml_path = release_dir / "physics" / "model.xml"
    manifest_path = release_dir / "cad" / "manifest.json"
    phys_path = release_dir / "physics" / "PHYSICS_REPORT.json"
    html_path = release_dir / "manual" / "KURULUM_KITAPCIGI.html"
    md_path = release_dir / "manual" / "KURULUM_KITAPCIGI.md"
    bom_path = release_dir / "manual" / "BOM.csv"

    images_meta = [
        {
            "path": rel_img,
            "sha256": compute_file_sha256(release_dir / rel_img),
        }
        for rel_img in sorted(set(cad_res.manual_images))
    ]

    payload: Dict[str, Any] = {
        "schema_version": 1,
        "robot_id": blueprint["id"],
        "archetype": blueprint["archetype"],
        "blueprint_sha256": compute_file_sha256(blueprint_path),
        "robot_yaml_sha256": compute_file_sha256(robot_yaml_path),
        "model_xml_sha256": compute_file_sha256(model_xml_path),
        "manifest_sha256": compute_file_sha256(manifest_path),
        "physics_report_sha256": compute_file_sha256(phys_path),
        "physics_all_passed": True,
        "parts": cad_res.parts_report,
        "plates": cad_res.plates_report,
        "manual": {
            "html_path": "manual/KURULUM_KITAPCIGI.html",
            "html_sha256": compute_file_sha256(html_path),
            "md_path": "manual/KURULUM_KITAPCIGI.md",
            "md_sha256": compute_file_sha256(md_path),
            "bom_csv_path": "manual/BOM.csv",
            "bom_csv_sha256": compute_file_sha256(bom_path),
            "images": images_meta,
        },
        "policies": policy_entries,
        "gates": {
            "schema": "PASS",
            "dfam_material": "PASS",
            "physics": "PASS",
            "manual_bom": "PASS",
            "policy_hash": "PASS",
        },
    }
    payload["bundle_sha256"] = compute_bundle_seal_hash(payload)
    return payload


def _verify_all_policies_in_release(
    release_dir: Path,
    blueprint: Dict[str, Any],
    *,
    allow_generate_baseline: bool = True,
    refresh_baseline: bool = False,
) -> List[Dict[str, Any]]:
    policies_dir = release_dir / "policies"
    policies_dir.mkdir(parents=True, exist_ok=True)
    robot_yaml_path = release_dir / "physics" / "robot.yaml"
    robot_spec = load_robot_spec(robot_yaml_path)
    expected_robot_hash = compute_file_sha256(robot_yaml_path)

    walk_path = policies_dir / "walk.json"
    if not walk_path.exists():
        if not allow_generate_baseline:
            raise BundleSealError(
                f"Politika dosyası eksik: {walk_path}",
                remediation="Politikayı export edin veya build sırasında baseline üretimine izin verin.",
                part=str(walk_path),
            )
        export_baseline_policy(robot_yaml_path, walk_path, blueprint)
    elif refresh_baseline:
        existing = json.loads(walk_path.read_text(encoding="utf-8"))
        desc = existing.get("manifest", {}).get("description", "")
        if "Baseline contract policy" in desc:
            export_baseline_policy(robot_yaml_path, walk_path, blueprint)

    policy_files = sorted(p for p in policies_dir.glob("*.json") if not p.name.startswith("parity_"))
    if not policy_files:
        raise BundleSealError(
            f"Politika dizininde hiç politika bulunamadı: {policies_dir}",
            remediation="En az walk.json politikasını ekleyin.",
            part=str(policies_dir),
        )

    entries: List[Dict[str, Any]] = []
    seen_slots: Dict[str, str] = {}
    for pfile in policy_files:
        art = json.loads(pfile.read_text(encoding="utf-8"))
        if not isinstance(art, dict) or "manifest" not in art or not isinstance(art["manifest"], dict):
            raise BundleSealError(
                f"Geçersiz politika dosyası formatı ({pfile.name}): 'manifest' alanı eksik.",
                remediation="Politikayı geçerli policy_artifact.schema.json formatında export edin.",
                part=str(pfile),
            )
        slot = art["manifest"].get("slot", pfile.stem)
        if slot in seen_slots:
            raise BundleSealError(
                f"Çakışan politika slot'u '{slot}': '{seen_slots[slot]}' ve '{pfile.name}'",
                remediation="Her politika dosyası farklı bir 'manifest.slot' değerine sahip olmalıdır.",
                part=str(pfile),
            )
        seen_slots[slot] = pfile.name
        report_out = policies_dir / "parity_report.json" if pfile.name == "walk.json" else (policies_dir / f"parity_{pfile.stem}.json")
        prep = verify_policy_parity(
            pfile,
            robot_yaml_path,
            out_report_path=report_out,
        )
        entries.append(
            {
                "slot": slot,
                "path": f"policies/{pfile.name}",
                "sha256": prep["policy_sha256"],
                "robot_hash": expected_robot_hash,
                "obs_len": prep["obs_len"],
                "action_len": robot_spec.num_dof,
                "control_hz": prep["control_hz"],
                "parity_passed": True,
                "max_abs_diff": prep["max_abs_diff"],
            }
        )
    return entries


def build_robot_bundle(
    robot_id_or_path: str | Path,
    *,
    render_images: bool = True,
    skip_cad: bool = False,
    refresh_baseline: bool = True,
    strict: bool = True,
) -> Path:
    """
    Tek bir robot paketi için tüm boru hattını baştan sona çalıştırır ve mühürler.
    """
    bundle_dir = resolve_robot_bundle_dir(robot_id_or_path)
    blueprint_path = bundle_dir / "blueprint.yaml"
    blueprint = validate_blueprint(blueprint_path)

    release_dir = bundle_dir / "release"
    cad_dir = release_dir / "cad"
    phys_dir = release_dir / "physics"
    manual_dir = release_dir / "manual"
    manual_img_dir = manual_dir / "manual_images"
    for d in (cad_dir, phys_dir, manual_dir, manual_img_dir):
        d.mkdir(parents=True, exist_ok=True)

    archetype = get_archetype(blueprint["archetype"])
    part_specs = archetype.part_specs(blueprint)

    dfam_records = None
    if not skip_cad:
        cad_out = archetype.build_cad(blueprint, cad_dir, phys_dir)
        dfam_records = cad_out.dfam_records
        archetype.verify_physics(blueprint, phys_dir)
        if render_images:
            archetype.render_manual_images(blueprint, cad_dir, manual_img_dir)
    else:
        # Eğer skip_cad ile yeniden kitapçık/mühür kuruluyorsa mevcut legacyden görselleri kontrol et
        pass

    phys_report_path = phys_dir / "PHYSICS_REPORT.json"
    if not phys_report_path.exists():
        raise PhysicsGateError(
            f"PHYSICS_REPORT.json üretilmedi: {phys_report_path}",
            remediation="archetype.verify_physics() çalıştırılıp fizik raporu üretilmelidir.",
            part=str(phys_report_path),
        )
    phys_report = json.loads(phys_report_path.read_text(encoding="utf-8"))
    if phys_report.get("all_passed") is not True:
        raise PhysicsGateError(
            f"Fizik doğrulama kapısı başarısız (all_passed != true): {phys_report_path}",
            remediation="Tork, eğim, düşüş veya self-collision başarısızlıklarını blueprint/CAD üzerinden giderin.",
            part=str(phys_report_path),
        )

    lego_map = {}
    for key, pat in (("overview", "lego_*overview*"), ("chassis", "lego_*chassis*"), ("leg", "lego_*leg*")):
        matches = sorted(
            p for p in manual_img_dir.glob(pat)
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
        )
        if matches:
            lego_map[key] = matches[0]
    image_gen_files = lego_map or None

    preset_name = blueprint.get("preset", "compact")
    generate_manual_documents(
        preset=preset_name,
        image_gen_files=image_gen_files,
        out_dir=manual_dir,
        manifest_path=cad_dir / "manifest.json",
        physics_report_path=phys_report_path,
        blueprint=blueprint,
        robot_yaml_path=phys_dir / "robot.yaml",
        strict=strict,
    )

    cad_res = CadContractValidator().validate_release(
        blueprint,
        release_dir,
        part_specs,
        dfam_records=dfam_records,
        require_xml_hash_match=True,
    )

    policy_entries = _verify_all_policies_in_release(
        release_dir,
        blueprint,
        allow_generate_baseline=True,
        refresh_baseline=refresh_baseline,
    )

    seal_payload = _assemble_seal_payload(
        blueprint=blueprint,
        blueprint_path=blueprint_path,
        release_dir=release_dir,
        cad_res=cad_res,
        policy_entries=policy_entries,
    )
    seal_path = release_dir / "bundle.seal.json"
    seal_path.write_bytes(json.dumps(seal_payload, indent=2).encode("utf-8"))

    # Son fail-closed kendi kendini doğrulama
    validate_bundle_seal(release_dir, blueprint_path=blueprint_path)
    return seal_path


def reseal_bundle(robot_id_or_path: str | Path) -> Path:
    """Eğitim veya politika export sonrası mevcut release klasörünü yeniden doğrular ve mühürler."""
    return build_robot_bundle(
        robot_id_or_path,
        render_images=False,
        skip_cad=True,
        refresh_baseline=False,
        strict=True,
    )


def verify_robot_bundle(robot_id_or_path: str | Path) -> Dict[str, Any]:
    """
    Tüm 5 kapıyı (Schema, DfAM/Material, Physics, Manual/BOM, Policy/Parity/Seal) offline doğrular.
    Herhangi bir eksik/bozulma varsa ilgili sözleşme hatasını fırlatır.
    """
    bundle_dir = resolve_robot_bundle_dir(robot_id_or_path)
    blueprint_path = bundle_dir / "blueprint.yaml"
    release_dir = bundle_dir / "release"

    blueprint = validate_blueprint(blueprint_path)
    archetype = get_archetype(blueprint["archetype"])
    part_specs = archetype.part_specs(blueprint)

    cad_res = CadContractValidator().validate_release(
        blueprint,
        release_dir,
        part_specs,
        require_xml_hash_match=True,
    )
    seal = validate_bundle_seal(release_dir, blueprint_path=blueprint_path)
    return {
        "robot_id": blueprint["id"],
        "archetype": blueprint["archetype"],
        "release_dir": str(release_dir),
        "gates": seal["gates"],
        "parts_verified": len(cad_res.parts_report),
        "plates_verified": len(cad_res.plates_report),
        "policies_verified": len(seal["policies"]),
        "bundle_sha256": seal["bundle_sha256"],
    }
