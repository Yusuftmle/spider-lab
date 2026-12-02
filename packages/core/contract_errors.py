"""
Fail-Closed Sözleşme Hata Sınıfları
Her hata sınıfı 'neyi unuttun + nasıl düzeltirsin' bilgisini taşır; sessiz geçilmez.
"""

from __future__ import annotations

from typing import Optional


class PlatformContractError(RuntimeError):
    """Üst sınıf: sessiz hata olmaz, üretim veya çalıştırma anında kesilir."""

    gate: str = "CONTRACT"
    code: str = "CONTRACT_VIOLATION"

    def __init__(
        self,
        message: str,
        *,
        remediation: Optional[str] = None,
        part: Optional[str] = None,
        gate: Optional[str] = None,
        code: Optional[str] = None,
    ) -> None:
        self.summary = message
        self.remediation = remediation
        self.part = part
        if gate is not None:
            self.gate = gate
        if code is not None:
            self.code = code
        full = f"[{self.gate}/{self.code}] {message}"
        if part:
            full += f" (Parça/Hedef: {part})"
        if remediation:
            full += f" | Çözüm: {remediation}"
        super().__init__(full)


class BlueprintSchemaError(PlatformContractError):
    """Eksik veya hatalı blueprint.yaml, şema veya donanım katalog uyuşmazlığı."""

    gate = "GATE_1_BLUEPRINT"
    code = "BLUEPRINT_INVALID"


class MaterialContractError(PlatformContractError):
    """Örn: RF kapakta PETG-CF, yük taşıyan parçada PLA veya nozul katı olmayan duvar."""

    gate = "GATE_1_2_MATERIAL"
    code = "MATERIAL_FORBIDDEN"


class DfamContractError(PlatformContractError):
    """Örn: 06_COXA_BOT parçasında Passive_Horn_01 veya 5.80mm somun cebi eksik, STL watertight değil."""

    gate = "GATE_2_DFAM"
    code = "DFAM_MISSING_FEATURE"


class PlateOverflowError(PlatformContractError):
    """Örn: Plate_01 180x180mm baskı tablasını aştı."""

    gate = "GATE_2_PLATE_FIT"
    code = "PLATE_OVERFLOW"


class PhysicsGateError(PlatformContractError):
    """Örn: Zayıf pilde tork > limit, PHYSICS_REPORT eksik/bayat veya self_collision_pairs boş değil."""

    gate = "GATE_3_PHYSICS"
    code = "PHYSICS_FAILED"


class BundleSealError(PlatformContractError):
    """Örn: Kitapçık/BOM/görsel eksik veya bundle.seal.json / robot_hash uyuşmuyor."""

    gate = "GATE_4_5_SEAL"
    code = "BUNDLE_SEAL_INVALID"


class ParityGateError(PlatformContractError):
    """Python <-> JS/TS <-> Rust çıkarım farkı 1e-5 eşiğinin üzerinde."""

    gate = "GATE_5_PARITY"
    code = "PARITY_VIOLATION"


ReleaseBlockedError = PlatformContractError
