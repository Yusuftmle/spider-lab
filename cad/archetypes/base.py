"""Arketip Protokolü ve ortak veri yapıları (Her yeni robot morfolojisi bu arayüzü uygular)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Protocol

from cad.lib.dfam import PartDfamRecord, PartSpec


@dataclass
class CadBuildOutput:
    part_specs: List[PartSpec]
    dfam_records: Dict[str, PartDfamRecord]
    manifest: Dict[str, Any]
    robot_yaml_path: Path
    model_xml_path: Path


class RobotArchetype(Protocol):
    archetype_id: str

    def part_specs(self, blueprint: Dict[str, Any]) -> List[PartSpec]:
        ...

    def build_cad(
        self,
        blueprint: Dict[str, Any],
        cad_dir: Path,
        physics_dir: Path,
    ) -> CadBuildOutput:
        ...

    def verify_physics(
        self,
        blueprint: Dict[str, Any],
        physics_dir: Path,
    ) -> Dict[str, Any]:
        ...

    def render_manual_images(
        self,
        blueprint: Dict[str, Any],
        cad_dir: Path,
        manual_images_dir: Path,
    ) -> Dict[str, Path]:
        ...
