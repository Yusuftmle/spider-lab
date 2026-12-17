"""Robot morfoloji arketip kayıt defteri."""

from __future__ import annotations

from typing import Dict

from packages.core.contract_errors import BlueprintSchemaError

from .base import RobotArchetype
from .hexapod import HexapodArchetype
from .quadruped import QuadrupedArchetype
from .walle import WalleArchetype


_ARCHETYPES: Dict[str, RobotArchetype] = {
    "hexapod": HexapodArchetype(),
    "quadruped": QuadrupedArchetype(),
    "walle": WalleArchetype(),
}


def get_archetype(archetype_id: str) -> RobotArchetype:
    if archetype_id not in _ARCHETYPES:
        raise BlueprintSchemaError(
            f"Henüz CAD arketipi kayıtlı olmayan morfoloji: '{archetype_id}'",
            remediation=f"Desteklenen CAD arketipleri: {sorted(_ARCHETYPES.keys())}",
            part="blueprint.archetype",
        )
    return _ARCHETYPES[archetype_id]
