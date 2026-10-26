"""
Sözleşme Tabanlı Gözlem Vektörü İnşa Edici (ObsBuilder)
Manifest'teki obs_spec sırasını, ölçeklerini ve clip limitlerini birebir uygular.
"""

from __future__ import annotations
import math
from typing import List, Dict, Callable
from packages.core.types import StepContext, ObsTermSpec


def get_term_vector(term_name: str, ctx: StepContext) -> List[float]:
    """Terim ismine göre ham durumdan vektör parçası üretir."""
    if term_name == "base_ang_vel":
        return list(ctx.state.base_ang_vel)
    elif term_name == "projected_gravity":
        return list(ctx.state.projected_gravity)
    elif term_name == "command_vel":
        return [ctx.command.lin_vel_x, ctx.command.lin_vel_y, ctx.command.ang_vel_yaw]
    elif term_name == "joint_pos_rel":
        # Varsayılan duruşa göre bağıl eklem açıları
        return [
            curr - default
            for curr, default in zip(ctx.state.joint_pos, ctx.robot_spec.default_pose)
        ]
    elif term_name == "joint_vel":
        return list(ctx.state.joint_vel)
    elif term_name == "last_action":
        if ctx.prev_action is not None:
            return list(ctx.prev_action)
        return [0.0] * ctx.robot_spec.num_dof
    elif term_name == "gait_phase":
        # 1.5 Hz periyodik faz saati: sin(2*pi*f*t), cos(2*pi*f*t)
        freq = 1.5
        phase = 2.0 * math.pi * freq * ctx.state.time
        return [math.sin(phase), math.cos(phase)]
    else:
        raise ValueError(f"Unknown observation term: '{term_name}'")


def build_observation_vector(
    obs_spec: List[ObsTermSpec],
    ctx: StepContext,
    normalizer: Dict[str, Any] = None
) -> List[float]:
    """Manifest spesifikasyonuna göre tek bir float vektörü kurar."""
    obs_vec: List[float] = []

    for spec in obs_spec:
        raw_vals = get_term_vector(spec.term, ctx)
        if len(raw_vals) != spec.dim:
            raise ValueError(
                f"Term '{spec.term}' returned dim {len(raw_vals)}, expected {spec.dim}"
            )

        # Scale & Clip
        scaled_vals = []
        for v in raw_vals:
            val = v
            if spec.scale is not None:
                val *= spec.scale
            if spec.clip is not None:
                val = max(-spec.clip, min(spec.clip, val))
            scaled_vals.append(val)

        obs_vec.extend(scaled_vals)

    # Normalizer varsa uygula: (x - mean) / sqrt(var + eps)
    if normalizer and "mean" in normalizer and "var" in normalizer:
        mean = normalizer["mean"]
        var = normalizer["var"]
        eps = normalizer.get("eps", 1e-8)

        normalized_vec = []
        for i, val in enumerate(obs_vec):
            m = mean[i] if i < len(mean) else 0.0
            v = var[i] if i < len(var) else 1.0
            norm_val = (val - m) / math.sqrt(v + eps)
            # Clip between -5 and 5
            norm_val = max(-5.0, min(5.0, norm_val))
            normalized_vec.append(norm_val)
        return normalized_vec

    return obs_vec
