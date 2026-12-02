"""
Sözleşme Tabanlı Gözlem Vektörü İnşa Edici (ObsBuilder)
Manifest'teki obs_spec sırasını, ölçeklerini ve clip limitlerini birebir uygular.
"""

from __future__ import annotations
import math
from typing import List, Dict, Callable, Any, Optional
from packages.core.types import StepContext, ObsTermSpec


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def get_term_vector(
    term_name: str, ctx: StepContext, spec: Optional[ObsTermSpec] = None
) -> List[float]:
    """Terim ismine göre ham durumdan vektör parçası üretir."""
    if term_name == "base_ang_vel":
        return list(ctx.state.base_ang_vel)
    elif term_name == "projected_gravity":
        return list(ctx.state.projected_gravity)
    elif term_name == "command_vel":
        return [ctx.command.lin_vel_x, ctx.command.lin_vel_y, ctx.command.ang_vel_yaw]
    elif term_name == "command_pose":
        return [
            float(getattr(ctx.command, "body_height", 0.0)),
            float(getattr(ctx.command, "body_pitch", 0.0)),
            float(getattr(ctx.command, "body_roll", 0.0)),
            float(getattr(ctx.command, "posture_mode", 0.0)),
        ]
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
        # Manifest obs_spec.real_sensor.frequency_hz frekans saati (varsayılan 1.5 Hz): Duruşta [0.0, 1.0]
        cmd_act = max(
            abs(_safe_float(ctx.command.lin_vel_x)),
            abs(_safe_float(ctx.command.lin_vel_y)),
            abs(_safe_float(ctx.command.ang_vel_yaw)),
        )
        if cmd_act < 0.03:
            return [0.0, 1.0]
        custom_phase = ctx.state.extras.get("gait_phase_rad")
        if custom_phase is not None:
            cp = _safe_float(custom_phase, float("nan"))
            if math.isfinite(cp):
                return [math.sin(cp), math.cos(cp)]
        raw_freq = spec.real_sensor.get("frequency_hz") if (spec is not None and spec.real_sensor) else None
        freq = float(raw_freq) if (raw_freq is not None and float(raw_freq) > 0.0) else 1.5
        phase = 2.0 * math.pi * freq * ctx.state.time
        return [math.sin(phase), math.cos(phase)]
    elif term_name == "elevation_grid":
        grid = ctx.state.extras.get("elevation_grid")
        if grid is not None and len(grid) == 63:
            return [_safe_float(v) for v in grid]
        return [0.0] * 63
    elif term_name == "joint_track_err_hist":
        expected_dim = spec.dim if spec is not None else 3 * ctx.robot_spec.num_dof
        hist = ctx.state.extras.get("joint_track_err_hist")
        if hist is not None and len(hist) == expected_dim:
            return [_safe_float(v) for v in hist]
        return [0.0] * expected_dim
    elif term_name == "elevation_confidence":
        expected_dim = spec.dim if spec is not None else 63
        conf = ctx.state.extras.get("elevation_confidence")
        if conf is not None and len(conf) == expected_dim:
            return [max(0.0, min(1.0, _safe_float(v))) for v in conf]
        return [0.0] * expected_dim
    elif term_name == "last_phase_warp":
        raw = ctx.state.extras.get("last_phase_warp", 0.0)
        return [max(-1.0, min(1.0, _safe_float(raw)))]
    elif term_name == "tof_clearances":
        tc = ctx.state.extras.get("tof_clearances")
        if tc is not None and len(tc) == 3:
            return [max(0.02, min(1.0, _safe_float(v, 1.0))) for v in tc]
        return [1.0, 1.0, 1.0]
    else:
        raise ValueError(f"Unknown observation term: '{term_name}'")


def build_observation_vector(
    obs_spec: List[ObsTermSpec],
    ctx: StepContext,
    normalizer: Optional[Dict[str, Any]] = None
) -> List[float]:
    """Manifest spesifikasyonuna göre tek bir float vektörü kurar."""
    obs_vec: List[float] = []

    for spec in obs_spec:
        raw_vals = get_term_vector(spec.term, ctx, spec)
        if len(raw_vals) != spec.dim:
            raise ValueError(
                f"Term '{spec.term}' returned dim {len(raw_vals)}, expected {spec.dim}"
            )

        # Scale & Clip
        scaled_vals = []
        for v in raw_vals:
            val = _safe_float(v)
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
