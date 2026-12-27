"""Automated 4-Gate RL & Sim-to-Real CI verification suite for Spider Lab."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from packages.algos.ppo import PPOTrainer
from packages.backends.cpu_reference import CpuReferenceBackend
from packages.core.types import Command, ObsTermSpec, State, StepContext
from packages.core.validator import compute_file_sha256, load_robot_spec, validate_policy_artifact
from packages.envs.rewards import ActionRate, AliveReward, GaitContactReward, TrackLinVel, Upright
from packages.envs.terminations import FellOver, NanState
from packages.envs.vector_env import SpiderVectorEnv

DEFAULT_ROBOT_YAML = WORKSPACE_ROOT / "robots" / "bundles" / "hexapod_compact" / "release" / "physics" / "robot.yaml"
DEFAULT_MODEL_XML = WORKSPACE_ROOT / "robots" / "bundles" / "hexapod_compact" / "release" / "physics" / "model.xml"
DEFAULT_SCHEMA = WORKSPACE_ROOT / "spec" / "schemas" / "policy_artifact.schema.json"
DEFAULT_PT = WORKSPACE_ROOT / "artifacts" / "policies" / "cad_compact" / "policy_unified_bamv3_best.pt"
DEFAULT_JSON = WORKSPACE_ROOT / "artifacts" / "policies" / "cad_compact" / "policy_unified_bamv3_test.json"
DEFAULT_REPORT = WORKSPACE_ROOT / "artifacts" / "policies" / "cad_compact" / "bamv2_sim2real_report.json"

EFFORT_MAX_STS3215 = 2.94
MIN_SAFE_BUS_VOLT = 9.5


def _build_hexapod_test_env(num_envs: int = 2) -> SpiderVectorEnv:
    """Builds a lightweight CPU MuJoCo SpiderVectorEnv for hexapod_compact."""
    spec = load_robot_spec(DEFAULT_ROBOT_YAML)
    n_joints = len(spec.joints)
    obs_spec = [
        ObsTermSpec("base_ang_vel", 3, scale=0.25, clip=5.0),
        ObsTermSpec("projected_gravity", 3),
        ObsTermSpec("command_vel", 3),
        ObsTermSpec("joint_pos_rel", n_joints),
        ObsTermSpec("joint_vel", n_joints, scale=0.05),
        ObsTermSpec("last_action", n_joints),
    ]
    rewards = [TrackLinVel(1.5), Upright(0.5), ActionRate(-0.01), AliveReward(0.1)]
    terminations = [FellOver(0.06), NanState()]

    backends = []
    for _ in range(num_envs):
        b = CpuReferenceBackend()
        b.init_robot(spec, xml_path=DEFAULT_MODEL_XML)
        backends.append(b)

    return SpiderVectorEnv(
        robot_spec=spec,
        obs_spec=obs_spec,
        reward_terms=rewards,
        termination_terms=terminations,
        backends=backends,
        action_scale=0.5,
        action_delay_steps=1,
    )


def gate_1_mdp_and_sanity() -> List[str]:
    print("\n[GATE 1] MDP, Physics Sanity & Termination Force-Trigger")
    failures: List[str] = []

    env = _build_hexapod_test_env(num_envs=2)
    obs = env.reset()
    if not np.all(np.isfinite(obs)):
        failures.append("Initial reset observation contains NaN/Inf")

    rng = np.random.default_rng(42)
    for label, action_fn in (
        ("zero", lambda: np.zeros((env.num_envs, env.action_dim), dtype=np.float32)),
        ("random", lambda: rng.uniform(-1.0, 1.0, size=(env.num_envs, env.action_dim)).astype(np.float32)),
    ):
        for step_idx in range(10):
            next_obs, rewards, dones, _ = env.step(action_fn())
            if not np.all(np.isfinite(next_obs)):
                failures.append(f"{label}-action step {step_idx}: obs has NaN/Inf")
                break
            if not np.all(np.isfinite(rewards)):
                failures.append(f"{label}-action step {step_idx}: rewards has NaN/Inf")
                break

    # Skeptical verification: force-trigger termination detectors
    fell_det = FellOver(0.12)
    nan_det = NanState()
    bad_state = State(
        step_count=5,
        time=0.1,
        base_pos=(0.0, 0.0, 0.02),
        base_quat=(1.0, 0.0, 0.0, 0.0),
        base_lin_vel=(0.0, 0.0, 0.0),
        base_ang_vel=(0.0, 0.0, 0.0),
        projected_gravity=(0.0, 0.0, 1.0),
        joint_pos=tuple([0.0] * 18),
        joint_vel=tuple([0.0] * 18),
        feet_contact=tuple([False] * 6),
    )
    ctx_fell = StepContext(
        state=bad_state,
        prev_state=None,
        command=Command(0.2, 0.0, 0.0),
        action=tuple([0.0] * 18),
        prev_action=None,
        robot_spec=None,
        dt=0.02,
    )
    if not fell_det(ctx_fell):
        failures.append("FellOver detector failed to trigger on inverted/collapsed State")

    nan_state = State(
        step_count=5,
        time=0.1,
        base_pos=(float("nan"), 0.0, 0.2),
        base_quat=(1.0, 0.0, 0.0, 0.0),
        base_lin_vel=(0.0, 0.0, 0.0),
        base_ang_vel=(0.0, 0.0, 0.0),
        projected_gravity=(0.0, 0.0, -1.0),
        joint_pos=tuple([0.0] * 18),
        joint_vel=tuple([0.0] * 18),
        feet_contact=tuple([True] * 6),
    )
    ctx_nan = StepContext(
        state=nan_state,
        prev_state=None,
        command=Command(0.2, 0.0, 0.0),
        action=tuple([0.0] * 18),
        prev_action=None,
        robot_spec=None,
        dt=0.02,
    )
    if not nan_det(ctx_nan):
        failures.append("NanState detector failed to trigger on NaN base_pos")

    print(
        f"  obs_dim={env.obs_dim}, action_dim={env.action_dim}, "
        f"zero/random_sanity={'OK' if not failures else 'FAIL'}, "
        f"detectors_armed=True"
    )
    for f in failures:
        print(f"  FAIL: {f}")
    return failures


def gate_2_ppo_health() -> List[str]:
    print("\n[GATE 2] PPO Training Health & 6-Leg Reward Sanity")
    failures: List[str] = []

    env = _build_hexapod_test_env(num_envs=2)
    trainer = PPOTrainer(
        env=env,
        hidden_units=64,
        lr=3e-4,
        num_steps=32,
        minibatch_size=32,
        update_epochs=2,
        device="cpu",
    )
    metrics = trainer.train_iteration()

    required_keys = ("policy_loss", "value_loss", "entropy", "explained_variance", "approx_kl", "clipfrac")
    for k in required_keys:
        if k not in metrics:
            failures.append(f"PPOTrainer missing health metric '{k}'")
        elif not math.isfinite(float(metrics[k])):
            failures.append(f"PPOTrainer metric '{k}' is non-finite: {metrics[k]}")

    # Verify 6-leg hexapod tripod gait reward is active (not silently returning 0.0)
    gait_rew = GaitContactReward(weight=1.0, frequency_hz=1.5)
    # At t = 0.1s (sin(2*pi*1.5*0.1) > 0), Group A=[0,3,4] swing (False), Group B=[1,2,5] stance (True)
    hex_state = State(
        step_count=5,
        time=0.1,
        base_pos=(0.0, 0.0, 0.12),
        base_quat=(1.0, 0.0, 0.0, 0.0),
        base_lin_vel=(0.2, 0.0, 0.0),
        base_ang_vel=(0.0, 0.0, 0.0),
        projected_gravity=(0.0, 0.0, -1.0),
        joint_pos=tuple([0.0] * 18),
        joint_vel=tuple([0.0] * 18),
        feet_contact=(False, True, True, False, False, True),
    )
    gait_val = gait_rew(
        StepContext(
            state=hex_state,
            prev_state=None,
            command=Command(0.2, 0.0, 0.0),
            action=tuple([0.0] * 18),
            prev_action=None,
            robot_spec=None,
            dt=0.02,
        )
    )
    if gait_val <= 0.0:
        failures.append(f"GaitContactReward returned {gait_val:.4f} for 6-leg hexapod tripod phase (expected > 0)")

    alive_default = AliveReward()
    if alive_default.weight > 0.2:
        failures.append(f"AliveReward default weight={alive_default.weight} exceeds 0.2 (risks frozen stance)")

    print(
        "  "
        + ", ".join(f"{k}={metrics.get(k, float('nan')):.4f}" for k in required_keys)
        + f", 6leg_gait_rew={gait_val:.2f}, alive_default={alive_default.weight}"
    )
    return failures


def gate_3_locomotion_report_audit(report_path: Path, strict: bool = False) -> List[str]:
    print(f"\n[GATE 3] Locomotion Report Audit ({report_path.name})")
    failures: List[str] = []
    if not report_path.exists():
        failures.append(f"Report file missing: {report_path}")
        return failures

    data = json.loads(report_path.read_text(encoding="utf-8"))
    tasks = data.get("tasks")
    if not tasks:
        # Support BAMv3 unified_bamv3_report.json format (`eval_20ms` / `eval_40ms`)
        tasks = {k: v for k, v in data.items() if k.startswith("eval_") and isinstance(v, dict)}
    if not tasks:
        failures.append("Report contains no 'tasks' or 'eval_*' entries")
        return failures

    def _iter_metric_entries(node: Any, prefix: str):
        if not isinstance(node, dict):
            return
        sub_dicts = {k: v for k, v in node.items() if isinstance(v, dict)}
        if any(k in node for k in ("pass_pct", "pass_rate_pct", "righted_pct")) and not sub_dicts:
            yield prefix, node
            return
        for k, v in sub_dicts.items():
            yield from _iter_metric_entries(v, f"{prefix}/{k}" if prefix else str(k))

    warnings: List[str] = []
    seen_entries = 0
    missing_telemetry_entries: List[str] = []
    for entry_name, m in _iter_metric_entries(tasks, ""):
        seen_entries += 1
        pass_pct = float(m.get("pass_pct", m.get("pass_rate_pct", m.get("righted_pct", 0.0))))
        edge_foot = float(m.get("edge_foot_pct", 0.0))
        if "peak_tau" not in m or m["peak_tau"] is None:
            failures.append(f"{entry_name}: missing required hardware telemetry 'peak_tau'")
        else:
            peak_tau = float(m["peak_tau"])
            if peak_tau > EFFORT_MAX_STS3215 + 1e-3:
                failures.append(f"{entry_name}: peak_tau={peak_tau:.2f} > {EFFORT_MAX_STS3215}")
        if "min_v_eff" not in m or m["min_v_eff"] is None:
            failures.append(f"{entry_name}: missing required hardware telemetry 'min_v_eff'")
        else:
            min_v_eff = float(m["min_v_eff"])
            if min_v_eff < MIN_SAFE_BUS_VOLT:
                failures.append(f"{entry_name}: min_v_eff={min_v_eff:.2f}V < {MIN_SAFE_BUS_VOLT}V")
        has_slip = "foot_slip" in m or "foot_slip_cm_s" in m
        if not (has_slip and "cost_of_transport" in m):
            missing_telemetry_entries.append(entry_name)
        if pass_pct < 80.0:
            msg = f"{entry_name}: pass_pct={pass_pct:.1f}% (< 80%), edge_foot={edge_foot:.1f}%"
            if strict:
                failures.append(msg)
            else:
                warnings.append(msg)

    if seen_entries > 0 and missing_telemetry_entries:
        warnings.append(
            f"Report missing locomotion quality telemetry ['foot_slip'|'foot_slip_cm_s', 'cost_of_transport'] "
            f"in {len(missing_telemetry_entries)}/{seen_entries} entries: {missing_telemetry_entries[:5]}"
        )

    for w in warnings:
        print(f"  WARN: {w}")
    if not warnings and not failures:
        print("  All reported scenarios pass torque, voltage, pass_pct, and locomotion telemetry checks.")
    return failures


def _forward_json_mlp(artifact: Dict[str, Any], raw_obs: np.ndarray) -> np.ndarray:
    norm = artifact["manifest"]["normalizer"]
    mean = np.asarray(norm["mean"], dtype=np.float64)
    var = np.asarray(norm["var"], dtype=np.float64)
    eps = float(norm.get("eps", 1e-8))
    x = np.clip((raw_obs.astype(np.float64) - mean) / np.sqrt(var + eps), -5.0, 5.0).astype(np.float32)

    x_in = x.copy()
    weights = artifact["weights"]
    layers = artifact["manifest"]["network"]["layers"]
    for idx, layer in enumerate(layers):
        w = np.asarray(weights[f"layer_{idx}_w"], dtype=np.float32)
        b = np.asarray(weights[f"layer_{idx}_b"], dtype=np.float32)
        x = x @ w.T + b
        act = layer.get("act", "identity")
        if act == "elu":
            x = np.where(x > 0.0, x, np.expm1(x)).astype(np.float32)
        elif act == "tanh":
            x = np.tanh(x).astype(np.float32)
        elif act == "relu":
            x = np.maximum(0.0, x).astype(np.float32)
    adapter_cfg = artifact["manifest"]["network"].get("residual_adapter")
    if adapter_cfg and "adapter_gate_w" in weights:
        gw = np.asarray(weights["adapter_gate_w"], dtype=np.float32)
        gb = np.asarray(weights["adapter_gate_b"], dtype=np.float32)
        g_logits = x_in @ gw.T + gb
        gate = (1.0 / (1.0 + np.exp(-np.clip(g_logits, -40.0, 40.0)))).astype(np.float32)
        ax = x_in
        for idx, layer in enumerate(adapter_cfg.get("layers", [])):
            w = np.asarray(weights[f"adapter_{idx}_w"], dtype=np.float32)
            b = np.asarray(weights[f"adapter_{idx}_b"], dtype=np.float32)
            ax = ax @ w.T + b
            act = layer.get("act", "identity")
            if act == "elu":
                ax = np.where(ax > 0.0, ax, np.expm1(ax)).astype(np.float32)
            elif act == "tanh":
                ax = np.tanh(ax).astype(np.float32)
            elif act == "relu":
                ax = np.maximum(0.0, ax).astype(np.float32)
        x = (x + gate * ax).astype(np.float32)
    return x


def _apply_torch_activation(x: torch.Tensor, act: str) -> torch.Tensor:
    if act == "elu":
        return F.elu(x)
    if act == "relu":
        return F.relu(x)
    if act == "tanh":
        return torch.tanh(x)
    if act in ("linear", "identity"):
        return x
    raise ValueError(f"Unsupported activation in manifest: '{act}'")


def _forward_pt_actor(
    ckpt: Dict[str, Any],
    raw_obs: np.ndarray,
    manifest: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    mean = np.asarray(ckpt["mean"], dtype=np.float64)
    var = np.asarray(ckpt["var"], dtype=np.float64)
    eps = float((manifest or {}).get("normalizer", {}).get("eps", 1e-8))
    x_np = np.clip((raw_obs.astype(np.float64) - mean) / np.sqrt(var + eps), -5.0, 5.0).astype(np.float32)
    x = torch.from_numpy(x_np)

    sd = ckpt["model"]
    net_cfg = (manifest or {}).get("network", {})
    layers_cfg = net_cfg.get("layers", [])
    layer_indices = sorted(
        int(k.split(".")[1]) for k in sd.keys() if k.startswith("actor_net.") and k.endswith(".weight")
    )
    with torch.no_grad():
        x_in = x
        for i, idx in enumerate(layer_indices):
            w = sd[f"actor_net.{idx}.weight"].cpu().float()
            b = sd[f"actor_net.{idx}.bias"].cpu().float()
            x = F.linear(x, w, b)
            act = layers_cfg[i].get("act", "identity") if i < len(layers_cfg) else (
                "elu" if i < len(layer_indices) - 1 else "identity"
            )
            x = _apply_torch_activation(x, act)
        if "squeeze_gate.weight" in sd:
            gw = sd["squeeze_gate.weight"].cpu().float()
            gb = sd["squeeze_gate.bias"].cpu().float()
            gate = torch.sigmoid(F.linear(x_in, gw, gb))
            ax = x_in
            ad_layers_cfg = net_cfg.get("residual_adapter", {}).get("layers", [])
            ad_indices = sorted(
                int(k.split(".")[1]) for k in sd.keys() if k.startswith("squeeze_adapter.") and k.endswith(".weight")
            )
            for i, idx in enumerate(ad_indices):
                w = sd[f"squeeze_adapter.{idx}.weight"].cpu().float()
                b = sd[f"squeeze_adapter.{idx}.bias"].cpu().float()
                ax = F.linear(ax, w, b)
                act = ad_layers_cfg[i].get("act", "identity") if i < len(ad_layers_cfg) else (
                    "elu" if i < len(ad_indices) - 1 else "identity"
                )
                ax = _apply_torch_activation(ax, act)
            x = x + gate * ax
    return x.numpy()


def _resolve_robot_yaml_for_manifest(manifest: Dict[str, Any], robot_yaml: Optional[Path]) -> Path:
    if robot_yaml is not None:
        return robot_yaml
    robot_name = manifest.get("robot", "")
    cad_yaml = WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "hexapod_cad" / f"robot_{robot_name.replace('hexapod_', '')}.yaml"
    if cad_yaml.exists():
        return cad_yaml
    return DEFAULT_ROBOT_YAML


def _check_manifest_robot_parity(manifest: Dict[str, Any], robot_yaml: Optional[Path]) -> List[str]:
    failures: List[str] = []
    yaml_path = _resolve_robot_yaml_for_manifest(manifest, robot_yaml)
    if not yaml_path.exists():
        return [f"Robot spec YAML missing for parity check: {yaml_path}"]
    robot_spec = load_robot_spec(yaml_path)

    expected_hash = compute_file_sha256(yaml_path)
    if manifest.get("robot") != robot_spec.name:
        failures.append(f"Manifest robot '{manifest.get('robot')}' != robot.yaml '{robot_spec.name}'")
    if manifest.get("robot_hash") != expected_hash:
        failures.append(f"Manifest robot_hash {manifest.get('robot_hash')} != {yaml_path.name} ({expected_hash})")

    ctrl = manifest["control"]
    if not math.isclose(float(ctrl["physics_dt"]), robot_spec.control.physics_dt, rel_tol=1e-6, abs_tol=1e-9):
        failures.append(
            f"Manifest control.physics_dt={ctrl['physics_dt']} != robot.yaml {robot_spec.control.physics_dt}"
        )
    if int(ctrl["decimation"]) != robot_spec.control.decimation:
        failures.append(
            f"Manifest control.decimation={ctrl['decimation']} != robot.yaml {robot_spec.control.decimation}"
        )

    obs_spec = manifest["obs_spec"]
    obs_dim = sum(int(t["dim"]) for t in obs_spec)
    norm = manifest["normalizer"]
    if len(norm["mean"]) != obs_dim or len(norm["var"]) != obs_dim:
        failures.append(
            f"Normalizer length ({len(norm['mean'])}, {len(norm['var'])}) != obs_spec dim ({obs_dim})"
        )
    layers = manifest["network"]["layers"]
    if layers and "in_dim" in layers[0] and int(layers[0]["in_dim"]) != obs_dim:
        failures.append(f"Network input dim {layers[0]['in_dim']} != obs_spec dim {obs_dim}")
    for term_cfg in obs_spec:
        tname = term_cfg["term"]
        tdim = int(term_cfg["dim"])
        if tname in ("joint_pos_rel", "joint_vel", "last_action") and tdim != robot_spec.num_dof:
            failures.append(f"obs_spec term '{tname}' dim={tdim} != robot.yaml num_dof={robot_spec.num_dof}")
        elif tname == "joint_track_err_hist" and tdim % robot_spec.num_dof != 0:
            failures.append(f"obs_spec term '{tname}' dim={tdim} not divisible by num_dof={robot_spec.num_dof}")
        for bound_key in ("scale", "clip"):
            val = term_cfg.get(bound_key)
            if val is not None and (not math.isfinite(float(val)) or float(val) <= 0.0):
                failures.append(f"obs_spec term '{tname}' invalid {bound_key}={val}")

    act_spec = manifest["action_spec"]
    if layers and "out_dim" in layers[-1] and int(layers[-1]["out_dim"]) != int(act_spec["dim"]):
        failures.append(f"Network output dim {layers[-1]['out_dim']} != action_spec.dim {act_spec['dim']}")
    if not math.isfinite(float(act_spec["scale"])) or float(act_spec["scale"]) <= 0.0:
        failures.append(f"Invalid action_spec.scale={act_spec['scale']}")
    if not math.isfinite(float(act_spec["clip"])) or float(act_spec["clip"]) <= 0.0:
        failures.append(f"Invalid action_spec.clip={act_spec['clip']}")
    if "default_pose" in manifest and not np.allclose(
        np.asarray(manifest["default_pose"], dtype=np.float64),
        np.asarray(robot_spec.default_pose, dtype=np.float64),
        atol=1e-5,
    ):
        failures.append("Manifest default_pose does not match robot.yaml default_pose")

    return failures


def gate_4_export_parity(
    pt_path: Path,
    json_path: Path,
    schema_path: Path,
    robot_yaml: Optional[Path] = None,
) -> List[str]:
    print(f"\n[GATE 4] Schema Validation & .pt <-> .json Export Parity ({json_path.name})")
    failures: List[str] = []

    if not json_path.exists():
        failures.append(f"JSON artifact missing: {json_path}")
        return failures
    if not pt_path.exists():
        failures.append(f"PyTorch checkpoint missing: {pt_path}")
        return failures

    artifact = json.loads(json_path.read_text(encoding="utf-8"))
    try:
        validate_policy_artifact(artifact, schema_path=schema_path)
    except Exception as exc:
        failures.append(f"Schema validation failed: {exc}")
        return failures

    failures.extend(_check_manifest_robot_parity(artifact["manifest"], robot_yaml))

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)

    obs_dim = sum(int(t["dim"]) for t in artifact["manifest"]["obs_spec"])
    rng = np.random.default_rng(1234)
    raw_obs = rng.normal(0.0, 2.0, size=(64, obs_dim)).astype(np.float32)

    out_json = _forward_json_mlp(artifact, raw_obs)
    out_pt = _forward_pt_actor(ckpt, raw_obs, manifest=artifact["manifest"])

    max_diff = float(np.max(np.abs(out_json - out_pt)))
    mean_diff = float(np.mean(np.abs(out_json - out_pt)))
    print(f"  obs_dim={obs_dim}, max_abs_diff={max_diff:.2e}, mean_abs_diff={mean_diff:.2e}")
    if max_diff >= 1e-5:
        failures.append(f".pt vs .json export parity failed: max_abs_diff={max_diff:.3e} >= 1e-5")

    sac_json = WORKSPACE_ROOT / "artifacts" / "policies" / "cad_compact" / "policy_nav_sac.json"
    if sac_json.exists():
        sac_art = json.loads(sac_json.read_text(encoding="utf-8"))
        try:
            validate_policy_artifact(sac_art, schema_path=schema_path)
            sac_obs = rng.normal(0.0, 1.0, size=(32, 90)).astype(np.float32)
            sac_out = _forward_json_mlp(sac_art, sac_obs)
            if sac_out.shape != (32, 6) or not np.all(np.isfinite(sac_out)):
                failures.append(f"policy_nav_sac.json invalid output shape/finite: {sac_out.shape}")
            else:
                print(f"  policy_nav_sac.json schema & 90D->6D forward OK")
        except Exception as exc:
            failures.append(f"policy_nav_sac.json schema validation failed: {exc}")
    return failures


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Spider Lab 4-Gate RL & Sim-to-Real CI")
    parser.add_argument("--pt", type=Path, default=DEFAULT_PT)
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--strict-report", action="store_true", help="Fail Gate 3 if any scenario pass_pct < 80%%")
    args = parser.parse_args(argv)

    all_failures: List[str] = []
    all_failures.extend(gate_1_mdp_and_sanity())
    all_failures.extend(gate_2_ppo_health())
    all_failures.extend(gate_3_locomotion_report_audit(args.report, strict=args.strict_report))
    all_failures.extend(gate_4_export_parity(args.pt, args.json, args.schema))

    print("\n" + "=" * 60)
    if all_failures:
        print(f"RL CI FAILED ({len(all_failures)} failure(s)):")
        for f in all_failures:
            print(f"  - {f}")
        return 1
    print("RL CI PASSED ALL 4 GATES.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
