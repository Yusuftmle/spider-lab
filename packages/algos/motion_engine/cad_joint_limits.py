"""
Generic CAD-Mesh Kinematic Clearance & Joint-Limit Abstraction Layer.

Provides a robot-agnostic `CadClearanceGuard` + `RobotCadProfile` layer that mounts
real 3D CAD meshes (`.glb` or `.stl`/`.obj`) onto any MuJoCo kinematic tree, sweeps
hinge joint groups against non-parent-child bodies via `cKDTree`, verifies that
MJCF XML / YAML joint limits stay within the collision-free CAD envelope
(`>= min_clearance_mm`), and optionally syncs those limits back to XML/YAML.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import trimesh
from scipy.spatial import cKDTree

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
HEXAPOD_CAD_DIR = WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "hexapod_cad"

# Standard GLTF/GLB (Y-up) -> MuJoCo local body frame (Z-up, +X forward)
DEFAULT_GLB_TO_MJ = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)


@dataclass(frozen=True)
class JointSweepSpec:
    """Defines how a joint group is swept for CAD self-collision clearance."""

    name: str
    joint_regex: str
    sweep_min_deg: float
    sweep_max_deg: float
    step_deg: float = 1.0
    symmetric: bool = True
    # Optional per-joint multiplier during sweep (e.g. +1/-1 for mirror or 0.4 for corner legs)
    sign_rules: Tuple[Tuple[str, float], ...] = ()
    # Optional coupled poses applied to other joints during the sweep: [{regex: deg}, ...]
    coupled_poses: Tuple[Dict[str, float], ...] = ()


@dataclass(frozen=True)
class RobotCadProfile:
    """Declarative CAD + MJCF/YAML binding for any articulated MuJoCo robot."""

    name: str
    xml_paths: Tuple[Path, ...]
    yaml_paths: Tuple[Path, ...]
    mesh_source: Path  # .glb scene or directory of .stl/.obj files
    # Maps MuJoCo body regex -> mesh prefix (in .glb) or relative filename (in mesh_dir)
    body_mesh_rules: Tuple[Tuple[str, str], ...]
    joint_sweeps: Tuple[JointSweepSpec, ...]
    min_clearance_mm: float = 5.0
    r_mesh_to_mj: np.ndarray = field(default_factory=lambda: DEFAULT_GLB_TO_MJ.copy())

    @staticmethod
    def from_json(json_path: Path) -> "RobotCadProfile":
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        base = json_path.parent
        sweeps = tuple(
            JointSweepSpec(
                name=s["name"],
                joint_regex=s["joint_regex"],
                sweep_min_deg=float(s["sweep_min_deg"]),
                sweep_max_deg=float(s["sweep_max_deg"]),
                step_deg=float(s.get("step_deg", 1.0)),
                symmetric=bool(s.get("symmetric", True)),
                sign_rules=tuple((r["regex"], float(r["scale"])) for r in s.get("sign_rules", ())),
                coupled_poses=tuple(s.get("coupled_poses", ())),
            )
            for s in raw["joint_sweeps"]
        )
        r_mat = np.asarray(raw.get("r_mesh_to_mj", DEFAULT_GLB_TO_MJ.tolist()), dtype=np.float64)
        return RobotCadProfile(
            name=raw["name"],
            xml_paths=tuple((base / p).resolve() for p in raw["xml_paths"]),
            yaml_paths=tuple((base / p).resolve() for p in raw.get("yaml_paths", [])),
            mesh_source=(base / raw["mesh_source"]).resolve(),
            body_mesh_rules=tuple((r["body_regex"], r["mesh_key"]) for r in raw["body_mesh_rules"]),
            joint_sweeps=sweeps,
            min_clearance_mm=float(raw.get("min_clearance_mm", 5.0)),
            r_mesh_to_mj=r_mat,
        )


@dataclass
class SweepResult:
    group_name: str
    joint_names: List[str]
    safe_min_deg: float
    safe_max_deg: float
    worst_clearance_mm: float
    worst_pair: Tuple[str, str]
    joint_limits_deg: Dict[str, Tuple[float, float]] = field(default_factory=dict)


class CadClearanceGuard:
    """Robot-agnostic CAD mesh clearance analyzer, CI checker, and XML/YAML limit syncer."""

    def __init__(self, profile: RobotCadProfile, samples_per_part: int = 3000, seed: int = 42) -> None:
        self.profile = profile
        self.samples_per_part = samples_per_part
        self.seed = seed
        self.model = mujoco.MjModel.from_xml_path(str(profile.xml_paths[0]))
        self.data = mujoco.MjData(self.model)

        self.hinge_joints: List[Tuple[int, str, int]] = []  # (jnt_id, name, qpos_adr)
        for i in range(self.model.njnt):
            if self.model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE:
                jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i) or f"j_{i}"
                self.hinge_joints.append((i, jname, int(self.model.jnt_qposadr[i])))

        self.bodies = self._bind_bodies()
        self.part_pts = self._load_mesh_points()

    def _bind_bodies(self) -> List[Tuple[int, str, str]]:
        bound: List[Tuple[int, str, str]] = []
        for bid in range(1, self.model.nbody):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            for pat, mesh_key in self.profile.body_mesh_rules:
                if re.fullmatch(pat, bname):
                    bound.append((bid, bname, mesh_key))
                    break
        if not bound:
            raise RuntimeError(f"No MuJoCo bodies matched body_mesh_rules for profile '{self.profile.name}'")
        return bound

    def _load_mesh_points(self) -> Dict[str, np.ndarray]:
        needed_keys = sorted({mk for _, _, mk in self.bodies})
        part_pts: Dict[str, np.ndarray] = {}
        src = self.profile.mesh_source
        r_mat = self.profile.r_mesh_to_mj

        if src.is_file() and src.suffix.lower() in (".glb", ".gltf"):
            scene = trimesh.load(str(src))
            for mk in needed_keys:
                meshes = [g for k, g in scene.geometry.items() if k == mk or k.startswith(mk + "__")]
                if not meshes:
                    raise RuntimeError(f"Mesh key '{mk}' not found in {src}")
                comb = trimesh.util.concatenate(meshes)
                comb.vertices = comb.vertices @ r_mat.T
                np.random.seed(self.seed)
                pts, _ = trimesh.sample.sample_surface(comb, self.samples_per_part)
                part_pts[mk] = np.asarray(pts, dtype=np.float64)
        elif src.is_dir():
            for mk in needed_keys:
                mp = src / mk
                if not mp.exists():
                    raise RuntimeError(f"Mesh file '{mp}' not found")
                mesh = trimesh.load(str(mp), force="mesh")
                mesh.vertices = mesh.vertices @ r_mat.T
                np.random.seed(self.seed)
                pts, _ = trimesh.sample.sample_surface(mesh, self.samples_per_part)
                part_pts[mk] = np.asarray(pts, dtype=np.float64)
        else:
            raise RuntimeError(f"Unsupported mesh_source: {src}")
        return part_pts

    def measure_clearance_mm(self, joint_deg_map: Dict[str, float]) -> Tuple[float, str, str]:
        """Measures minimum non-parent-child CAD mesh clearance (mm) at `joint_deg_map`."""
        self.data.qpos[:] = 0.0
        if self.model.nq >= 7 and self.model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE:
            self.data.qpos[2] = 0.30
            self.data.qpos[3] = 1.0
        for _, jname, qadr in self.hinge_joints:
            if jname in joint_deg_map:
                self.data.qpos[qadr] = math.radians(joint_deg_map[jname])
        mujoco.mj_forward(self.model, self.data)

        world_pts: Dict[str, np.ndarray] = {}
        world_trees: Dict[str, cKDTree] = {}
        for bid, bname, mk in self.bodies:
            pos = self.data.xpos[bid]
            rot = self.data.xmat[bid].reshape(3, 3)
            pts_w = self.part_pts[mk] @ rot.T + pos
            world_pts[bname] = pts_w
            world_trees[bname] = cKDTree(pts_w)

        min_d = float("inf")
        worst_a, worst_b = "", ""
        for i in range(len(self.bodies)):
            bi, name_i, _ = self.bodies[i]
            for j in range(i + 1, len(self.bodies)):
                bj, name_j, _ = self.bodies[j]
                if self.model.body_parentid[bi] == bj or self.model.body_parentid[bj] == bi:
                    continue
                dists, _ = world_trees[name_i].query(world_pts[name_j])
                d_mm = float(np.min(dists)) * 1000.0
                if d_mm < min_d:
                    min_d = d_mm
                    worst_a, worst_b = name_i, name_j
        return min_d, worst_a, worst_b

    def _apply_pose_rules(self, rules: Dict[str, float]) -> Dict[str, float]:
        pose: Dict[str, float] = {}
        for _, jname, _ in self.hinge_joints:
            for pat, val in rules.items():
                if re.fullmatch(pat, jname):
                    pose[jname] = float(val)
        return pose

    @staticmethod
    def _joint_scale(spec: JointSweepSpec, joint_name: str) -> float:
        for sr_pat, sr_val in spec.sign_rules:
            if re.fullmatch(sr_pat, joint_name):
                return float(sr_val)
        return 1.0

    def compute_safe_limits(self) -> List[SweepResult]:
        """Sweeps every configured `JointSweepSpec` and returns CAD-safe limits."""
        results: List[SweepResult] = []
        min_clr = self.profile.min_clearance_mm

        for spec in self.profile.joint_sweeps:
            if spec.step_deg <= 0.0:
                raise ValueError(f"Sweep '{spec.name}' step_deg must be > 0, got {spec.step_deg}")
            matched = [jn for _, jn, _ in self.hinge_joints if re.fullmatch(spec.joint_regex, jn)]
            if not matched:
                continue
            coupled_list = spec.coupled_poses if spec.coupled_poses else ({},)

            def _eval_angle(deg_val: float) -> Tuple[float, Tuple[str, str]]:
                worst_c = float("inf")
                worst_p = ("", "")
                for cp in coupled_list:
                    pose = self._apply_pose_rules(cp)
                    for jn in matched:
                        pose[jn] = deg_val * self._joint_scale(spec, jn)
                    c, a, b = self.measure_clearance_mm(pose)
                    if c < worst_c:
                        worst_c = c
                        worst_p = (a, b)
                return worst_c, worst_p

            if spec.symmetric:
                lo_mag = max(0.0, abs(spec.sweep_min_deg))
                hi_mag = max(lo_mag, abs(spec.sweep_max_deg))
                safe_mag: Optional[float] = None
                best_clr, best_pair = float("inf"), ("", "")
                last_c, last_p = float("inf"), ("", "")
                ang = lo_mag
                while ang <= hi_mag + 1e-6:
                    c, p = _eval_angle(ang)
                    if ang > 0.0:
                        c_neg, p_neg = _eval_angle(-ang)
                        if c_neg < c:
                            c, p = c_neg, p_neg
                    last_c, last_p = c, p
                    if c >= min_clr:
                        safe_mag = ang
                        if c < best_clr:
                            best_clr, best_pair = c, p
                    else:
                        break
                    ang += spec.step_deg
                if safe_mag is None:
                    raise RuntimeError(
                        f"Sweep '{spec.name}' failed: no angle in [{lo_mag:.1f}, {hi_mag:.1f}]deg "
                        f"meets min_clearance_mm={min_clr:.2f} (got {last_c:.2f}mm @ {last_p[0]}<->{last_p[1]})"
                    )
                safe_lo, safe_hi = -safe_mag, safe_mag
            else:
                lo_bound = min(spec.sweep_min_deg, spec.sweep_max_deg)
                hi_bound = max(spec.sweep_min_deg, spec.sweep_max_deg)
                anchor = min(max(0.0, lo_bound), hi_bound)
                safe_lo_opt: Optional[float] = None
                safe_hi_opt: Optional[float] = None
                best_clr, best_pair = float("inf"), ("", "")
                last_c, last_p = float("inf"), ("", "")
                ang = anchor
                while ang <= hi_bound + 1e-6:
                    c, p = _eval_angle(ang)
                    last_c, last_p = c, p
                    if c >= min_clr:
                        safe_hi_opt = ang
                        if safe_lo_opt is None:
                            safe_lo_opt = ang
                        if c < best_clr:
                            best_clr, best_pair = c, p
                    else:
                        break
                    ang += spec.step_deg
                if safe_lo_opt is not None:
                    ang = anchor - spec.step_deg
                    while ang >= lo_bound - 1e-6:
                        c, p = _eval_angle(ang)
                        if c >= min_clr:
                            safe_lo_opt = ang
                            if c < best_clr:
                                best_clr, best_pair = c, p
                        else:
                            break
                        ang -= spec.step_deg
                if safe_lo_opt is None or safe_hi_opt is None:
                    raise RuntimeError(
                        f"Sweep '{spec.name}' failed: no angle at anchor {anchor:.1f}deg in "
                        f"[{lo_bound:.1f}, {hi_bound:.1f}]deg meets min_clearance_mm={min_clr:.2f} "
                        f"(got {last_c:.2f}mm @ {last_p[0]}<->{last_p[1]})"
                    )
                safe_lo, safe_hi = safe_lo_opt, safe_hi_opt

            joint_limits: Dict[str, Tuple[float, float]] = {}
            for jn in matched:
                mult = self._joint_scale(spec, jn)
                lim_a, lim_b = safe_lo * mult, safe_hi * mult
                joint_limits[jn] = (min(lim_a, lim_b), max(lim_a, lim_b))
            results.append(
                SweepResult(spec.name, matched, safe_lo, safe_hi, best_clr, best_pair, joint_limits)
            )

        return results

    def verify_xml_limits(self, margin_deg: float = 0.5) -> Tuple[List[SweepResult], List[str]]:
        """Verifies that XML joint ranges lie inside CAD-safe limits."""
        sweeps = self.compute_safe_limits()
        failures: List[str] = []
        xml_ranges: Dict[str, Tuple[float, float]] = {}
        for _, jname, _ in self.hinge_joints:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            lo, hi = np.degrees(self.model.jnt_range[jid])
            xml_ranges[jname] = (float(lo), float(hi))

        for sr in sweeps:
            for jn in sr.joint_names:
                safe_lo, safe_hi = sr.joint_limits_deg.get(jn, (sr.safe_min_deg, sr.safe_max_deg))
                lo, hi = xml_ranges[jn]
                if lo < safe_lo - margin_deg or hi > safe_hi + margin_deg:
                    failures.append(
                        f"{jn} XML range [{lo:.1f}, {hi:.1f}]deg exceeds CAD-safe "
                        f"[{safe_lo:.1f}, {safe_hi:.1f}]deg (clr={sr.worst_clearance_mm:.2f}mm)"
                    )
        return sweeps, failures

    def sync_files(self, sweeps: Sequence[SweepResult]) -> List[Path]:
        """Writes CAD-safe limits into the profile's XML and YAML files."""
        j_limits: Dict[str, Tuple[float, float]] = {}
        for sr in sweeps:
            for jn in sr.joint_names:
                safe_lo, safe_hi = sr.joint_limits_deg.get(jn, (sr.safe_min_deg, sr.safe_max_deg))
                j_limits[jn] = (round(math.radians(safe_lo), 3), round(math.radians(safe_hi), 3))

        updated: List[Path] = []
        for xp in self.profile.xml_paths:
            if not xp.exists():
                continue
            raw_txt = xp.read_text(encoding="utf-8")
            tree = ET.parse(xp)
            root = tree.getroot()
            xml_changed = False
            for j_el in root.iter("joint"):
                jn = j_el.get("name")
                if jn in j_limits:
                    lo_r, hi_r = j_limits[jn]
                    new_range = f"{lo_r:.3f} {hi_r:.3f}"
                    if j_el.get("range") != new_range:
                        j_el.set("range", new_range)
                        xml_changed = True
            if xml_changed:
                tree.write(xp, encoding="utf-8", xml_declaration=raw_txt.lstrip().startswith("<?xml"))
                updated.append(xp)

        for yp in self.profile.yaml_paths:
            if not yp.exists():
                continue
            lines = yp.read_text(encoding="utf-8").splitlines(keepends=True)
            cur_joint = ""
            out_lines: List[str] = []
            for ln in lines:
                m_name = re.search(r"name:\s*([A-Za-z0-9_]+)", ln)
                if m_name:
                    cur_joint = m_name.group(1)
                if "limit:" in ln and cur_joint in j_limits:
                    lo_r, hi_r = j_limits[cur_joint]
                    ln = re.sub(r"limit:\s*\[[^\]]+\]", f"limit: [{lo_r:.3f}, {hi_r:.3f}]", ln)
                out_lines.append(ln)
            new_txt = "".join(out_lines)
            if new_txt != yp.read_text(encoding="utf-8"):
                yp.write_text(new_txt, encoding="utf-8")
                updated.append(yp)

        return updated


def get_builtin_profiles() -> Dict[str, RobotCadProfile]:
    """Built-in robot CAD profiles registered in the architecture."""
    hexapod_rules = (
        (r"torso", "torso"),
        (r"[LR][123]_yaw_link", "coxa"),
        (r"[LR][123]_hip_link", "femur"),
        (r"[LR][123]_knee_link", "tibia"),
    )
    hexapod_sweeps = (
        JointSweepSpec(
            name="coxa_yaw",
            joint_regex=r"[LR][123]_yaw",
            sweep_min_deg=28.0,
            sweep_max_deg=45.0,
            step_deg=1.0,
            symmetric=True,
            sign_rules=(
                (r"L1_yaw", -0.35),
                (r"R1_yaw", -0.35),
                (r"L2_yaw", -1.0),
                (r"R2_yaw", 1.0),
                (r"L3_yaw", 0.35),
                (r"R3_yaw", 0.35),
            ),
            coupled_poses=(
                {r"[LR]2_hip": -85.0, r"[LR]2_knee": -55.0, r"[LR][13]_hip": -35.0, r"[LR][13]_knee": 110.0},
                {r"[LR]2_hip": -60.0, r"[LR]2_knee": 128.0, r"[LR][13]_hip": -45.0, r"[LR][13]_knee": 128.0},
            ),
        ),
        JointSweepSpec(
            name="hip_pitch",
            joint_regex=r"[LR][123]_hip",
            sweep_min_deg=-100.3,
            sweep_max_deg=100.3,
            step_deg=5.0,
            symmetric=False,
            coupled_poses=(
                {r"[LR]1_yaw": -12.0, r"L2_yaw": -35.0, r"R2_yaw": 35.0, r"[LR]3_yaw": 12.0, r"[LR][123]_knee": 100.0},
                {r"[LR]1_yaw": 0.0, r"L2_yaw": 0.0, r"R2_yaw": 0.0, r"[LR]3_yaw": 0.0, r"[LR][123]_knee": 0.0},
            ),
        ),
        JointSweepSpec(
            name="femur_knee",
            joint_regex=r"[LR][123]_knee",
            sweep_min_deg=-120.0,
            sweep_max_deg=130.0,
            step_deg=5.0,
            symmetric=False,
            coupled_poses=(
                {r"[LR]1_yaw": -12.0, r"L2_yaw": -35.0, r"R2_yaw": 35.0, r"[LR]3_yaw": 12.0, r"[LR][123]_hip": -60.0},
            ),
        ),
    )
    return {
        "hexapod_compact": RobotCadProfile(
            name="hexapod_compact",
            xml_paths=(HEXAPOD_CAD_DIR / "model_cad_compact.xml",),
            yaml_paths=(HEXAPOD_CAD_DIR / "robot_cad_compact.yaml",),
            mesh_source=HEXAPOD_CAD_DIR / "hexapod_cad_compact.glb",
            body_mesh_rules=hexapod_rules,
            joint_sweeps=hexapod_sweeps,
            min_clearance_mm=5.0,
        ),
        "hexapod_pi5": RobotCadProfile(
            name="hexapod_pi5",
            xml_paths=(HEXAPOD_CAD_DIR / "model_cad_pi5.xml",),
            yaml_paths=(HEXAPOD_CAD_DIR / "robot_cad_pi5.yaml",),
            mesh_source=HEXAPOD_CAD_DIR / "hexapod_cad_pi5.glb",
            body_mesh_rules=hexapod_rules,
            joint_sweeps=hexapod_sweeps,
            min_clearance_mm=5.0,
        ),
    }


def main() -> int:
    profiles = get_builtin_profiles()
    parser = argparse.ArgumentParser(description="Generic CAD-Mesh Joint Limit Guard & Syncer")
    parser.add_argument("--profile", choices=sorted(profiles.keys()), default="hexapod_compact")
    parser.add_argument("--config", type=Path, default=None, help="Optional custom RobotCadProfile JSON path")
    parser.add_argument("--min-clearance-mm", type=float, default=None)
    parser.add_argument("--apply", action="store_true", help="Write CAD-safe limits into XML and YAML files")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if XML exceeds CAD-safe limits")
    args = parser.parse_args()

    profile = RobotCadProfile.from_json(args.config) if args.config else profiles[args.profile]
    if args.min_clearance_mm is not None:
        profile = RobotCadProfile(
            name=profile.name,
            xml_paths=profile.xml_paths,
            yaml_paths=profile.yaml_paths,
            mesh_source=profile.mesh_source,
            body_mesh_rules=profile.body_mesh_rules,
            joint_sweeps=profile.joint_sweeps,
            min_clearance_mm=args.min_clearance_mm,
            r_mesh_to_mj=profile.r_mesh_to_mj,
        )

    guard = CadClearanceGuard(profile)
    sweeps, failures = guard.verify_xml_limits()
    for sr in sweeps:
        print(
            f"[CAD GUARD:{profile.name}] {sr.group_name}: safe=[{sr.safe_min_deg:+.1f}, {sr.safe_max_deg:+.1f}]deg "
            f"(clr={sr.worst_clearance_mm:.2f}mm @ {sr.worst_pair[0]}<->{sr.worst_pair[1]})"
        )

    if args.apply:
        changed = guard.sync_files(sweeps)
        print(f"[CAD SYNC] Updated {len(changed)} file(s): {[p.name for p in changed]}")

    if args.check and failures:
        for f in failures:
            print(f"  FAIL: {f}")
        return 1
    if args.check:
        print(f"[CAD CHECK:{profile.name}] All XML joint ranges within CAD-safe envelope.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
