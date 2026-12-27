"""
Vectorized Dual -15° VL53L8CX ToF Cone + Rolling Odometry Elevation Memory & Foothold Geometry
==============================================================================================
1:1 mathematical mirror of `apps/web_demo/src/terrain.ts` (`UsarTerrainCourse.updateFromFrontTofRays`
and `computeElevationGrid`) vectorized in float32 NumPy for 512+ parallel MuJoCo RL environments.

Key capabilities:
  - Dual front VL53L8CX sensors at (+98 mm, ±19.8 mm, +4 mm), ±6° toe-out yaw, -15° pitch center
    (4 pitch rows [-37°, -24°, -11°, +2°] x 8 yaw cols [-21°..+21°] = 64 rays/env)
  - Full 3D body quaternion rotation so nose-up climb pitch and body roll tilt the ToF cone realistically
  - Analytic raycast against floor (z=0), optional pits, and static AABB/OBB boxes with coarse culling
  - Toroidal 2.5 cm rolling odometry map per env with direct (quality=2), 4-neighbor soft-fill (1),
    and startup footprint seed (3), plus age-decayed cell confidence in [0.0, 1.0]
  - Unseen-cell handling (confidence=0.0, delta_z=0.0) during sharp yaw turns, reverse, strafe, and
    riser/gap occlusion shadows
  - Foothold edge-gradient / edge-roughness query (`|∇z|` & local step discontinuity) for stable foot placement
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import numpy as np


def _build_local_tof_rays() -> Tuple[np.ndarray, np.ndarray]:
    """Builds the exact 64 local sensor origins (64, 3) and unit directions (64, 3) matching terrain.ts."""
    origins = np.zeros((64, 3), dtype=np.float32)
    dirs = np.zeros((64, 3), dtype=np.float32)
    deg2rad = math.pi / 180.0
    idx = 0
    for side in range(2):
        sign_y = 1.0 if side == 0 else -1.0  # Left (+Y), Right (-Y)
        lx0 = 0.098
        ly0 = sign_y * 0.0198
        lz0 = 0.004
        toe_yaw = sign_y * 6.0 * deg2rad
        for row in range(4):
            pitch_local = (-37.0 + row * 13.0) * deg2rad
            cpl = math.cos(pitch_local)
            spl = math.sin(pitch_local)
            for col in range(8):
                yaw_local = toe_yaw + (-21.0 + (col / 7.0) * 42.0) * deg2rad
                origins[idx, 0] = lx0
                origins[idx, 1] = ly0
                origins[idx, 2] = lz0
                dirs[idx, 0] = cpl * math.cos(yaw_local)
                dirs[idx, 1] = cpl * math.sin(yaw_local)
                dirs[idx, 2] = spl
                idx += 1
    return origins, dirs


def quat_to_rotmat_batch(quat: np.ndarray) -> np.ndarray:
    """Converts [w, x, y, z] unit quaternions (N, 4) to body->world rotation matrices (N, 3, 3)."""
    q = np.asarray(quat, dtype=np.float32)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    safe_q = np.where(norm > 1e-8, q / np.maximum(norm, 1e-8), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    w, x, y, z = safe_q[:, 0], safe_q[:, 1], safe_q[:, 2], safe_q[:, 3]

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    R = np.empty((q.shape[0], 3, 3), dtype=np.float32)
    R[:, 0, 0] = 1.0 - 2.0 * (yy + zz)
    R[:, 0, 1] = 2.0 * (xy - wz)
    R[:, 0, 2] = 2.0 * (xz + wy)
    R[:, 1, 0] = 2.0 * (xy + wz)
    R[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
    R[:, 1, 2] = 2.0 * (yz - wx)
    R[:, 2, 0] = 2.0 * (xz - wy)
    R[:, 2, 1] = 2.0 * (yz + wx)
    R[:, 2, 2] = 1.0 - 2.0 * (xx + yy)
    return R


def compute_foothold_edge_roughness(
    get_terrain_z_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    foot_x: np.ndarray,
    foot_y: np.ndarray,
    delta: float = 0.025,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes per-foot local step discontinuity (`edge_roughness`, meters) and central-difference
    slope magnitude (`grad_mag`, dimensionless) around each foot position `(N, K)`.

    Using max(|z(±δ) - z(0)|) in addition to central difference ensures narrow ridges and thin
    bricks (where z(+δ) == z(-δ) != z(0)) are still properly flagged as unstable edges.
    """
    z_c = get_terrain_z_fn(foot_x, foot_y)
    z_px = get_terrain_z_fn(foot_x + delta, foot_y)
    z_mx = get_terrain_z_fn(foot_x - delta, foot_y)
    z_py = get_terrain_z_fn(foot_x, foot_y + delta)
    z_my = get_terrain_z_fn(foot_x, foot_y - delta)

    edge_roughness = np.maximum.reduce(
        [
            np.abs(z_px - z_c),
            np.abs(z_mx - z_c),
            np.abs(z_py - z_c),
            np.abs(z_my - z_c),
        ]
    )
    inv_2d = 0.5 / max(delta, 1e-4)
    gx = (z_px - z_mx) * inv_2d
    gy = (z_py - z_my) * inv_2d
    grad_mag = np.hypot(gx, gy)
    return edge_roughness, grad_mag


class BatchedTofElevationMemory:
    """
    Vectorized dual -15° VL53L8CX raycaster + toroidal 2.5 cm rolling odometry memory for N envs.
    Matches `apps/web_demo/src/terrain.ts` geometry, noise, quantization, and confidence decay.
    """

    def __init__(
        self,
        num_envs: int,
        boxes: Optional[np.ndarray] = None,
        pits: Optional[np.ndarray] = None,
        mem_n: int = 128,
        mem_res: float = 0.025,
        tof_noise_sigma_m: float = 0.008,
        max_range_m: float = 0.92,
        valid_write_range_m: float = 0.88,
        max_age_s: float = 12.0,
        live_age_s: float = 0.16,
    ) -> None:
        self.num_envs = int(num_envs)
        self.mem_n = int(mem_n)
        self.mem_res = float(mem_res)
        self.inv_res = 1.0 / self.mem_res
        self.tof_noise_sigma_m = float(tof_noise_sigma_m)
        self.max_range_m = float(max_range_m)
        self.valid_write_range_m = float(valid_write_range_m)
        self.max_age_s = float(max_age_s)
        self.live_age_s = float(live_age_s)

        # Static obstacle boxes: (B, 6) = [cx, cy, hx, hy, top_z, yaw_rad]
        if boxes is not None and len(boxes) > 0:
            b_arr = np.asarray(boxes, dtype=np.float32)
            if b_arr.shape[1] == 5:
                zeros = np.zeros((b_arr.shape[0], 1), dtype=np.float32)
                b_arr = np.concatenate([b_arr, zeros], axis=1)
            self.boxes = b_arr.copy()
        else:
            self.boxes = np.zeros((0, 6), dtype=np.float32)

        self.box_cos = np.cos(self.boxes[:, 5]).astype(np.float32) if len(self.boxes) else np.zeros(0, dtype=np.float32)
        self.box_sin = np.sin(self.boxes[:, 5]).astype(np.float32) if len(self.boxes) else np.zeros(0, dtype=np.float32)
        # Coarse bounding radius for per-env culling
        self.box_bound_r = (
            np.hypot(self.boxes[:, 2], self.boxes[:, 3]).astype(np.float32) + self.max_range_m + 0.16
            if len(self.boxes)
            else np.zeros(0, dtype=np.float32)
        )

        # Optional pits: (P, 5) = [cx, cy, hx, hy, bottom_z]
        if pits is not None and len(pits) > 0:
            self.pits = np.asarray(pits, dtype=np.float32).copy()
        else:
            self.pits = np.zeros((0, 5), dtype=np.float32)

        # 64 local dual-ToF rays and 9x7=63 elevation grid points
        self.ray_origins_local, self.ray_dirs_local = _build_local_tof_rays()
        gx, gy = np.meshgrid(np.linspace(-0.10, 0.30, 9), np.linspace(-0.15, 0.15, 7), indexing="ij")
        self.grid_local_x = gx.reshape(-1).astype(np.float32)
        self.grid_local_y = gy.reshape(-1).astype(np.float32)

        # Precompute circular startup seed offsets (r = 8 cells = 20 cm radius, matching terrain.ts)
        seed_dx, seed_dy = [], []
        for dx in range(-8, 9):
            for dy in range(-8, 9):
                if dx * dx + dy * dy <= 64:
                    seed_dx.append(dx)
                    seed_dy.append(dy)
        self._seed_dx = np.array(seed_dx, dtype=np.int32)
        self._seed_dy = np.array(seed_dy, dtype=np.int32)

        # Toroidal memory arrays: (N, mem_n, mem_n)
        M = self.mem_n
        self.mem_ix = np.full((self.num_envs, M, M), -999999, dtype=np.int32)
        self.mem_iy = np.full((self.num_envs, M, M), -999999, dtype=np.int32)
        self.mem_z = np.zeros((self.num_envs, M, M), dtype=np.float32)
        self.mem_stamp = np.full((self.num_envs, M, M), -999.0, dtype=np.float32)
        # Quality: 0=empty, 1=softFill, 2=direct ToF, 3=startup seed
        self.mem_quality = np.zeros((self.num_envs, M, M), dtype=np.uint8)
        self.mem_last_time = np.full(self.num_envs, -999.0, dtype=np.float32)
        self.mem_seeded = np.zeros(self.num_envs, dtype=bool)
        # Per-env cadence countdown for realistic 15-25 Hz ToF updates during training
        self.tof_skip_counter = np.zeros(self.num_envs, dtype=np.int32)

    def reset_envs(
        self,
        env_ids: np.ndarray,
        torso_x: np.ndarray,
        torso_y: np.ndarray,
        sim_time: np.ndarray,
        seed_support_z: Optional[np.ndarray] = None,
    ) -> None:
        """Clears rolling memory for `env_ids` and seeds the 20 cm support footprint."""
        ids = np.asarray(env_ids, dtype=np.int32)
        if len(ids) == 0:
            return
        self.mem_ix[ids] = -999999
        self.mem_iy[ids] = -999999
        self.mem_z[ids] = 0.0
        self.mem_stamp[ids] = -999.0
        self.mem_quality[ids] = 0
        self.mem_seeded[ids] = True
        self.tof_skip_counter[ids] = 0

        tx = np.asarray(torso_x, dtype=np.float32)
        ty = np.asarray(torso_y, dtype=np.float32)
        st = np.asarray(sim_time, dtype=np.float32)
        tx = np.where(np.isfinite(tx), tx, 0.0)
        ty = np.where(np.isfinite(ty), ty, 0.0)
        st = np.where(np.isfinite(st), st, 0.0)
        self.mem_last_time[ids] = st

        if seed_support_z is None:
            base_z = np.zeros(len(ids), dtype=np.float32)
        else:
            sz = np.asarray(seed_support_z, dtype=np.float32)
            base_z = np.where(np.isfinite(sz), sz, 0.0)

        cix = np.floor(tx * self.inv_res + np.float32(0.5)).astype(np.int32)
        ciy = np.floor(ty * self.inv_res + np.float32(0.5)).astype(np.int32)
        ix = cix[:, None] + self._seed_dx[None, :]
        iy = ciy[:, None] + self._seed_dy[None, :]
        sx = np.mod(ix, self.mem_n)
        sy = np.mod(iy, self.mem_n)

        row_idx = ids[:, None]
        self.mem_ix[row_idx, sx, sy] = ix
        self.mem_iy[row_idx, sx, sy] = iy
        self.mem_z[row_idx, sx, sy] = base_z[:, None]
        self.mem_stamp[row_idx, sx, sy] = (st - 0.5)[:, None]
        self.mem_quality[row_idx, sx, sy] = 3

    def _raycast_subset(
        self,
        ox: np.ndarray,
        oy: np.ndarray,
        oz: np.ndarray,
        dx: np.ndarray,
        dy: np.ndarray,
        dz: np.ndarray,
        torso_x: np.ndarray,
        torso_y: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized analytic raycast for a subset of envs (K, 64). Returns (best_t, best_z)."""
        K = ox.shape[0]
        max_r = np.float32(self.max_range_m)
        best_t = np.full((K, 64), max_r, dtype=np.float32)
        best_z = oz + dz * max_r

        # 1. Floor (z = 0) + optional pits
        down_mask = dz < -1e-4
        safe_dz = np.where(down_mask, dz, np.float32(-1.0))
        t_floor = np.where(down_mask, -oz / safe_dz, max_r)
        floor_hit = down_mask & (t_floor > 0.02) & (t_floor < best_t)

        if len(self.pits) > 0 and np.any(floor_hit):
            hx_f = ox + dx * t_floor
            hy_f = oy + dy * t_floor
            in_any_pit = np.zeros((K, 64), dtype=bool)
            for p_idx in range(len(self.pits)):
                pcx, pcy, phx, phy, pbot = self.pits[p_idx]
                in_p = floor_hit & (np.abs(hx_f - pcx) <= phx) & (np.abs(hy_f - pcy) <= phy)
                if np.any(in_p):
                    t_pit = np.minimum(max_r, (pbot - oz) / safe_dz)
                    pit_hit = in_p & (t_pit > 0.02) & (t_pit < best_t)
                    best_t = np.where(pit_hit, t_pit, best_t)
                    best_z = np.where(pit_hit, oz + dz * t_pit, best_z)
                    in_any_pit |= in_p
            plain_floor = floor_hit & (~in_any_pit)
            best_t = np.where(plain_floor, t_floor, best_t)
            best_z = np.where(plain_floor, np.float32(0.0), best_z)
        else:
            best_t = np.where(floor_hit, t_floor, best_t)
            best_z = np.where(floor_hit, np.float32(0.0), best_z)

        # 2. Static AABB/OBB boxes with per-env coarse culling
        for bi in range(len(self.boxes)):
            top_z = self.boxes[bi, 4]
            if top_z <= 0.002:
                continue
            cx = self.boxes[bi, 0]
            cy = self.boxes[bi, 1]
            br = self.box_bound_r[bi]
            near = (np.abs(torso_x - cx) <= br) & (np.abs(torso_y - cy) <= br)
            if not np.any(near):
                continue

            e_idx = np.nonzero(near)[0]
            hx = self.boxes[bi, 2]
            hy = self.boxes[bi, 3]
            c = self.box_cos[bi]
            s = self.box_sin[bi]

            rx = ox[e_idx] - cx
            ry = oy[e_idx] - cy
            loz = oz[e_idx]
            ldz = dz[e_idx]
            if abs(float(s)) < 1e-6:
                lox = rx
                loy = ry
                ldx = dx[e_idx]
                ldy = dy[e_idx]
            else:
                dx_e = dx[e_idx]
                dy_e = dy[e_idx]
                lox = c * rx + s * ry
                loy = -s * rx + c * ry
                ldx = c * dx_e + s * dy_e
                ldy = -s * dx_e + c * dy_e

            bt_e = best_t[e_idx]
            tmin = np.full_like(bt_e, np.float32(0.02))
            tmax = bt_e.copy()
            valid = np.ones_like(bt_e, dtype=bool)

            # X slab
            par_x = np.abs(ldx) < 1e-6
            valid &= np.where(par_x, np.abs(lox) <= hx, True)
            inv_x = np.where(par_x, np.float32(1.0), np.float32(1.0) / np.where(par_x, np.float32(1.0), ldx))
            tx1 = (-hx - lox) * inv_x
            tx2 = (hx - lox) * inv_x
            tmin = np.where(par_x, tmin, np.maximum(tmin, np.minimum(tx1, tx2)))
            tmax = np.where(par_x, tmax, np.minimum(tmax, np.maximum(tx1, tx2)))
            valid &= tmin <= tmax

            # Y slab
            par_y = np.abs(ldy) < 1e-6
            valid &= np.where(par_y, np.abs(loy) <= hy, True)
            inv_y = np.where(par_y, np.float32(1.0), np.float32(1.0) / np.where(par_y, np.float32(1.0), ldy))
            ty1 = (-hy - loy) * inv_y
            ty2 = (hy - loy) * inv_y
            tmin = np.where(par_y, tmin, np.maximum(tmin, np.minimum(ty1, ty2)))
            tmax = np.where(par_y, tmax, np.minimum(tmax, np.maximum(ty1, ty2)))
            valid &= tmin <= tmax

            # Z slab (-0.02 .. top_z)
            par_z = np.abs(ldz) < 1e-6
            valid &= np.where(par_z, (loz >= -0.02) & (loz <= top_z), True)
            inv_z = np.where(par_z, np.float32(1.0), np.float32(1.0) / np.where(par_z, np.float32(1.0), ldz))
            tz1 = (np.float32(-0.02) - loz) * inv_z
            tz2 = (top_z - loz) * inv_z
            enter_top = (~par_z) & (tz1 > tz2)
            tz_min = np.minimum(tz1, tz2)
            tz_max = np.maximum(tz1, tz2)
            hit_top = enter_top & (tz_min > tmin)
            tmin = np.where(par_z, tmin, np.maximum(tmin, tz_min))
            tmax = np.where(par_z, tmax, np.minimum(tmax, tz_max))
            valid &= (tmin <= tmax) & (tmin > 0.02) & (tmin < bt_e)

            if np.any(valid):
                hz = loz + ldz * tmin
                if top_z > 0.14:
                    side_z = np.maximum(hz, np.float32(0.22))
                else:
                    side_z = np.maximum(hz, np.float32(top_z * 0.85))
                cand_z = np.where(hit_top, np.float32(top_z), side_z)
                best_t[e_idx] = np.where(valid, tmin, bt_e)
                best_z[e_idx] = np.where(valid, cand_z, best_z[e_idx])

        return best_t, best_z

    def _write_cells_batch(
        self,
        env_ids: np.ndarray,
        ix: np.ndarray,
        iy: np.ndarray,
        z_val: np.ndarray,
        stamp: np.ndarray,
        valid_mask: np.ndarray,
        quality: int,
    ) -> None:
        """Scatter-writes valid hits (K, M) into toroidal memory with ray-order-independent max tie-breaking."""
        finite_valid = valid_mask & np.isfinite(z_val)
        if not np.any(finite_valid):
            return
        k_idx, r_idx = np.nonzero(finite_valid)
        e = env_ids[k_idx]
        cx = ix[k_idx, r_idx]
        cy = iy[k_idx, r_idx]
        zv = z_val[k_idx, r_idx]
        st = stamp[k_idx]
        sx = np.mod(cx, self.mem_n)
        sy = np.mod(cy, self.mem_n)

        same = (self.mem_ix[e, sx, sy] == cx) & (self.mem_iy[e, sx, sy] == cy)
        dt = st - self.mem_stamp[e, sx, sy]
        prev_q = self.mem_quality[e, sx, sy]
        same_tick_same_q = same & (np.abs(dt) < 1e-6) & (prev_q == quality)

        if quality == 1:
            # Mirror terrain.ts Bug T2 fix:
            # 1) Never overwrite fresh direct ToF hits (quality=2, age < 0.50 s)
            # 2) Never smear a higher deck/edge value over a deeper measured gap/pit cell
            # 3) Never overwrite fresh (< 0.35 s) cells from prior ticks
            has_prev = same & (prev_q > 0)
            prev_z_chk = self.mem_z[e, sx, sy]
            blocked = (
                (has_prev & (prev_q == 2) & (dt < 0.50))
                | (has_prev & (dt >= -0.01) & (dt <= 12.0) & (prev_z_chk < zv - np.float32(0.045)))
                | (has_prev & (~same_tick_same_q) & (dt < 0.35))
            )
            keep = ~blocked
            if not np.any(keep):
                return
            e, sx, sy, cx, cy, zv, st, same_tick_same_q = (
                e[keep], sx[keep], sy[keep], cx[keep], cy[keep], zv[keep], st[keep], same_tick_same_q[keep]
            )

        # Preserve existing mem_z for same-tick same-quality re-writes
        prev_z = self.mem_z[e, sx, sy].copy()
        self.mem_ix[e, sx, sy] = cx
        self.mem_iy[e, sx, sy] = cy
        self.mem_stamp[e, sx, sy] = st
        self.mem_quality[e, sx, sy] = quality
        if quality == 1:
            # Same-tick smear collision: prefer deeper/lower zVal so gap/drop cells are never masked upward
            self.mem_z[e, sx, sy] = np.where(same_tick_same_q, prev_z, np.float32(1e9))
            np.minimum.at(self.mem_z, (e, sx, sy), zv)
        else:
            self.mem_z[e, sx, sy] = np.where(same_tick_same_q, prev_z, np.float32(-1e9))
            np.maximum.at(self.mem_z, (e, sx, sy), zv)

    def update_from_front_tof_rays(
        self,
        torso_pos: np.ndarray,
        torso_quat: np.ndarray,
        sim_time: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        add_noise: bool = True,
        ray_dropout_prob: float = 0.05,
        cadence_randomize: bool = False,
        env_ids: Optional[np.ndarray] = None,
    ) -> None:
        """
        Casts 64 rays from the dual -15° front VL53L8CX sensors and updates rolling odometry memory.
        Supports optional realistic 15-25 Hz cadence randomization and 5% ray dropout during training.
        """
        ids = np.arange(self.num_envs, dtype=np.int32) if env_ids is None else np.asarray(env_ids, dtype=np.int32)
        if len(ids) == 0:
            return

        pos = np.asarray(torso_pos[ids], dtype=np.float32)
        quat = np.asarray(torso_quat[ids], dtype=np.float32)
        st = np.asarray(sim_time[ids], dtype=np.float32)

        # Guard non-finite poses
        finite_env = np.all(np.isfinite(pos), axis=-1) & np.all(np.isfinite(quat), axis=-1) & np.isfinite(st)
        if not np.any(finite_env):
            return
        ids = ids[finite_env]
        pos = pos[finite_env]
        quat = quat[finite_env]
        st = st[finite_env]

        # Backward time jump auto-reset guard
        back_jump = self.mem_seeded[ids] & (st < self.mem_last_time[ids] - 0.05)
        if np.any(back_jump):
            bj_idx = np.nonzero(back_jump)[0]
            self.reset_envs(ids[bj_idx], pos[bj_idx, 0], pos[bj_idx, 1], st[bj_idx])

        # Auto-seed any unseeded envs
        unseeded = ~self.mem_seeded[ids]
        if np.any(unseeded):
            us_idx = np.nonzero(unseeded)[0]
            self.reset_envs(ids[us_idx], pos[us_idx, 0], pos[us_idx, 1], st[us_idx])

        # Always advance mem_last_time so age calculations stay exact even when cadence skips a scan
        self.mem_last_time[ids] = st

        # Realistic 15-25 Hz ToF frame cadence during training
        if cadence_randomize and rng is not None:
            due = self.tof_skip_counter[ids] <= 0
            self.tof_skip_counter[ids] = np.where(
                due,
                rng.integers(1, 3, size=len(ids), dtype=np.int32),  # next scan in 2-3 policy ticks (16.7-25 Hz)
                self.tof_skip_counter[ids] - 1,
            )
            if not np.any(due):
                return
            ids = ids[due]
            pos = pos[due]
            quat = quat[due]
            st = st[due]

        R = quat_to_rotmat_batch(quat)  # (K, 3, 3)
        # Transform local origins (64, 3) and dirs (64, 3) to world frame (K, 64, 3)
        orig_w = pos[:, None, :] + np.einsum("nij,rj->nri", R, self.ray_origins_local)
        dirs_w = np.einsum("nij,rj->nri", R, self.ray_dirs_local)

        ox, oy, oz = orig_w[:, :, 0], orig_w[:, :, 1], orig_w[:, :, 2]
        dx, dy, dz = dirs_w[:, :, 0], dirs_w[:, :, 1], dirs_w[:, :, 2]

        best_t, best_z = self._raycast_subset(ox, oy, oz, dx, dy, dz, pos[:, 0], pos[:, 1])
        valid = best_t < self.valid_write_range_m

        if add_noise and rng is not None:
            if ray_dropout_prob > 0.0:
                valid &= rng.random(best_t.shape) >= ray_dropout_prob
            noisy_z = best_z + rng.normal(0.0, self.tof_noise_sigma_m, size=best_z.shape).astype(np.float32)
        else:
            noisy_z = best_z

        hx = ox + dx * best_t
        hy = oy + dy * best_t
        ix = np.floor(hx * self.inv_res + np.float32(0.5)).astype(np.int32)
        iy = np.floor(hy * self.inv_res + np.float32(0.5)).astype(np.int32)

        # Pass 1: direct hits (quality=2)
        self._write_cells_batch(ids, ix, iy, noisy_z, st, valid, quality=2)
        # Pass 2: all 4-neighbor soft-fills together (quality=1) so same-tick soft-fills take max height
        ix_nb = np.concatenate([ix + 1, ix - 1, ix, ix], axis=1)
        iy_nb = np.concatenate([iy, iy, iy + 1, iy - 1], axis=1)
        z_nb = np.concatenate([noisy_z, noisy_z, noisy_z, noisy_z], axis=1)
        v_nb = np.concatenate([valid, valid, valid, valid], axis=1)
        self._write_cells_batch(ids, ix_nb, iy_nb, z_nb, st, v_nb, quality=1)

    def query_elevation_grid(
        self,
        torso_pos: np.ndarray,
        yaw_rad: np.ndarray,
        min_clamp: float = -0.22,
        max_clamp: float = 0.35,
        rng: Optional[np.random.Generator] = None,
        add_odom_drift: bool = False,
        mem_dropout_prob: float = 0.0,
        pitch_rad: Optional[np.ndarray] = None,
        roll_rad: Optional[np.ndarray] = None,
        support_ground_z: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Queries the 9x7 = 63-point body-centered elevation grid and cell confidence `[0, 1]`
        from rolling odometry memory. Unseen/expired cells return `delta_z = 0.0`, `conf = 0.0`.
        """
        pos = np.asarray(torso_pos, dtype=np.float32)
        yaw = np.asarray(yaw_rad, dtype=np.float32)
        safe_tx = np.where(np.isfinite(pos[:, 0]), pos[:, 0], np.float32(0.0))
        safe_ty = np.where(np.isfinite(pos[:, 1]), pos[:, 1], np.float32(0.0))
        safe_tz = np.where(np.isfinite(pos[:, 2]), pos[:, 2], np.float32(0.06))
        safe_yaw = np.where(np.isfinite(yaw), yaw, np.float32(0.0))

        cy = np.cos(safe_yaw)
        sy = np.sin(safe_yaw)
        wx = safe_tx[:, None] + cy[:, None] * self.grid_local_x[None, :] - sy[:, None] * self.grid_local_y[None, :]
        wy = safe_ty[:, None] + sy[:, None] * self.grid_local_x[None, :] + cy[:, None] * self.grid_local_y[None, :]

        if add_odom_drift and rng is not None:
            # Small per-env odometry drift jitter (+/- 8 mm) simulating real IMU/wheel odom error
            drift_x = rng.normal(0.0, 0.006, size=(self.num_envs, 1)).astype(np.float32)
            drift_y = rng.normal(0.0, 0.006, size=(self.num_envs, 1)).astype(np.float32)
            wx = wx + drift_x
            wy = wy + drift_y

        ix = np.floor(wx * self.inv_res + np.float32(0.5)).astype(np.int32)
        iy = np.floor(wy * self.inv_res + np.float32(0.5)).astype(np.int32)
        sx = np.mod(ix, self.mem_n)
        syi = np.mod(iy, self.mem_n)

        row_idx = np.arange(self.num_envs, dtype=np.int32)[:, None]
        stored_ix = self.mem_ix[row_idx, sx, syi]
        stored_iy = self.mem_iy[row_idx, sx, syi]
        stored_z = self.mem_z[row_idx, sx, syi]
        stored_stamp = self.mem_stamp[row_idx, sx, syi]
        stored_q = self.mem_quality[row_idx, sx, syi]

        age = self.mem_last_time[:, None] - stored_stamp
        seen = (
            self.mem_seeded[:, None]
            & (stored_ix == ix)
            & (stored_iy == iy)
            & (age >= -0.01)
            & (age <= self.max_age_s)
        )

        if mem_dropout_prob > 0.0 and rng is not None:
            # Random stale memory cell dropouts so policy handles partial blindness gracefully
            drop_mask = (age > self.live_age_s) & (rng.random(seen.shape) < mem_dropout_prob)
            seen &= ~drop_mask

        if support_ground_z is not None:
            sgz = np.asarray(support_ground_z, dtype=np.float32)
            base_ref_z = np.where(np.isfinite(sgz), sgz, safe_tz - np.float32(0.060))[:, None]
        else:
            base_ref_z = safe_tz[:, None] - np.float32(0.060)

        ref_z_at_point = base_ref_z
        if pitch_rad is not None or roll_rad is not None:
            p_arr = np.asarray(pitch_rad, dtype=np.float32) if pitch_rad is not None else np.zeros(self.num_envs, dtype=np.float32)
            r_arr = np.asarray(roll_rad, dtype=np.float32) if roll_rad is not None else np.zeros(self.num_envs, dtype=np.float32)
            safe_p = np.where(np.isfinite(p_arr), p_arr, np.float32(0.0))
            safe_r = np.where(np.isfinite(r_arr), r_arr, np.float32(0.0))
            ref_z_at_point = (
                base_ref_z
                - np.sin(safe_p)[:, None] * self.grid_local_x[None, :]
                + (np.cos(safe_p) * np.sin(safe_r))[:, None] * self.grid_local_y[None, :]
            )

        ground_z = np.where(seen, stored_z, ref_z_at_point)
        raw_delta = np.where(np.isfinite(ground_z), ground_z - ref_z_at_point, np.float32(0.0))
        quantized = np.floor(raw_delta * np.float32(1000.0) + np.float32(0.5)) * np.float32(0.001)
        delta_elev = np.clip(quantized, np.float32(min_clamp), np.float32(max_clamp)).astype(np.float32)

        age_clamped = np.maximum(np.float32(0.0), age)
        age_factor = np.where(
            age_clamped <= self.live_age_s,
            np.float32(1.0),
            np.maximum(np.float32(0.10), np.exp(-(age_clamped - np.float32(self.live_age_s)) / np.float32(3.5))),
        )
        q_mult = np.where(
            stored_q == 2,
            np.float32(1.0),
            np.where(stored_q == 1, np.float32(0.80), np.float32(0.50)),
        )
        conf = np.where(seen, np.clip(q_mult * age_factor, np.float32(0.0), np.float32(1.0)), np.float32(0.0)).astype(np.float32)
        return delta_elev, conf
