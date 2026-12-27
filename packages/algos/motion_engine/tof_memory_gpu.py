"""
GPU-Accelerated Dual -15° VL53L8CX ToF Cone + Rolling Odometry Memory, Side/Ceil Clearances & Foothold Engine
=============================================================================================================
PyTorch (CUDA / CPU) 1:1 mathematical mirror of `packages/algos/motion_engine/tof_memory.py` and
`apps/web_demo/src/terrain.ts`, eliminating Python per-box loops and `np.maximum.at` scatter bottlenecks:
  - Single-kernel `(K, 64, B)` slab raycasting against static AABB/OBB boxes + floor + pits
  - Fast `scatter_reduce_('amax')` toroidal `(N, 128, 128)` rolling odometry memory updates
  - Vectorized Side-Left, Side-Right, and Overhead-Ceiling ToF clearance raycaster (`tof_clearances`, 3D)
  - Vectorized exact terrain height & foothold edge-roughness (`|∇z|` & local step discontinuity) on GPU
"""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import numpy as np
import torch

from packages.algos.motion_engine.tof_memory import _build_local_tof_rays


def _js_round_torch(x: torch.Tensor) -> torch.Tensor:
    """Matches JavaScript `Math.round(x)` (`floor(x + 0.5)`)."""
    return torch.floor(x + 0.5)


def quat_to_rotmat_torch(quat: torch.Tensor) -> torch.Tensor:
    """Converts `[w, x, y, z]` unit quaternions `(N, 4)` to body->world rotation matrices `(N, 3, 3)`."""
    q = quat.to(dtype=torch.float32)
    finite = torch.all(torch.isfinite(q), dim=-1, keepdim=True)
    q = torch.where(finite, q, torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=q.device))
    norm = torch.linalg.norm(q, dim=-1, keepdim=True)
    default_q = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=q.device)
    safe_q = torch.where(norm > 1e-8, q / torch.clamp(norm, min=1e-8), default_q)
    w, x, y, z = safe_q[:, 0], safe_q[:, 1], safe_q[:, 2], safe_q[:, 3]

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    R = torch.empty((q.shape[0], 3, 3), dtype=torch.float32, device=q.device)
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


class GpuExactTerrainQuery:
    """
    Vectorized GPU evaluator for exact terrain top-Z and foothold edge roughness across
    axis-aligned, yaw-rotated (OBB), or roll/pitch-tilted slabs.
    Slab format `(S, 8)`: `[cx, cy, hx, hy, top_z, yaw_rad, roll_rad, pitch_rad]`.
    """

    def __init__(self, slabs: Optional[np.ndarray], device: Union[str, torch.device] = "cuda") -> None:
        self.device = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
        if slabs is not None and len(slabs) > 0:
            arr = np.asarray(slabs, dtype=np.float32)
            if arr.shape[1] < 8:
                pad = np.zeros((arr.shape[0], 8 - arr.shape[1]), dtype=np.float32)
                arr = np.concatenate([arr, pad], axis=1)
            t = torch.tensor(arr[:, :8], dtype=torch.float32, device=self.device)
        else:
            t = torch.zeros((0, 8), dtype=torch.float32, device=self.device)

        self.num_slabs = int(t.shape[0])
        self.cx = t[:, 0]
        self.cy = t[:, 1]
        self.hx = t[:, 2]
        self.hy = t[:, 3]
        self.top_z = t[:, 4]
        self.cos_y = torch.cos(t[:, 5])
        self.sin_y = torch.sin(t[:, 5])
        self.tan_r = torch.tan(t[:, 6])
        self.tan_p = torch.tan(t[:, 7])
        self.has_tilt = bool(torch.any((torch.abs(t[:, 6]) > 1e-5) | (torch.abs(t[:, 7]) > 1e-5)).item()) if self.num_slabs else False

    @torch.no_grad()
    def get_terrain_z_torch(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Evaluates exact physical terrain Z for arbitrary shape `(...)` tensors on `self.device`."""
        orig_shape = x.shape
        if self.num_slabs == 0:
            return torch.zeros(orig_shape, dtype=torch.float32, device=self.device)

        xf = x.reshape(-1, 1).to(device=self.device, dtype=torch.float32)
        yf = y.reshape(-1, 1).to(device=self.device, dtype=torch.float32)
        dx = xf - self.cx[None, :]
        dy = yf - self.cy[None, :]
        lx = self.cos_y[None, :] * dx + self.sin_y[None, :] * dy
        ly = -self.sin_y[None, :] * dx + self.cos_y[None, :] * dy
        inside = (torch.abs(lx) <= self.hx[None, :]) & (torch.abs(ly) <= self.hy[None, :])

        if self.has_tilt:
            slab_z = torch.clamp(self.top_z[None, :] + self.tan_r[None, :] * ly - self.tan_p[None, :] * lx, min=0.0)
        else:
            slab_z = self.top_z[None, :]

        cand = torch.where(inside, slab_z, torch.zeros(1, dtype=torch.float32, device=self.device))
        out = torch.amax(cand, dim=-1)
        return out.reshape(orig_shape)

    @torch.no_grad()
    def get_terrain_z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        xt = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        yt = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        return self.get_terrain_z_torch(xt, yt).cpu().numpy()

    @torch.no_grad()
    def compute_foothold_edge_roughness(
        self,
        foot_x: Union[np.ndarray, torch.Tensor],
        foot_y: Union[np.ndarray, torch.Tensor],
        delta: float = 0.025,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Single-batch GPU evaluation of 5-point foothold discontinuity & slope magnitude."""
        fx = torch.as_tensor(foot_x, dtype=torch.float32, device=self.device)
        fy = torch.as_tensor(foot_y, dtype=torch.float32, device=self.device)
        d = float(delta)
        pts_x = torch.stack([fx, fx + d, fx - d, fx, fx], dim=0)
        pts_y = torch.stack([fy, fy, fy, fy + d, fy - d], dim=0)
        z_all = self.get_terrain_z_torch(pts_x, pts_y)
        z_c, z_px, z_mx, z_py, z_my = z_all[0], z_all[1], z_all[2], z_all[3], z_all[4]

        edge_rough = torch.maximum(
            torch.maximum(torch.abs(z_px - z_c), torch.abs(z_mx - z_c)),
            torch.maximum(torch.abs(z_py - z_c), torch.abs(z_my - z_c)),
        )
        inv_2d = 0.5 / max(d, 1e-4)
        gx = (z_px - z_mx) * inv_2d
        gy = (z_py - z_my) * inv_2d
        grad_mag = torch.hypot(gx, gy)
        return edge_rough.cpu().numpy(), grad_mag.cpu().numpy()


class TorchBatchedTofElevationMemory:
    """
    GPU-accelerated dual -15° VL53L8CX raycaster + toroidal 2.5 cm rolling odometry memory
    + 3D side/ceiling ToF clearance simulator (`[clear_left, clear_right, clear_ceil]`).
    """

    def __init__(
        self,
        num_envs: int,
        boxes: Optional[np.ndarray] = None,
        pits: Optional[np.ndarray] = None,
        ceilings: Optional[np.ndarray] = None,
        device: Union[str, torch.device] = "cuda",
        mem_n: int = 128,
        mem_res: float = 0.025,
        tof_noise_sigma_m: float = 0.008,
        max_range_m: float = 0.92,
        valid_write_range_m: float = 0.88,
        max_age_s: float = 12.0,
        live_age_s: float = 0.16,
    ) -> None:
        self.device = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
        self.num_envs = int(num_envs)
        self.mem_n = int(mem_n)
        self.mem_res = float(mem_res)
        self.inv_res = 1.0 / self.mem_res
        self.tof_noise_sigma_m = float(tof_noise_sigma_m)
        self.max_range_m = float(max_range_m)
        self.valid_write_range_m = float(valid_write_range_m)
        self.max_age_s = float(max_age_s)
        self.live_age_s = float(live_age_s)

        # Static floor/wall boxes: (B, 6) = [cx, cy, hx, hy, top_z, yaw_rad]
        if boxes is not None and len(boxes) > 0:
            b_arr = np.asarray(boxes, dtype=np.float32)
            if b_arr.shape[1] == 5:
                b_arr = np.concatenate([b_arr, np.zeros((b_arr.shape[0], 1), dtype=np.float32)], axis=1)
            if b_arr.shape[1] == 6:
                b_arr = np.concatenate([b_arr, np.full((b_arr.shape[0], 1), -0.02, dtype=np.float32)], axis=1)
            b_arr = b_arr[b_arr[:, 4] > 0.002]
            b_t = torch.tensor(b_arr[:, :7], dtype=torch.float32, device=self.device) if len(b_arr) else torch.zeros((0, 7), dtype=torch.float32, device=self.device)
        else:
            b_t = torch.zeros((0, 7), dtype=torch.float32, device=self.device)

        self.num_boxes = int(b_t.shape[0])
        self.box_cx = b_t[:, 0]
        self.box_cy = b_t[:, 1]
        self.box_hx = b_t[:, 2]
        self.box_hy = b_t[:, 3]
        self.box_top_z = b_t[:, 4]
        self.box_cos = torch.cos(b_t[:, 5])
        self.box_sin = torch.sin(b_t[:, 5])
        self.box_bottom_z = b_t[:, 6]
        self.box_bound_r = torch.hypot(self.box_hx, self.box_hy) + self.max_range_m + 0.16

        # Tall walls (> 13 cm) also reflect side horizontal ToF sensors (`clear_left`, `clear_right`)
        if self.num_boxes > 0:
            wall_mask = self.box_top_z >= 0.13
            self.side_cx = self.box_cx[wall_mask]
            self.side_cy = self.box_cy[wall_mask]
            self.side_hx = self.box_hx[wall_mask]
            self.side_hy = self.box_hy[wall_mask]
            self.side_cos = self.box_cos[wall_mask]
            self.side_sin = self.box_sin[wall_mask]
            self.num_side_walls = int(self.side_cx.shape[0])
        else:
            self.side_cx = self.side_cy = self.side_hx = self.side_hy = self.side_cos = self.side_sin = torch.zeros(0, dtype=torch.float32, device=self.device)
            self.num_side_walls = 0

        # Optional pits: (P, 5) = [cx, cy, hx, hy, bottom_z]
        if pits is not None and len(pits) > 0:
            p_t = torch.tensor(np.asarray(pits, dtype=np.float32)[:, :5], dtype=torch.float32, device=self.device)
        else:
            p_t = torch.zeros((0, 5), dtype=torch.float32, device=self.device)
        self.num_pits = int(p_t.shape[0])
        self.pits = p_t

        # Optional overhead ceilings: (C, 6) = [cx, cy, hx, hy, bottom_z, yaw_rad]
        if ceilings is not None and len(ceilings) > 0:
            c_arr = np.asarray(ceilings, dtype=np.float32)
            if c_arr.shape[1] == 5:
                c_arr = np.concatenate([c_arr, np.zeros((c_arr.shape[0], 1), dtype=np.float32)], axis=1)
            c_t = torch.tensor(c_arr[:, :6], dtype=torch.float32, device=self.device)
        else:
            c_t = torch.zeros((0, 6), dtype=torch.float32, device=self.device)
        self.num_ceils = int(c_t.shape[0])
        self.ceil_cx = c_t[:, 0]
        self.ceil_cy = c_t[:, 1]
        self.ceil_hx = c_t[:, 2]
        self.ceil_hy = c_t[:, 3]
        self.ceil_bot_z = c_t[:, 4]
        self.ceil_cos = torch.cos(c_t[:, 5])
        self.ceil_sin = torch.sin(c_t[:, 5])

        # Local 64 front ToF rays & 63 elevation query offsets
        ro_np, rd_np = _build_local_tof_rays()
        self.ray_origins_local = torch.tensor(ro_np, dtype=torch.float32, device=self.device)
        self.ray_dirs_local = torch.tensor(rd_np, dtype=torch.float32, device=self.device)

        gx, gy = np.meshgrid(np.linspace(-0.10, 0.30, 9), np.linspace(-0.15, 0.15, 7), indexing="ij")
        self.grid_local_x = torch.tensor(gx.reshape(-1), dtype=torch.float32, device=self.device)
        self.grid_local_y = torch.tensor(gy.reshape(-1), dtype=torch.float32, device=self.device)

        # Side ToF local cone matching `renderer.ts:getSideAndCeilingToF` 1:1:
        # 2 longitudinal offsets `[+0.06, -0.11]` x 4 yaw offsets `[-0.26, 0.0, +0.26, +0.65 fwd]` = 8 rays/side
        self.side_ahead_offs = torch.tensor([0.06, -0.11], dtype=torch.float32, device=self.device)
        left_angs = [math.pi * 0.5 + a for a in (0.26, 0.0, -0.26, -0.65)]   # +Y_body tilted toward +X_body by -0.65
        right_angs = [-math.pi * 0.5 + a for a in (-0.26, 0.0, 0.26, 0.65)]  # -Y_body tilted toward +X_body by +0.65
        self.side_left_dirs = torch.tensor(
            [[math.cos(a), math.sin(a)] for a in left_angs], dtype=torch.float32, device=self.device
        )  # (4, 2)
        self.side_right_dirs = torch.tensor(
            [[math.cos(a), math.sin(a)] for a in right_angs], dtype=torch.float32, device=self.device
        )  # (4, 2)
        # Ceiling lookahead offsets in body XY matching `min(clearCeil, clearCeilAhead)` (-0.10 .. +0.44 m)
        self.ceil_probe_lx = torch.tensor([-0.10, 0.0, 0.12, 0.24, 0.36, 0.44, 0.10, 0.10], dtype=torch.float32, device=self.device)
        self.ceil_probe_ly = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.08, -0.08], dtype=torch.float32, device=self.device)

        # Circular 20 cm startup seed offsets (r = 8 cells)
        seed_dx, seed_dy = [], []
        for dx in range(-8, 9):
            for dy in range(-8, 9):
                if dx * dx + dy * dy <= 64:
                    seed_dx.append(dx)
                    seed_dy.append(dy)
        self._seed_dx = torch.tensor(seed_dx, dtype=torch.int32, device=self.device)
        self._seed_dy = torch.tensor(seed_dy, dtype=torch.int32, device=self.device)

        # Toroidal rolling memory on device: (N, M, M)
        M = self.mem_n
        self.mem_ix = torch.full((self.num_envs, M, M), -999999, dtype=torch.int32, device=self.device)
        self.mem_iy = torch.full((self.num_envs, M, M), -999999, dtype=torch.int32, device=self.device)
        self.mem_z = torch.zeros((self.num_envs, M, M), dtype=torch.float32, device=self.device)
        self.mem_stamp = torch.full((self.num_envs, M, M), -999.0, dtype=torch.float32, device=self.device)
        self.mem_quality = torch.zeros((self.num_envs, M, M), dtype=torch.uint8, device=self.device)
        self.mem_last_time = torch.full((self.num_envs,), -999.0, dtype=torch.float32, device=self.device)
        self.mem_seeded = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self.tof_skip_counter = torch.zeros((self.num_envs,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def reset_envs(
        self,
        env_ids: Union[np.ndarray, torch.Tensor],
        torso_x: Union[np.ndarray, torch.Tensor],
        torso_y: Union[np.ndarray, torch.Tensor],
        sim_time: Union[np.ndarray, torch.Tensor],
        seed_support_z: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> None:
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if ids.numel() == 0:
            return
        self.mem_ix[ids] = -999999
        self.mem_iy[ids] = -999999
        self.mem_z[ids] = 0.0
        self.mem_stamp[ids] = -999.0
        self.mem_quality[ids] = 0
        self.mem_seeded[ids] = True
        self.tof_skip_counter[ids] = 0

        tx = torch.as_tensor(torso_x, dtype=torch.float32, device=self.device)
        ty = torch.as_tensor(torso_y, dtype=torch.float32, device=self.device)
        st = torch.as_tensor(sim_time, dtype=torch.float32, device=self.device)
        tx = torch.where(torch.isfinite(tx), tx, torch.zeros_like(tx))
        ty = torch.where(torch.isfinite(ty), ty, torch.zeros_like(ty))
        st = torch.where(torch.isfinite(st), st, torch.zeros_like(st))
        self.mem_last_time[ids] = st

        if seed_support_z is None:
            base_z = torch.zeros(ids.numel(), dtype=torch.float32, device=self.device)
        else:
            sz = torch.as_tensor(seed_support_z, dtype=torch.float32, device=self.device)
            base_z = torch.where(torch.isfinite(sz), sz, torch.zeros_like(sz))

        cix = _js_round_torch(tx * self.inv_res).to(torch.int32)
        ciy = _js_round_torch(ty * self.inv_res).to(torch.int32)
        ix = cix[:, None] + self._seed_dx[None, :]
        iy = ciy[:, None] + self._seed_dy[None, :]
        sx = torch.remainder(ix, self.mem_n).to(torch.long)
        sy = torch.remainder(iy, self.mem_n).to(torch.long)

        row_idx = ids[:, None].expand_as(sx)
        self.mem_ix[row_idx, sx, sy] = ix
        self.mem_iy[row_idx, sx, sy] = iy
        self.mem_z[row_idx, sx, sy] = base_z[:, None].expand_as(sx.to(torch.float32))
        self.mem_stamp[row_idx, sx, sy] = (st - 0.5)[:, None].expand_as(sx.to(torch.float32))
        self.mem_quality[row_idx, sx, sy] = 3

    @torch.no_grad()
    def _raycast_subset(
        self,
        ox: torch.Tensor,
        oy: torch.Tensor,
        oz: torch.Tensor,
        dx: torch.Tensor,
        dy: torch.Tensor,
        dz: torch.Tensor,
        torso_x: torch.Tensor,
        torso_y: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-kernel vectorized `(K, 64, B)` analytic raycast on GPU."""
        K = ox.shape[0]
        max_r = self.max_range_m
        best_t = torch.full((K, 64), max_r, dtype=torch.float32, device=self.device)
        best_z = oz + dz * max_r

        # 1. Floor (z = 0) + optional pits
        down_mask = dz < -1e-4
        safe_dz = torch.where(down_mask, dz, torch.full_like(dz, -1.0))
        t_floor = torch.where(down_mask, -oz / safe_dz, torch.full_like(dz, max_r))
        floor_hit = down_mask & (t_floor > 0.02) & (t_floor < best_t)

        if self.num_pits > 0 and bool(torch.any(floor_hit)):
            hx_f = ox + dx * t_floor
            hy_f = oy + dy * t_floor
            in_any_pit = torch.zeros((K, 64), dtype=torch.bool, device=self.device)
            for p_idx in range(self.num_pits):
                pcx, pcy, phx, phy, pbot = self.pits[p_idx]
                in_p = floor_hit & (torch.abs(hx_f - pcx) <= phx) & (torch.abs(hy_f - pcy) <= phy)
                t_pit = torch.clamp((pbot - oz) / safe_dz, max=max_r)
                pit_hit = in_p & (t_pit > 0.02) & (t_pit < best_t)
                best_t = torch.where(pit_hit, t_pit, best_t)
                best_z = torch.where(pit_hit, oz + dz * t_pit, best_z)
                in_any_pit |= in_p
            plain_floor = floor_hit & (~in_any_pit)
            best_t = torch.where(plain_floor, t_floor, best_t)
            best_z = torch.where(plain_floor, torch.zeros_like(best_z), best_z)
        else:
            best_t = torch.where(floor_hit, t_floor, best_t)
            best_z = torch.where(floor_hit, torch.zeros_like(best_z), best_z)

        if self.num_boxes == 0:
            return best_t, best_z

        # 2. Vectorized `(K, 64, B)` slab test against all nearby boxes
        near_kb = (torch.abs(torso_x[:, None] - self.box_cx[None, :]) <= self.box_bound_r[None, :]) & (
            torch.abs(torso_y[:, None] - self.box_cy[None, :]) <= self.box_bound_r[None, :]
        )
        active_box_mask = torch.any(near_kb, dim=0)
        if not bool(torch.any(active_box_mask)):
            return best_t, best_z

        b_idx = torch.nonzero(active_box_mask, as_tuple=False).squeeze(-1)
        cx = self.box_cx[b_idx][None, None, :]
        cy = self.box_cy[b_idx][None, None, :]
        hx = self.box_hx[b_idx][None, None, :]
        hy = self.box_hy[b_idx][None, None, :]
        top_z = self.box_top_z[b_idx][None, None, :]
        bottom_z = self.box_bottom_z[b_idx][None, None, :]
        c = self.box_cos[b_idx][None, None, :]
        s = self.box_sin[b_idx][None, None, :]
        near = near_kb[:, b_idx][:, None, :]  # (K, 1, Ba)

        rx = ox[:, :, None] - cx
        ry = oy[:, :, None] - cy
        loz = oz[:, :, None].expand_as(rx)
        dx3 = dx[:, :, None]
        dy3 = dy[:, :, None]
        ldz = dz[:, :, None].expand_as(rx)

        lox = c * rx + s * ry
        loy = -s * rx + c * ry
        ldx = c * dx3 + s * dy3
        ldy = -s * dx3 + c * dy3

        tmin = torch.full_like(rx, 0.02)
        tmax = best_t[:, :, None].expand_as(rx).clone()
        valid = near.expand_as(rx).clone()

        # X slab
        par_x = torch.abs(ldx) < 1e-6
        valid &= torch.where(par_x, torch.abs(lox) <= hx, torch.ones_like(valid))
        inv_x = 1.0 / torch.where(par_x, torch.ones_like(ldx), ldx)
        tx1 = (-hx - lox) * inv_x
        tx2 = (hx - lox) * inv_x
        tmin = torch.where(par_x, tmin, torch.maximum(tmin, torch.minimum(tx1, tx2)))
        tmax = torch.where(par_x, tmax, torch.minimum(tmax, torch.maximum(tx1, tx2)))
        valid &= tmin <= tmax

        # Y slab
        par_y = torch.abs(ldy) < 1e-6
        valid &= torch.where(par_y, torch.abs(loy) <= hy, torch.ones_like(valid))
        inv_y = 1.0 / torch.where(par_y, torch.ones_like(ldy), ldy)
        ty1 = (-hy - loy) * inv_y
        ty2 = (hy - loy) * inv_y
        tmin = torch.where(par_y, tmin, torch.maximum(tmin, torch.minimum(ty1, ty2)))
        tmax = torch.where(par_y, tmax, torch.minimum(tmax, torch.maximum(ty1, ty2)))
        valid &= tmin <= tmax

        # Z slab (bottom_z .. top_z)
        par_z = torch.abs(ldz) < 1e-6
        valid &= torch.where(par_z, (loz >= bottom_z) & (loz <= top_z), torch.ones_like(valid))
        inv_z = 1.0 / torch.where(par_z, torch.ones_like(ldz), ldz)
        tz1 = (bottom_z - loz) * inv_z
        tz2 = (top_z - loz) * inv_z
        enter_top = (~par_z) & (tz1 > tz2)
        tz_min = torch.minimum(tz1, tz2)
        tz_max = torch.maximum(tz1, tz2)
        hit_top = enter_top & (tz_min > tmin)
        tmin = torch.where(par_z, tmin, torch.maximum(tmin, tz_min))
        tmax = torch.where(par_z, tmax, torch.minimum(tmax, tz_max))
        valid &= (tmin <= tmax) & (tmin > 0.02) & (tmin < best_t[:, :, None])

        if bool(torch.any(valid)):
            cand_t = torch.where(valid, tmin, torch.full_like(tmin, 1e9))
            min_box_t, min_box_i = torch.min(cand_t, dim=-1)  # (K, 64)
            any_box_hit = min_box_t < best_t
            if bool(torch.any(any_box_hit)):
                hit_top_sel = torch.gather(hit_top, 2, min_box_i[:, :, None]).squeeze(-1)
                top_z_sel = top_z[0, 0, min_box_i]
                hz = oz + dz * min_box_t
                side_z = torch.where(
                    top_z_sel > 0.14,
                    torch.clamp(hz, min=0.22),
                    torch.maximum(hz, top_z_sel * 0.85),
                )
                cand_z = torch.where(hit_top_sel, top_z_sel, side_z)
                best_t = torch.where(any_box_hit, min_box_t, best_t)
                best_z = torch.where(any_box_hit, cand_z, best_z)

        return best_t, best_z

    @torch.no_grad()
    def _write_cells_batch(
        self,
        env_ids: torch.Tensor,
        ix: torch.Tensor,
        iy: torch.Tensor,
        z_val: torch.Tensor,
        stamp: torch.Tensor,
        valid_mask: torch.Tensor,
        quality: int,
    ) -> None:
        valid_mask = valid_mask & torch.isfinite(z_val) & torch.isfinite(stamp[:, None])
        if not bool(torch.any(valid_mask)):
            return
        nz = torch.nonzero(valid_mask, as_tuple=False)
        k_idx = nz[:, 0]
        r_idx = nz[:, 1]
        e = env_ids[k_idx]
        cx = ix[k_idx, r_idx]
        cy = iy[k_idx, r_idx]
        zv = z_val[k_idx, r_idx]
        st = stamp[k_idx]
        sx = torch.remainder(cx, self.mem_n).to(torch.long)
        sy = torch.remainder(cy, self.mem_n).to(torch.long)

        if quality == 1:
            same = (self.mem_ix[e, sx, sy] == cx) & (self.mem_iy[e, sx, sy] == cy)
            dt = st - self.mem_stamp[e, sx, sy]
            prev_q = self.mem_quality[e, sx, sy]
            has_prev = same & (prev_q > 0)
            same_tick_soft = same & (torch.abs(dt) < 1e-6) & (prev_q == 1)
            prev_z_chk = self.mem_z[e, sx, sy]
            blocked = (
                (has_prev & (prev_q == 2) & (dt < 0.50))
                | (has_prev & (dt >= -0.01) & (dt <= 12.0) & (prev_z_chk < zv - 0.045))
                | (has_prev & (~same_tick_soft) & (dt < 0.35))
            )
            keep = ~blocked
            if not bool(torch.any(keep)):
                return
            e, sx, sy, cx, cy, zv, st = e[keep], sx[keep], sy[keep], cx[keep], cy[keep], zv[keep], st[keep]

        # Preserve same-tick same-quality prior value before scatter_reduce
        prior_same_tick_q = (
            (self.mem_ix[e, sx, sy] == cx)
            & (self.mem_iy[e, sx, sy] == cy)
            & (self.mem_quality[e, sx, sy] == quality)
            & (torch.abs(st - self.mem_stamp[e, sx, sy]) < 1e-6)
        )
        init_val = 1e9 if quality == 1 else -1e9
        prior_z = torch.where(prior_same_tick_q, self.mem_z[e, sx, sy], torch.full_like(zv, init_val))

        self.mem_ix[e, sx, sy] = cx
        self.mem_iy[e, sx, sy] = cy
        self.mem_stamp[e, sx, sy] = st
        self.mem_quality[e, sx, sy] = quality
        self.mem_z[e, sx, sy] = prior_z

        M = self.mem_n
        flat_idx = e * (M * M) + sx * M + sy
        flat_z = self.mem_z.view(-1)
        flat_z.scatter_reduce_(0, flat_idx, zv, reduce="amin" if quality == 1 else "amax", include_self=True)

    @torch.no_grad()
    def update_from_front_tof_rays(
        self,
        torso_pos: Union[np.ndarray, torch.Tensor],
        torso_quat: Union[np.ndarray, torch.Tensor],
        sim_time: Union[np.ndarray, torch.Tensor],
        rng: Optional[np.random.Generator] = None,
        add_noise: bool = True,
        ray_dropout_prob: float = 0.05,
        cadence_randomize: bool = False,
        env_ids: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> None:
        if env_ids is None:
            ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        else:
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if ids.numel() == 0:
            return

        pos_all = torch.as_tensor(torso_pos, dtype=torch.float32, device=self.device)
        quat_all = torch.as_tensor(torso_quat, dtype=torch.float32, device=self.device)
        st_all = torch.as_tensor(sim_time, dtype=torch.float32, device=self.device)

        pos = pos_all[ids]
        quat = quat_all[ids]
        st = st_all[ids]

        finite_env = torch.all(torch.isfinite(pos), dim=-1) & torch.all(torch.isfinite(quat), dim=-1) & torch.isfinite(st)
        if not bool(torch.any(finite_env)):
            return
        ids = ids[finite_env]
        pos = pos[finite_env]
        quat = quat[finite_env]
        st = st[finite_env]

        back_jump = self.mem_seeded[ids] & (st < self.mem_last_time[ids] - 0.05)
        if bool(torch.any(back_jump)):
            bj = torch.nonzero(back_jump, as_tuple=False).squeeze(-1)
            self.reset_envs(ids[bj], pos[bj, 0], pos[bj, 1], st[bj])

        unseeded = ~self.mem_seeded[ids]
        if bool(torch.any(unseeded)):
            us = torch.nonzero(unseeded, as_tuple=False).squeeze(-1)
            self.reset_envs(ids[us], pos[us, 0], pos[us, 1], st[us])

        self.mem_last_time[ids] = st

        if cadence_randomize:
            due = self.tof_skip_counter[ids] <= 0
            if rng is not None:
                next_skip = torch.tensor(rng.integers(1, 3, size=ids.numel(), dtype=np.int32), dtype=torch.int32, device=self.device)
            else:
                next_skip = torch.randint(1, 3, (ids.numel(),), dtype=torch.int32, device=self.device)
            self.tof_skip_counter[ids] = torch.where(due, next_skip, self.tof_skip_counter[ids] - 1)
            if not bool(torch.any(due)):
                return
            ids = ids[due]
            pos = pos[due]
            quat = quat[due]
            st = st[due]

        R = quat_to_rotmat_torch(quat)
        orig_w = pos[:, None, :] + torch.einsum("nij,rj->nri", R, self.ray_origins_local)
        dirs_w = torch.einsum("nij,rj->nri", R, self.ray_dirs_local)

        ox, oy, oz = orig_w[:, :, 0], orig_w[:, :, 1], orig_w[:, :, 2]
        dx, dy, dz = dirs_w[:, :, 0], dirs_w[:, :, 1], dirs_w[:, :, 2]

        best_t, best_z = self._raycast_subset(ox, oy, oz, dx, dy, dz, pos[:, 0], pos[:, 1])
        valid = best_t < self.valid_write_range_m

        if add_noise:
            if ray_dropout_prob > 0.0:
                drop_u = torch.rand(best_t.shape, dtype=torch.float32, device=self.device)
                valid &= drop_u >= ray_dropout_prob
            noisy_z = best_z + torch.randn(best_z.shape, dtype=torch.float32, device=self.device) * self.tof_noise_sigma_m
        else:
            noisy_z = best_z

        hx = ox + dx * best_t
        hy = oy + dy * best_t
        ix = _js_round_torch(hx * self.inv_res).to(torch.int32)
        iy = _js_round_torch(hy * self.inv_res).to(torch.int32)

        self._write_cells_batch(ids, ix, iy, noisy_z, st, valid, quality=2)
        ix_nb = torch.cat([ix + 1, ix - 1, ix, ix], dim=1)
        iy_nb = torch.cat([iy, iy, iy + 1, iy - 1], dim=1)
        z_nb = torch.cat([noisy_z, noisy_z, noisy_z, noisy_z], dim=1)
        v_nb = torch.cat([valid, valid, valid, valid], dim=1)
        self._write_cells_batch(ids, ix_nb, iy_nb, z_nb, st, v_nb, quality=1)

    @torch.no_grad()
    def query_elevation_grid_torch(
        self,
        torso_pos: Union[np.ndarray, torch.Tensor],
        yaw_rad: Union[np.ndarray, torch.Tensor],
        min_clamp: float = -0.22,
        max_clamp: float = 0.35,
        add_odom_drift: bool = False,
        mem_dropout_prob: float = 0.0,
        pitch_rad: Optional[Union[np.ndarray, torch.Tensor]] = None,
        roll_rad: Optional[Union[np.ndarray, torch.Tensor]] = None,
        support_ground_z: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.as_tensor(torso_pos, dtype=torch.float32, device=self.device)
        yaw = torch.as_tensor(yaw_rad, dtype=torch.float32, device=self.device)
        z_zero = torch.zeros_like(yaw)
        safe_tx = torch.where(torch.isfinite(pos[:, 0]), pos[:, 0], z_zero)
        safe_ty = torch.where(torch.isfinite(pos[:, 1]), pos[:, 1], z_zero)
        safe_tz = torch.where(torch.isfinite(pos[:, 2]), pos[:, 2], torch.full_like(yaw, 0.06))
        safe_yaw = torch.where(torch.isfinite(yaw), yaw, z_zero)

        if pitch_rad is not None:
            pr = torch.as_tensor(pitch_rad, dtype=torch.float32, device=self.device)
            safe_pitch = torch.where(torch.isfinite(pr), pr, z_zero)
        else:
            safe_pitch = z_zero

        if roll_rad is not None:
            rr = torch.as_tensor(roll_rad, dtype=torch.float32, device=self.device)
            safe_roll = torch.where(torch.isfinite(rr), rr, z_zero)
        else:
            safe_roll = z_zero

        cy = torch.cos(safe_yaw)
        sy = torch.sin(safe_yaw)
        wx = safe_tx[:, None] + cy[:, None] * self.grid_local_x[None, :] - sy[:, None] * self.grid_local_y[None, :]
        wy = safe_ty[:, None] + sy[:, None] * self.grid_local_x[None, :] + cy[:, None] * self.grid_local_y[None, :]

        if add_odom_drift:
            wx = wx + torch.randn((self.num_envs, 1), dtype=torch.float32, device=self.device) * 0.006
            wy = wy + torch.randn((self.num_envs, 1), dtype=torch.float32, device=self.device) * 0.006

        ix = _js_round_torch(wx * self.inv_res).to(torch.int32)
        iy = _js_round_torch(wy * self.inv_res).to(torch.int32)
        sx = torch.remainder(ix, self.mem_n).to(torch.long)
        syi = torch.remainder(iy, self.mem_n).to(torch.long)

        row_idx = torch.arange(self.num_envs, dtype=torch.long, device=self.device)[:, None].expand_as(sx)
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

        if mem_dropout_prob > 0.0:
            drop_mask = (age > self.live_age_s) & (torch.rand(seen.shape, dtype=torch.float32, device=self.device) < mem_dropout_prob)
            seen = seen & (~drop_mask)

        if support_ground_z is not None:
            sgz = torch.as_tensor(support_ground_z, dtype=torch.float32, device=self.device)
            base_ref_z = torch.where(torch.isfinite(sgz), sgz, safe_tz - 0.060)[:, None]
        else:
            base_ref_z = (safe_tz - 0.060)[:, None]

        tilt_dx = (-torch.sin(safe_pitch))[:, None]
        tilt_dy = (torch.cos(safe_pitch) * torch.sin(safe_roll))[:, None]
        ref_z_at_pt = base_ref_z + self.grid_local_x[None, :] * tilt_dx + self.grid_local_y[None, :] * tilt_dy

        ground_z = torch.where(seen, stored_z, ref_z_at_pt)
        raw_delta = torch.where(torch.isfinite(ground_z), ground_z - ref_z_at_pt, torch.zeros_like(ref_z_at_pt))
        quantized = _js_round_torch(raw_delta * 1000.0) * 0.001
        delta_elev = torch.clamp(quantized, min=float(min_clamp), max=float(max_clamp))

        age_clamped = torch.clamp(age, min=0.0)
        age_factor = torch.where(
            age_clamped <= self.live_age_s,
            torch.ones_like(age_clamped),
            torch.clamp(torch.exp(-(age_clamped - self.live_age_s) / 3.5), min=0.10),
        )
        q_mult = torch.where(
            stored_q == 2,
            torch.ones_like(age_clamped),
            torch.where(stored_q == 1, torch.full_like(age_clamped, 0.80), torch.full_like(age_clamped, 0.50)),
        )
        conf = torch.where(seen, torch.clamp(q_mult * age_factor, 0.0, 1.0), torch.zeros_like(age_clamped))
        return delta_elev, conf

    @torch.no_grad()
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
        del rng  # uses fast on-device torch RNG when noise/dropout enabled
        d, c = self.query_elevation_grid_torch(
            torso_pos,
            yaw_rad,
            min_clamp=min_clamp,
            max_clamp=max_clamp,
            add_odom_drift=add_odom_drift,
            mem_dropout_prob=mem_dropout_prob,
            pitch_rad=pitch_rad,
            roll_rad=roll_rad,
            support_ground_z=support_ground_z,
        )
        return d.cpu().numpy(), c.cpu().numpy()

    @torch.no_grad()
    def query_tof_clearances_torch(
        self,
        torso_pos: Union[np.ndarray, torch.Tensor],
        yaw_rad: Union[np.ndarray, torch.Tensor],
        support_ground_z: Optional[Union[np.ndarray, torch.Tensor]] = None,
        add_noise: bool = True,
    ) -> torch.Tensor:
        """
        Computes `(N, 3)` `[clear_left, clear_right, clear_ceil]` in `[0.02, 1.0]` meters,
        matching browser canopy side ToF (`±47.6 mm` -> `clearLeft/Right` wall distance from body center/canopy)
        and overhead ceiling clearance (`effectiveCeil = min(clearCeil, clearCeilAhead)` above ground).
        """
        pos = torch.as_tensor(torso_pos, dtype=torch.float32, device=self.device)
        yaw = torch.as_tensor(yaw_rad, dtype=torch.float32, device=self.device)
        N = pos.shape[0]
        tx = torch.where(torch.isfinite(pos[:, 0]), pos[:, 0], torch.zeros(N, dtype=torch.float32, device=self.device))
        ty = torch.where(torch.isfinite(pos[:, 1]), pos[:, 1], torch.zeros(N, dtype=torch.float32, device=self.device))
        syaw = torch.where(torch.isfinite(yaw), yaw, torch.zeros(N, dtype=torch.float32, device=self.device))
        cy = torch.cos(syaw)
        sy = torch.sin(syaw)

        clear_left = torch.ones(N, dtype=torch.float32, device=self.device)
        clear_right = torch.ones(N, dtype=torch.float32, device=self.device)
        clear_ceil = torch.ones(N, dtype=torch.float32, device=self.device)

        # 1. Side Left (+Y) & Side Right (-Y) 8-ray cone from ahead_offs=[+0.06, -0.11] (matches renderer.ts 1:1)
        if self.num_side_walls > 0:
            # Ray origins for the 2 longitudinal offsets: (N, 2_orig, 1_dir, 1_wall)
            ox_2 = tx[:, None] + cy[:, None] * self.side_ahead_offs[None, :]
            oy_2 = ty[:, None] + sy[:, None] * self.side_ahead_offs[None, :]
            for is_left, local_dirs in ((True, self.side_left_dirs), (False, self.side_right_dirs)):
                # World ray directions: (N, 4_dirs) -> broadcast over (N, 2_orig, 4_dirs, W)
                wdx = cy[:, None] * local_dirs[None, :, 0] - sy[:, None] * local_dirs[None, :, 1]
                wdy = sy[:, None] * local_dirs[None, :, 0] + cy[:, None] * local_dirs[None, :, 1]

                rx = ox_2[:, :, None, None] - self.side_cx[None, None, None, :]
                ry = oy_2[:, :, None, None] - self.side_cy[None, None, None, :]
                c_w = self.side_cos[None, None, None, :]
                s_w = self.side_sin[None, None, None, :]
                lox = (c_w * rx + s_w * ry).expand(-1, 2, 4, -1)
                loy = (-s_w * rx + c_w * ry).expand(-1, 2, 4, -1)
                ldx = (c_w * wdx[:, None, :, None] + s_w * wdy[:, None, :, None]).expand(-1, 2, 4, -1)
                ldy = (-s_w * wdx[:, None, :, None] + c_w * wdy[:, None, :, None]).expand(-1, 2, 4, -1)

                hx = self.side_hx[None, None, None, :]
                hy = self.side_hy[None, None, None, :]
                tmin = torch.full_like(lox, 0.005)
                tmax = torch.ones_like(lox)
                valid = torch.ones_like(lox, dtype=torch.bool)

                par_x = torch.abs(ldx) < 1e-6
                valid &= torch.where(par_x, torch.abs(lox) <= hx, torch.ones_like(valid))
                inv_x = 1.0 / torch.where(par_x, torch.ones_like(ldx), ldx)
                tx1 = (-hx - lox) * inv_x
                tx2 = (hx - lox) * inv_x
                tmin = torch.where(par_x, tmin, torch.maximum(tmin, torch.minimum(tx1, tx2)))
                tmax = torch.where(par_x, tmax, torch.minimum(tmax, torch.maximum(tx1, tx2)))
                valid &= tmin <= tmax

                par_y = torch.abs(ldy) < 1e-6
                valid &= torch.where(par_y, torch.abs(loy) <= hy, torch.ones_like(valid))
                inv_y = 1.0 / torch.where(par_y, torch.ones_like(ldy), ldy)
                ty1 = (-hy - loy) * inv_y
                ty2 = (hy - loy) * inv_y
                tmin = torch.where(par_y, tmin, torch.maximum(tmin, torch.minimum(ty1, ty2)))
                tmax = torch.where(par_y, tmax, torch.minimum(tmax, torch.maximum(ty1, ty2)))
                valid &= (tmin <= tmax) & (tmin < 1.0)

                cand_d = torch.where(valid, torch.clamp(tmin, min=0.02), torch.ones_like(tmin))
                min_d = torch.amin(cand_d, dim=(1, 2, 3))
                if is_left:
                    clear_left = min_d
                else:
                    clear_right = min_d

        # 2. Overhead ceiling height above ground (`effectiveCeil` across torso + 24 cm forward lookahead)
        if self.num_ceils > 0:
            px = tx[:, None] + cy[:, None] * self.ceil_probe_lx[None, :] - sy[:, None] * self.ceil_probe_ly[None, :]
            py = ty[:, None] + sy[:, None] * self.ceil_probe_lx[None, :] + cy[:, None] * self.ceil_probe_ly[None, :]
            rx = px[:, :, None] - self.ceil_cx[None, None, :]
            ry = py[:, :, None] - self.ceil_cy[None, None, :]
            lox = self.ceil_cos[None, None, :] * rx + self.ceil_sin[None, None, :] * ry
            loy = -self.ceil_sin[None, None, :] * rx + self.ceil_cos[None, None, :] * ry
            under = (torch.abs(lox) <= self.ceil_hx[None, None, :]) & (torch.abs(loy) <= self.ceil_hy[None, None, :])
            if support_ground_z is not None:
                gz = torch.as_tensor(support_ground_z, dtype=torch.float32, device=self.device)[:, None, None]
            else:
                gz = torch.zeros((N, 1, 1), dtype=torch.float32, device=self.device)
            rel_ceil = self.ceil_bot_z[None, None, :] - gz
            cand_c = torch.where(under & (rel_ceil > 0.02), rel_ceil, torch.ones_like(lox))
            clear_ceil = torch.amin(cand_c, dim=(1, 2))

        out = torch.stack([clear_left, clear_right, clear_ceil], dim=-1)
        if add_noise:
            # Apply realistic ±8 mm VL53L8CX noise only on active wall/ceiling detections (< 0.96 m)
            hit_mask = out < 0.96
            noisy = out + torch.randn_like(out) * self.tof_noise_sigma_m
            out = torch.where(hit_mask, noisy, out)
        return torch.clamp(out, 0.02, 1.0)

    @torch.no_grad()
    def query_tof_clearances(
        self,
        torso_pos: np.ndarray,
        yaw_rad: np.ndarray,
        support_ground_z: Optional[np.ndarray] = None,
        add_noise: bool = True,
    ) -> np.ndarray:
        return self.query_tof_clearances_torch(torso_pos, yaw_rad, support_ground_z=support_ground_z, add_noise=add_noise).cpu().numpy()
