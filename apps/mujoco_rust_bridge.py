"""Lightweight 50 Hz lockstep TCP bridge between MuJoCo (hexapod_compact) and spider_sim."""

from __future__ import annotations

import argparse
import json
import socketserver
import threading
from pathlib import Path

import mujoco
import numpy as np

DEFAULT_XML = Path("robots/bundles/hexapod_compact/release/physics/model.xml")
DEFAULT_POSE = np.array([0.0, -0.558505, 1.745329] * 6, dtype=np.float64)
KP = np.array([32.0, 42.0, 36.0] * 6, dtype=np.float64)
KD = np.array([1.8, 2.2, 2.0] * 6, dtype=np.float64)
EFFORT_MAX = 2.94


def quat_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world-frame vector `v` into body frame using MuJoCo quaternion (w, x, y, z)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    # Conjugate quaternion for inverse rotation
    qv = np.array([-x, -y, -z], dtype=np.float64)
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


class MujocoSim:
    def __init__(self, xml_path: Path, decimation: int = 4) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.decimation = decimation
        self.reset()

    def reset(self) -> dict:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[2] = 0.08
        self.data.qpos[3] = 1.0
        self.data.qpos[7:25] = DEFAULT_POSE
        self.data.ctrl[:18] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.state_dict()

    def step(self, targets: list[float]) -> dict:
        if len(targets) != 18:
            raise ValueError(f"expected 18 targets, got {len(targets)}")
        q_des = np.asarray(targets, dtype=np.float64)
        for _ in range(self.decimation):
            tau = KP * (q_des - self.data.qpos[7:25]) - KD * self.data.qvel[6:24]
            self.data.ctrl[:18] = np.clip(tau, -EFFORT_MAX, EFFORT_MAX)
            mujoco.mj_step(self.model, self.data)
        return self.state_dict()

    def mirror_pose(self, joint_pos: list[float], imu_quat: list[float] | None = None) -> dict:
        if len(joint_pos) != 18:
            raise ValueError(f"expected 18 joint_pos, got {len(joint_pos)}")
        if imu_quat is not None and len(imu_quat) == 4:
            self.data.qpos[3:7] = np.asarray(imu_quat, dtype=np.float64)
        self.data.qpos[7:25] = np.asarray(joint_pos, dtype=np.float64)
        mujoco.mj_forward(self.model, self.data)
        return self.state_dict()

    def state_dict(self) -> dict:
        grav = quat_rotate_inv(self.data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        return {
            "joint_pos": [float(v) for v in self.data.qpos[7:25]],
            "joint_vel": [float(v) for v in self.data.qvel[6:24]],
            "imu_quat": [float(v) for v in self.data.qpos[3:7]],
            "gyro": [float(v) for v in self.data.qvel[3:6]],
            "projected_gravity": [float(v) for v in grav],
            "torso_pos": [float(v) for v in self.data.qpos[0:3]],
        }


def make_handler(sim: MujocoSim, lock: threading.Lock):
    class BridgeHandler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            while True:
                line = self.rfile.readline()
                if not line:
                    break
                req = json.loads(line.decode("utf-8"))
                op = req.get("op")
                with lock:
                    if op == "reset":
                        resp = sim.reset()
                    elif op == "step":
                        resp = sim.step(req["targets"])
                    elif op == "mirror_pose":
                        resp = sim.mirror_pose(req["joint_pos"], req.get("imu_quat"))
                    elif op == "state":
                        resp = sim.state_dict()
                    else:
                        resp = {"error": f"unknown op: {op}"}
                self.wfile.write((json.dumps(resp) + "\n").encode("utf-8"))
                self.wfile.flush()

    return BridgeHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo TCP bridge for spider_sim")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9205)
    args = parser.parse_args()

    sim = MujocoSim(args.xml)
    lock = threading.Lock()
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer((args.host, args.port), make_handler(sim, lock)) as srv:
        srv.daemon_threads = True
        print(f"[mujoco_rust_bridge] listening on {args.host}:{args.port} ({args.xml})", flush=True)
        srv.serve_forever()


if __name__ == "__main__":
    main()
