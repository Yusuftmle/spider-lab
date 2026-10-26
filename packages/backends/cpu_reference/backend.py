"""
MuJoCo CPU Reference Physics Backend
MuJoCo C API (Python bindings) kullanarak deterministik, tek ortamlı fizik simülasyonu sunar.
Web ortamındaki MuJoCo WASM ile birebir aynı çekirdek dinamiğini paylaşır.
"""

from __future__ import annotations
import math
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
import mujoco
import numpy as np

from packages.core.types import State, RobotSpec, Array
from packages.core.protocols import PhysicsBackend
from packages.core.registry import BACKENDS


@BACKENDS.register("cpu_reference")
class CpuReferenceBackend:
    """MuJoCo tabanlı deterministik referans fizik simülatörü."""

    def __init__(self, xml_path: Optional[str | Path] = None, num_envs: int = 1) -> None:
        self._num_envs = num_envs
        self._robot_spec: Optional[RobotSpec] = None
        self._model: Optional[mujoco.MjModel] = None
        self._data: Optional[mujoco.MjData] = None
        self._step_count = 0
        self._xml_path: Optional[Path] = Path(xml_path) if xml_path else None

        # Ayak geom ID'leri
        self._foot_geom_ids: List[int] = []

        if self._xml_path and self._xml_path.exists():
            self._load_model(str(self._xml_path))

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def model(self) -> mujoco.MjModel:
        if self._model is None:
            raise RuntimeError("Model yüklenmedi!")
        return self._model

    @property
    def data(self) -> mujoco.MjData:
        if self._data is None:
            raise RuntimeError("Data başlatılmadı!")
        return self._data

    def _load_model(self, xml_path: str) -> None:
        self._model = mujoco.MjModel.from_xml_path(xml_path)
        self._data = mujoco.MjData(self._model)

        # Ayak geom id'lerini eşle
        if self._robot_spec:
            self._update_foot_ids()

    def _update_foot_ids(self) -> None:
        if not self._model or not self._robot_spec:
            return
        self._foot_geom_ids = []
        for foot_name in self._robot_spec.feet:
            geom_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, foot_name)
            self._foot_geom_ids.append(geom_id)

    def init_robot(self, robot_spec: RobotSpec, xml_path: Optional[str | Path] = None) -> None:
        """Robot spesifikasyonu ve model dosyasını yükler."""
        self._robot_spec = robot_spec
        if xml_path:
            self._xml_path = Path(xml_path)
            self._load_model(str(self._xml_path))
        elif self._model is None:
            # Standart robots/<robot.name>/model.xml ara
            candidate = Path("robots") / robot_spec.name / "model.xml"
            if candidate.exists():
                self._load_model(str(candidate))
            else:
                raise FileNotFoundError(f"model.xml bulunamadı: {candidate}")

        self._update_foot_ids()
        self.reset()

    def reset(self, env_ids: Optional[Array] = None, seed: Optional[int] = None) -> State:
        """Simülasyon durumunu varsayılan duruşa ve başlangıç yüksekliğine sıfırlar."""
        if self._model is None or self._data is None:
            raise RuntimeError("Simülatör başlatılmadı!")

        if seed is not None:
            np.random.seed(seed)

        mujoco.mj_resetData(self._model, self._data)
        self._step_count = 0

        # Başlangıç yüksekliği (model.xml'deki torso başlangıç pozisyonunu koru)
        torso_body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        init_pos = self._model.body_pos[torso_body_id]

        # Freejoint qpos: [x, y, z, qw, qx, qy, qz]
        self._data.qpos[0] = init_pos[0]
        self._data.qpos[1] = init_pos[1]
        self._data.qpos[2] = init_pos[2]
        self._data.qpos[3] = 1.0  # qw
        self._data.qpos[4] = 0.0  # qx
        self._data.qpos[5] = 0.0  # qy
        self._data.qpos[6] = 0.0  # qz

        # Eklemleri default_pose ile ayarla
        if self._robot_spec:
            for i, angle in enumerate(self._robot_spec.default_pose):
                self._data.qpos[7 + i] = angle

        # Hızları sıfırla
        self._data.qvel[:] = 0.0
        self._data.ctrl[:] = 0.0

        # Kinematik ve sensörleri güncelle
        mujoco.mj_forward(self._model, self._data)

        return self._build_state()

    def step(self, pd_targets: Array) -> State:
        """
        Sözleşmeye uygun PD kontrolcü döngüsü:
        tau = kp * (target - q) - kd * q_dot
        Decimation (örn. 4 substep) boyunca 200 Hz fizik adımı atar (Politika 50 Hz).
        """
        if not self._robot_spec or not self._model or not self._data:
            raise RuntimeError("Simülatör veya robot spec yüklenmedi!")

        decimation = self._robot_spec.control.decimation
        num_dof = self._robot_spec.num_dof

        for _ in range(decimation):
            # PD kontrol torklarını hesapla
            for i in range(num_dof):
                joint_spec = self._robot_spec.joints[i]
                target = pd_targets[i]
                current_q = self._data.qpos[7 + i]
                current_qd = self._data.qvel[6 + i]

                # PD hesabı
                tau = joint_spec.kp * (target - current_q) - joint_spec.kd * current_qd
                # Efor doygunluğu (Effort max clamp)
                effort = max(-joint_spec.effort_max, min(joint_spec.effort_max, tau))

                self._data.ctrl[i] = effort

            # MuJoCo fizik adımı
            mujoco.mj_step(self._model, self._data)

        self._step_count += 1
        return self._build_state()

    def apply_external_force(self, body_name: str, force: Array, duration_s: float = 0.0) -> None:
        """Belirtilen gövdeye anlık dış kuvvet uygular."""
        if not self._model or not self._data:
            return
        body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id >= 0:
            self._data.xfrc_applied[body_id, 0] = force[0]
            self._data.xfrc_applied[body_id, 1] = force[1]
            self._data.xfrc_applied[body_id, 2] = force[2]

    def _compute_projected_gravity(self, quat_wxyz: np.ndarray) -> List[float]:
        """Dünya yerçekimi vektörünü ([0, 0, -1]) robot gövde eksenine projekte eder."""
        w, x, y, z = quat_wxyz
        # R(q)^T * [0, 0, -1]
        gx = -2.0 * (x * z - w * y)
        gy = -2.0 * (y * z + w * x)
        gz = -(w * w - x * x - y * y + z * z)
        return [float(gx), float(gy), float(gz)]

    def _get_feet_contacts(self) -> List[bool]:
        """Her bir ayak geomu için temas durumunu belirler."""
        if not self._foot_geom_ids or not self._data:
            return [False] * 4

        contacts = [False] * len(self._foot_geom_ids)
        for i in range(self._data.ncon):
            con = self._data.contact[i]
            g1 = con.geom1
            g2 = con.geom2
            for idx, foot_id in enumerate(self._foot_geom_ids):
                if foot_id >= 0 and (g1 == foot_id or g2 == foot_id):
                    contacts[idx] = True
        return contacts

    def _build_state(self) -> State:
        base_pos = [float(x) for x in self._data.qpos[0:3]]
        base_quat = [float(x) for x in self._data.qpos[3:7]]  # [w, x, y, z]
        base_lin_vel = [float(x) for x in self._data.qvel[0:3]]
        base_ang_vel = [float(x) for x in self._data.qvel[3:6]]

        num_dof = self._robot_spec.num_dof if self._robot_spec else 8
        joint_pos = [float(x) for x in self._data.qpos[7:7 + num_dof]]
        joint_vel = [float(x) for x in self._data.qvel[6:6 + num_dof]]

        proj_grav = self._compute_projected_gravity(np.array(base_quat))
        feet_contacts = self._get_feet_contacts()

        return State(
            step_count=self._step_count,
            time=float(self._data.time),
            base_pos=base_pos,
            base_quat=base_quat,
            base_lin_vel=base_lin_vel,
            base_ang_vel=base_ang_vel,
            projected_gravity=proj_grav,
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            feet_contact=feet_contacts,
        )
