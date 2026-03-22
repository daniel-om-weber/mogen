from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import h5py
import numpy as np


@dataclass
class SensorConfig:
    imus: list[str] = field(default_factory=list)
    joint_positions: bool = False
    joint_velocities: bool = False
    contact_forces: bool = False
    body_positions: bool = False
    body_orientations: bool = False


@dataclass
class ControlConfig:
    kp: float | dict[str, float] = 100.0
    # Velocity damping gain for free joints. 0 means use library defaults.
    kv: float | dict[str, float] = 0.0
    substeps: int = 1
    kinematic: bool = False


@dataclass
class Trajectory:
    time: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    q_ref: np.ndarray | None = None
    imu: dict[str, dict[str, np.ndarray]] | None = None
    contact_forces: np.ndarray | None = None
    body_pos: dict[str, np.ndarray] | None = None
    body_quat: dict[str, np.ndarray] | None = None
    # Raw body transform arrays, shape (T, nbody, 3) and (T, nbody, 4).
    # Populated when body transforms are recorded (not serialized to HDF5).
    body_pos_array: np.ndarray | None = None
    body_quat_array: np.ndarray | None = None


class Dataset:
    def __init__(
        self,
        trajectories: list[Trajectory],
        model_xml: str | None = None,
    ):
        self._trajectories = trajectories
        self.model_xml = model_xml

    def __len__(self) -> int:
        return len(self._trajectories)

    def __getitem__(self, idx: int) -> Trajectory:
        return self._trajectories[idx]

    def __iter__(self):
        return iter(self._trajectories)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        with h5py.File(path, "w") as f:
            f.attrs["n_trajectories"] = len(self._trajectories)
            if self.model_xml is not None:
                f.attrs["model_xml"] = self.model_xml

            for i, traj in enumerate(self._trajectories):
                g = f.create_group(f"traj_{i:04d}")
                g.create_dataset("time", data=traj.time.astype(np.float32))
                g.create_dataset("q", data=traj.q.astype(np.float32))
                g.create_dataset("qd", data=traj.qd.astype(np.float32))

                if traj.q_ref is not None:
                    g.create_dataset("q_ref", data=traj.q_ref.astype(np.float32))

                if traj.imu is not None:
                    imu_g = g.create_group("imu")
                    for body_name, sensors in traj.imu.items():
                        body_g = imu_g.create_group(body_name)
                        for key, arr in sensors.items():
                            body_g.create_dataset(key, data=arr.astype(np.float32))

                if traj.contact_forces is not None:
                    g.create_dataset(
                        "contact_forces",
                        data=traj.contact_forces.astype(np.float32),
                    )

                if traj.body_pos is not None:
                    pos_g = g.create_group("body_pos")
                    for name, arr in traj.body_pos.items():
                        pos_g.create_dataset(name, data=arr.astype(np.float32))

                if traj.body_quat is not None:
                    quat_g = g.create_group("body_quat")
                    for name, arr in traj.body_quat.items():
                        quat_g.create_dataset(name, data=arr.astype(np.float32))

    @classmethod
    def load(cls, path: str | Path) -> Dataset:
        path = Path(path)
        trajectories: list[Trajectory] = []
        model_xml: str | None = None

        with h5py.File(path, "r") as f:
            n = int(f.attrs["n_trajectories"])
            if "model_xml" in f.attrs:
                model_xml = str(f.attrs["model_xml"])

            for i in range(n):
                g = f[f"traj_{i:04d}"]
                time = np.array(g["time"])
                q = np.array(g["q"])
                qd = np.array(g["qd"])

                q_ref = np.array(g["q_ref"]) if "q_ref" in g else None

                imu: dict | None = None
                if "imu" in g:
                    imu = {}
                    for body_name in g["imu"]:
                        imu[body_name] = {
                            key: np.array(arr)
                            for key, arr in g["imu"][body_name].items()
                        }

                contact_forces = (
                    np.array(g["contact_forces"]) if "contact_forces" in g else None
                )

                body_pos: dict | None = None
                if "body_pos" in g:
                    body_pos = {
                        name: np.array(arr) for name, arr in g["body_pos"].items()
                    }

                body_quat: dict | None = None
                if "body_quat" in g:
                    body_quat = {
                        name: np.array(arr) for name, arr in g["body_quat"].items()
                    }

                trajectories.append(
                    Trajectory(
                        time=time,
                        q=q,
                        qd=qd,
                        q_ref=q_ref,
                        imu=imu,
                        contact_forces=contact_forces,
                        body_pos=body_pos,
                        body_quat=body_quat,
                    )
                )

        return cls(trajectories, model_xml=model_xml)
