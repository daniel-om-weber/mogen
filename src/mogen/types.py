from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np


@dataclass
class SensorConfig:
    imus: list[str] = field(default_factory=list)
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


@dataclass
class SegmentData:
    """Per-segment IMU and orientation data for one training sample."""
    acc: np.ndarray        # (T, 3) accelerometer
    gyr: np.ndarray        # (T, 3) gyroscope
    q: np.ndarray          # (T, 4) quaternion orientation
    dof: int | None = None
    joint_axes: np.ndarray | None = None  # (3,) for 1-DOF, (6,) for 2-DOF


def save_sample_h5(
    path: str | Path,
    dt: float,
    segments: dict[str, SegmentData],
) -> None:
    """Write one training sample as a flat HDF5 file (ring-compatible layout)."""
    path = Path(path)
    with h5py.File(path, "w") as f:
        f.attrs["dt"] = np.float32(dt)
        for seg, data in segments.items():
            f.create_dataset(
                f"{seg}_acc", data=data.acc.astype(np.float32), chunks=None
            )
            f.create_dataset(
                f"{seg}_gyr", data=data.gyr.astype(np.float32), chunks=None
            )
            f.create_dataset(
                f"{seg}_q", data=data.q.astype(np.float32), chunks=None
            )
            if data.dof is not None:
                f.attrs[f"{seg}_dof"] = np.int32(data.dof)
                ja_rr = np.zeros(3, dtype=np.float32)
                ja_rsaddle = np.zeros(6, dtype=np.float32)
                if data.joint_axes is not None:
                    if data.dof == 1:
                        ja_rr = data.joint_axes.astype(np.float32)
                    elif data.dof == 2:
                        ja_rsaddle = data.joint_axes.astype(np.float32)
                f.attrs[f"{seg}_ja_rr"] = ja_rr
                f.attrs[f"{seg}_ja_rsaddle"] = ja_rsaddle


def load_sample_h5(path: str | Path) -> tuple[float, dict[str, SegmentData]]:
    """Load one training sample from a ring-compatible HDF5 file."""
    path = Path(path)
    segments: dict[str, SegmentData] = {}
    with h5py.File(path, "r") as f:
        dt = float(f.attrs["dt"])
        seg_names = sorted(k[:-4] for k in f.keys() if k.endswith("_acc"))
        for seg in seg_names:
            acc = np.array(f[f"{seg}_acc"])
            gyr = np.array(f[f"{seg}_gyr"])
            q = np.array(f[f"{seg}_q"])
            dof = None
            joint_axes = None
            if f"{seg}_dof" in f.attrs:
                dof = int(f.attrs[f"{seg}_dof"])
                if dof == 1:
                    ja = np.array(f.attrs[f"{seg}_ja_rr"])
                    if np.any(ja != 0):
                        joint_axes = ja
                elif dof == 2:
                    ja = np.array(f.attrs[f"{seg}_ja_rsaddle"])
                    if np.any(ja != 0):
                        joint_axes = ja
            segments[seg] = SegmentData(
                acc=acc, gyr=gyr, q=q, dof=dof, joint_axes=joint_axes
            )
    return dt, segments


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
