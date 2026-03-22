from __future__ import annotations

from pathlib import Path
from typing import Iterator

import mujoco
import numpy as np

from rcmg_mujoco.model import Model
from rcmg_mujoco.motion import MotionConfig
from rcmg_mujoco.simulate import simulate
from rcmg_mujoco.trajectory import generate_q_ref
from rcmg_mujoco.types import ControlConfig, Dataset, SensorConfig, Trajectory


class Generator:
    def __init__(
        self,
        model: Model,
        motion: dict[str, MotionConfig],
        sensors: SensorConfig | None = None,
        control: ControlConfig | None = None,
    ):
        self.model = model
        self.motion = motion
        self.sensors = sensors or SensorConfig()
        self.control = control or ControlConfig()

        # Precompute joint info from model
        self._joint_info = _extract_joint_info(model.mj_model)

    def generate(
        self,
        n: int,
        duration: float,
        seed: int = 0,
        n_workers: int | None = None,
    ) -> Dataset:
        rng = np.random.default_rng(seed)
        trajectories: list[Trajectory] = []

        for i in range(n):
            child_rng = np.random.default_rng(rng.integers(0, 2**63))
            traj = self._generate_one(child_rng, duration)
            trajectories.append(traj)

        return Dataset(trajectories, model_xml=self.model.xml)

    def batches(
        self,
        n: int,
        batch_size: int,
        duration: float,
        seed: int = 0,
    ) -> Iterator[Dataset]:
        rng = np.random.default_rng(seed)
        generated = 0
        while generated < n:
            this_batch = min(batch_size, n - generated)
            trajectories: list[Trajectory] = []
            for _ in range(this_batch):
                child_rng = np.random.default_rng(rng.integers(0, 2**63))
                traj = self._generate_one(child_rng, duration)
                trajectories.append(traj)
            generated += this_batch
            yield Dataset(trajectories, model_xml=self.model.xml)

    def to_folder(
        self,
        path: str | Path,
        n: int,
        duration: float,
        seed: int = 0,
        batch_size: int = 10,
    ) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for i, batch in enumerate(self.batches(n, batch_size, duration, seed)):
            batch.save(path / f"batch_{i:04d}.h5")

    def _generate_one(self, rng: np.random.Generator, duration: float) -> Trajectory:
        q_ref = generate_q_ref(
            self.motion, self._joint_info, duration, self.model.dt, rng
        )
        return simulate(
            self.model, q_ref, self.motion, self.sensors, self.control
        )


def _extract_joint_info(mj_model: mujoco.MjModel) -> list[dict]:
    """Extract joint metadata for trajectory generation."""
    _type_map = {
        mujoco.mjtJoint.mjJNT_FREE: "free",
        mujoco.mjtJoint.mjJNT_BALL: "ball",
        mujoco.mjtJoint.mjJNT_SLIDE: "slide",
        mujoco.mjtJoint.mjJNT_HINGE: "hinge",
    }
    _qpos_width = {
        "free": 7,
        "ball": 4,
        "slide": 1,
        "hinge": 1,
    }

    info = []
    for i in range(mj_model.njnt):
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, i)
        typ = _type_map[mj_model.jnt_type[i]]
        info.append(
            {
                "name": name,
                "type": typ,
                "qpos_adr": mj_model.jnt_qposadr[i],
                "qpos_width": _qpos_width[typ],
                "dof_adr": mj_model.jnt_dofadr[i],
            }
        )
    return info
