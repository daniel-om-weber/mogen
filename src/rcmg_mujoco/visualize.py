from __future__ import annotations

import time as _time
from typing import TYPE_CHECKING

import mujoco
import mujoco.viewer

if TYPE_CHECKING:
    from rcmg_mujoco.model import Model
    from rcmg_mujoco.types import Trajectory


def playback(model: Model, trajectory: Trajectory, speed: float = 1.0) -> None:
    """Play back a trajectory in the MuJoCo viewer.

    Args:
        model: The Model wrapper.
        trajectory: Trajectory with recorded q.
        speed: Playback speed multiplier.
    """
    mj_model = model.mj_model
    mj_data = mujoco.MjData(mj_model)
    dt = model.dt

    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        for t in range(len(trajectory.q)):
            if not viewer.is_running():
                break

            mj_data.qpos[:] = trajectory.q[t]
            mujoco.mj_forward(mj_model, mj_data)
            viewer.sync()

            _time.sleep(dt / speed)
