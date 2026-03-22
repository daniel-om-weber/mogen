from __future__ import annotations

import concurrent.futures
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from rcmg_mujoco.motion import FreeMotion, MotionConfig
from rcmg_mujoco.types import ControlConfig, SensorConfig, Trajectory

if TYPE_CHECKING:
    from rcmg_mujoco.model import Model


# Default PD gains for free joint (applied via qfrc_applied)
_P_ROT = 100.0
_P_POS = 250.0


def simulate(
    model: Model,
    q_ref: np.ndarray,
    motion: dict[str, MotionConfig] | None = None,
    sensors: SensorConfig | None = None,
    control: ControlConfig | None = None,
) -> Trajectory:
    """Run forward dynamics through MuJoCo.

    For hinge/slide joints: uses MuJoCo position actuators (defined in MJCF).
    For free joints: applies PD torques via qfrc_applied.
    For spring-damper joints (no actuator): driven by MJCF stiffness/damping.

    Args:
        model: The Model wrapper.
        q_ref: Reference trajectory, shape (T, nq).
        motion: Per-joint motion config (used to determine physics-driven DOFs).
        sensors: Which sensors to record.
        control: PD controller config.

    Returns:
        Trajectory with recorded data, plus body_pos_rec and body_quat_rec arrays.
    """
    if control is None:
        control = ControlConfig()
    if sensors is None:
        sensors = SensorConfig()

    mj_model = model.mj_model
    mj_data = mujoco.MjData(mj_model)

    T = q_ref.shape[0]
    nq = mj_model.nq
    nv = mj_model.nv
    nbody = mj_model.nbody

    # Precompute actuator → qpos index mapping
    ctrl_qpos_map = np.array([
        mj_model.jnt_qposadr[mj_model.actuator_trnid[i, 0]]
        for i in range(mj_model.nu)
    ]) if mj_model.nu > 0 else np.array([], dtype=int)

    # Find free joint and configure implicit spring tracking.
    # Instead of computing explicit PD torques via qfrc_applied (which is
    # unstable for coupled multi-body chains), we use MuJoCo's joint spring
    # mechanism: set jnt_stiffness and update qpos_spring each timestep.
    # MuJoCo handles spring forces implicitly in its solver.
    free_joint_qpos_adr = None
    free_joint_dof_adr = None
    saved_stiffness = None
    saved_damping = None
    saved_qpos_spring = None
    physics_driven_translation = False

    if not control.kinematic:
        for i in range(mj_model.njnt):
            if mj_model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
                jnt_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, i)
                free_joint_qpos_adr = mj_model.jnt_qposadr[i]
                free_joint_dof_adr = mj_model.jnt_dofadr[i]

                kp_rot = _P_ROT
                kp_pos = _P_POS
                if isinstance(control.kp, (int, float)):
                    kp_rot = float(control.kp)
                    kp_pos = float(control.kp)

                if motion is not None and jnt_name in motion:
                    cfg = motion[jnt_name]
                    if isinstance(cfg, FreeMotion) and cfg.translation == "physics":
                        physics_driven_translation = True

                # Save and set stiffness/damping on free joint DOFs
                saved_stiffness = mj_model.jnt_stiffness.copy()
                saved_damping = mj_model.dof_damping.copy()
                saved_qpos_spring = mj_model.qpos_spring.copy()

                # Per-DOF stiffness via dof_stiffness doesn't exist in MuJoCo,
                # but jnt_stiffness applies uniformly. We use dof_damping for
                # implicit velocity feedback and apply P-gains through
                # jnt_stiffness (uniform) + qpos_spring reference tracking.
                mj_model.jnt_stiffness[i] = kp_rot
                kv_rot = 2.0 * np.sqrt(kp_rot)
                kv_pos = 2.0 * np.sqrt(kp_pos) if not physics_driven_translation else 0.0
                mj_model.dof_damping[free_joint_dof_adr:free_joint_dof_adr + 3] += kv_rot
                mj_model.dof_damping[free_joint_dof_adr + 3:free_joint_dof_adr + 6] += kv_pos

                break

    # Preallocate recording arrays
    q_rec = np.zeros((T, nq))
    qd_rec = np.zeros((T, nv))
    time_rec = np.zeros(T)

    need_body_transforms = (
        sensors.body_positions
        or sensors.body_orientations
        or len(sensors.imus) > 0
    )
    body_pos_rec = np.zeros((T, nbody, 3)) if need_body_transforms or sensors.body_positions else None
    body_quat_rec = np.zeros((T, nbody, 4)) if need_body_transforms or sensors.body_orientations else None

    contact_rec = (
        np.zeros((T, nbody, 6)) if sensors.contact_forces else None
    )

    # Set initial state from q_ref
    mj_data.qpos[:] = q_ref[0]
    mujoco.mj_forward(mj_model, mj_data)

    if control.kinematic:
        dt = mj_model.opt.timestep * max(control.substeps, 1)
        for t in range(T):
            mj_data.qpos[:] = q_ref[t]
            mujoco.mj_forward(mj_model, mj_data)

            time_rec[t] = t * dt
            q_rec[t] = q_ref[t].copy()

            if body_pos_rec is not None:
                body_pos_rec[t] = mj_data.xpos.copy()
            if body_quat_rec is not None:
                body_quat_rec[t] = mj_data.xquat.copy()
    else:
        for t in range(T):
            # Set actuator targets from q_ref
            if len(ctrl_qpos_map) > 0:
                mj_data.ctrl[:] = q_ref[t, ctrl_qpos_map]

            # Free joint: update spring reference (implicit PD)
            if free_joint_qpos_adr is not None:
                adr = free_joint_qpos_adr
                mj_model.qpos_spring[adr:adr + 7] = q_ref[t, adr:adr + 7]

            for _ in range(control.substeps):
                mujoco.mj_step(mj_model, mj_data)

            time_rec[t] = mj_data.time
            q_rec[t] = mj_data.qpos.copy()
            qd_rec[t] = mj_data.qvel.copy()

            if body_pos_rec is not None:
                body_pos_rec[t] = mj_data.xpos.copy()
            if body_quat_rec is not None:
                body_quat_rec[t] = mj_data.xquat.copy()
            if contact_rec is not None:
                contact_rec[t] = mj_data.cfrc_ext.copy()

    # Build body dicts
    body_pos_dict = None
    body_quat_dict = None
    if sensors.body_positions and body_pos_rec is not None:
        body_pos_dict = {}
        for bi in range(nbody):
            bname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bi)
            if bname is not None:
                body_pos_dict[bname] = body_pos_rec[:, bi]

    if sensors.body_orientations and body_quat_rec is not None:
        body_quat_dict = {}
        for bi in range(nbody):
            bname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bi)
            if bname is not None:
                body_quat_dict[bname] = body_quat_rec[:, bi]

    # Restore model state so it isn't mutated across calls
    if saved_stiffness is not None:
        mj_model.jnt_stiffness[:] = saved_stiffness
    if saved_damping is not None:
        mj_model.dof_damping[:] = saved_damping
    if saved_qpos_spring is not None:
        mj_model.qpos_spring[:] = saved_qpos_spring

    return Trajectory(
        time=time_rec,
        q=q_rec,
        qd=qd_rec,
        q_ref=q_ref,
        imu=None,
        contact_forces=contact_rec,
        body_pos=body_pos_dict,
        body_quat=body_quat_dict,
    ), body_pos_rec, body_quat_rec


def simulate_batch(
    model: Model,
    q_refs: list[np.ndarray],
    motion: dict[str, MotionConfig] | None = None,
    sensors: SensorConfig | None = None,
    control: ControlConfig | None = None,
    n_workers: int | None = None,
) -> list[tuple]:
    if n_workers is None or n_workers <= 1:
        return [simulate(model, qr, motion, sensors, control) for qr in q_refs]

    def _run(q_ref):
        return simulate(model, q_ref, motion, sensors, control)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
        results = list(executor.map(_run, q_refs))

    return results
