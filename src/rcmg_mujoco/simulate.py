from __future__ import annotations

import concurrent.futures
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from rcmg_mujoco.motion import FreeMotion, MotionConfig
from rcmg_mujoco.types import ControlConfig, SensorConfig, Trajectory

if TYPE_CHECKING:
    from rcmg_mujoco.model import Model


# Default PD gains (from ring's finalize_fns.py)
_P_ROT = 100.0
_P_POS = 250.0


def simulate(
    model: Model,
    q_ref: np.ndarray,
    motion: dict[str, MotionConfig] | None = None,
    sensors: SensorConfig | None = None,
    control: ControlConfig | None = None,
) -> Trajectory:
    """Run PD-tracked forward dynamics through MuJoCo.

    Args:
        model: The Model wrapper.
        q_ref: Reference trajectory, shape (T, nq).
        motion: Per-joint motion config (used to determine physics-driven DOFs).
        sensors: Which sensors to record.
        control: PD controller config.

    Returns:
        Trajectory with recorded data.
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

    # Build per-DOF gain arrays
    kp_arr = np.zeros(nv)
    kv_arr = np.zeros(nv)
    saved_damping = None

    if not control.kinematic:
        for i in range(mj_model.njnt):
            jnt_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, i)
            jnt_type = mj_model.jnt_type[i]
            dof_adr = mj_model.jnt_dofadr[i]

            if jnt_type == mujoco.mjtJoint.mjJNT_FREE:
                ndof = 6
                default_kp = np.array([_P_ROT] * 3 + [_P_POS] * 3)
            elif jnt_type == mujoco.mjtJoint.mjJNT_BALL:
                ndof = 3
                default_kp = np.array([_P_ROT] * 3)
            elif jnt_type in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                ndof = 1
                if jnt_type == mujoco.mjtJoint.mjJNT_SLIDE:
                    default_kp = np.array([_P_POS])
                else:
                    default_kp = np.array([_P_ROT])
            else:
                continue

            # User-specified gains
            if isinstance(control.kp, dict):
                kp_val = control.kp.get(jnt_name, default_kp)
                if isinstance(kp_val, (int, float)):
                    kp_val = np.full(ndof, kp_val)
            elif isinstance(control.kp, (int, float)):
                kp_val = np.full(ndof, control.kp)
            else:
                kp_val = default_kp

            if isinstance(control.kv, dict):
                kv_val = control.kv.get(jnt_name, np.zeros(ndof))
                if isinstance(kv_val, (int, float)):
                    kv_val = np.full(ndof, kv_val)
            elif isinstance(control.kv, (int, float)):
                kv_val = np.full(ndof, control.kv)
            else:
                kv_val = np.zeros(ndof)

            kp_arr[dof_adr : dof_adr + ndof] = kp_val
            kv_arr[dof_adr : dof_adr + ndof] = kv_val

        # Zero out gains for physics-driven free joint translation DOFs
        if motion is not None:
            for i in range(mj_model.njnt):
                jnt_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, i)
                if jnt_name in motion and isinstance(motion[jnt_name], FreeMotion):
                    if motion[jnt_name].translation == "physics":
                        dof_adr = mj_model.jnt_dofadr[i]
                        # Free joint qvel: [ang_vel(3), lin_vel(3)]
                        # Zero out translational DOFs (indices 3,4,5)
                        kp_arr[dof_adr + 3 : dof_adr + 6] = 0.0
                        kv_arr[dof_adr + 3 : dof_adr + 6] = 0.0

        # Move velocity damping (kv) to MuJoCo's implicit solver for stability.
        # MuJoCo's dof_damping is handled implicitly (added to the system matrix),
        # which is unconditionally stable. Explicit D-terms in qfrc_applied can
        # cause instability in coupled multi-body chains.
        saved_damping = mj_model.dof_damping.copy()
        mj_model.dof_damping[:] += kv_arr
        kv_arr[:] = 0.0

    # Preallocate recording arrays
    q_rec = np.zeros((T, nq))
    qd_rec = np.zeros((T, nv))
    time_rec = np.zeros(T)

    body_pos_rec = np.zeros((T, nbody, 3)) if sensors.body_positions else None
    body_quat_rec = np.zeros((T, nbody, 4)) if sensors.body_orientations else None

    # Always record body transforms if IMUs are requested
    need_body_transforms = (
        sensors.body_positions
        or sensors.body_orientations
        or len(sensors.imus) > 0
    )
    if need_body_transforms and body_pos_rec is None:
        body_pos_rec = np.zeros((T, nbody, 3))
    if need_body_transforms and body_quat_rec is None:
        body_quat_rec = np.zeros((T, nbody, 4))

    contact_rec = (
        np.zeros((T, nbody, 6)) if sensors.contact_forces else None
    )

    # Set initial state from q_ref
    mj_data.qpos[:] = q_ref[0]
    mujoco.mj_forward(mj_model, mj_data)

    if control.kinematic:
        # Kinematic playback: set qpos directly from reference, use forward
        # kinematics to compute body transforms. Equivalent to perfect PD
        # tracking with infinite gains. Avoids PD instability on coupled
        # multi-body chains with kinematic reference trajectories.
        # dt is derived from the model's timestep; callers must ensure
        # mj_model.opt.timestep matches the desired output rate.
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
        # PD-tracked forward dynamics
        for t in range(T):
            tau = _compute_pd_torques(mj_model, mj_data, q_ref[t], kp_arr, kv_arr)
            mj_data.qfrc_applied[:] = tau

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

    # Restore dof_damping so the model isn't mutated across calls
    if saved_damping is not None:
        mj_model.dof_damping[:] = saved_damping

    return Trajectory(
        time=time_rec,
        q=q_rec,
        qd=qd_rec,
        q_ref=q_ref,
        imu=None,  # Computed in sensors.py
        contact_forces=contact_rec,
        body_pos=body_pos_dict,
        body_quat=body_quat_dict,
    ), body_pos_rec, body_quat_rec


def _compute_pd_torques(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    q_ref_t: np.ndarray,
    kp: np.ndarray,
    kv: np.ndarray,
) -> np.ndarray:
    """Compute PD torques for all joints."""
    tau = np.zeros(mj_model.nv)

    for i in range(mj_model.njnt):
        jnt_type = mj_model.jnt_type[i]
        qpos_adr = mj_model.jnt_qposadr[i]
        dof_adr = mj_model.jnt_dofadr[i]

        if jnt_type == mujoco.mjtJoint.mjJNT_HINGE:
            # Wrap angular error to [-pi, pi]
            err = _wrap_to_pi(q_ref_t[qpos_adr] - _wrap_to_pi(mj_data.qpos[qpos_adr]))
            tau[dof_adr] = kp[dof_adr] * err - kv[dof_adr] * mj_data.qvel[dof_adr]

        elif jnt_type == mujoco.mjtJoint.mjJNT_SLIDE:
            err = q_ref_t[qpos_adr] - mj_data.qpos[qpos_adr]
            tau[dof_adr] = kp[dof_adr] * err - kv[dof_adr] * mj_data.qvel[dof_adr]

        elif jnt_type == mujoco.mjtJoint.mjJNT_BALL:
            q_curr = mj_data.qpos[qpos_adr : qpos_adr + 4]
            q_target = q_ref_t[qpos_adr : qpos_adr + 4]
            rot_err = _quat_p_error(q_curr, q_target)
            for d in range(3):
                tau[dof_adr + d] = (
                    kp[dof_adr + d] * rot_err[d]
                    - kv[dof_adr + d] * mj_data.qvel[dof_adr + d]
                )

        elif jnt_type == mujoco.mjtJoint.mjJNT_FREE:
            # qfrc_applied is in WORLD frame for free joints.
            q_quat_curr = mj_data.qpos[qpos_adr + 3 : qpos_adr + 7]
            q_quat_ref = q_ref_t[qpos_adr + 3 : qpos_adr + 7]

            rot_err = _quat_p_error(q_quat_curr, q_quat_ref)
            for d in range(3):
                tau[dof_adr + d] = (
                    kp[dof_adr + d] * rot_err[d]
                    - kv[dof_adr + d] * mj_data.qvel[dof_adr + d]
                )

            pos_curr = mj_data.qpos[qpos_adr : qpos_adr + 3]
            pos_ref = q_ref_t[qpos_adr : qpos_adr + 3]
            pos_err = pos_ref - pos_curr
            for d in range(3):
                tau[dof_adr + 3 + d] = (
                    kp[dof_adr + 3 + d] * pos_err[d]
                    - kv[dof_adr + 3 + d] * mj_data.qvel[dof_adr + 3 + d]
                )

    return tau


def _quat_p_error(q_curr: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    """Compute rotational P-error as axis*angle from quat_mul(q_ref, quat_inv(q_curr))."""
    # Ensure shortest path: q and -q represent the same rotation.
    if np.dot(q_ref, q_curr) < 0:
        q_ref = -q_ref
    dq = _quat_mul(q_ref, _quat_inv(q_curr))
    axis, angle = _quat_to_axis_angle(dq)
    return axis * angle


def _quat_mul(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Quaternion multiplication. Convention: [w, x, y, z]."""
    return np.array([
        u[0] * v[0] - u[1] * v[1] - u[2] * v[2] - u[3] * v[3],
        u[0] * v[1] + u[1] * v[0] + u[2] * v[3] - u[3] * v[2],
        u[0] * v[2] - u[1] * v[3] + u[2] * v[0] + u[3] * v[1],
        u[0] * v[3] + u[1] * v[2] - u[2] * v[1] + u[3] * v[0],
    ])


def _quat_inv(q: np.ndarray) -> np.ndarray:
    """Quaternion conjugate/inverse (for unit quaternions)."""
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def _quat_to_axis_angle(q: np.ndarray) -> tuple[np.ndarray, float]:
    """Extract rotation axis and angle from quaternion [w, x, y, z]."""
    # Angle
    vec = q[1:]
    sin_half = np.linalg.norm(vec)
    angle = 2.0 * np.arctan2(sin_half, q[0])
    # Wrap to [-pi, pi]
    angle = _wrap_to_pi(angle)
    # Note: ring negates this angle (maths.py:277) but ring's dynamics engine
    # compensates internally. MuJoCo uses standard convention where positive
    # qfrc_applied → positive angular acceleration. No negation needed here.

    # Axis
    if sin_half > 1e-10:
        axis = vec / sin_half
    else:
        axis = np.array([0.0, 0.0, 1.0])

    return axis, angle


def _wrap_to_pi(phi):
    return (phi + np.pi) % (2 * np.pi) - np.pi


def simulate_batch(
    model: Model,
    q_refs: list[np.ndarray],
    motion: dict[str, MotionConfig] | None = None,
    sensors: SensorConfig | None = None,
    control: ControlConfig | None = None,
    n_workers: int | None = None,
) -> list[tuple]:
    """Run simulation for a batch of reference trajectories.

    Uses ProcessPoolExecutor for parallelism.
    """
    if n_workers is None or n_workers <= 1:
        return [simulate(model, qr, motion, sensors, control) for qr in q_refs]

    # For multiprocessing, we serialize the arguments
    def _run(q_ref):
        return simulate(model, q_ref, motion, sensors, control)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
        results = list(executor.map(_run, q_refs))

    return results
