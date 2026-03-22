from __future__ import annotations

import concurrent.futures
import copy
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from rcmg_mujoco.motion import FreeMotion, MotionConfig
from rcmg_mujoco.sensors import compute_sensors
from rcmg_mujoco.types import ControlConfig, SensorConfig, Trajectory

if TYPE_CHECKING:
    from rcmg_mujoco.model import Model


# Default PD gains for free joint
_P_ROT = 100.0
# Default damping for free joint (used when ControlConfig.kv is 0)
_D_ROT = 5.0
_D_POS = 25.0


def simulate(
    model: Model,
    q_ref: np.ndarray,
    motion: dict[str, MotionConfig] | None = None,
    sensors: SensorConfig | None = None,
    control: ControlConfig | None = None,
) -> Trajectory:
    """Run forward dynamics through MuJoCo.

    For hinge/slide joints: uses MuJoCo position actuators (defined in MJCF).
    For free/ball joints: uses implicit spring/damper tracking via jnt_stiffness,
        dof_damping, and qpos_spring (updated each timestep to follow q_ref).
    For spring-damper joints (no actuator): driven by MJCF stiffness/damping.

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

    T = q_ref.shape[0]
    nq = mj_model.nq
    nv = mj_model.nv
    nbody = mj_model.nbody

    # Precompute actuator → qpos index mapping
    ctrl_qpos_map = np.array([
        mj_model.jnt_qposadr[mj_model.actuator_trnid[i, 0]]
        for i in range(mj_model.nu)
    ]) if mj_model.nu > 0 else np.array([], dtype=int)

    # Collect all free joints and ball joints for implicit spring tracking.
    # Free joint: set jnt_stiffness and update qpos_spring each timestep.
    # Ball joint: stiffness/damping set in MJCF; only qpos_spring needs updating.
    # MuJoCo handles spring forces implicitly in its solver.
    free_joints = []   # list of {"jnt_idx", "qpos_adr", "dof_adr", "physics_translation"}
    ball_joints = []   # list of {"jnt_idx", "qpos_adr"}

    if not control.kinematic:
        for i in range(mj_model.njnt):
            if mj_model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
                jnt_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, i)
                phys_trans = False
                if motion is not None and jnt_name in motion:
                    cfg = motion[jnt_name]
                    if isinstance(cfg, FreeMotion) and cfg.translation == "physics":
                        phys_trans = True
                free_joints.append({
                    "jnt_idx": i,
                    "qpos_adr": mj_model.jnt_qposadr[i],
                    "dof_adr": mj_model.jnt_dofadr[i],
                    "physics_translation": phys_trans,
                })
            elif mj_model.jnt_type[i] == mujoco.mjtJoint.mjJNT_BALL:
                ball_joints.append({
                    "jnt_idx": i,
                    "qpos_adr": mj_model.jnt_qposadr[i],
                })

    # Deep copy the model if we need to mutate stiffness/damping/qpos_spring,
    # so the original model is never modified (thread-safe for simulate_batch).
    if free_joints or ball_joints:
        mj_model = copy.deepcopy(mj_model)

    # Configure stiffness and damping for each free joint
    for fj in free_joints:
        idx = fj["jnt_idx"]
        dof_adr = fj["dof_adr"]

        kp_rot = _P_ROT
        if isinstance(control.kp, (int, float)):
            kp_rot = float(control.kp)

        mj_model.jnt_stiffness[idx] = kp_rot
        if isinstance(control.kv, (int, float)) and control.kv > 0:
            kv_rot = float(control.kv)
            kv_pos = float(control.kv) if not fj["physics_translation"] else 0.0
        else:
            kv_rot = _D_ROT
            kv_pos = _D_POS if not fj["physics_translation"] else 0.0
        mj_model.dof_damping[dof_adr:dof_adr + 3] += kv_rot
        mj_model.dof_damping[dof_adr + 3:dof_adr + 6] += kv_pos

    mj_data = mujoco.MjData(mj_model)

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

    # Detect native IMU sensors in the model (accelerometer/gyro)
    imu_sensor_map = {}  # {imu_name: {"acc_adr": int, "gyr_adr": int}}
    for imu_name in sensors.imus:
        acc_name = f"acc_{imu_name}"
        gyr_name = f"gyr_{imu_name}"
        acc_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, acc_name)
        gyr_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, gyr_name)
        if acc_id >= 0 and gyr_id >= 0:
            imu_sensor_map[imu_name] = {
                "acc_adr": mj_model.sensor_adr[acc_id],
                "gyr_adr": mj_model.sensor_adr[gyr_id],
            }
    has_native_sensors = len(imu_sensor_map) > 0 and not control.kinematic

    imu_rec = {}
    if has_native_sensors:
        for imu_name in imu_sensor_map:
            imu_rec[imu_name] = {
                "acc": np.zeros((T, 3)),
                "gyr": np.zeros((T, 3)),
            }

    # Set initial state from q_ref
    mj_data.qpos[:] = q_ref[0]
    mujoco.mj_forward(mj_model, mj_data)

    if control.kinematic:
        dt = mj_model.opt.timestep * max(control.substeps, 1)
        for t in range(T):
            mj_data.qpos[:] = q_ref[t]
            mujoco.mj_kinematics(mj_model, mj_data)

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

            # Update spring reference for all free/ball joints (implicit PD)
            for fj in free_joints:
                adr = fj["qpos_adr"]
                mj_model.qpos_spring[adr:adr + 7] = q_ref[t, adr:adr + 7]
            for bj in ball_joints:
                adr = bj["qpos_adr"]
                mj_model.qpos_spring[adr:adr + 4] = q_ref[t, adr:adr + 4]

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
            if has_native_sensors:
                sd = mj_data.sensordata
                for imu_name, addrs in imu_sensor_map.items():
                    imu_rec[imu_name]["acc"][t] = sd[addrs["acc_adr"]:addrs["acc_adr"] + 3]
                    imu_rec[imu_name]["gyr"][t] = sd[addrs["gyr_adr"]:addrs["gyr_adr"] + 3]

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

    # Compute IMU via finite-difference fallback if native sensors unavailable
    if (
        sensors.imus
        and not has_native_sensors
        and body_pos_rec is not None
        and body_quat_rec is not None
    ):
        body_quat_w2b = body_quat_rec.copy()
        body_quat_w2b[:, :, 1:] *= -1  # MuJoCo xquat (body→world) to world→body

        imu_body_ids = []
        imu_body_names = []
        for bname in sensors.imus:
            bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                imu_body_ids.append(bid)
                imu_body_names.append(bname)

        sensor_data = compute_sensors(
            body_pos_rec, body_quat_w2b, mj_model.opt.timestep, imu_body_ids
        )

        for bid, bname in zip(imu_body_ids, imu_body_names):
            imu_rec[bname] = sensor_data[bid]

    return Trajectory(
        time=time_rec,
        q=q_rec,
        qd=qd_rec,
        q_ref=q_ref,
        imu=imu_rec if imu_rec else None,
        contact_forces=contact_rec,
        body_pos=body_pos_dict,
        body_quat=body_quat_dict,
        body_pos_array=body_pos_rec,
        body_quat_array=body_quat_rec,
    )


def simulate_batch(
    model: Model,
    q_refs: list[np.ndarray],
    motion: dict[str, MotionConfig] | None = None,
    sensors: SensorConfig | None = None,
    control: ControlConfig | None = None,
    n_workers: int | None = None,
) -> list[Trajectory]:
    if n_workers is None or n_workers <= 1:
        return [simulate(model, qr, motion, sensors, control) for qr in q_refs]

    def _run(q_ref):
        return simulate(model, q_ref, motion, sensors, control)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
        results = list(executor.map(_run, q_refs))

    return results
