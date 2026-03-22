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


# Default PD gains for free joints (used when ControlConfig values are default)
_P_ROT = 100.0
_P_POS = 250.0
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
    For free joints: explicit PD control via qfrc_applied with separate
        translation and rotation gains.
    For ball joints: implicit spring/damper tracking via jnt_stiffness,
        dof_damping, and qpos_spring (updated each timestep).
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

    # Collect all free joints and ball joints.
    # Free joints: explicit PD via qfrc_applied (separate rotation/translation gains).
    # Ball joints: implicit spring/damper via qpos_spring (requires model copy).
    free_joints = []   # list of {"qpos_adr", "dof_adr", "kp_rot", "kp_pos", "kv_rot", "kv_pos"}
    ball_joints = []   # list of {"qpos_adr"}

    if not control.kinematic:
        for i in range(mj_model.njnt):
            if mj_model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
                jnt_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, i)
                phys_trans = False
                if motion is not None and jnt_name in motion:
                    cfg = motion[jnt_name]
                    if isinstance(cfg, FreeMotion) and cfg.translation == "physics":
                        phys_trans = True

                kp_rot = _P_ROT
                kp_pos = _P_POS
                if isinstance(control.kp, (int, float)):
                    kp_rot = float(control.kp)
                    kp_pos = float(control.kp)

                if isinstance(control.kv, (int, float)) and control.kv > 0:
                    kv_rot = float(control.kv)
                    kv_pos = float(control.kv)
                else:
                    kv_rot = _D_ROT
                    kv_pos = _D_POS

                if phys_trans:
                    kp_pos = 0.0
                    kv_pos = 0.0

                free_joints.append({
                    "qpos_adr": mj_model.jnt_qposadr[i],
                    "dof_adr": mj_model.jnt_dofadr[i],
                    "kp_rot": kp_rot,
                    "kp_pos": kp_pos,
                    "kv_rot": kv_rot,
                    "kv_pos": kv_pos,
                })
            elif mj_model.jnt_type[i] == mujoco.mjtJoint.mjJNT_BALL:
                ball_joints.append({
                    "qpos_adr": mj_model.jnt_qposadr[i],
                })

    # Deep copy the model only if ball joints need qpos_spring mutation.
    # Free joints no longer require model mutation (PD via qfrc_applied).
    if ball_joints:
        mj_model = copy.deepcopy(mj_model)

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

            # Free joints: explicit PD via qfrc_applied
            for fj in free_joints:
                qadr = fj["qpos_adr"]
                dadr = fj["dof_adr"]

                # Rotation PD (DOFs 0-2: angular velocity)
                quat_err = np.zeros(3)
                mujoco.mju_subQuat(quat_err, q_ref[t, qadr + 3:qadr + 7],
                                   mj_data.qpos[qadr + 3:qadr + 7])
                ang_vel = mj_data.qvel[dadr:dadr + 3]
                mj_data.qfrc_applied[dadr:dadr + 3] = (
                    fj["kp_rot"] * quat_err - fj["kv_rot"] * ang_vel
                )

                # Translation PD (DOFs 3-5: linear velocity)
                pos_err = q_ref[t, qadr:qadr + 3] - mj_data.qpos[qadr:qadr + 3]
                lin_vel = mj_data.qvel[dadr + 3:dadr + 6]
                mj_data.qfrc_applied[dadr + 3:dadr + 6] = (
                    fj["kp_pos"] * pos_err - fj["kv_pos"] * lin_vel
                )

            # Ball joints: implicit spring/damper via qpos_spring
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
