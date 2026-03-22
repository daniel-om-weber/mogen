from __future__ import annotations

import numpy as np

from rcmg_mujoco.motion import BallMotion, FreeMotion, HingeMotion, MotionConfig


def generate_q_ref(
    motion: dict[str, MotionConfig],
    joint_info: list[dict],
    duration: float,
    dt: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate reference joint trajectories.

    Args:
        motion: Per-joint motion config keyed by joint name.
        joint_info: List of dicts with keys 'name', 'type', 'qpos_adr', 'qpos_width'.
        duration: Duration in seconds.
        dt: Timestep.
        rng: Numpy random generator.

    Returns:
        Array of shape (T, nq).
    """
    T = int(duration / dt)
    nq = sum(j["qpos_width"] for j in joint_info)
    q_ref = np.zeros((T, nq))

    for ji in joint_info:
        name = ji["name"]
        typ = ji["type"]
        adr = ji["qpos_adr"]
        w = ji["qpos_width"]

        if name not in motion:
            # Default: identity for quaternion parts, zero otherwise
            if typ == "ball":
                q_ref[:, adr] = 1.0  # w component
            elif typ == "free":
                q_ref[:, adr + 3] = 1.0  # quat w component
            continue

        cfg = motion[name]

        if typ == "hinge" or typ == "slide":
            q_ref[:, adr] = _generate_scalar_trajectory(cfg, typ, duration, dt, rng)

        elif typ == "ball":
            euler = np.stack(
                [
                    _generate_angle_trajectory(
                        rng,
                        duration,
                        dt,
                        cfg.ang_vel_range[0],
                        cfg.ang_vel_range[1],
                        cfg.keyframe_interval[0],
                        cfg.keyframe_interval[1],
                        standstill_prob=cfg.standstill_prob,
                        standstill_t_min=cfg.standstill_duration[0],
                        standstill_t_max=cfg.standstill_duration[1],
                    )
                    for _ in range(3)
                ],
                axis=-1,
            )
            q_ref[:, adr : adr + 4] = _euler_to_quat(euler)

        elif typ == "free":
            assert isinstance(cfg, FreeMotion)
            # Rotation: 3 euler angles -> quaternion
            euler = np.stack(
                [
                    _generate_angle_trajectory(
                        rng,
                        duration,
                        dt,
                        cfg.ang_vel_range[0],
                        cfg.ang_vel_range[1],
                        cfg.keyframe_interval[0],
                        cfg.keyframe_interval[1],
                        standstill_prob=cfg.standstill_prob,
                        standstill_t_min=cfg.standstill_duration[0],
                        standstill_t_max=cfg.standstill_duration[1],
                    )
                    for _ in range(3)
                ],
                axis=-1,
            )
            quats = _euler_to_quat(euler)

            # Translation
            if cfg.translation == "track":
                assert cfg.lin_vel_range is not None
                pos = np.stack(
                    [
                        _generate_position_trajectory(
                            rng,
                            duration,
                            dt,
                            dpos_min=cfg.lin_vel_range[0],
                            dpos_max=cfg.lin_vel_range[1],
                            pos_min=cfg.pos_range[0] if cfg.pos_range else -10.0,
                            pos_max=cfg.pos_range[1] if cfg.pos_range else 10.0,
                            t_min=cfg.keyframe_interval[0],
                            t_max=cfg.keyframe_interval[1],
                            standstill_prob=cfg.standstill_prob,
                            standstill_t_min=cfg.standstill_duration[0],
                            standstill_t_max=cfg.standstill_duration[1],
                        )
                        for _ in range(3)
                    ],
                    axis=-1,
                )
            else:
                pos = np.zeros((T, 3))

            # MuJoCo free joint: [pos(3), quat(4)]
            q_ref[:, adr : adr + 3] = pos
            q_ref[:, adr + 3 : adr + 7] = quats

    return q_ref


def _generate_scalar_trajectory(
    cfg: HingeMotion,
    joint_type: str,
    duration: float,
    dt: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if joint_type == "hinge":
        return _generate_angle_trajectory(
            rng,
            duration,
            dt,
            dang_min=cfg.vel_range[0],
            dang_max=cfg.vel_range[1],
            t_min=cfg.keyframe_interval[0],
            t_max=cfg.keyframe_interval[1],
            standstill_prob=cfg.standstill_prob,
            standstill_t_min=cfg.standstill_duration[0],
            standstill_t_max=cfg.standstill_duration[1],
        )
    else:
        # slide joint
        return _generate_position_trajectory(
            rng,
            duration,
            dt,
            dpos_min=cfg.vel_range[0],
            dpos_max=cfg.vel_range[1],
            pos_min=cfg.pos_range[0] if cfg.pos_range else -10.0,
            pos_max=cfg.pos_range[1] if cfg.pos_range else 10.0,
            t_min=cfg.keyframe_interval[0],
            t_max=cfg.keyframe_interval[1],
            standstill_prob=cfg.standstill_prob,
            standstill_t_min=cfg.standstill_duration[0],
            standstill_t_max=cfg.standstill_duration[1],
            initial_pos=cfg.initial_pos,
        )


def _generate_angle_trajectory(
    rng: np.random.Generator,
    duration: float,
    dt: float,
    dang_min: float = 0.2,
    dang_max: float = 3.0,
    t_min: float = 0.3,
    t_max: float = 1.5,
    max_iter: int = 5,
    standstill_prob: float = 0.0,
    standstill_t_min: float = 0.5,
    standstill_t_max: float = 5.0,
) -> np.ndarray:
    """Generate a random angle trajectory using keyframe + cosine interpolation.

    Port of ring's random_angle_over_time.
    """
    ang_0 = rng.uniform(-np.pi, np.pi)

    # Preallocate keyframes: (time, value)
    max_kf = int(duration / t_min) + 2
    kf_times = np.zeros(max_kf)
    kf_values = np.zeros(max_kf)
    kf_values[0] = ang_0
    n_kf = 1

    t = 0.0
    phi = ang_0
    while t < duration:
        if standstill_prob > 0.0 and rng.random() < standstill_prob:
            delta_t = rng.uniform(standstill_t_min, standstill_t_max)
        else:
            # Try to find a valid next keyframe
            found = False
            for _ in range(max_iter):
                delta_t = rng.uniform(t_min, t_max)
                sign = rng.choice([-1.0, 1.0])
                delta_ang = sign * rng.uniform(dang_min * delta_t, dang_max * delta_t)
                next_phi = phi + delta_ang

                # Check velocity constraints
                actual_vel = abs(delta_ang) / delta_t
                if dang_min <= actual_vel <= dang_max:
                    phi = next_phi
                    found = True
                    break

            if not found:
                delta_t = rng.uniform(t_min, t_max)
                sign = rng.choice([-1.0, 1.0])
                phi = phi + sign * dang_min * delta_t

        t += delta_t
        kf_times[n_kf] = t
        kf_values[n_kf] = phi
        n_kf += 1
        if n_kf >= max_kf:
            break

    # Trim
    kf_times = kf_times[:n_kf]
    kf_values = kf_values[:n_kf]

    # Resample via cosine interpolation
    N = int(duration / dt)
    t_grid = np.arange(N) * dt
    result = _cos_interpolate(t_grid, kf_times, kf_values)

    # Wrap to [-pi, pi]
    result = _wrap_to_pi(result)
    return result


def _generate_position_trajectory(
    rng: np.random.Generator,
    duration: float,
    dt: float,
    dpos_min: float = 0.1,
    dpos_max: float = 1.0,
    pos_min: float = -10.0,
    pos_max: float = 10.0,
    t_min: float = 0.3,
    t_max: float = 1.5,
    max_iter: int = 100,
    standstill_prob: float = 0.0,
    standstill_t_min: float = 0.5,
    standstill_t_max: float = 5.0,
    initial_pos: float | None = None,
) -> np.ndarray:
    """Generate a random position trajectory with position bounds.

    Port of ring's random_position_over_time.
    """
    pos_0 = initial_pos if initial_pos is not None else rng.uniform(pos_min, pos_max)

    max_kf = int(duration / t_min) + 2
    kf_times = np.zeros(max_kf)
    kf_values = np.zeros(max_kf)
    kf_values[0] = pos_0
    n_kf = 1

    t = 0.0
    x = pos_0
    while t < duration:
        if standstill_prob > 0.0 and rng.random() < standstill_prob:
            delta_t = rng.uniform(standstill_t_min, standstill_t_max)
        else:
            delta_t = rng.uniform(t_min, t_max)

            # Try to find valid position change
            found = False
            for _ in range(max_iter):
                sign = rng.choice([-1.0, 1.0])
                dx = sign * rng.uniform(dpos_min, dpos_max) * delta_t
                new_x = x + dx
                actual_vel = abs(dx) / delta_t

                if (
                    dpos_min <= actual_vel <= dpos_max
                    and pos_min <= new_x <= pos_max
                ):
                    x = new_x
                    found = True
                    break

            if not found:
                x = np.clip(x, pos_min, pos_max)

        t += delta_t
        kf_times[n_kf] = t
        kf_values[n_kf] = x
        n_kf += 1
        if n_kf >= max_kf:
            break

    kf_times = kf_times[:n_kf]
    kf_values = kf_values[:n_kf]

    N = int(duration / dt)
    t_grid = np.arange(N) * dt
    return _cos_interpolate(t_grid, kf_times, kf_values)


def _cos_interpolate(
    t: np.ndarray, kf_times: np.ndarray, kf_values: np.ndarray
) -> np.ndarray:
    """Cosine interpolation between keyframes.

    Port of ring's cosInterpolate.
    """
    i = np.clip(np.searchsorted(kf_times, t, side="right"), 1, len(kf_times) - 1)
    dx = kf_times[i] - kf_times[i - 1]
    alpha = np.where(dx == 0, 0.0, (t - kf_times[i - 1]) / np.where(dx == 0, 1.0, dx))
    alpha = np.clip(alpha, 0.0, 1.0)

    x1 = kf_values[i - 1]
    x2 = kf_values[i]
    f = (x1 + x2) / 2 + (x1 - x2) / 2 * np.cos(alpha * np.pi)

    # Clamp beyond last keyframe
    f = np.where(t > kf_times[-1], kf_values[-1], f)
    return f


def _wrap_to_pi(phi: np.ndarray) -> np.ndarray:
    return (phi + np.pi) % (2 * np.pi) - np.pi


def _euler_to_quat(angles: np.ndarray) -> np.ndarray:
    """Convert ZYX intrinsic Euler angles to quaternion [w, x, y, z].

    Args:
        angles: Array of shape (N, 3) with [z, y, x] Euler angles.

    Returns:
        Array of shape (N, 4) with [w, x, y, z] quaternions.
    """
    # ZYX intrinsic: R = Rz * Ry * Rx
    # Equivalent to constructing three axis-angle quats and multiplying
    z, y, x = angles[:, 0], angles[:, 1], angles[:, 2]

    cx, sx = np.cos(x / 2), np.sin(x / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    cz, sz = np.cos(z / 2), np.sin(z / 2)

    # q = qz * qy * qx (intrinsic ZYX)
    w = cz * cy * cx + sz * sy * sx
    qx = cz * cy * sx - sz * sy * cx
    qy = cz * sy * cx + sz * cy * sx
    qz = sz * cy * cx - cz * sy * sx

    quats = np.stack([w, qx, qy, qz], axis=-1)

    # Normalize
    norms = np.linalg.norm(quats, axis=-1, keepdims=True)
    quats = quats / np.where(norms == 0, 1.0, norms)

    return quats
