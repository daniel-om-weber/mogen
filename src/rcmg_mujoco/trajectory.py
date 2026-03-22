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
    T = round(duration / dt)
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
            assert isinstance(cfg, BallMotion)
            q_ref[:, adr : adr + 4] = _generate_quaternion_trajectory(
                rng, duration, dt,
                ang_vel_min=cfg.ang_vel_range[0],
                ang_vel_max=cfg.ang_vel_range[1],
                t_min=cfg.keyframe_interval[0],
                t_max=cfg.keyframe_interval[1],
                standstill_prob=cfg.standstill_prob,
                standstill_t_min=cfg.standstill_duration[0],
                standstill_t_max=cfg.standstill_duration[1],
                delta_ang_min=cfg.delta_ang_min,
                delta_ang_max=cfg.delta_ang_max,
                randomized_interpolation=cfg.randomized_interpolation,
                cdf_bins_min=cfg.cdf_bins_min,
                cdf_bins_max=cfg.cdf_bins_max,
            )

        elif typ == "free":
            assert isinstance(cfg, FreeMotion)
            quats = _generate_quaternion_trajectory(
                rng, duration, dt,
                ang_vel_min=cfg.ang_vel_range[0],
                ang_vel_max=cfg.ang_vel_range[1],
                t_min=cfg.keyframe_interval[0],
                t_max=cfg.keyframe_interval[1],
                standstill_prob=cfg.standstill_prob,
                standstill_t_min=cfg.standstill_duration[0],
                standstill_t_max=cfg.standstill_duration[1],
                delta_ang_min=cfg.delta_ang_min,
                delta_ang_max=cfg.delta_ang_max,
                randomized_interpolation=cfg.randomized_interpolation,
                cdf_bins_min=cfg.cdf_bins_min,
                cdf_bins_max=cfg.cdf_bins_max,
            )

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
                            randomized_interpolation=cfg.randomized_interpolation,
                            cdf_bins_min=cfg.cdf_bins_min,
                            cdf_bins_max=cfg.cdf_bins_max,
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
            delta_ang_min=cfg.delta_ang_min,
            delta_ang_max=cfg.delta_ang_max,
            range_of_motion=cfg.range_of_motion,
            range_of_motion_method=cfg.range_of_motion_method,
            rom_halfsize=cfg.rom_halfsize,
            randomized_interpolation=cfg.randomized_interpolation,
            cdf_bins_min=cfg.cdf_bins_min,
            cdf_bins_max=cfg.cdf_bins_max,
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
            randomized_interpolation=cfg.randomized_interpolation,
            cdf_bins_min=cfg.cdf_bins_min,
            cdf_bins_max=cfg.cdf_bins_max,
        )


# ── Sign bias helpers (ROM methods) ─────────────────────────────────────────


def _sign_probability_positive(phi: float, method: str) -> float:
    """Return probability of choosing sign=+1 for next keyframe."""
    if method == "coinflip":
        return 0.5
    elif method == "uniform":
        return 0.5 * (1.0 - phi / np.pi)
    elif method.startswith("sigmoid"):
        scale = 1.5
        parts = method.split("-")
        if len(parts) == 2:
            scale = float(parts[1])
        hardcut = np.pi - 0.01
        if phi > hardcut:
            return 0.0
        elif phi < -hardcut:
            return 1.0
        else:
            return 1.0 / (1.0 + np.exp(scale * phi))
    else:
        raise ValueError(f"Unknown ROM method: {method}")


# ── Angle trajectory generation ──────────────────────────────────────────────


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
    delta_ang_min: float = 0.0,
    delta_ang_max: float = 2 * np.pi,
    range_of_motion: bool = True,
    range_of_motion_method: str = "uniform",
    rom_halfsize: float = 2 * np.pi,
    randomized_interpolation: bool = False,
    cdf_bins_min: int = 5,
    cdf_bins_max: int | None = None,
) -> np.ndarray:
    """Generate a random angle trajectory using keyframe + cosine interpolation.

    Port of ring's random_angle_over_time + _resolve_range_of_motion.
    """
    ang_0 = rng.uniform(-np.pi, np.pi)
    rom_lower = ang_0 - rom_halfsize
    rom_upper = ang_0 + rom_halfsize

    if not range_of_motion:
        range_of_motion_method = "coinflip"

    max_kf = round(duration / t_min) + 2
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
            found = False
            for _ in range(max_iter):
                delta_t = rng.uniform(t_min, t_max)

                # Choose direction with ROM bias
                p_pos = _sign_probability_positive(phi, range_of_motion_method)
                sign = 1.0 if rng.random() < p_pos else -1.0

                # Compute bounds for next angle
                lower = phi + sign * dang_min * delta_t
                upper = phi + sign * dang_max * delta_t

                if range_of_motion:
                    lower = np.clip(lower, -np.pi, np.pi)
                    upper = np.clip(upper, -np.pi, np.pi)

                # Sort so lower <= upper
                lower, upper = min(lower, upper), max(lower, upper)

                # Clip to ROM bounds
                lower = max(lower, rom_lower)
                upper = min(upper, rom_upper)

                if lower >= upper:
                    continue

                next_phi = rng.uniform(lower, upper)

                # Validate constraints
                delta_phi = abs(next_phi - phi)
                dang = delta_phi / delta_t
                if (delta_ang_min <= delta_phi <= delta_ang_max
                        and dang_min <= dang <= dang_max):
                    phi = next_phi
                    found = True
                    break

            if not found:
                # Fallback: minimal step in biased direction
                delta_t = rng.uniform(t_min, t_max)
                p_pos = _sign_probability_positive(phi, range_of_motion_method)
                sign = 1.0 if rng.random() < p_pos else -1.0
                phi = phi + sign * dang_min * delta_t
                if range_of_motion:
                    phi = np.clip(phi, rom_lower, rom_upper)

        t += delta_t
        kf_times[n_kf] = t
        kf_values[n_kf] = phi
        n_kf += 1
        if n_kf >= max_kf:
            break

    kf_times = kf_times[:n_kf]
    kf_values = kf_values[:n_kf]

    N = round(duration / dt)
    t_grid = np.arange(N) * dt

    if randomized_interpolation:
        result = _cdf_cos_interpolate(
            t_grid, kf_times, kf_values, rng, cdf_bins_min, cdf_bins_max
        )
    else:
        result = _cos_interpolate(t_grid, kf_times, kf_values)

    result = _wrap_to_pi(result)
    return result


# ── Position trajectory generation ───────────────────────────────────────────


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
    randomized_interpolation: bool = False,
    cdf_bins_min: int = 5,
    cdf_bins_max: int | None = None,
) -> np.ndarray:
    """Generate a random position trajectory with position bounds.

    Port of ring's random_position_over_time.
    """
    pos_0 = initial_pos if initial_pos is not None else rng.uniform(pos_min, pos_max)

    max_kf = round(duration / t_min) + 2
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

    N = round(duration / dt)
    t_grid = np.arange(N) * dt

    if randomized_interpolation:
        return _cdf_cos_interpolate(
            t_grid, kf_times, kf_values, rng, cdf_bins_min, cdf_bins_max
        )
    else:
        return _cos_interpolate(t_grid, kf_times, kf_values)


# ── Interpolation ────────────────────────────────────────────────────────────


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


def _generate_cdf(
    rng: np.random.Generator,
    bins_min: int,
    bins_max: int | None,
) -> np.ndarray:
    """Generate a random monotonic CDF on [0, 1].

    Returns array of shape (n_bins + 1,) starting at 0.0 and ending at 1.0.
    Port of ring's _generate_cdf.
    """
    if bins_max is None or bins_max == bins_min:
        n_bins = bins_min
    else:
        n_bins = rng.integers(bins_min, bins_max + 1)

    vals = rng.uniform(0.0, 1.0, size=n_bins)
    cdf = np.cumsum(vals)
    cdf = cdf / cdf[-1]  # normalize to [0, 1]
    return np.concatenate(([0.0], cdf))


def _biject_alpha(alpha: np.ndarray, cdf: np.ndarray) -> np.ndarray:
    """Remap alpha through a CDF using linear interpolation.

    cdf is shape (n+1,) with cdf[0]=0, cdf[-1]=1.
    The x-coordinates are evenly spaced on [0, 1].
    """
    n = len(cdf) - 1
    cdf_x = np.linspace(0.0, 1.0, n + 1)
    return np.interp(alpha, cdf_x, cdf)


def _cdf_cos_interpolate(
    t: np.ndarray,
    kf_times: np.ndarray,
    kf_values: np.ndarray,
    rng: np.random.Generator,
    bins_min: int = 5,
    bins_max: int | None = None,
) -> np.ndarray:
    """Cosine interpolation with per-segment CDF alpha warping.

    Port of ring's randomized interpolation.
    """
    n_kf = len(kf_times)
    seg_idx = np.clip(np.searchsorted(kf_times, t, side="right"), 1, n_kf - 1)
    dx = kf_times[seg_idx] - kf_times[seg_idx - 1]
    alpha = np.where(
        dx == 0, 0.0, (t - kf_times[seg_idx - 1]) / np.where(dx == 0, 1.0, dx)
    )
    alpha = np.clip(alpha, 0.0, 1.0)

    # Generate one CDF per keyframe segment and warp alpha
    cdfs = [_generate_cdf(rng, bins_min, bins_max) for _ in range(n_kf)]
    warped_alpha = np.empty_like(alpha)
    for seg in range(1, n_kf):
        mask = seg_idx == seg
        if np.any(mask):
            warped_alpha[mask] = _biject_alpha(alpha[mask], cdfs[seg])

    x1 = kf_values[seg_idx - 1]
    x2 = kf_values[seg_idx]
    f = (x1 + x2) / 2 + (x1 - x2) / 2 * np.cos(warped_alpha * np.pi)

    f = np.where(t > kf_times[-1], kf_values[-1], f)
    return f


# ── Quaternion trajectory generation ──────────────────────────────────────


def _random_unit_quaternion(rng: np.random.Generator) -> np.ndarray:
    """Generate a uniformly random unit quaternion on SO(3).

    Uses the Shoemake method for uniform random rotations.
    Returns [w, x, y, z].
    """
    u = rng.uniform(0, 1, 3)
    w = np.sqrt(1 - u[0]) * np.sin(2 * np.pi * u[1])
    x = np.sqrt(1 - u[0]) * np.cos(2 * np.pi * u[1])
    y = np.sqrt(u[0]) * np.sin(2 * np.pi * u[2])
    z = np.sqrt(u[0]) * np.cos(2 * np.pi * u[2])
    return np.array([w, x, y, z])


def _slerp(q0: np.ndarray, q1: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Spherical linear interpolation between two quaternions.

    Args:
        q0: Start quaternion, shape (4,) [w, x, y, z].
        q1: End quaternion, shape (4,) [w, x, y, z].
        t: Interpolation parameters, shape (N,) in [0, 1].

    Returns:
        Interpolated quaternions, shape (N, 4).
    """
    dot = np.dot(q0, q1)
    # Ensure shortest path
    if dot < 0:
        q1 = -q1
        dot = -dot
    dot = np.clip(dot, -1.0, 1.0)

    # Near-parallel: fall back to normalized linear interpolation
    if dot > 0.9995:
        result = q0[None, :] * (1 - t[:, None]) + q1[None, :] * t[:, None]
        return result / np.linalg.norm(result, axis=-1, keepdims=True)

    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    s0 = np.sin((1 - t) * theta) / sin_theta
    s1 = np.sin(t * theta) / sin_theta
    return s0[:, None] * q0[None, :] + s1[:, None] * q1[None, :]


def _geodesic_angle(q0: np.ndarray, q1: np.ndarray) -> float:
    """Compute the geodesic angle between two unit quaternions."""
    dot = abs(np.dot(q0, q1))
    dot = min(dot, 1.0)
    return 2.0 * np.arccos(dot)


def _generate_quaternion_trajectory(
    rng: np.random.Generator,
    duration: float,
    dt: float,
    ang_vel_min: float = 0.2,
    ang_vel_max: float = 2.0,
    t_min: float = 0.3,
    t_max: float = 1.5,
    max_iter: int = 10,
    standstill_prob: float = 0.0,
    standstill_t_min: float = 0.5,
    standstill_t_max: float = 5.0,
    delta_ang_min: float = 0.0,
    delta_ang_max: float = 2 * np.pi,
    randomized_interpolation: bool = False,
    cdf_bins_min: int = 5,
    cdf_bins_max: int | None = None,
) -> np.ndarray:
    """Generate a random quaternion trajectory using keyframe + SLERP.

    Uses uniform SO(3) sampling for keyframes and SLERP interpolation
    with cosine-warped (or CDF-warped) parameter for smooth motion.

    Returns:
        Array of shape (T, 4) with [w, x, y, z] quaternions.
    """
    T = round(duration / dt)
    q0 = _random_unit_quaternion(rng)

    max_kf = round(duration / t_min) + 2
    kf_times = np.zeros(max_kf)
    kf_quats = np.zeros((max_kf, 4))
    kf_quats[0] = q0
    n_kf = 1

    t = 0.0
    q_cur = q0
    while t < duration:
        if standstill_prob > 0.0 and rng.random() < standstill_prob:
            delta_t = rng.uniform(standstill_t_min, standstill_t_max)
            q_next = q_cur  # hold current orientation
        else:
            found = False
            for _ in range(max_iter):
                delta_t = rng.uniform(t_min, t_max)
                q_next = _random_unit_quaternion(rng)
                angle = _geodesic_angle(q_cur, q_next)
                ang_vel = angle / delta_t

                if (delta_ang_min <= angle <= delta_ang_max
                        and ang_vel_min <= ang_vel <= ang_vel_max):
                    found = True
                    break

            if not found:
                # Fallback: small rotation around a random axis
                delta_t = rng.uniform(t_min, t_max)
                angle = ang_vel_min * delta_t
                axis = rng.standard_normal(3)
                axis = axis / (np.linalg.norm(axis) + 1e-10)
                half = angle / 2
                q_next = np.array([np.cos(half), *(np.sin(half) * axis)])
                # Compose: q_next = q_delta * q_cur
                q_next = _qmul(q_next, q_cur)
                q_next = q_next / np.linalg.norm(q_next)

        t += delta_t
        q_cur = q_next
        kf_times[n_kf] = t
        kf_quats[n_kf] = q_cur
        n_kf += 1
        if n_kf >= max_kf:
            break

    kf_times = kf_times[:n_kf]
    kf_quats = kf_quats[:n_kf]

    t_grid = np.arange(T) * dt
    return _slerp_interpolate(t_grid, kf_times, kf_quats, rng,
                              randomized_interpolation, cdf_bins_min, cdf_bins_max)


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Quaternion multiplication (single pair). [w, x, y, z] convention."""
    w = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3]
    x = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2]
    y = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1]
    z = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0]
    return np.array([w, x, y, z])


def _slerp_interpolate(
    t_grid: np.ndarray,
    kf_times: np.ndarray,
    kf_quats: np.ndarray,
    rng: np.random.Generator,
    randomized: bool = False,
    cdf_bins_min: int = 5,
    cdf_bins_max: int | None = None,
) -> np.ndarray:
    """Interpolate quaternion keyframes using SLERP with cosine-warped alpha."""
    n_kf = len(kf_times)
    seg_idx = np.clip(np.searchsorted(kf_times, t_grid, side="right"), 1, n_kf - 1)
    dx = kf_times[seg_idx] - kf_times[seg_idx - 1]
    alpha = np.where(dx == 0, 0.0,
                     (t_grid - kf_times[seg_idx - 1]) / np.where(dx == 0, 1.0, dx))
    alpha = np.clip(alpha, 0.0, 1.0)

    # Apply cosine easing for smooth acceleration/deceleration
    if randomized:
        cdfs = [_generate_cdf(rng, cdf_bins_min, cdf_bins_max) for _ in range(n_kf)]
        warped = np.empty_like(alpha)
        for seg in range(1, n_kf):
            mask = seg_idx == seg
            if np.any(mask):
                warped[mask] = _biject_alpha(alpha[mask], cdfs[seg])
        alpha = warped

    # Cosine easing: alpha_cos = 0.5 * (1 - cos(alpha * pi))
    alpha = 0.5 * (1.0 - np.cos(alpha * np.pi))

    # SLERP each sample between its pair of keyframes
    result = np.zeros((len(t_grid), 4))
    for seg in range(1, n_kf):
        mask = seg_idx == seg
        if not np.any(mask):
            continue
        q0 = kf_quats[seg - 1]
        q1 = kf_quats[seg]
        result[mask] = _slerp(q0, q1, alpha[mask])

    # Beyond last keyframe: hold
    beyond = t_grid > kf_times[-1]
    if np.any(beyond):
        result[beyond] = kf_quats[-1]

    return result


# ── Utilities ────────────────────────────────────────────────────────────────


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

    norms = np.linalg.norm(quats, axis=-1, keepdims=True)
    quats = quats / np.where(norms == 0, 1.0, norms)

    return quats
