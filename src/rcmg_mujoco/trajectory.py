from __future__ import annotations

import math

import numpy as np

from rcmg_mujoco.motion import BallMotion, FreeMotion, HingeMotion, MotionConfig

_PI = math.pi
_TWO_PI = 2.0 * _PI
_MATH_EXP = math.exp
_MATH_ACOS = math.acos
_MATH_SQRT = math.sqrt
_MATH_SIN = math.sin
_MATH_COS = math.cos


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
        return 0.5 * (1.0 - phi / _PI)
    elif method.startswith("sigmoid"):
        scale = 1.5
        parts = method.split("-")
        if len(parts) == 2:
            scale = float(parts[1])
        hardcut = _PI - 0.01
        if phi > hardcut:
            return 0.0
        elif phi < -hardcut:
            return 1.0
        else:
            return 1.0 / (1.0 + _MATH_EXP(scale * phi))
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
    PI = _PI
    m_exp = _MATH_EXP

    ang_0 = rng.uniform(-PI, PI)
    rom_lower = ang_0 - rom_halfsize
    rom_upper = ang_0 + rom_halfsize

    if not range_of_motion:
        range_of_motion_method = "coinflip"

    # Pre-parse ROM method to avoid string checks in loop
    rom_is_coinflip = range_of_motion_method == "coinflip"
    rom_is_uniform = range_of_motion_method == "uniform"
    rom_sig_scale = 1.5
    rom_sig_hardcut = PI - 0.01
    rom_sig_neg_hardcut = -rom_sig_hardcut
    if not rom_is_coinflip and not rom_is_uniform:
        if not range_of_motion_method.startswith("sigmoid"):
            raise ValueError(f"Unknown ROM method: {range_of_motion_method}")
        parts = range_of_motion_method.split("-")
        if len(parts) == 2:
            rom_sig_scale = float(parts[1])
    rom_is_sigmoid = not rom_is_coinflip and not rom_is_uniform

    max_kf = round(duration / t_min) + 2
    kf_times = np.zeros(max_kf)
    kf_values = np.zeros(max_kf)
    kf_values[0] = ang_0
    n_kf = 1

    t = 0.0
    phi = ang_0
    do_rom = range_of_motion
    _rng_random = rng.random
    _rng_uniform = rng.uniform
    neg_PI = -PI

    while t < duration:
        if standstill_prob > 0.0 and _rng_random() < standstill_prob:
            delta_t = _rng_uniform(standstill_t_min, standstill_t_max)
        else:
            found = False
            for _ in range(max_iter):
                delta_t = _rng_uniform(t_min, t_max)

                # Inline _sign_probability_positive
                if rom_is_coinflip:
                    p_pos = 0.5
                elif rom_is_uniform:
                    p_pos = 0.5 * (1.0 - phi / PI)
                else:  # sigmoid
                    if phi > rom_sig_hardcut:
                        p_pos = 0.0
                    elif phi < rom_sig_neg_hardcut:
                        p_pos = 1.0
                    else:
                        p_pos = 1.0 / (1.0 + m_exp(rom_sig_scale * phi))

                sign = 1.0 if _rng_random() < p_pos else -1.0

                # Compute bounds for next angle
                lower = phi + sign * dang_min * delta_t
                upper = phi + sign * dang_max * delta_t

                if do_rom:
                    if lower < neg_PI:
                        lower = neg_PI
                    elif lower > PI:
                        lower = PI
                    if upper < neg_PI:
                        upper = neg_PI
                    elif upper > PI:
                        upper = PI

                # Sort so lower <= upper
                if lower > upper:
                    lower, upper = upper, lower

                # Clip to ROM bounds
                if lower < rom_lower:
                    lower = rom_lower
                if upper > rom_upper:
                    upper = rom_upper

                if lower >= upper:
                    continue

                next_phi = _rng_uniform(lower, upper)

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
                delta_t = _rng_uniform(t_min, t_max)
                if rom_is_coinflip:
                    p_pos = 0.5
                elif rom_is_uniform:
                    p_pos = 0.5 * (1.0 - phi / PI)
                else:
                    if phi > rom_sig_hardcut:
                        p_pos = 0.0
                    elif phi < rom_sig_neg_hardcut:
                        p_pos = 1.0
                    else:
                        p_pos = 1.0 / (1.0 + m_exp(rom_sig_scale * phi))
                sign = 1.0 if _rng_random() < p_pos else -1.0
                phi = phi + sign * dang_min * delta_t
                if do_rom:
                    if phi < rom_lower:
                        phi = rom_lower
                    elif phi > rom_upper:
                        phi = rom_upper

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
    _rng_random = rng.random
    _rng_uniform = rng.uniform
    _rng_choice = rng.choice
    _sign_arr = np.array([-1.0, 1.0])

    while t < duration:
        if standstill_prob > 0.0 and _rng_random() < standstill_prob:
            delta_t = _rng_uniform(standstill_t_min, standstill_t_max)
        else:
            delta_t = _rng_uniform(t_min, t_max)

            # Try to find valid position change
            found = False
            for _ in range(max_iter):
                sign = _rng_choice(_sign_arr)
                dx = sign * _rng_uniform(dpos_min, dpos_max) * delta_t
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
                if x < pos_min:
                    x = pos_min
                elif x > pos_max:
                    x = pos_max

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
    f = (x1 + x2) / 2 + (x1 - x2) / 2 * np.cos(alpha * _PI)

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
        n_bins = int(rng.integers(bins_min, bins_max + 1))

    vals = rng.uniform(0.0, 1.0, size=n_bins)
    # Manual cumsum + normalize for small arrays (avoids np.cumsum/concatenate overhead)
    out = np.empty(n_bins + 1)
    out[0] = 0.0
    acc = 0.0
    for i in range(n_bins):
        acc += float(vals[i])
        out[i + 1] = acc
    inv_total = 1.0 / acc
    for i in range(1, n_bins + 1):
        out[i] *= inv_total
    return out


def _biject_alpha(alpha: np.ndarray, cdf: np.ndarray) -> np.ndarray:
    """Remap alpha through a CDF using linear interpolation.

    cdf is shape (n+1,) with cdf[0]=0, cdf[-1]=1.
    The x-coordinates are evenly spaced on [0, 1].
    """
    n = len(cdf) - 1
    cdf_x = np.linspace(0.0, 1.0, n + 1)
    return np.interp(alpha, cdf_x, cdf)


def _generate_and_pad_cdfs(rng, n_kf, bins_min, bins_max):
    """Generate CDFs and return padded array + lengths for vectorized warp."""
    max_possible = (bins_max if bins_max is not None else bins_min) + 1
    # Pre-fill with 1.0 so padding is automatic
    cdf_array = np.ones((n_kf, max_possible))
    cdf_array[:, 0] = 0.0
    cdf_nbins = np.empty(n_kf, dtype=np.intp)
    fixed_bins = bins_max is None or bins_max == bins_min
    _rng_integers = rng.integers
    _rng_uniform = rng.uniform

    for i in range(n_kf):
        n_bins = bins_min if fixed_bins else int(_rng_integers(bins_min, bins_max + 1))
        vals = _rng_uniform(0.0, 1.0, size=n_bins)
        acc = 0.0
        for j in range(n_bins):
            acc += float(vals[j])
            cdf_array[i, j + 1] = acc
        inv_total = 1.0 / acc
        for j in range(1, n_bins + 1):
            cdf_array[i, j] *= inv_total
        cdf_nbins[i] = n_bins

    return cdf_array, cdf_nbins


def _warp_alpha_vectorized(seg_idx, alpha, cdf_array, cdf_nbins):
    """Fully vectorized CDF alpha warp using gathered indexing."""
    # Gather per-timestep CDF and bin count
    seg_cdf = cdf_array[seg_idx]       # (T, max_bins+1)
    seg_nbins = cdf_nbins[seg_idx]     # (T,)

    # Manual linear interpolation on evenly-spaced CDF x-coords
    # scaled = alpha * n_bins gives the float index into the CDF
    scaled = alpha * seg_nbins
    idx = np.minimum(np.floor(scaled).astype(np.intp), seg_nbins - 1)
    frac = scaled - idx

    # Gather CDF values at idx and idx+1
    T = len(alpha)
    t_idx = np.arange(T)
    y0 = seg_cdf[t_idx, idx]
    y1 = seg_cdf[t_idx, idx + 1]

    return y0 + frac * (y1 - y0)


def _warp_alpha_segments(seg_idx, alpha, cdfs, n_kf):
    """Warp alpha values per-segment using slice boundaries (not boolean masks)."""
    warped = np.empty_like(alpha)
    boundaries = np.searchsorted(seg_idx, np.arange(1, n_kf + 1))
    for seg in range(1, n_kf):
        start = boundaries[seg - 1]
        end = boundaries[seg]
        if start < end:
            warped[start:end] = _biject_alpha(alpha[start:end], cdfs[seg])
    return warped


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

    # Generate CDFs and warp alpha (fully vectorized)
    cdf_array, cdf_nbins = _generate_and_pad_cdfs(rng, n_kf, bins_min, bins_max)
    warped_alpha = _warp_alpha_vectorized(seg_idx, alpha, cdf_array, cdf_nbins)

    x1 = kf_values[seg_idx - 1]
    x2 = kf_values[seg_idx]
    f = (x1 + x2) / 2 + (x1 - x2) / 2 * np.cos(warped_alpha * _PI)

    f = np.where(t > kf_times[-1], kf_values[-1], f)
    return f


# ── Quaternion trajectory generation ──────────────────────────────────────


def _random_unit_quaternion(rng: np.random.Generator) -> np.ndarray:
    """Generate a uniformly random unit quaternion on SO(3).

    Uses the Shoemake method for uniform random rotations.
    Returns [w, x, y, z].
    """
    u = rng.uniform(0, 1, 3)
    u0, u1, u2 = float(u[0]), float(u[1]), float(u[2])
    s0 = _MATH_SQRT(1.0 - u0)
    s1 = _MATH_SQRT(u0)
    a1 = _TWO_PI * u1
    a2 = _TWO_PI * u2
    return np.array([
        s0 * _MATH_SIN(a1), s0 * _MATH_COS(a1),
        s1 * _MATH_SIN(a2), s1 * _MATH_COS(a2),
    ])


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


def _slerp_batch(q0: np.ndarray, q1: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Batched SLERP: q0 and q1 are (N, 4), t is (N,). Returns (N, 4)."""
    dot = np.sum(q0 * q1, axis=-1)

    # Ensure shortest path
    neg = dot < 0
    q1 = q1.copy()
    q1[neg] *= -1
    dot[neg] *= -1
    dot = np.minimum(dot, 1.0)

    # Threshold matching original _slerp
    near = dot > 0.9995
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)

    # Guard division by zero for near-parallel
    safe_sin = np.where(near, 1.0, sin_theta)
    s0 = np.where(near, 1.0 - t, np.sin((1.0 - t) * theta) / safe_sin)
    s1 = np.where(near, t, np.sin(t * theta) / safe_sin)

    result = s0[:, None] * q0 + s1[:, None] * q1

    # Normalize near-parallel (linear interp doesn't preserve unit norm)
    if np.any(near):
        norms = np.linalg.norm(result[near], axis=-1, keepdims=True)
        result[near] /= norms

    return result


def _geodesic_angle(q0: np.ndarray, q1: np.ndarray) -> float:
    """Compute the geodesic angle between two unit quaternions."""
    dot = abs(float(q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3]))
    if dot > 1.0:
        dot = 1.0
    return 2.0 * _MATH_ACOS(dot)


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
    m_sqrt = _MATH_SQRT
    m_sin = _MATH_SIN
    m_cos = _MATH_COS
    m_acos = _MATH_ACOS
    TWO_PI = _TWO_PI
    _rng_random = rng.random
    _rng_uniform = rng.uniform

    T = round(duration / dt)

    # Inline _random_unit_quaternion for initial quaternion
    u = rng.uniform(0, 1, 3)
    u0, u1, u2 = float(u[0]), float(u[1]), float(u[2])
    s0 = m_sqrt(1.0 - u0)
    s1 = m_sqrt(u0)
    a1 = TWO_PI * u1
    a2 = TWO_PI * u2
    cw, cx, cy, cz = s0 * m_sin(a1), s0 * m_cos(a1), s1 * m_sin(a2), s1 * m_cos(a2)

    max_kf = round(duration / t_min) + 2
    kf_times = np.zeros(max_kf)
    kf_quats = np.zeros((max_kf, 4))
    kf_quats[0] = [cw, cx, cy, cz]
    n_kf = 1

    t_elapsed = 0.0
    while t_elapsed < duration:
        if standstill_prob > 0.0 and _rng_random() < standstill_prob:
            delta_t = _rng_uniform(standstill_t_min, standstill_t_max)
            nw, nx, ny, nz = cw, cx, cy, cz
        else:
            found = False
            for _ in range(max_iter):
                delta_t = _rng_uniform(t_min, t_max)

                # Inline _random_unit_quaternion
                u = rng.uniform(0, 1, 3)
                u0, u1, u2 = float(u[0]), float(u[1]), float(u[2])
                s0 = m_sqrt(1.0 - u0)
                s1 = m_sqrt(u0)
                a1 = TWO_PI * u1
                a2 = TWO_PI * u2
                nw = s0 * m_sin(a1)
                nx = s0 * m_cos(a1)
                ny = s1 * m_sin(a2)
                nz = s1 * m_cos(a2)

                # Inline _geodesic_angle
                dot = abs(cw * nw + cx * nx + cy * ny + cz * nz)
                if dot > 1.0:
                    dot = 1.0
                angle = 2.0 * m_acos(dot)
                ang_vel = angle / delta_t

                if (delta_ang_min <= angle <= delta_ang_max
                        and ang_vel_min <= ang_vel <= ang_vel_max):
                    found = True
                    break

            if not found:
                # Fallback: small rotation around a random axis
                delta_t = _rng_uniform(t_min, t_max)
                angle = ang_vel_min * delta_t
                axis = rng.standard_normal(3)
                ax0, ax1, ax2 = float(axis[0]), float(axis[1]), float(axis[2])
                inv_norm = 1.0 / (m_sqrt(ax0 * ax0 + ax1 * ax1 + ax2 * ax2) + 1e-10)
                ax0 *= inv_norm
                ax1 *= inv_norm
                ax2 *= inv_norm
                half = angle / 2.0
                ch = m_cos(half)
                sh = m_sin(half)
                dw, dx, dy, dz = ch, sh * ax0, sh * ax1, sh * ax2
                # Inline _qmul(q_delta, q_cur)
                nw = dw * cw - dx * cx - dy * cy - dz * cz
                nx = dw * cx + dx * cw + dy * cz - dz * cy
                ny = dw * cy - dx * cz + dy * cw + dz * cx
                nz = dw * cz + dx * cy - dy * cx + dz * cw
                # Normalize
                inv_n = 1.0 / m_sqrt(nw * nw + nx * nx + ny * ny + nz * nz)
                nw *= inv_n
                nx *= inv_n
                ny *= inv_n
                nz *= inv_n

        t_elapsed += delta_t
        cw, cx, cy, cz = nw, nx, ny, nz
        kf_times[n_kf] = t_elapsed
        kf_quats[n_kf, 0] = cw
        kf_quats[n_kf, 1] = cx
        kf_quats[n_kf, 2] = cy
        kf_quats[n_kf, 3] = cz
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
    a0, a1, a2, a3 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    b0, b1, b2, b3 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return np.array([
        a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
        a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
        a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
        a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
    ])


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
        cdf_array, cdf_nbins = _generate_and_pad_cdfs(rng, n_kf, cdf_bins_min, cdf_bins_max)
        alpha = _warp_alpha_vectorized(seg_idx, alpha, cdf_array, cdf_nbins)

    # Cosine easing: alpha_cos = 0.5 * (1 - cos(alpha * pi))
    alpha = 0.5 * (1.0 - np.cos(alpha * _PI))

    # Vectorized SLERP: gather q0/q1 for all timesteps, batch compute
    q0_all = kf_quats[seg_idx - 1]  # (T, 4)
    q1_all = kf_quats[seg_idx]      # (T, 4)
    result = _slerp_batch(q0_all, q1_all, alpha)

    # Beyond last keyframe: hold
    beyond = t_grid > kf_times[-1]
    if np.any(beyond):
        result[beyond] = kf_quats[-1]

    return result


# ── Utilities ────────────────────────────────────────────────────────────────


def _wrap_to_pi(phi: np.ndarray) -> np.ndarray:
    return (phi + _PI) % _TWO_PI - _PI
