from __future__ import annotations

import numpy as np


def compute_sensors(
    body_pos: np.ndarray,
    body_quat: np.ndarray,
    dt: float,
    imu_body_ids: list[int] | None = None,
    gravity: np.ndarray | None = None,
) -> dict[int, dict[str, np.ndarray]]:
    """Compute IMU sensor readings from body transform trajectories.

    Args:
        body_pos: Body positions, shape (T, nbody, 3).
        body_quat: Body quaternions [w,x,y,z], shape (T, nbody, 4).
            Must be world→body (ring convention). If using MuJoCo's xquat
            (body→world), conjugate first: quat[:, :, 1:] *= -1.
        dt: Timestep.
        imu_body_ids: List of body IDs to compute IMU for.
        gravity: Gravity vector in world frame, default [0, 0, -9.81].

    Returns:
        Dict mapping body_id -> {"acc": (T,3), "gyr": (T,3)}.
    """
    if gravity is None:
        gravity = np.array([0.0, 0.0, -9.81])

    if imu_body_ids is None:
        return {}

    result = {}
    for bid in imu_body_ids:
        pos = body_pos[:, bid]  # (T, 3)
        quat = body_quat[:, bid]  # (T, 4)

        acc = _accelerometer(pos, quat, gravity, dt)
        gyr = _gyroscope(quat, dt)

        result[bid] = {"acc": acc, "gyr": gyr}

    return result


def _accelerometer(
    pos: np.ndarray,
    quat: np.ndarray,
    gravity: np.ndarray,
    dt: float,
    n: int = 1,
) -> np.ndarray:
    """Compute accelerometer readings.

    Port of ring's accelerometer function.

    Uses central finite difference for 2nd derivative of position,
    adds gravity, rotates to local frame.
    """
    T = len(pos)

    # 2nd order numerical derivative: (pos[i-n] + pos[i+n] - 2*pos[i]) / (n*dt)^2
    acc_mid = (pos[:-2 * n] + pos[2 * n:] - 2 * pos[n:-n]) / (n * dt) ** 2
    acc_mid = acc_mid + gravity

    # Pad edges by repeating boundary values (finite-difference limitation;
    # first/last n samples are approximate copies of the nearest valid sample)
    acc = np.vstack((acc_mid[:n], acc_mid, acc_mid[-n:]))

    # Rotate to local frame
    acc = _rotate_by_quat(acc, quat)

    return acc


def _gyroscope(
    quat: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Compute gyroscope readings.

    Port of ring's gyroscope function (1st order).
    """
    T = len(quat)

    # dq = q[i+1] * inv(q[i])
    dq = _quat_mul_batch(quat[1:], _quat_inv_batch(quat[:-1]))

    # Pad last element to keep shape (finite-difference boundary)
    dq = np.vstack([dq, dq[-1:]])

    # Extract axis-angle
    axis, angle = _quat_to_axis_angle_batch(dq)
    gyr = axis * angle[:, None] / dt

    # Zero out very small rotations
    gyr = np.where(np.abs(angle[:, None]) > 1e-10, gyr, 0.0)

    return gyr


def _rotate_by_quat(vec: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """Rotate vectors by quaternions. vec: (N,3), quat: (N,4) [w,x,y,z].

    Implements q * v * q^* where v is treated as a pure quaternion.
    """
    # Pure quaternion from vector
    qv = np.zeros((len(vec), 4))
    qv[:, 1:] = vec

    # q * v * q^*
    q_conj = _quat_inv_batch(quat)
    result = _quat_mul_batch(quat, _quat_mul_batch(qv, q_conj))
    return result[:, 1:]


def _quat_mul_batch(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Batch quaternion multiplication. [w, x, y, z] convention."""
    w = u[:, 0] * v[:, 0] - u[:, 1] * v[:, 1] - u[:, 2] * v[:, 2] - u[:, 3] * v[:, 3]
    x = u[:, 0] * v[:, 1] + u[:, 1] * v[:, 0] + u[:, 2] * v[:, 3] - u[:, 3] * v[:, 2]
    y = u[:, 0] * v[:, 2] - u[:, 1] * v[:, 3] + u[:, 2] * v[:, 0] + u[:, 3] * v[:, 1]
    z = u[:, 0] * v[:, 3] + u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1] + u[:, 3] * v[:, 0]
    return np.stack([w, x, y, z], axis=-1)


def _quat_inv_batch(q: np.ndarray) -> np.ndarray:
    """Batch quaternion inverse (conjugate for unit quaternions)."""
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def _quat_to_axis_angle_batch(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract axis and angle from batch of quaternions."""
    vec = q[:, 1:]
    sin_half = np.linalg.norm(vec, axis=-1)
    angle = 2.0 * np.arctan2(sin_half, q[:, 0])
    angle = _wrap_to_pi(angle)
    # Negate to convert from world→body rotation to body-frame angular velocity
    # (matches ring's convention where gyroscope reports body-local rates)
    angle = -angle

    # Axis: normalize the vector part
    safe_sin = np.where(sin_half > 1e-10, sin_half, 1.0)
    axis = vec / safe_sin[:, None]
    axis = np.where(sin_half[:, None] > 1e-10, axis, np.array([0.0, 0.0, 1.0]))

    return axis, angle


def _wrap_to_pi(phi: np.ndarray) -> np.ndarray:
    return (phi + np.pi) % (2 * np.pi) - np.pi
