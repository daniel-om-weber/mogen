"""Compare sensor math between ring and rcmg_mujoco.

Feeds identical body_pos + body_quat arrays into both pipelines
and verifies outputs match numerically.

Usage (from repo root):
    uv run python rcmg_mujoco/scripts/compare_sensors.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure rcmg_mujoco is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

import jax
import jax.numpy as jnp

from ring.algorithms.sensors import accelerometer as ring_accelerometer
from ring.algorithms.sensors import gyroscope as ring_gyroscope
from ring.base import Transform

from rcmg_mujoco.sensors import _accelerometer, _gyroscope


# ── Helpers ──────────────────────────────────────────────────────────────────


def _run_ring_acc(pos: np.ndarray, quat: np.ndarray, gravity: np.ndarray, dt: float, n: int = 1):
    """Call ring's accelerometer with numpy inputs, return numpy output."""
    xs = Transform.create(pos=jnp.array(pos, dtype=jnp.float64),
                          rot=jnp.array(quat, dtype=jnp.float64))
    acc = ring_accelerometer(xs, jnp.array(gravity, dtype=jnp.float64), dt, n)
    return np.asarray(acc)


def _run_ring_gyr(quat: np.ndarray, dt: float):
    """Call ring's gyroscope (1st order) with numpy inputs, return numpy output."""
    rot = jnp.array(quat, dtype=jnp.float64)
    gyr = ring_gyroscope(rot, dt, second_order=False)
    return np.asarray(gyr)


def _run_mujoco_acc(pos: np.ndarray, quat: np.ndarray, gravity: np.ndarray, dt: float, n: int = 1):
    """Call rcmg_mujoco's _accelerometer."""
    return _accelerometer(pos.astype(np.float64), quat.astype(np.float64), gravity.astype(np.float64), dt, n)


def _run_mujoco_gyr(quat: np.ndarray, dt: float):
    """Call rcmg_mujoco's _gyroscope."""
    return _gyroscope(quat.astype(np.float64), dt)


# ── Test Cases ───────────────────────────────────────────────────────────────


def _identity_quat(T: int) -> np.ndarray:
    q = np.zeros((T, 4))
    q[:, 0] = 1.0
    return q


def _quat_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Single quaternion [w,x,y,z] from axis-angle."""
    axis = axis / np.linalg.norm(axis)
    ha = angle / 2
    return np.array([np.cos(ha), *(np.sin(ha) * axis)])


passed = 0
failed = 0


def check(name: str, ring_val: np.ndarray, mujoco_val: np.ndarray, atol: float = 1e-6):
    global passed, failed
    diff = np.max(np.abs(ring_val - mujoco_val))
    ok = diff < atol
    status = "PASS" if ok else "FAIL"
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"  [{status}] {name}: max_diff={diff:.2e} (atol={atol:.0e})")
    if not ok:
        # Show first few differing values for debugging
        idx = np.unravel_index(np.argmax(np.abs(ring_val - mujoco_val)), ring_val.shape)
        print(f"         worst at index {idx}: ring={ring_val[idx]:.8f}, mujoco={mujoco_val[idx]:.8f}")


def check_value(name: str, actual: np.ndarray, expected: np.ndarray, atol: float = 1e-2):
    global passed, failed
    diff = np.max(np.abs(actual - expected))
    ok = diff < atol
    status = "PASS" if ok else "FAIL"
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"  [{status}] {name}: max_diff={diff:.2e} (atol={atol:.0e})")
    if not ok:
        print(f"         actual={actual}, expected={expected}")


# ── Test 1: Static identity ─────────────────────────────────────────────────


def test_static_identity():
    """Body at origin, identity quat, gravity [0,0,9.81].
    Expected: acc = [0,0,9.81] in body frame, gyr = [0,0,0]."""
    print("\nTest 1: Static identity")
    T = 100
    dt = 0.01
    gravity = np.array([0.0, 0.0, 9.81])

    pos = np.zeros((T, 3))
    quat = _identity_quat(T)

    ring_acc = _run_ring_acc(pos, quat, gravity, dt)
    mujoco_acc = _run_mujoco_acc(pos, quat, gravity, dt)
    ring_gyr = _run_ring_gyr(quat, dt)
    mujoco_gyr = _run_mujoco_gyr(quat, dt)

    check("acc ring vs mujoco", ring_acc, mujoco_acc)
    check("gyr ring vs mujoco", ring_gyr, mujoco_gyr)

    # Also check expected values
    expected_acc = np.tile([0.0, 0.0, 9.81], (T, 1))
    expected_gyr = np.zeros((T, 3))
    check_value("acc expected", ring_acc, expected_acc, atol=1e-6)
    check_value("gyr expected", ring_gyr, expected_gyr, atol=1e-6)


# ── Test 2: Static 90° rotation about x ─────────────────────────────────────


def test_static_rotated():
    """Body rotated 90° about x-axis. Gravity [0,0,9.81] in world.
    In body frame: acc should be ≈ [0, -9.81, 0] or [0, 9.81, 0] depending on convention."""
    print("\nTest 2: Static 90° rotation about x-axis")
    T = 100
    dt = 0.01
    gravity = np.array([0.0, 0.0, 9.81])

    pos = np.zeros((T, 3))
    q = _quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), np.pi / 2)
    quat = np.tile(q, (T, 1))

    ring_acc = _run_ring_acc(pos, quat, gravity, dt)
    mujoco_acc = _run_mujoco_acc(pos, quat, gravity, dt)
    ring_gyr = _run_ring_gyr(quat, dt)
    mujoco_gyr = _run_mujoco_gyr(quat, dt)

    check("acc ring vs mujoco", ring_acc, mujoco_acc)
    check("gyr ring vs mujoco", ring_gyr, mujoco_gyr)

    # Gravity [0,0,9.81] rotated by 90° about x → [0, -9.81, 0] or [0, 9.81, 0]
    mid = T // 2
    acc_mag = np.linalg.norm(ring_acc[mid])
    check_value("acc magnitude ≈ 9.81", np.array([acc_mag]), np.array([9.81]), atol=0.01)
    # z-component should be ~0 (gravity rotated into y)
    check_value("acc_z ≈ 0", np.array([np.abs(ring_acc[mid, 2])]), np.array([0.0]), atol=0.01)
    check_value("gyr zero", ring_gyr, np.zeros_like(ring_gyr), atol=1e-6)

    print(f"  (info) acc at mid-frame: {ring_acc[mid]}")


# ── Test 3: Constant angular velocity about z ───────────────────────────────


def test_constant_angular_velocity():
    """Body rotating about z-axis at 1 rad/s.
    Expected: gyr ≈ [0, 0, 1] in body frame (or [0,0,-1] depending on convention)."""
    print("\nTest 3: Constant angular velocity about z-axis (1 rad/s)")
    T = 200
    dt = 0.01
    gravity = np.array([0.0, 0.0, 9.81])
    omega = 1.0  # rad/s

    # Build quaternion trajectory: rotation about z
    pos = np.zeros((T, 3))
    quat = np.zeros((T, 4))
    for i in range(T):
        angle = omega * i * dt
        quat[i] = _quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), angle)

    ring_acc = _run_ring_acc(pos, quat, gravity, dt)
    mujoco_acc = _run_mujoco_acc(pos, quat, gravity, dt)
    ring_gyr = _run_ring_gyr(quat, dt)
    mujoco_gyr = _run_mujoco_gyr(quat, dt)

    check("acc ring vs mujoco", ring_acc, mujoco_acc)
    check("gyr ring vs mujoco", ring_gyr, mujoco_gyr)

    # Check gyr magnitude ≈ 1 rad/s (interior samples, avoid edges)
    mid = T // 2
    gyr_mag = np.linalg.norm(ring_gyr[mid])
    check_value("gyr magnitude ≈ 1", np.array([gyr_mag]), np.array([1.0]), atol=0.05)
    # xy components should be ~0
    check_value("|gyr_x| ≈ 0", np.array([np.abs(ring_gyr[mid, 0])]), np.array([0.0]), atol=0.05)
    check_value("|gyr_y| ≈ 0", np.array([np.abs(ring_gyr[mid, 1])]), np.array([0.0]), atol=0.05)

    print(f"  (info) gyr at mid-frame: {ring_gyr[mid]}")


# ── Test 4: Synthetic smooth trajectory ──────────────────────────────────────


def test_smooth_trajectory():
    """Random smooth pos/quat curves — compare outputs between implementations."""
    print("\nTest 4: Synthetic smooth trajectory")
    T = 500
    dt = 0.01
    gravity = np.array([0.0, 0.0, 9.81])
    rng = np.random.default_rng(42)

    # Smooth position: sum of low-frequency sinusoids
    t = np.arange(T) * dt
    pos = np.zeros((T, 3))
    for axis in range(3):
        for _ in range(3):
            freq = rng.uniform(0.2, 2.0)
            amp = rng.uniform(0.01, 0.1)
            phase = rng.uniform(0, 2 * np.pi)
            pos[:, axis] += amp * np.sin(2 * np.pi * freq * t + phase)

    # Smooth quaternion: rotation about a slowly-varying axis
    quat = np.zeros((T, 4))
    axis_base = rng.standard_normal(3)
    axis_base /= np.linalg.norm(axis_base)
    for i in range(T):
        angle = 0.5 * np.sin(0.5 * t[i]) + 0.3 * np.sin(1.2 * t[i])
        # Slightly perturb axis over time for realism
        axis = axis_base + 0.1 * np.array([np.sin(0.3 * t[i]), np.cos(0.4 * t[i]), np.sin(0.2 * t[i])])
        axis /= np.linalg.norm(axis)
        quat[i] = _quat_from_axis_angle(axis, angle)

    ring_acc = _run_ring_acc(pos, quat, gravity, dt)
    mujoco_acc = _run_mujoco_acc(pos, quat, gravity, dt)
    ring_gyr = _run_ring_gyr(quat, dt)
    mujoco_gyr = _run_mujoco_gyr(quat, dt)

    check("acc ring vs mujoco", ring_acc, mujoco_acc, atol=1e-4)
    check("gyr ring vs mujoco", ring_gyr, mujoco_gyr, atol=1e-4)

    # Report typical magnitudes for context
    print(f"  (info) acc range: [{np.min(ring_acc):.2f}, {np.max(ring_acc):.2f}]")
    print(f"  (info) gyr range: [{np.min(ring_gyr):.2f}, {np.max(ring_gyr):.2f}]")


# ── Test 5: Different n values for accelerometer ─────────────────────────────


def test_acc_n2():
    """Test with n=2 (wider finite difference stencil)."""
    print("\nTest 5: Accelerometer with n=2")
    T = 200
    dt = 0.01
    gravity = np.array([0.0, 0.0, 9.81])
    rng = np.random.default_rng(123)

    t = np.arange(T) * dt
    pos = np.zeros((T, 3))
    for axis in range(3):
        pos[:, axis] = 0.05 * np.sin(2 * np.pi * 0.5 * t + rng.uniform(0, 2 * np.pi))

    quat = _identity_quat(T)

    ring_acc = _run_ring_acc(pos, quat, gravity, dt, n=2)
    mujoco_acc = _run_mujoco_acc(pos, quat, gravity, dt, n=2)

    check("acc ring vs mujoco (n=2)", ring_acc, mujoco_acc, atol=1e-4)


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    # Enable float64 in JAX
    jax.config.update("jax_enable_x64", True)

    print("=" * 60)
    print("Sensor Math Comparison: ring vs rcmg_mujoco")
    print("=" * 60)

    test_static_identity()
    test_static_rotated()
    test_constant_angular_velocity()
    test_smooth_trajectory()
    test_acc_n2()

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)

    sys.exit(1 if failed > 0 else 0)


if __name__ == "__main__":
    main()
