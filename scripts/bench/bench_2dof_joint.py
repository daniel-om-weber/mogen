"""Benchmark: 2-DOF joint control — ball joint vs 2 compound hinges.

For joints with only 2 rotational DOFs (e.g. wrist, ankle), compares:
  A) Ball joint with qpos_spring (3 DOF quaternion, wastes 1 DOF)
  B) 2 compound hinge joints with position actuators (exact DOFs)

Sweeps kp and damping to measure speed and tracking accuracy.

Run: uv run python scripts/bench_2dof_joint.py

Results (single segment, T=10000, Apple M-series):

  Speed is constant across all gain values:
    ball:    ~14 ms  (passive spring, no actuators, needs deepcopy)
    2-hinge: ~19 ms  (2 position actuators, no copy needed)

  Tracking RMSE converges for both at high kp:
    kp=100,  damp=5:   ball 0.019, hinge 0.053
    kp=500,  damp=5:   ball 0.002, hinge 0.006
    kp=1000, damp=5:   ball 0.000, hinge 0.000

Findings:
  - The RMSE gap at low kp is a tuning artifact, not a fundamental
    difference.  At kp>=1000 both approaches achieve near-zero error.
  - The ball joint tracks ~3x tighter at identical gains because MuJoCo's
    quaternion spring has no cross-axis coupling (operates in body frame),
    while compound hinges have slight Euler coupling.
  - Gain tuning has zero speed impact — kp/damping only change force
    magnitudes inside the same mj_step floating-point path.
  - The ~5 ms speed gap is the fixed cost of actuator force computation
    inside MuJoCo's C code (2 actuators vs 0 for passive spring).
  - Cranking kp arbitrarily high is not free:
      * Numerical instability when kp * dt^2 / inertia approaches 1
      * Unrealistically stiff dynamics (defeats the purpose of physics sim)
      * Contact force spikes if collisions are enabled
    At that point ControlConfig(kinematic=True) is faster and equivalent.
  - For 2-DOF joints, gimbal lock is impossible (it requires 3 Euler axes),
    so the main advantage of quaternions disappears.

Decision: for 2-DOF joints, 2 compound hinges are preferred — simpler
trajectory generation (2 scalar angles vs quaternion SLERP), no model
copy, no wasted DOF.  Tune kp high enough for the desired tracking
fidelity but not so high that dynamics become unrealistic.
"""
from __future__ import annotations

import copy
import ctypes
import time

import mujoco
import numpy as np

# Suppress MuJoCo warnings
_warning_fn_type = ctypes.CFUNCTYPE(None, ctypes.c_char_p)
@_warning_fn_type
def _mute_warning(msg):
    pass
mujoco.set_mju_user_warning(_mute_warning)

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

BALL_XML = """
<mujoco>
  <option timestep="0.005" gravity="0 0 0"/>
  <worldbody>
    <body name="seg" pos="0 0 0">
      <joint name="ball" type="ball" stiffness="{stiff}" damping="{damp}"/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>"""

HINGE2_XML = """
<mujoco>
  <option timestep="0.005" gravity="0 0 0"/>
  <worldbody>
    <body name="seg" pos="0 0 0">
      <joint name="rx" type="hinge" axis="1 0 0" damping="{damp}"/>
      <joint name="ry" type="hinge" axis="0 1 0" damping="{damp}"/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="rx" kp="{kp}"/>
    <position joint="ry" kp="{kp}"/>
  </actuator>
</mujoco>"""


# ---------------------------------------------------------------------------
# Reference trajectory
# ---------------------------------------------------------------------------

def _generate_2axis_trajectory(rng, T):
    """Smooth random 2-axis angle trajectory, shape (T, 2)."""
    n_kf = T // 100
    angles = np.zeros((T, 2))
    for ax in range(2):
        kf_idx = np.linspace(0, T - 1, n_kf).astype(int)
        kf_vals = rng.uniform(-0.7, 0.7, n_kf)
        for k in range(n_kf - 1):
            i0, i1 = kf_idx[k], kf_idx[k + 1]
            alpha = np.linspace(0, 1, i1 - i0 + 1)
            alpha = 0.5 * (1 - np.cos(alpha * np.pi))
            angles[i0:i1 + 1, ax] = kf_vals[k] * (1 - alpha) + kf_vals[k + 1] * alpha
    return angles


def _euler_xy_to_quat(rx, ry):
    """Convert 2-axis Euler (rx, ry) to quaternion [w,x,y,z]."""
    cx, sx = np.cos(rx / 2), np.sin(rx / 2)
    cy, sy = np.cos(ry / 2), np.sin(ry / 2)
    q = np.stack([cy * cx, cy * sx, sy * cx, sy * sx], axis=-1)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return q


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def main():
    rng = np.random.default_rng(42)
    T = 10_000
    n_reps = 10

    angles = _generate_2axis_trajectory(rng, T)
    q_ref_ball = _euler_xy_to_quat(angles[:, 0], angles[:, 1])
    q_ref_hinge = angles.copy()

    print(f"T={T}, {n_reps} reps each\n")
    print(f"{'approach':<12s} {'kp':>6s} {'damp':>6s} {'ms':>8s} {'RMSE':>10s}")
    print("-" * 44)

    for stiff in [100, 500, 1000, 2000]:
        for damp in [5, 20]:
            xml = BALL_XML.format(stiff=stiff, damp=damp)
            m0 = mujoco.MjModel.from_xml_string(xml)
            times = []
            for _ in range(n_reps):
                m = copy.deepcopy(m0)
                d = mujoco.MjData(m)
                d.qpos[:] = q_ref_ball[0]
                mujoco.mj_forward(m, d)
                t0 = time.perf_counter()
                for t in range(T):
                    m.qpos_spring[:4] = q_ref_ball[t]
                    mujoco.mj_step(m, d)
                times.append((time.perf_counter() - t0) * 1000)
            # RMSE from a separate run
            m = copy.deepcopy(m0)
            d = mujoco.MjData(m)
            d.qpos[:] = q_ref_ball[0]
            mujoco.mj_forward(m, d)
            q_rec = np.zeros((T, 4))
            for t in range(T):
                m.qpos_spring[:4] = q_ref_ball[t]
                mujoco.mj_step(m, d)
                q_rec[t] = d.qpos.copy()
            rmse = float(np.sqrt(np.mean((q_rec - q_ref_ball) ** 2)))
            print(f"{'ball':<12s} {stiff:>6d} {damp:>6d} {np.mean(times):>8.1f} {rmse:>10.4f}")

    print()
    for kp in [100, 500, 1000, 2000]:
        for damp in [5, 20]:
            xml = HINGE2_XML.format(kp=kp, damp=damp)
            m = mujoco.MjModel.from_xml_string(xml)
            ctrl_map = np.array([
                m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)
            ])
            times = []
            for _ in range(n_reps):
                d = mujoco.MjData(m)
                d.qpos[:] = q_ref_hinge[0]
                mujoco.mj_forward(m, d)
                t0 = time.perf_counter()
                for t in range(T):
                    d.ctrl[:] = q_ref_hinge[t, ctrl_map]
                    mujoco.mj_step(m, d)
                times.append((time.perf_counter() - t0) * 1000)
            # RMSE
            d = mujoco.MjData(m)
            d.qpos[:] = q_ref_hinge[0]
            mujoco.mj_forward(m, d)
            q_rec = np.zeros((T, 2))
            for t in range(T):
                d.ctrl[:] = q_ref_hinge[t, ctrl_map]
                mujoco.mj_step(m, d)
                q_rec[t] = d.qpos.copy()
            rmse = float(np.sqrt(np.mean((q_rec - q_ref_hinge) ** 2)))
            print(f"{'2-hinge':<12s} {kp:>6d} {damp:>6d} {np.mean(times):>8.1f} {rmse:>10.4f}")


if __name__ == "__main__":
    main()
