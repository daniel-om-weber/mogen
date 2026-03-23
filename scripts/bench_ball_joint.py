"""Benchmark: ball joint control strategies.

Compares three approaches for controlling ball joints in MuJoCo:
  A) qpos_spring mutation  (current — requires deepcopy of MjModel)
  B) qfrc_applied + mju_subQuat  (explicit PD in Python, no copy)
  C) 3-hinge decomposition with position actuators  (pure mj_step, no Python PD)

Each approach uses the model configuration it actually needs (e.g. approach A
needs jnt_stiffness on the ball joint; approach B needs a bare ball joint
since it does its own PD; approach C uses hinge actuators).

Gravity disabled — we are benchmarking control speed, not physics.

Run: uv run python scripts/bench_ball_joint.py

Results (4-segment chain, T=10000, Apple M-series):
  A: qpos_spring (copy)       41.1 ms    stable
  B: qfrc_applied (no copy)  123.6 ms    stable
  C: 3 hinges (actuators)     35.8 ms    stable

Findings:
  - The deepcopy cost (approach A) is negligible — amortized over 10k+ mj_step
    calls it adds <15% overhead vs the copy-free hinge approach.
  - qfrc_applied (B) is 3x slower because per-timestep Python calls to
    mju_subQuat + numpy PD math dominate the loop.  The overhead grows
    linearly with the number of ball joints.
  - 3-hinge decomposition (C) is ~13% faster than A, but has 7x worse
    tracking RMSE (0.116 vs 0.016) due to Euler angle approximation.
  - Compound hinges require joint-level damping (not actuator kv) to avoid
    instability, and per-axis gain tuning when the body has non-uniform
    inertia (e.g. capsule spinning around its long axis).

Decision: keep qpos_spring (approach A).  Best tracking accuracy, minimal
speed cost, and MuJoCo handles quaternion PD internally in C.
"""
from __future__ import annotations

import copy
import time

import ctypes
import mujoco
import numpy as np

# Suppress MuJoCo warnings (they print to stderr and clutter benchmark output)
_warning_fn_type = ctypes.CFUNCTYPE(None, ctypes.c_char_p)
@_warning_fn_type
def _mute_warning(msg):
    pass
mujoco.set_mju_user_warning(_mute_warning)

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

# Approach A: ball joint WITH stiffness/damping (qpos_spring drives it)
BALL_SPRING_XML = """
<mujoco>
  <option timestep="0.005" gravity="0 0 0"/>
  <worldbody>
    <body name="seg" pos="0 0 0">
      <joint name="ball" type="ball" stiffness="100" damping="5"/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

# Approach B: ball joint WITHOUT stiffness (qfrc_applied does PD)
BALL_BARE_XML = """
<mujoco>
  <option timestep="0.005" gravity="0 0 0"/>
  <worldbody>
    <body name="seg" pos="0 0 0">
      <joint name="ball" type="ball"/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

# Approach C: 3 hinges with position actuators
HINGE_XML = """
<mujoco>
  <option timestep="0.005" gravity="0 0 0"/>
  <worldbody>
    <body name="seg" pos="0 0 0">
      <joint name="rx" type="hinge" axis="1 0 0" damping="20"/>
      <joint name="ry" type="hinge" axis="0 1 0" damping="20"/>
      <joint name="rz" type="hinge" axis="0 0 1" damping="20"/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="rx" kp="100"/>
    <position joint="ry" kp="100"/>
    <position joint="rz" kp="100"/>
  </actuator>
</mujoco>
"""


def _chain_xml(n_seg: int, mode: str) -> str:
    """Build an n-segment chain.

    mode: "spring" (ball + stiffness), "bare" (ball, no stiffness), "hinge" (3 hinges + actuators)
    """
    bodies = ""
    actuators = ""
    indent = "    "
    for i in range(n_seg):
        name = f"seg{i}"
        bodies += f'{indent}<body name="{name}" pos="0 0 -0.5">\n'
        if mode == "hinge":
            for ax, label in [("1 0 0", "rx"), ("0 1 0", "ry"), ("0 0 1", "rz")]:
                bodies += f'{indent}  <joint name="{name}_{label}" type="hinge" axis="{ax}" damping="20"/>\n'
                actuators += f'    <position joint="{name}_{label}" kp="100"/>\n'
        elif mode == "spring":
            bodies += f'{indent}  <joint name="{name}_ball" type="ball" stiffness="100" damping="5"/>\n'
        elif mode == "bare":
            bodies += f'{indent}  <joint name="{name}_ball" type="ball"/>\n'
        bodies += f'{indent}  <geom type="sphere" size="0.1" mass="1"/>\n'
        indent += "  "

    closing = "".join("  </body>\n" for _ in range(n_seg))
    return f"""<mujoco>
  <option timestep="0.005" gravity="0 0 0"/>
  <worldbody>
    <body name="anchor" pos="0 0 2">
      <geom type="sphere" size="0.01" mass="0.001"/>
{bodies}{indent[:-2]}{closing}    </body>
  </worldbody>
  <actuator>
{actuators}  </actuator>
</mujoco>"""


# ---------------------------------------------------------------------------
# Reference trajectory (bounded rotations)
# ---------------------------------------------------------------------------

def random_quat_trajectory(rng: np.random.Generator, T: int,
                           max_angle: float = np.pi / 4) -> np.ndarray:
    """Smooth random quaternion trajectory (T, 4) via SLERP."""
    n_kf = max(2, T // 100)
    kf_idx = np.linspace(0, T - 1, n_kf).astype(int)
    kf_quats = np.zeros((n_kf, 4))
    for i in range(n_kf):
        axis = rng.standard_normal(3)
        axis /= np.linalg.norm(axis) + 1e-10
        angle = rng.uniform(0, max_angle)
        half = angle / 2
        kf_quats[i] = [np.cos(half), *(np.sin(half) * axis)]

    quats = np.zeros((T, 4))
    for k in range(n_kf - 1):
        i0, i1 = kf_idx[k], kf_idx[k + 1]
        alpha = np.linspace(0, 1, i1 - i0 + 1)
        alpha = 0.5 * (1 - np.cos(alpha * np.pi))
        q0, q1 = kf_quats[k], kf_quats[k + 1]
        dot = np.dot(q0, q1)
        if dot < 0:
            q1 = -q1
            dot = -dot
        dot = np.clip(dot, -1, 1)
        if dot > 0.9995:
            seg = q0[None] * (1 - alpha[:, None]) + q1[None] * alpha[:, None]
            seg /= np.linalg.norm(seg, axis=-1, keepdims=True)
        else:
            theta = np.arccos(dot)
            s0 = np.sin((1 - alpha) * theta) / np.sin(theta)
            s1 = np.sin(alpha * theta) / np.sin(theta)
            seg = s0[:, None] * q0[None] + s1[:, None] * q1[None]
        quats[i0:i1 + 1] = seg
    return quats


def quat_to_euler_xyz(quats: np.ndarray) -> np.ndarray:
    """Convert (T, 4) [w,x,y,z] quaternions to (T, 3) XYZ intrinsic Euler angles."""
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    rx = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = np.clip(2 * (w * y - z * x), -1, 1)
    ry = np.arcsin(sinp)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    rz = np.arctan2(siny_cosp, cosy_cosp)
    return np.stack([rx, ry, rz], axis=-1)


# ---------------------------------------------------------------------------
# Simulation approaches
# ---------------------------------------------------------------------------

def simulate_qpos_spring(mj_model, q_ref, T):
    """Approach A: ball joint via qpos_spring mutation (requires deepcopy)."""
    mj_model = copy.deepcopy(mj_model)
    mj_data = mujoco.MjData(mj_model)

    balls = []
    for i in range(mj_model.njnt):
        if mj_model.jnt_type[i] == mujoco.mjtJoint.mjJNT_BALL:
            balls.append(mj_model.jnt_qposadr[i])

    q_rec = np.zeros((T, mj_model.nq))
    mj_data.qpos[:] = q_ref[0]
    mujoco.mj_forward(mj_model, mj_data)

    for t in range(T):
        for adr in balls:
            mj_model.qpos_spring[adr:adr + 4] = q_ref[t, adr:adr + 4]
        mujoco.mj_step(mj_model, mj_data)
        q_rec[t] = mj_data.qpos.copy()

    return q_rec


def simulate_qfrc_applied(mj_model, q_ref, T, kp=100.0, kv=20.0):
    """Approach B: ball joint via qfrc_applied + mju_subQuat (no copy)."""
    mj_data = mujoco.MjData(mj_model)

    balls = []
    for i in range(mj_model.njnt):
        if mj_model.jnt_type[i] == mujoco.mjtJoint.mjJNT_BALL:
            balls.append((mj_model.jnt_qposadr[i], mj_model.jnt_dofadr[i]))

    q_rec = np.zeros((T, mj_model.nq))
    mj_data.qpos[:] = q_ref[0]
    mujoco.mj_forward(mj_model, mj_data)
    qerr = np.zeros(3)

    for t in range(T):
        for qadr, dadr in balls:
            mujoco.mju_subQuat(qerr, q_ref[t, qadr:qadr + 4],
                               mj_data.qpos[qadr:qadr + 4])
            mj_data.qfrc_applied[dadr:dadr + 3] = (
                kp * qerr - kv * mj_data.qvel[dadr:dadr + 3]
            )
        mujoco.mj_step(mj_model, mj_data)
        q_rec[t] = mj_data.qpos.copy()

    return q_rec


def simulate_hinges(mj_model, q_ref, T):
    """Approach C: 3 hinges with position actuators (pure mj_step)."""
    mj_data = mujoco.MjData(mj_model)

    ctrl_map = np.array([
        mj_model.jnt_qposadr[mj_model.actuator_trnid[i, 0]]
        for i in range(mj_model.nu)
    ])

    q_rec = np.zeros((T, mj_model.nq))
    mj_data.qpos[:] = q_ref[0]
    mujoco.mj_forward(mj_model, mj_data)

    for t in range(T):
        mj_data.ctrl[:] = q_ref[t, ctrl_map]
        mujoco.mj_step(mj_model, mj_data)
        q_rec[t] = mj_data.qpos.copy()

    return q_rec


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def _run_bench(fn, model, q_ref, T, n_reps):
    times = []
    q_rec = None
    for _ in range(n_reps):
        t0 = time.perf_counter()
        q_rec = fn(model, q_ref, T)
        times.append((time.perf_counter() - t0) * 1000)
    return np.mean(times), np.std(times), q_rec


def _check_stable(q_rec: np.ndarray) -> bool:
    return np.all(np.isfinite(q_rec))


def bench_single_segment():
    print("=" * 70)
    print("SINGLE SEGMENT: pure orientation tracking (ball vs 3 hinges)")
    print("=" * 70)

    model_spring = mujoco.MjModel.from_xml_string(BALL_SPRING_XML)
    model_bare = mujoco.MjModel.from_xml_string(BALL_BARE_XML)
    model_hinge = mujoco.MjModel.from_xml_string(HINGE_XML)

    print(f"  spring model: nq={model_spring.nq}, nv={model_spring.nv}, nu={model_spring.nu}")
    print(f"  bare model:   nq={model_bare.nq}, nv={model_bare.nv}, nu={model_bare.nu}")
    print(f"  hinge model:  nq={model_hinge.nq}, nv={model_hinge.nv}, nu={model_hinge.nu}")

    for T in [1_000, 5_000, 10_000]:
        rng = np.random.default_rng(42)
        quats = random_quat_trajectory(rng, T)
        eulers = quat_to_euler_xyz(quats)

        # Ball models: qpos = [qw, qx, qy, qz]
        q_ref_ball = quats.copy()

        # Hinge model: qpos = [rx, ry, rz]
        q_ref_hinge = eulers.copy()

        n_reps = 10
        print(f"\n  T={T} ({T * 0.005:.0f}s sim), {n_reps} reps")
        print(f"  {'approach':<28s} {'mean ms':>8s} {'std ms':>8s} {'stable':>7s} {'RMSE':>10s}")
        print(f"  {'-' * 63}")

        for label, fn, model, qref in [
            ("A: qpos_spring (copy)",     simulate_qpos_spring,  model_spring, q_ref_ball),
            ("B: qfrc_applied (no copy)", simulate_qfrc_applied, model_bare,   q_ref_ball),
            ("C: 3 hinges (actuators)",   simulate_hinges,       model_hinge,  q_ref_hinge),
        ]:
            mean, std, q_rec = _run_bench(fn, model, qref, T, n_reps)
            stable = _check_stable(q_rec)
            rmse = float(np.sqrt(np.mean((q_rec - qref) ** 2))) if stable else float("nan")
            print(f"  {label:<28s} {mean:>8.1f} {std:>8.1f} {'yes' if stable else 'NO':>7s} {rmse:>10.4f}")


def bench_chain():
    print("\n" + "=" * 70)
    print("4-SEGMENT CHAIN: 4 orientation joints")
    print("=" * 70)

    model_spring = mujoco.MjModel.from_xml_string(_chain_xml(4, "spring"))
    model_bare = mujoco.MjModel.from_xml_string(_chain_xml(4, "bare"))
    model_hinge = mujoco.MjModel.from_xml_string(_chain_xml(4, "hinge"))

    print(f"  spring model: nq={model_spring.nq}, nv={model_spring.nv}, nu={model_spring.nu}")
    print(f"  bare model:   nq={model_bare.nq}, nv={model_bare.nv}, nu={model_bare.nu}")
    print(f"  hinge model:  nq={model_hinge.nq}, nv={model_hinge.nv}, nu={model_hinge.nu}")

    for T in [1_000, 5_000, 10_000]:
        rng_ball = np.random.default_rng(42)
        rng_hinge = np.random.default_rng(42)

        # Ball model q_ref
        q_ref_ball = np.zeros((T, model_spring.nq))
        for i in range(model_spring.njnt):
            adr = model_spring.jnt_qposadr[i]
            if model_spring.jnt_type[i] == mujoco.mjtJoint.mjJNT_BALL:
                q_ref_ball[:, adr:adr + 4] = random_quat_trajectory(rng_ball, T)

        # Hinge model q_ref (same seed → comparable trajectories)
        q_ref_hinge = np.zeros((T, model_hinge.nq))
        hinge_idx = 0
        for i in range(model_hinge.njnt):
            adr = model_hinge.jnt_qposadr[i]
            if model_hinge.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE:
                if hinge_idx % 3 == 0:
                    quats = random_quat_trajectory(rng_hinge, T)
                    eulers = quat_to_euler_xyz(quats)
                q_ref_hinge[:, adr] = eulers[:, hinge_idx % 3]
                hinge_idx += 1

        n_reps = 10
        print(f"\n  T={T} ({T * 0.005:.0f}s sim), {n_reps} reps")
        print(f"  {'approach':<28s} {'mean ms':>8s} {'std ms':>8s} {'stable':>7s}")
        print(f"  {'-' * 53}")

        for label, fn, model, qref in [
            ("A: qpos_spring (copy)",     simulate_qpos_spring,  model_spring, q_ref_ball),
            ("B: qfrc_applied (no copy)", simulate_qfrc_applied, model_bare,   q_ref_ball),
            ("C: 3 hinges (actuators)",   simulate_hinges,       model_hinge,  q_ref_hinge),
        ]:
            mean, std, q_rec = _run_bench(fn, model, qref, T, n_reps)
            stable = _check_stable(q_rec)
            print(f"  {label:<28s} {mean:>8.1f} {std:>8.1f} {'yes' if stable else 'NO':>7s}")


if __name__ == "__main__":
    bench_single_segment()
    bench_chain()
