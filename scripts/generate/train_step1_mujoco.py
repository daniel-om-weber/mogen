"""Generate training data for a 4-segment chain using mogen.

Uses continuous motion parameterization with Beta CDF interpolation
instead of discrete motion presets.

Usage:
  python train_step1_mujoco_v2.py 65536 ring_data
  python train_step1_mujoco_v2.py 64 test_output --seed 1
"""

import multiprocessing
import pickle
from pathlib import Path

import fire
import mujoco
import numpy as np
from tqdm import tqdm


class _MjWarning(Exception):
    """Raised from MuJoCo warning callback to abort unstable simulations."""
    pass


def _raise_on_warning(msg):
    raise _MjWarning(msg)

import mogen
from mogen.generator import _extract_joint_info
from mogen.simulate import simulate
from mogen.trajectory import generate_q_ref

# ── Constants ────────────────────────────────────────────────────────────────

SEGMENTS = ["seg2", "seg3", "seg4", "seg5"]
IMUS = ["imu2", "imu3", "imu4", "imu5"]
DEFAULT_SAMPLING_RATES = [100]
WARMUP_STEPS = 100  # 1 second at 100 Hz; trimmed from output so acc[0] reads gravity
# Segment geometry (half-sizes for MuJoCo box geoms)
SEG_HALF_SIZE = "0.1 0.025 0.025"
SEG_MASS = 1.0
IMU_HALF_SIZE = "0.025 0.015 0.01"
IMU_MASS = 0.1
IMU_Z_OFFSET = 0.035
# Geom center offset along the segment (segment length = 0.2, geom centered)
SEG_GEOM_OFFSET = 0.1
# Default link offset along x-axis
CHAIN_OFFSET = 0.2

# Position randomization bounds (from original ring XML)
POS_BOUNDS = {
    "seg2": (np.array([0.15, -0.05, -0.05]), np.array([0.35, 0.05, 0.05])),
    "seg3": (np.array([0.0, -0.05, -0.05]), np.array([0.35, 0.05, 0.05])),
    "seg4": (np.array([0.0, -0.05, -0.05]), np.array([0.35, 0.05, 0.05])),
    "seg5": (np.array([0.0, -0.05, -0.05]), np.array([0.35, 0.05, 0.05])),
}

DEFAULT_HINGE_DAMPING = 3.0

# PD gains for position actuators (from ring's finalize_fns.py)
_P_ROT = 100.0   # rotational joints (hinge)
_P_POS = 250.0   # translational joints (slide, free joint position)

# IMU motion artifact stiffness/damping (from ring's motion_artifacts.py)
IMU_RIGID_ROT_STIFFNESS = 200.0
IMU_RIGID_POS_STIFFNESS = 20000.0
IMU_RIGID_DAMP_RATIO = 0.2  # damping = ratio * stiffness

IMU_FLEX_ROT_STIFFNESS = (0.2, 10.0)    # log-uniform range
IMU_FLEX_POS_STIFFNESS = (25.0, 1000.0)  # log-uniform range
IMU_FLEX_DAMP_RATIO = (0.05, 0.5)        # log-uniform range

# ── Motion distribution parameters ─────────────────────────────────────────
# These control the continuous sampling of motion parameters per joint/sequence.
# See docs/motion_generation.md for design rationale.

# Hinge joint angular velocity (rad/s) — log-normal
HINGE_VEL_CENTER = 1.5       # mode at exp(log(1.5) - 1.0²) ≈ 0.55 rad/s
HINGE_VEL_SIGMA = 1.0        # ±1σ: [0.55, 4.1], ±3σ: [0.075, 30]
HINGE_VEL_LO = 0.001         # lower clip (near-static)
HINGE_VEL_HI_FACTOR = 4      # upper clip = factor * π

# Free joint angular velocity (rad/s) — log-normal (typically slower than hinges)
FREE_VEL_CENTER = 0.75
FREE_VEL_SIGMA = 1.0
FREE_VEL_LO = 0.001
FREE_VEL_HI_FACTOR = 2       # upper clip = factor * π

# Keyframe interval (seconds) — log-uniform per joint
KF_LO_MIN = 0.02             # shortest possible keyframe interval
KF_LO_MAX = 5.0              # longest minimum interval
KF_HI_MAX = 15.0             # longest maximum interval

# Free joint keyframe timescale (seconds) — log-normal
FREE_TAU_CENTER = 0.3
FREE_TAU_SIGMA = 0.8
FREE_TAU_LO = 0.02
FREE_TAU_HI = 10.0

# Range of motion halfsize (radians) — log-normal
ROM_CENTER = 1.0              # ~57 degrees
ROM_SIGMA = 0.7
ROM_LO = 0.1
ROM_HI_FACTOR = 2            # upper clip = factor * π

# Standstill probability — uniform with spike at zero
STANDSTILL_PROB_MAX = 0.5     # upper bound of uniform draw
STANDSTILL_ZERO_PROB = 0.15   # probability of exactly zero standstill

# Standstill duration (seconds) — log-normal within bounds
STANDSTILL_DUR_LO = 0.3      # minimum pause length
STANDSTILL_DUR_HI = 30.0     # maximum pause length (rare)
STANDSTILL_DUR_CENTER = 1.0   # most pauses ~1 second
STANDSTILL_DUR_SIGMA = 0.8

# Angular acceleration cap (rad/s²) — limits v when kf_lo is short
ANG_ACC_MAX = 75.0            # v = min(v, ANG_ACC_MAX * kf_lo)

# Beta CDF interpolation shape — log-uniform per keyframe segment
BETA_AB_RANGE = (0.1, 10.0)   # range for a and b parameters
BETA_ASYMMETRY_PROB = 0.3     # probability that a ≠ b

# Linear velocity for free joint translation (m/s) — log-normal
LIN_VEL_CENTER = 0.05
LIN_VEL_SIGMA = 0.8
LIN_VEL_LO = 0.001
LIN_VEL_HI = 0.3

# COR (center-of-rotation) slide joints — fixed ranges
COR_VEL_HI_MAX = 0.5         # max slide velocity (m/s)
COR_POS_RANGE = (-0.4, 0.4)  # position bounds (m)
COR_KF_INTERVAL = (0.2, 3.0) # keyframe interval (s)


# ── Axis helpers (rr_imp joint) ──────────────────────────────────────────────


def _random_unit_quaternion(rng):
    """Uniform random unit quaternion (scalar-first: w, x, y, z)."""
    u1, u2, u3 = rng.uniform(0, 1, 3)
    return np.array([
        np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
        np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
        np.sqrt(u1) * np.sin(2 * np.pi * u3),
        np.sqrt(u1) * np.cos(2 * np.pi * u3),
    ])


def _rotate_vec_by_quat(vec, q):
    """Rotate vector by unit quaternion (scalar-first: w, x, y, z)."""
    w, x, y, z = q
    u = np.array([x, y, z])
    t = 2 * np.cross(u, vec)
    return vec + w * t + np.cross(u, t)


def _random_perpendicular_axes(rng):
    """Generate random perpendicular primary/residual axes (matches ring's rr_imp)."""
    phi = rng.uniform(0, 2 * np.pi)
    pri = np.array([0.0, 0.0, 1.0])
    res = np.array([np.cos(phi), np.sin(phi), 0.0])
    q = _random_unit_quaternion(rng)
    pri = _rotate_vec_by_quat(pri, q)
    res = _rotate_vec_by_quat(res, q)
    return pri, res


# ── Motion Config Mapping ────────────────────────────────────────────────────


def sample_motion_params(rng):
    """Draw continuous motion parameters for one sequence (free joint + shared)."""
    import math

    def _log_normal(center, sigma, lo, hi):
        return float(np.clip(np.exp(rng.normal(np.log(center), sigma)), lo, hi))

    p_still = float(rng.uniform(0.0, STANDSTILL_PROB_MAX)) if rng.random() > STANDSTILL_ZERO_PROB else 0.0
    v_free = _log_normal(FREE_VEL_CENTER, FREE_VEL_SIGMA, FREE_VEL_LO, FREE_VEL_HI_FACTOR * math.pi)
    tau_free = _log_normal(FREE_TAU_CENTER, FREE_TAU_SIGMA, FREE_TAU_LO, FREE_TAU_HI)
    lin_v = _log_normal(LIN_VEL_CENTER, LIN_VEL_SIGMA, LIN_VEL_LO, LIN_VEL_HI)

    return dict(
        p_still=p_still,
        v_free=v_free, tau_free=tau_free, lin_v=lin_v,
    )


def params_to_motion_preset(p):
    """Convert continuous motion parameters to a preset dict for the free joint and COR slides."""
    v_free = p["v_free"]
    tau_free = p["tau_free"]
    lin_v = p["lin_v"]
    p_still = p["p_still"]

    free_kf_lo = max(KF_LO_MIN, tau_free * 0.5)
    free_kf_hi = max(free_kf_lo + 0.01, min(tau_free * 2.0, KF_HI_MAX))
    v_free = min(v_free, ANG_ACC_MAX * free_kf_lo)
    free_vel_lo = max(0.001, v_free * 0.1)
    free = mogen.FreeMotion(
        ang_vel_range=(free_vel_lo, max(free_vel_lo + 0.001, v_free)),
        keyframe_interval=(free_kf_lo, free_kf_hi),
        standstill_prob=p_still,
        standstill_duration=(STANDSTILL_DUR_LO, STANDSTILL_DUR_HI),
        standstill_log_normal=(STANDSTILL_DUR_CENTER, STANDSTILL_DUR_SIGMA),
        translation="track",
        lin_vel_range=(max(0.0001, lin_v * 0.1), max(0.0005, lin_v)),
        pos_range=(-0.5, 0.5),
        beta_ab_range=BETA_AB_RANGE,
        beta_asymmetry_prob=BETA_ASYMMETRY_PROB,
    )

    cor_slide = mogen.HingeMotion(
        vel_range=(0.00001, min(lin_v * 2.0, COR_VEL_HI_MAX)),
        pos_range=COR_POS_RANGE,
        keyframe_interval=COR_KF_INTERVAL,
        initial_pos=0.0,
        range_of_motion=False,
        beta_ab_range=BETA_AB_RANGE,
        beta_asymmetry_prob=BETA_ASYMMETRY_PROB,
    )

    return {"free": free, "cor_slide": cor_slide}


def _sample_joint_motion(rng):
    """Sample a fresh HingeMotion config for one joint."""
    import math
    TWO_PI = 2 * math.pi

    def _log_normal(center, sigma, lo, hi):
        return float(np.clip(np.exp(rng.normal(np.log(center), sigma)), lo, hi))

    def _log_uniform(lo, hi):
        return math.exp(rng.uniform(math.log(lo), math.log(hi)))

    v = _log_normal(HINGE_VEL_CENTER, HINGE_VEL_SIGMA, HINGE_VEL_LO, HINGE_VEL_HI_FACTOR * math.pi)
    p_still = float(rng.uniform(0.0, STANDSTILL_PROB_MAX)) if rng.random() > STANDSTILL_ZERO_PROB else 0.0
    rom_half = _log_normal(ROM_CENTER, ROM_SIGMA, ROM_LO, ROM_HI_FACTOR * math.pi)

    kf_lo = _log_uniform(KF_LO_MIN, KF_LO_MAX)
    kf_hi = _log_uniform(kf_lo, KF_HI_MAX)

    v = min(v, ANG_ACC_MAX * kf_lo)

    vel_lo = max(0.001, v * 0.1)

    return mogen.HingeMotion(
        vel_range=(vel_lo, max(vel_lo + 0.001, v)),
        keyframe_interval=(kf_lo, kf_hi),
        standstill_prob=p_still,
        standstill_duration=(STANDSTILL_DUR_LO, STANDSTILL_DUR_HI),
        standstill_log_normal=(STANDSTILL_DUR_CENTER, STANDSTILL_DUR_SIGMA),
        delta_ang_min=0.0,
        delta_ang_max=min(rom_half, TWO_PI),
        range_of_motion=True,
        range_of_motion_method="sigmoid",
        rom_halfsize=min(rom_half, TWO_PI),
        beta_ab_range=BETA_AB_RANGE,
        beta_asymmetry_prob=BETA_ASYMMETRY_PROB,
    )


def _build_motion_dict(preset, model, rng):
    """Build per-joint motion config dict, sampling fresh params per joint."""
    motion = {}
    free_cfg = preset["free"]
    for name, typ in model.joint_type.items():
        if typ == "free":
            motion[name] = free_cfg
        elif typ == "ball" and name == "root_ball":
            motion[name] = mogen.BallMotion(
                ang_vel_range=free_cfg.ang_vel_range,
                keyframe_interval=free_cfg.keyframe_interval,
                delta_ang_min=free_cfg.delta_ang_min,
                delta_ang_max=free_cfg.delta_ang_max,
                beta_ab_range=free_cfg.beta_ab_range,
                beta_asymmetry_prob=free_cfg.beta_asymmetry_prob,
            )
        elif typ == "ball":
            cfg = _sample_joint_motion(rng)
            motion[name] = mogen.BallMotion(
                ang_vel_range=cfg.vel_range,
                keyframe_interval=cfg.keyframe_interval,
                delta_ang_min=cfg.delta_ang_min,
                delta_ang_max=cfg.delta_ang_max,
                standstill_prob=cfg.standstill_prob,
                standstill_duration=cfg.standstill_duration,
                beta_ab_range=cfg.beta_ab_range,
                beta_asymmetry_prob=cfg.beta_asymmetry_prob,
            )
        elif typ == "slide" and name.startswith("root_"):
            motion[name] = mogen.HingeMotion(
                vel_range=free_cfg.lin_vel_range,
                pos_range=free_cfg.pos_range,
                keyframe_interval=free_cfg.keyframe_interval,
                range_of_motion=False,
                beta_ab_range=free_cfg.beta_ab_range,
                beta_asymmetry_prob=free_cfg.beta_asymmetry_prob,
            )
        elif typ == "slide" and name.startswith("cor_"):
            motion[name] = preset["cor_slide"]
        elif typ == "hinge":
            motion[name] = _sample_joint_motion(rng)
    return motion


# ── MJCF Model Building ─────────────────────────────────────────────────────


def _fmt(arr):
    return f"{arr[0]} {arr[1]} {arr[2]}"


def _imu_joint_xml(imu, indent, rot_stiffness, rot_damping, pos_stiffness, pos_damping):
    """Generate ball + 3 slide joint XML lines for a compliant IMU body."""
    lines = []
    lines.append(
        f'{indent}<joint name="{imu}_ball" type="ball"'
        f' stiffness="{rot_stiffness}" damping="{rot_damping}"/>'
    )
    for axis_name, axis_vec in [("sx", "1 0 0"), ("sy", "0 1 0"), ("sz", "0 0 1")]:
        lines.append(
            f'{indent}<joint name="{imu}_{axis_name}" type="slide"'
            f' axis="{axis_vec}" stiffness="{pos_stiffness}" damping="{pos_damping}"/>'
        )
    return lines


def _build_branch(seg_indices, body_positions, hinge_dampings, joint_axes, reversed_dir, indent, imu_stiffness_damping=None, seg_dof_types=None):
    """Recursively build nested body XML for a chain branch."""
    if not seg_indices:
        return []

    idx = seg_indices[0]
    remaining = seg_indices[1:]

    seg = SEGMENTS[idx]
    imu = IMUS[idx]
    pos = body_positions[seg].copy()
    if reversed_dir:
        pos[0] = -abs(pos[0])

    damp = hinge_dampings[seg]
    pri_axis, res_axis = joint_axes[seg]
    geom_x = -SEG_GEOM_OFFSET if reversed_dir else SEG_GEOM_OFFSET
    imu_x = geom_x

    seg_dof = seg_dof_types[seg] if seg_dof_types else 1

    lines = []
    lines.append(f'{indent}<body name="{seg}" pos="{_fmt(pos)}">')
    if seg_dof == 1:
        lines.append(
            f'{indent}  <joint name="j_{seg}_pri" type="hinge"'
            f' axis="{_fmt(pri_axis)}" damping="{damp}"/>'
        )
    elif seg_dof == 2:
        lines.append(
            f'{indent}  <joint name="j_{seg}_h1" type="hinge"'
            f' axis="{_fmt(pri_axis)}" damping="{damp}"/>'
        )
        lines.append(
            f'{indent}  <joint name="j_{seg}_h2" type="hinge"'
            f' axis="{_fmt(res_axis)}" damping="{damp}"/>'
        )
    elif seg_dof == 3:
        lines.append(
            f'{indent}  <joint name="j_{seg}_ball" type="ball"'
            f' stiffness="100" damping="{damp}"/>'
        )
    lines.append(
        f'{indent}  <geom type="box" size="{SEG_HALF_SIZE}"'
        f' mass="{SEG_MASS}" pos="{geom_x} 0 0"/>'
    )
    lines.append(f'{indent}  <body name="{imu}" pos="{imu_x} 0 {IMU_Z_OFFSET}">')
    if imu_stiffness_damping and imu in imu_stiffness_damping:
        rs, rd, ps, pd = imu_stiffness_damping[imu]
        lines.extend(_imu_joint_xml(imu, indent + "    ", rs, rd, ps, pd))
    lines.append(
        f'{indent}    <geom type="box" size="{IMU_HALF_SIZE}" mass="{IMU_MASS}"/>'
    )
    lines.append(f'{indent}    <site name="site_{imu}" pos="0 0 0"/>')
    lines.append(f"{indent}  </body>")

    # Nested children
    lines.extend(
        _build_branch(remaining, body_positions, hinge_dampings, joint_axes, reversed_dir, indent + "  ", imu_stiffness_damping, seg_dof_types)
    )

    lines.append(f"{indent}</body>")
    return lines


def build_chain_xml(anchor_idx, dt, body_positions=None, hinge_dampings=None, joint_axes=None, cor=True, imu_stiffness_damping=None, seg_dof_types=None):
    """Build MJCF XML for a 4-segment chain with the given anchor as root.

    Args:
        anchor_idx: Index (0-3) into SEGMENTS for the root body (free joint).
        dt: Simulation timestep.
        body_positions: Dict mapping segment name to (x,y,z) position offset.
        hinge_dampings: Dict mapping segment name to damping value.
        joint_axes: Dict mapping segment name to (pri_axis, res_axis) tuples.
        cor: If True, add a pivot body with the free joint and 3 COR slide
            joints on the anchor body (9-DOF root matching ring's cor=True).
        imu_stiffness_damping: Dict mapping IMU name to
            (rot_stiffness, rot_damping, pos_stiffness, pos_damping). When
            provided, adds ball + 3 slide joints to IMU bodies for motion
            artifacts. When None, IMUs are rigidly attached.
        seg_dof_types: Dict mapping segment name to DOF (1, 2, or 3).
            When None, defaults to 1-DOF hinge for all non-anchor segments.

    Returns:
        MJCF XML string.
    """
    if body_positions is None:
        body_positions = {s: np.array([CHAIN_OFFSET, 0.0, 0.0]) for s in SEGMENTS}
    if hinge_dampings is None:
        hinge_dampings = {s: DEFAULT_HINGE_DAMPING for s in SEGMENTS}
    if joint_axes is None:
        rng = np.random.default_rng(0)
        joint_axes = {s: _random_perpendicular_axes(rng) for s in SEGMENTS}

    # Left branch: segments before anchor (reversed direction)
    left = list(range(anchor_idx - 1, -1, -1))
    # Right branch: segments after anchor (original direction)
    right = list(range(anchor_idx + 1, 4))

    anchor_seg = SEGMENTS[anchor_idx]
    anchor_imu = IMUS[anchor_idx]
    anchor_pos = body_positions[anchor_seg]

    # Track joints for actuator generation
    actuated_joints = []  # (name, type) for hinge/slide joints needing actuators

    lines = [
        "<mujoco>",
        f'  <option timestep="{dt}" gravity="0 0 -9.81" integrator="implicitfast">',
        '    <flag contact="disable"/>',
        '  </option>',
        "  <worldbody>",
    ]

    if cor:
        # Pivot body holds root translation (3 slides) + rotation (ball);
        # anchor body gets 3 COR slide joints for moving center of rotation.
        lines.append(f'    <body name="cor_pivot" pos="{_fmt(anchor_pos)}">')
        lines.append('      <joint name="root_x" type="slide" axis="1 0 0" damping="25"/>')
        lines.append('      <joint name="root_y" type="slide" axis="0 1 0" damping="25"/>')
        lines.append('      <joint name="root_z" type="slide" axis="0 0 1" damping="25"/>')
        lines.append('      <joint name="root_ball" type="ball" stiffness="100" damping="5"/>')
        actuated_joints.extend([("root_x", "slide"), ("root_y", "slide"), ("root_z", "slide")])
        lines.append('      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>')
        lines.append(f'      <body name="{anchor_seg}" pos="0 0 0">')
        lines.append('        <joint name="cor_x" type="slide" axis="1 0 0" damping="5.0"/>')
        lines.append('        <joint name="cor_y" type="slide" axis="0 1 0" damping="5.0"/>')
        lines.append('        <joint name="cor_z" type="slide" axis="0 0 1" damping="5.0"/>')
        actuated_joints.extend([("cor_x", "slide"), ("cor_y", "slide"), ("cor_z", "slide")])
        lines.append(
            f'        <geom type="box" size="{SEG_HALF_SIZE}"'
            f' mass="{SEG_MASS}" pos="{SEG_GEOM_OFFSET} 0 0"/>'
        )
        lines.append(f'        <body name="{anchor_imu}" pos="{SEG_GEOM_OFFSET} 0 {IMU_Z_OFFSET}">')
        if imu_stiffness_damping and anchor_imu in imu_stiffness_damping:
            rs, rd, ps, pd = imu_stiffness_damping[anchor_imu]
            lines.extend(_imu_joint_xml(anchor_imu, "          ", rs, rd, ps, pd))
        lines.append(f'          <geom type="box" size="{IMU_HALF_SIZE}" mass="{IMU_MASS}"/>')
        lines.append(f'          <site name="site_{anchor_imu}" pos="0 0 0"/>')
        lines.append("        </body>")

        branch_indent = "        "
    else:
        lines.append(f'    <body name="{anchor_seg}" pos="{_fmt(anchor_pos)}">')
        lines.append('      <joint name="root_x" type="slide" axis="1 0 0" damping="25"/>')
        lines.append('      <joint name="root_y" type="slide" axis="0 1 0" damping="25"/>')
        lines.append('      <joint name="root_z" type="slide" axis="0 0 1" damping="25"/>')
        lines.append('      <joint name="root_ball" type="ball" stiffness="100" damping="5"/>')
        actuated_joints.extend([("root_x", "slide"), ("root_y", "slide"), ("root_z", "slide")])
        lines.append(
            f'      <geom type="box" size="{SEG_HALF_SIZE}"'
            f' mass="{SEG_MASS}" pos="{SEG_GEOM_OFFSET} 0 0"/>'
        )
        lines.append(f'      <body name="{anchor_imu}" pos="{SEG_GEOM_OFFSET} 0 {IMU_Z_OFFSET}">')
        if imu_stiffness_damping and anchor_imu in imu_stiffness_damping:
            rs, rd, ps, pd = imu_stiffness_damping[anchor_imu]
            lines.extend(_imu_joint_xml(anchor_imu, "        ", rs, rd, ps, pd))
        lines.append(f'        <geom type="box" size="{IMU_HALF_SIZE}" mass="{IMU_MASS}"/>')
        lines.append(f'        <site name="site_{anchor_imu}" pos="0 0 0"/>')
        lines.append("      </body>")

        branch_indent = "      "

    # Collect actuated joints from branch segments (ball joints use spring/damper, not actuators)
    for idx in left + right:
        seg = SEGMENTS[idx]
        seg_dof = seg_dof_types[seg] if seg_dof_types else 1
        if seg_dof == 1:
            actuated_joints.append((f"j_{seg}_pri", "hinge"))
        elif seg_dof == 2:
            actuated_joints.append((f"j_{seg}_h1", "hinge"))
            actuated_joints.append((f"j_{seg}_h2", "hinge"))
        # 3-DOF ball joints: no actuator (tracked via qpos_spring)

    # Left branch (reversed)
    lines.extend(
        _build_branch(left, body_positions, hinge_dampings, joint_axes, True, branch_indent, imu_stiffness_damping, seg_dof_types)
    )
    # Right branch (original direction)
    lines.extend(
        _build_branch(right, body_positions, hinge_dampings, joint_axes, False, branch_indent, imu_stiffness_damping, seg_dof_types)
    )

    if cor:
        lines.extend([
            "      </body>",
            "    </body>",
        ])
    else:
        lines.append("    </body>")

    lines.append("  </worldbody>")

    # Add position actuators for all PD-controlled joints
    lines.append("  <actuator>")
    for jnt_name, jnt_type in actuated_joints:
        kp = _P_POS if jnt_type == "slide" else _P_ROT
        lines.append(f'    <position joint="{jnt_name}" kp="{kp}"/>')
    lines.append("  </actuator>")

    # Add native accelerometer/gyro sensors for each IMU body
    lines.append("  <sensor>")
    for imu in IMUS:
        lines.append(f'    <accelerometer name="acc_{imu}" site="site_{imu}"/>')
        lines.append(f'    <gyro name="gyr_{imu}" site="site_{imu}"/>')
    lines.append("  </sensor>")

    lines.append("</mujoco>")

    return "\n".join(lines)


# ── Per-Sequence Generation ──────────────────────────────────────────────────


def _sample_imu_stiffness_damping(rng, prob_rigid=0.5, all_rigid_or_flex=False):
    """Sample per-IMU stiffness/damping for motion artifacts.

    Returns:
        Dict mapping IMU name to (rot_stiffness, rot_damping, pos_stiffness, pos_damping).
    """
    if all_rigid_or_flex:
        is_rigid = rng.random() < prob_rigid
        rigid_flags = {imu: is_rigid for imu in IMUS}
    else:
        rigid_flags = {imu: rng.random() < prob_rigid for imu in IMUS}

    result = {}
    for imu, rigid in rigid_flags.items():
        if rigid:
            rs = IMU_RIGID_ROT_STIFFNESS
            ps = IMU_RIGID_POS_STIFFNESS
            dr = IMU_RIGID_DAMP_RATIO
        else:
            rs = np.exp(rng.uniform(np.log(IMU_FLEX_ROT_STIFFNESS[0]), np.log(IMU_FLEX_ROT_STIFFNESS[1])))
            ps = np.exp(rng.uniform(np.log(IMU_FLEX_POS_STIFFNESS[0]), np.log(IMU_FLEX_POS_STIFFNESS[1])))
            dr = np.exp(rng.uniform(np.log(IMU_FLEX_DAMP_RATIO[0]), np.log(IMU_FLEX_DAMP_RATIO[1])))
        result[imu] = (rs, dr * rs, ps, dr * ps)
    return result


def _generate_one(
    anchor_idx,
    hz,
    seed,
    n_timesteps,
    randomize_positions=True,
    randomize_joint_params=True,
    imu_motion_artifacts=False,
    prob_rigid=0.5,
    all_rigid_or_flex=False,
    substeps=1,
):
    """Generate a single training sequence and return (X, y) dicts."""
    rng = np.random.default_rng(seed)

    dt = 1.0 / hz
    dt_phys = dt / substeps

    # Randomize body positions
    body_positions = {}
    for seg in SEGMENTS:
        if randomize_positions:
            lo, hi = POS_BOUNDS[seg]
            body_positions[seg] = rng.uniform(lo, hi)
        else:
            body_positions[seg] = np.array([CHAIN_OFFSET, 0.0, 0.0])

    # Randomize hinge dampings
    hinge_dampings = {}
    for seg in SEGMENTS:
        if randomize_joint_params:
            hinge_dampings[seg] = float(rng.uniform(0.5, 10.0))
        else:
            hinge_dampings[seg] = DEFAULT_HINGE_DAMPING

    # Generate random perpendicular axes per segment (rr_imp joint)
    joint_axes = {seg: _random_perpendicular_axes(rng) for seg in SEGMENTS}

    # Randomize DOF per non-anchor segment: 50% 3-DOF, 25% 2-DOF, 25% 1-DOF
    seg_dof_types = {}
    for i, seg in enumerate(SEGMENTS):
        if i == anchor_idx:
            seg_dof_types[seg] = 3  # anchor always 3-DOF (root ball)
        else:
            r = rng.random()
            if r < 0.50:
                seg_dof_types[seg] = 3
            elif r < 0.75:
                seg_dof_types[seg] = 2
            else:
                seg_dof_types[seg] = 1

    # Sample IMU stiffness/damping if motion artifacts enabled
    imu_sd = None
    if imu_motion_artifacts:
        imu_sd = _sample_imu_stiffness_damping(rng, prob_rigid, all_rigid_or_flex)

    # Build model (use smaller physics timestep when substeps > 1)
    xml = build_chain_xml(anchor_idx, dt_phys, body_positions, hinge_dampings, joint_axes, imu_stiffness_damping=imu_sd, seg_dof_types=seg_dof_types)
    model = mogen.Model(xml)

    # Motion config (continuous parameterization, per-joint sampling)
    params = sample_motion_params(rng)
    preset = params_to_motion_preset(params)
    motion = _build_motion_dict(preset, model, rng)

    # Generate reference trajectory at output rate (with warmup prefix)
    sensors = mogen.SensorConfig(imus=IMUS)
    control = mogen.ControlConfig(kinematic=False, substeps=substeps)
    joint_info = _extract_joint_info(model.mj_model)
    total_steps = n_timesteps + WARMUP_STEPS
    duration = total_steps * dt
    q_ref = generate_q_ref(motion, joint_info, duration, dt, rng)

    # Forward simulation
    traj = simulate(model, q_ref, motion, sensors, control)

    body_quat_rec = traj.body_quat_array
    mj_model = model.mj_model

    # ── Build per-segment SegmentData (trim warmup) ──
    from mogen import SegmentData

    seg_data = {}
    for i, seg in enumerate(SEGMENTS):
        imu = IMUS[i]
        acc = traj.imu[imu]["acc"][WARMUP_STEPS:].astype(np.float32) if traj.imu and imu in traj.imu else np.zeros((n_timesteps, 3), dtype=np.float32)
        gyr = traj.imu[imu]["gyr"][WARMUP_STEPS:].astype(np.float32) if traj.imu and imu in traj.imu else np.zeros((n_timesteps, 3), dtype=np.float32)

        # Body quaternion (body-to-world, matching ring convention)
        bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, seg)
        quat = body_quat_rec[WARMUP_STEPS:, bid].copy()

        dof = seg_dof_types[seg]
        pri_axis, res_axis = joint_axes[seg]
        if dof == 1:
            ja = pri_axis.astype(np.float32)
        elif dof == 2:
            ja = np.concatenate([pri_axis, res_axis]).astype(np.float32)
        else:  # 3-DOF
            ja = np.zeros(3, dtype=np.float32)

        seg_data[seg] = SegmentData(
            acc=acc, gyr=gyr, q=quat.astype(np.float32),
            dof=dof, joint_axes=ja,
        )

    return np.float32(dt), seg_data


# ── Worker for multiprocessing ───────────────────────────────────────────────


_MAX_SUBSTEPS = 4


def _generate_one_safe(**kwargs):
    """Run _generate_one, retrying with more substeps on solver warnings."""
    substeps = 1
    while True:
        try:
            return _generate_one(substeps=substeps, **kwargs)
        except _MjWarning:
            substeps *= 2
            if substeps > _MAX_SUBSTEPS:
                raise


def _save_sample(i, dt, seg_data, output_dir, fmt):
    """Save a sample in the requested format."""
    from mogen import save_sample_h5

    if fmt == "h5":
        save_sample_h5(Path(output_dir) / f"seq{i}.h5", dt, seg_data)
    else:
        X, y = _seg_data_to_pickle(dt, seg_data)
        with open(Path(output_dir) / f"seq{i}.pkl", "wb") as f:
            pickle.dump((X, y), f)


def _seg_data_to_pickle(dt, seg_data):
    """Convert SegmentData dict back to the legacy (X, y) pickle format."""
    X = {"dt": dt}
    y = {}
    for seg, data in seg_data.items():
        imu = seg.replace("seg", "imu")
        X[imu] = {"acc": data.acc, "gyr": data.gyr}
        y[seg] = data.q
        if data.dof is not None:
            X[seg] = {
                "dof": data.dof,
                "joint_params": {"joint_axes": data.joint_axes},
            }
    return X, y


def _worker(args):
    """Generate and save a single sequence. Top-level function for pickling."""
    (
        i, anchor_idx, hz, seq_seed,
        n_timesteps, randomize_positions, randomize_joint_params,
        imu_motion_artifacts, prob_rigid, all_rigid_or_flex, output_dir, fmt,
    ) = args
    mujoco.set_mju_user_warning(_raise_on_warning)
    dt, seg_data = _generate_one_safe(
        anchor_idx=anchor_idx,
        hz=hz,
        seed=seq_seed,
        n_timesteps=n_timesteps,
        randomize_positions=randomize_positions,
        randomize_joint_params=randomize_joint_params,
        imu_motion_artifacts=imu_motion_artifacts,
        prob_rigid=prob_rigid,
        all_rigid_or_flex=all_rigid_or_flex,
    )
    _save_sample(i, dt, seg_data, output_dir, fmt)


# ── Main ─────────────────────────────────────────────────────────────────────


def main(
    size: int,
    output_path: str,
    seed: int = 1,
    sampling_rates: list = None,
    T: float = 150.0,
    randomize_positions: bool = True,
    randomize_joint_params: bool = True,
    workers: int = 0,
    imu_motion_artifacts: bool = False,
    prob_rigid: float = 0.5,
    all_rigid_or_flex: bool = False,
    format: str = "h5",
):
    """Generate training data with continuous motion parameterization.

    Args:
        size: Number of sequences to generate.
        output_path: Folder to save files (seq0.h5, seq1.h5, ...).
        seed: Random seed.
        sampling_rates: List of Hz values to randomly sample from.
        T: Maximum trial length in seconds.
        randomize_positions: Randomize segment positions per sequence.
        randomize_joint_params: Randomize joint damping per sequence.
        workers: Number of parallel workers (default 0 = all CPU cores; 1 = no multiprocessing).
        imu_motion_artifacts: Add compliant spring-damper joints to IMU bodies.
        prob_rigid: Probability that each IMU gets rigid springs. Default 0.5.
        all_rigid_or_flex: If True, all IMUs in a sequence share the same decision.
        format: Output format — "h5" (default) or "pkl" (legacy).
    """
    if format not in ("h5", "pkl"):
        raise ValueError(f"Unknown format {format!r}, expected 'h5' or 'pkl'")

    if sampling_rates is None:
        sampling_rates = DEFAULT_SAMPLING_RATES

    n_timesteps = int(min(sampling_rates) * T)
    n_anchors = len(SEGMENTS)

    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    jobs = []
    for i in range(size):
        anchor_idx = i % n_anchors
        hz = float(rng.choice(sampling_rates))
        seq_seed = int(rng.integers(0, 2**63))
        jobs.append((
            i, anchor_idx, hz, seq_seed,
            n_timesteps, randomize_positions, randomize_joint_params,
            imu_motion_artifacts, prob_rigid, all_rigid_or_flex,
            str(output_dir), format,
        ))

    mujoco.set_mju_user_warning(_raise_on_warning)

    if workers == 0:
        workers = multiprocessing.cpu_count()

    if workers > 1:
        with multiprocessing.Pool(workers) as pool:
            list(tqdm(
                pool.imap_unordered(_worker, jobs),
                total=size,
                desc=f"Generating ({workers} workers)",
            ))
    else:
        for job in tqdm(jobs, desc="Generating"):
            (
                i, anchor_idx, hz, seq_seed,
                n_timesteps_, rp, rjp, ima, pr, arof, _od, _fmt,
            ) = job
            dt, seg_data = _generate_one_safe(
                anchor_idx=anchor_idx,
                hz=hz,
                seed=seq_seed,
                n_timesteps=n_timesteps_,
                randomize_positions=rp,
                randomize_joint_params=rjp,
                imu_motion_artifacts=ima,
                prob_rigid=pr,
                all_rigid_or_flex=arof,
            )
            _save_sample(i, dt, seg_data, output_dir, format)


if __name__ == "__main__":
    fire.Fire(main)
