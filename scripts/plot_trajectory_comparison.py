"""Plot reference trajectory vs MuJoCo PD vs ring PD body trajectories.

Generates one q_ref, runs it through kinematic (exact ref), MuJoCo PD, and
ring PD, then shows interactive zoomable comparison plots.

Usage:
    uv run python scripts/plot_trajectory_comparison.py [--seed 42] [--duration 10]
    uv run python scripts/plot_trajectory_comparison.py --save comparison.png
"""
import sys
from pathlib import Path

import fire
import matplotlib.pyplot as plt
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rcmg_mujoco as rm
from rcmg_mujoco.generator import _extract_joint_info
from sensors import compute_sensors
from rcmg_mujoco.simulate import simulate
from rcmg_mujoco.trajectory import generate_q_ref
from train_step1_mujoco import (
    SEGMENTS, IMUS, CHAIN_OFFSET, DEFAULT_HINGE_DAMPING,
    _random_perpendicular_axes, build_chain_xml,
)
from compare_same_qref import _run_ring_subprocess, _map_ring_bodies_to_mujoco

GRAVITY = np.array([0.0, 0.0, 9.81])
PHYSICS_DT = 0.001


def main(
    seed: int = 42,
    ring_dir: str = "~/Development/ring",
    output_hz: float = 100.0,
    duration: float = 10.0,
    save: str = "",
    pos_axis: int = 0,
    acc_axis: int = 0,
):
    """Plot trajectory comparison.

    Args:
        seed: Random seed.
        ring_dir: Path to ring project.
        output_hz: Output rate (Hz).
        duration: Duration (seconds).
        save: If set, save figure to this path instead of showing interactively.
        pos_axis: Position axis to plot (0=x, 1=y, 2=z).
        acc_axis: Accelerometer axis to plot (0=x, 1=y, 2=z).
    """
    ring_dir = Path(ring_dir).expanduser()
    axis_labels = ["x", "y", "z"]

    # Build model
    body_positions = {s: np.array([CHAIN_OFFSET, 0.0, 0.0]) for s in SEGMENTS}
    hinge_dampings = {s: DEFAULT_HINGE_DAMPING for s in SEGMENTS}
    axes_rng = np.random.default_rng(0)
    joint_axes = {s: _random_perpendicular_axes(axes_rng) for s in SEGMENTS}

    xml = build_chain_xml(
        anchor_idx=0, dt=PHYSICS_DT, body_positions=body_positions,
        hinge_dampings=hinge_dampings, joint_axes=joint_axes, cor=False,
    )
    model = rm.Model(xml)
    joint_info = _extract_joint_info(model.mj_model)

    seg_names = ["seg3", "seg4", "seg5"]
    axes_array = np.array([np.stack(joint_axes[s]) for s in seg_names])

    dt_out = 1.0 / output_hz
    n_timesteps = int(duration * output_hz)

    # Generate q_ref at physics rate
    rng = np.random.default_rng(seed)
    child_rng = np.random.default_rng(rng.integers(0, 2**63))

    motion = {}
    for name, typ in model.joint_type.items():
        if typ == "ball":
            motion[name] = rm.BallMotion(
                ang_vel_range=(0.1, 3.0), keyframe_interval=(0.05, 0.3),
            )
        elif typ == "slide" and name.startswith("root_"):
            motion[name] = rm.HingeMotion(
                vel_range=(0.01, 0.1), pos_range=(-0.5, 0.5),
                keyframe_interval=(0.05, 0.3), range_of_motion=False,
            )
        elif typ == "hinge":
            if name.endswith("_res"):
                motion[name] = rm.HingeMotion(vel_range=(0.1, 5.0))
            else:
                motion[name] = rm.HingeMotion(vel_range=(0.1, 3.0))

    duration_phys = n_timesteps * dt_out
    q_ref = generate_q_ref(motion, joint_info, duration_phys, PHYSICS_DT, child_rng)

    for ji in joint_info:
        if ji["name"].endswith("_res"):
            adr = ji["qpos_adr"]
            q_ref[:, adr] = q_ref[:, adr] * (np.deg2rad(7.5) / np.pi)
            q_ref[:, adr] -= np.mean(q_ref[:, adr])

    sensors = rm.SensorConfig(imus=IMUS)
    step = max(1, round(1.0 / (output_hz * PHYSICS_DT)))

    # 1. Reference (kinematic)
    print("Running kinematic (reference)...")
    control_kin = rm.ControlConfig(kinematic=True)
    traj_kin = simulate(model, q_ref, motion, sensors, control_kin)
    ref_pos = traj_kin.body_pos_array[::step]
    ref_quat = traj_kin.body_quat_array[::step]

    # 2. MuJoCo PD
    print("Running MuJoCo PD...")
    control_pd = rm.ControlConfig(kinematic=False)
    traj_pd = simulate(model, q_ref, motion, sensors, control_pd)
    mj_pos = traj_pd.body_pos_array[::step]
    mj_quat = traj_pd.body_quat_array[::step]

    # 3. Ring PD
    print("Running ring PD...")
    q_ref_out = q_ref[::step]
    ring_pos, ring_rot, ring_names = _run_ring_subprocess(
        q_ref_out, dt_out, axes_array, ring_dir,
    )

    # Map ring bodies to MuJoCo body IDs
    body_map = _map_ring_bodies_to_mujoco(ring_names, model.mj_model)

    # Compute sensors for all three
    T = min(len(ref_pos), len(mj_pos), len(ring_pos))
    ref_pos, ref_quat = ref_pos[:T], ref_quat[:T]
    mj_pos, mj_quat = mj_pos[:T], mj_quat[:T]
    ring_pos_all, ring_rot_all = ring_pos[:T], ring_rot[:T]

    # Conjugate MuJoCo quaternions (body→world to world→body)
    ref_quat_w2b = ref_quat.copy()
    ref_quat_w2b[:, :, 1:] *= -1
    mj_quat_w2b = mj_quat.copy()
    mj_quat_w2b[:, :, 1:] *= -1

    time = np.arange(T) * dt_out

    # Build per-IMU data
    imu_data = {}
    for imu in IMUS:
        if imu not in body_map:
            continue
        ring_idx, mj_bid = body_map[imu]

        # Positions
        pos_ref = ref_pos[:, mj_bid, pos_axis]
        pos_mj = mj_pos[:, mj_bid, pos_axis]
        pos_ring = ring_pos_all[:, ring_idx, pos_axis]

        # Sensors
        def _acc_1body(pos_full, quat_full, bid):
            s = compute_sensors(
                pos_full[:, bid:bid+1, :],
                quat_full[:, bid:bid+1, :],
                dt_out, [0], GRAVITY,
            )
            return s[0]["acc"][:, acc_axis]

        def _acc_1body_ring(pos_full, quat_full, idx):
            s = compute_sensors(
                pos_full[:, idx:idx+1, :],
                quat_full[:, idx:idx+1, :],
                dt_out, [0], GRAVITY,
            )
            return s[0]["acc"][:, acc_axis]

        acc_ref = _acc_1body(ref_pos, ref_quat_w2b, mj_bid)
        acc_mj = _acc_1body(mj_pos, mj_quat_w2b, mj_bid)
        acc_ring = _acc_1body_ring(ring_pos_all, ring_rot_all, ring_idx)

        std_mj = np.std(acc_mj)
        std_ring = np.std(acc_ring)
        std_rel = abs(std_mj - std_ring) / max(std_ring, 1e-10)

        imu_data[imu] = {
            "pos_ref": pos_ref, "pos_mj": pos_mj, "pos_ring": pos_ring,
            "acc_ref": acc_ref, "acc_mj": acc_mj, "acc_ring": acc_ring,
            "std_mj": std_mj, "std_ring": std_ring, "std_rel": std_rel,
        }

    # Plot
    n_imus = len(imu_data)
    fig, axes = plt.subplots(2, n_imus, figsize=(5 * n_imus, 8), sharex=True)
    if n_imus == 1:
        axes = axes.reshape(2, 1)

    for col, imu in enumerate(imu_data):
        d = imu_data[imu]

        # Top: body position
        ax = axes[0, col]
        ax.plot(time, d["pos_ref"], "k--", alpha=0.5, linewidth=1, label="q_ref (kinematic)")
        ax.plot(time, d["pos_mj"], "C0", alpha=0.7, linewidth=0.8, label="MuJoCo PD")
        ax.plot(time, d["pos_ring"], "C1", alpha=0.7, linewidth=0.8, label="ring PD")
        ax.set_title(f"{imu} — position {axis_labels[pos_axis]}")
        ax.set_ylabel("position (m)")
        if col == 0:
            ax.legend(fontsize=8)

        # Bottom: accelerometer
        ax = axes[1, col]
        ax.plot(time, d["acc_ref"], "k--", alpha=0.4, linewidth=0.7, label="q_ref")
        ax.plot(time, d["acc_mj"], "C0", alpha=0.6, linewidth=0.6, label=f"MuJoCo (std={d['std_mj']:.1f})")
        ax.plot(time, d["acc_ring"], "C1", alpha=0.6, linewidth=0.6, label=f"ring (std={d['std_ring']:.1f})")
        ax.set_title(f"{imu} — acc {axis_labels[acc_axis]}  (std_rel={d['std_rel']:.1%})")
        ax.set_ylabel("acc (m/s²)")
        ax.set_xlabel("time (s)")
        if col == 0:
            ax.legend(fontsize=7)

    fig.suptitle(
        f"Trajectory comparison: q_ref vs MuJoCo PD vs ring PD  (seed={seed}, {duration}s @ {output_hz}Hz)",
        fontsize=12,
    )
    fig.tight_layout()

    if save:
        fig.savefig(save, dpi=150)
        print(f"Saved to {save}")
    else:
        plt.show()


if __name__ == "__main__":
    fire.Fire(main)
