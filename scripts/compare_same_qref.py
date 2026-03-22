"""Compare ring and rcmg_mujoco using the exact same reference trajectory.

Generates q_ref once, runs both simulators, compares body transforms and
IMU sensor outputs sample-by-sample. Uses subprocess to call ring in its
own virtualenv.

Usage:
    uv run python scripts/compare_same_qref.py [--n 4] [--seed 42] [--ring-dir ~/Development/ring]
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import fire
import mujoco
import numpy as np

# Add scripts dir to path for importing train_step1_mujoco
sys.path.insert(0, str(Path(__file__).resolve().parent))

import rcmg_mujoco as rm
from rcmg_mujoco.generator import _extract_joint_info
from rcmg_mujoco.sensors import compute_sensors
from rcmg_mujoco.simulate import simulate
from rcmg_mujoco.trajectory import generate_q_ref
from train_step1_mujoco import (
    SEGMENTS,
    IMUS,
    CHAIN_OFFSET,
    DEFAULT_HINGE_DAMPING,
    _random_perpendicular_axes,
    build_chain_xml,
)

GRAVITY = np.array([0.0, 0.0, 9.81])
PHYSICS_DT = 0.001


def _run_mujoco(model, q_ref, output_hz):
    """Simulate in MuJoCo, return body transforms at output rate."""
    sensors = rm.SensorConfig(imus=IMUS)
    control = rm.ControlConfig(kinematic=False)

    # Build motion dict for ball+slides
    motion = {}
    for name, typ in model.joint_type.items():
        if typ == "ball":
            motion[name] = rm.BallMotion(ang_vel_range=(0.1, 1.0))
        elif typ == "slide" and name.startswith("root_"):
            motion[name] = rm.HingeMotion(
                vel_range=(0.01, 0.1), pos_range=(-0.5, 0.5),
                range_of_motion=False,
            )
        elif typ == "hinge":
            motion[name] = rm.HingeMotion(vel_range=(0.1, 3.0))

    traj, body_pos_rec, body_quat_rec = simulate(
        model, q_ref, motion, sensors, control
    )

    # Downsample to output rate
    step = max(1, round(1.0 / (output_hz * PHYSICS_DT)))
    body_pos = body_pos_rec[::step]
    body_quat = body_quat_rec[::step]

    return body_pos, body_quat


def _run_ring_subprocess(q_ref_mj, dt, joint_axes, ring_dir):
    """Run ring simulation via subprocess, return body transforms."""
    helper = Path(__file__).parent / "_ring_sim_helper.py"

    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = Path(tmpdir) / "input.npz"
        output_path = Path(tmpdir) / "output.npz"

        np.savez(input_path, q_ref=q_ref_mj, dt=dt, joint_axes=joint_axes)

        result = subprocess.run(
            ["uv", "run", "python", str(helper), str(input_path), str(output_path)],
            cwd=str(ring_dir),
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print("=== ring helper stderr ===")
            print(result.stderr)
            raise RuntimeError(f"Ring helper failed (exit {result.returncode})")
        if result.stdout.strip():
            print(f"  [ring] {result.stdout.strip()}")

        data = np.load(output_path, allow_pickle=True)
        return data["body_pos"], data["body_rot"], list(data["link_names"])


def _map_ring_bodies_to_mujoco(ring_names, mj_model):
    """Map ring link names to MuJoCo body indices."""
    mapping = {}
    for i, rname in enumerate(ring_names):
        bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, rname)
        if bid >= 0:
            mapping[rname] = (i, bid)
    return mapping


def _compare_sensors(
    mj_pos, mj_quat, ring_pos, ring_rot, body_map, imu_names, dt,
):
    """Compute IMU sensors for both and compare sample-by-sample."""
    results = {}
    for imu in imu_names:
        if imu not in body_map:
            continue
        ring_idx, mj_bid = body_map[imu]

        # MuJoCo body transforms
        pos_mj = mj_pos[:, mj_bid]
        quat_mj = mj_quat[:, mj_bid].copy()
        # Convert MuJoCo body→world to world→body (conjugate)
        quat_mj[:, 1:] *= -1

        # Ring body transforms (already world→body / eps→link)
        pos_ring = ring_pos[:, ring_idx]
        quat_ring = ring_rot[:, ring_idx]

        # Compute sensors using the same code
        T = min(len(pos_mj), len(pos_ring))
        pos_mj, quat_mj = pos_mj[:T], quat_mj[:T]
        pos_ring, quat_ring = pos_ring[:T], quat_ring[:T]

        mj_sensors = compute_sensors(
            pos_mj[:, None, :], quat_mj[:, None, :], dt, [0], GRAVITY
        )[0]
        ring_sensors = compute_sensors(
            pos_ring[:, None, :], quat_ring[:, None, :], dt, [0], GRAVITY
        )[0]

        results[imu] = {}
        for key in ("acc", "gyr"):
            mj_val = mj_sensors[key]
            ring_val = ring_sensors[key]
            diff = mj_val - ring_val
            rmse = np.sqrt(np.mean(diff ** 2))
            mae = np.mean(np.abs(diff))
            std_mj = np.std(mj_val)
            std_ring = np.std(ring_val)
            std_rel = abs(std_mj - std_ring) / max(std_ring, 1e-10)
            results[imu][key] = {
                "rmse": rmse,
                "mae": mae,
                "std_mj": std_mj,
                "std_ring": std_ring,
                "std_rel_diff": std_rel,
                "max_abs_diff": np.max(np.abs(diff)),
            }
    return results


def main(
    n: int = 4,
    seed: int = 42,
    ring_dir: str = "~/Development/ring",
    output_hz: float = 100.0,
    duration: float = 10.0,
):
    """Compare ring and rcmg_mujoco simulations with the same q_ref.

    Args:
        n: Number of sequences to compare.
        seed: Random seed.
        ring_dir: Path to ring project directory.
        output_hz: Output sampling rate (Hz).
        duration: Duration per sequence (seconds).
    """
    ring_dir = Path(ring_dir).expanduser()
    if not ring_dir.exists():
        raise FileNotFoundError(f"Ring directory not found: {ring_dir}")

    rng = np.random.default_rng(seed)

    # Fixed geometry: default positions, default damping, deterministic axes
    body_positions = {s: np.array([CHAIN_OFFSET, 0.0, 0.0]) for s in SEGMENTS}
    hinge_dampings = {s: DEFAULT_HINGE_DAMPING for s in SEGMENTS}
    axes_rng = np.random.default_rng(0)  # deterministic axes
    joint_axes = {s: _random_perpendicular_axes(axes_rng) for s in SEGMENTS}

    # Build model WITHOUT cor for simpler comparison
    xml = build_chain_xml(
        anchor_idx=0, dt=PHYSICS_DT, body_positions=body_positions,
        hinge_dampings=hinge_dampings, joint_axes=joint_axes, cor=False,
    )
    model = rm.Model(xml)
    joint_info = _extract_joint_info(model.mj_model)

    # Prepare joint axes array for ring helper (3 segments × (pri, res) × 3)
    seg_names = ["seg3", "seg4", "seg5"]
    axes_array = np.array([
        np.stack(joint_axes[s]) for s in seg_names
    ])  # (3, 2, 3)

    dt_out = 1.0 / output_hz
    n_timesteps = int(duration * output_hz)

    print(f"Comparing {n} sequences (seed={seed}, {duration}s @ {output_hz}Hz)")
    print(f"Physics dt={PHYSICS_DT}, output dt={dt_out}")
    print(f"Model nq={model.nq}, nv={model.nv}, joints: {list(model.joint_type.keys())}")
    print()

    all_results = []

    for i in range(n):
        child_rng = np.random.default_rng(rng.integers(0, 2**63))

        # Build motion config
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

        # Generate q_ref at physics rate
        duration_phys = n_timesteps * dt_out
        q_ref = generate_q_ref(motion, joint_info, duration_phys, PHYSICS_DT, child_rng)

        # Scale residual hinges to ±7.5°
        for ji in joint_info:
            if ji["name"].endswith("_res"):
                adr = ji["qpos_adr"]
                q_ref[:, adr] = q_ref[:, adr] * (np.deg2rad(7.5) / np.pi)
                q_ref[:, adr] -= np.mean(q_ref[:, adr])

        # MuJoCo simulation
        mj_pos, mj_quat = _run_mujoco(model, q_ref, output_hz)

        # Ring simulation (via subprocess)
        # Downsample q_ref to output rate for ring (ring uses output dt directly)
        step = max(1, round(dt_out / PHYSICS_DT))
        q_ref_out = q_ref[::step]

        ring_pos, ring_rot, ring_names = _run_ring_subprocess(
            q_ref_out, dt_out, axes_array, ring_dir
        )

        # Map bodies and compare
        body_map = _map_ring_bodies_to_mujoco(ring_names, model.mj_model)
        results = _compare_sensors(
            mj_pos, mj_quat, ring_pos, ring_rot, body_map, IMUS, dt_out
        )
        all_results.append(results)

        # Print per-sequence results
        print(f"--- Sequence {i} ---")
        for imu in IMUS:
            if imu not in results:
                continue
            for key in ("acc", "gyr"):
                r = results[imu][key]
                label = "accelerometer" if key == "acc" else "gyroscope"
                print(
                    f"  {imu} {label:14s}  "
                    f"RMSE={r['rmse']:.4f}  "
                    f"MAE={r['mae']:.4f}  "
                    f"std_rel={r['std_rel_diff']:.3f}  "
                    f"std_mj={r['std_mj']:.3f}  "
                    f"std_ring={r['std_ring']:.3f}"
                )
        print()

    # Aggregate
    print("=" * 70)
    print("  AGGREGATE (mean across sequences)")
    print("=" * 70)
    for imu in IMUS:
        for key in ("acc", "gyr"):
            vals = [r[imu][key] for r in all_results if imu in r]
            if not vals:
                continue
            label = "accelerometer" if key == "acc" else "gyroscope"
            mean_rmse = np.mean([v["rmse"] for v in vals])
            mean_std_rel = np.mean([v["std_rel_diff"] for v in vals])
            mean_std_mj = np.mean([v["std_mj"] for v in vals])
            mean_std_ring = np.mean([v["std_ring"] for v in vals])
            print(
                f"  {imu} {label:14s}  "
                f"RMSE={mean_rmse:.4f}  "
                f"std_rel={mean_std_rel:.3f}  "
                f"std_mj={mean_std_mj:.3f}  "
                f"std_ring={mean_std_ring:.3f}"
            )


if __name__ == "__main__":
    fire.Fire(main)
