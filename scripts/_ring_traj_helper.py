"""Ring trajectory helper — runs in ring's virtualenv.

Called by compare_trajectory_stats.py via subprocess. Generates quaternion
trajectories using ring's _draw_spherical function.

Usage (from ring project dir):
    uv run python /path/to/_ring_traj_helper.py <input.npz> <output.npz>
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np

from ring.algorithms.jcalc import MotionConfig, _draw_spherical


def main(input_path: str, output_path: str):
    data = np.load(input_path, allow_pickle=True)
    n = int(data["n"])
    duration = float(data["duration"])
    dt = float(data["dt"])
    seed = int(data["seed"])
    N_steps = round(duration / dt)

    cdf_bins_max_val = int(data["cdf_bins_max"])
    cdf_bins_max = None if cdf_bins_max_val < 0 else cdf_bins_max_val

    config = MotionConfig(
        T=duration,
        t_min=float(data["t_min"]),
        t_max=float(data["t_max"]),
        dang_min_free_spherical=float(data["dang_min"]),
        dang_max_free_spherical=float(data["dang_max"]),
        delta_ang_min_free_spherical=float(data["delta_ang_min"]),
        delta_ang_max_free_spherical=float(data["delta_ang_max"]),
        include_standstills_prob=float(data["standstill_prob"]),
        randomized_interpolation_angle=bool(data["randomized_interpolation"]),
        cdf_bins_min=int(data["cdf_bins_min"]),
        cdf_bins_max=cdf_bins_max,
    )

    all_quats = []
    for i in range(n):
        key = jax.random.PRNGKey(seed + i)
        key_t, key_value = jax.random.split(key)
        q = _draw_spherical(config, key_t, key_value, dt, N_steps, None)
        all_quats.append(np.array(q))

    quats = np.stack(all_quats)  # (n, T_steps, 4)
    np.savez(output_path, quats=quats)
    print(f"Generated {n} trajectories: shape {quats.shape}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <input.npz> <output.npz>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
