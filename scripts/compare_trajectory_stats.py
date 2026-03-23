"""Compare quaternion trajectory statistics between mogen and ring.

Generates quaternion trajectories from both systems with matched parameters,
computes distributional statistics, and reports side-by-side comparison.

Note on algorithmic difference:
  mogen: Uniform SO(3) keyframes (Shoemake) + SLERP with cosine easing.
         Constrains geodesic angular velocity directly.
  ring:  3 independent Euler angle trajectories composed via quat_euler(ZYX).
         Constrains per-Euler-axis angular velocity independently.

Usage:
    uv run python scripts/compare_trajectory_stats.py [--n 100] [--duration 10.0]
"""
import subprocess
import tempfile
from pathlib import Path

import fire
import numpy as np

from mogen.trajectory import _generate_quaternion_trajectory


def _angular_velocity(quats, dt):
    """Compute instantaneous angular velocity from quaternion trajectory.

    Args:
        quats: shape (T, 4), [w, x, y, z]
        dt: timestep

    Returns:
        shape (T-1,) angular velocity in rad/s
    """
    dot = np.abs(np.sum(quats[:-1] * quats[1:], axis=-1))
    dot = np.minimum(dot, 1.0)
    angle = 2.0 * np.arccos(dot)
    return angle / dt


def _stats_dict(arr):
    """Compute summary statistics for a 1D array."""
    return {
        "mean": np.mean(arr),
        "std": np.std(arr),
        "min": np.min(arr),
        "p5": np.percentile(arr, 5),
        "p25": np.percentile(arr, 25),
        "p50": np.percentile(arr, 50),
        "p75": np.percentile(arr, 75),
        "p95": np.percentile(arr, 95),
        "max": np.max(arr),
    }


def _wasserstein_1d(a, b, n_bins=200):
    """Approximate 1D Wasserstein distance via CDF difference."""
    lo = min(a.min(), b.min())
    hi = max(a.max(), b.max())
    if hi - lo < 1e-10:
        return 0.0
    bins = np.linspace(lo, hi, n_bins + 1)
    ha, _ = np.histogram(a, bins=bins, density=True)
    hb, _ = np.histogram(b, bins=bins, density=True)
    dx = bins[1] - bins[0]
    cdf_a = np.cumsum(ha) * dx
    cdf_b = np.cumsum(hb) * dx
    return np.sum(np.abs(cdf_a - cdf_b)) * dx


def _autocorrelation(signal, max_lag):
    """Compute normalized autocorrelation up to max_lag."""
    x = signal - np.mean(signal)
    var = np.var(signal)
    if var < 1e-12:
        return np.zeros(max_lag)
    result = np.correlate(x, x, mode="full")
    result = result[len(x) - 1:]  # positive lags only
    result = result[:max_lag] / (var * len(x))
    return result


def _print_table(name, mogen_stats, ring_stats, wasserstein):
    """Print side-by-side comparison table."""
    print(f"\n{'=' * 64}")
    print(f"  {name}")
    print(f"{'=' * 64}")
    print(f"  {'metric':<8s}  {'mogen':>12s}  {'ring':>12s}  {'ratio':>8s}")
    print(f"  {'-' * 8}  {'-' * 12}  {'-' * 12}  {'-' * 8}")
    for key in ("mean", "std", "p5", "p25", "p50", "p75", "p95"):
        m = mogen_stats[key]
        r = ring_stats[key]
        ratio = m / r if abs(r) > 1e-10 else float("inf")
        print(f"  {key:<8s}  {m:12.4f}  {r:12.4f}  {ratio:8.3f}")
    print(f"  {'W-dist':<8s}  {wasserstein:12.4f}")


def _generate_mogen_trajectories(n, duration, dt, seed, params):
    """Generate n quaternion trajectories using mogen."""
    all_quats = []
    for i in range(n):
        rng = np.random.default_rng(seed + i)
        q = _generate_quaternion_trajectory(
            rng, duration, dt,
            ang_vel_min=params["ang_vel_min"],
            ang_vel_max=params["ang_vel_max"],
            t_min=params["t_min"],
            t_max=params["t_max"],
            delta_ang_min=params["delta_ang_min"],
            delta_ang_max=params["delta_ang_max"],
            standstill_prob=params["standstill_prob"],
            randomized_interpolation=params["randomized_interpolation"],
            cdf_bins_min=params["cdf_bins_min"],
            cdf_bins_max=params["cdf_bins_max"],
        )
        all_quats.append(q)
    return np.stack(all_quats)  # (n, T, 4)


def _generate_ring_trajectories(n, duration, dt, seed, params, ring_dir):
    """Generate n quaternion trajectories using ring via subprocess."""
    helper = Path(__file__).parent / "_ring_traj_helper.py"
    ring_dir = Path(ring_dir).expanduser()

    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = Path(tmpdir) / "input.npz"
        output_path = Path(tmpdir) / "output.npz"

        np.savez(
            input_path,
            n=n, duration=duration, dt=dt, seed=seed,
            dang_min=params["ang_vel_min"],
            dang_max=params["ang_vel_max"],
            t_min=params["t_min"],
            t_max=params["t_max"],
            delta_ang_min=params["delta_ang_min"],
            delta_ang_max=params["delta_ang_max"],
            standstill_prob=params["standstill_prob"],
            randomized_interpolation=params["randomized_interpolation"],
            cdf_bins_min=params["cdf_bins_min"],
            cdf_bins_max=params["cdf_bins_max"] if params["cdf_bins_max"] is not None else -1,
        )

        result = subprocess.run(
            ["uv", "run", "python", str(helper), str(input_path), str(output_path)],
            cwd=str(ring_dir),
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print("=== ring traj helper stderr ===")
            print(result.stderr)
            raise RuntimeError(f"Ring traj helper failed (exit {result.returncode})")
        if result.stdout.strip():
            print(f"  [ring] {result.stdout.strip()}")

        data = np.load(output_path)
        return data["quats"]  # (n, T, 4)


def _compute_all_stats(quats, dt):
    """Compute all trajectory statistics from (n, T, 4) quaternion array.

    Returns dict of {stat_name: (summary_dict, flat_values)}.
    """
    n, T, _ = quats.shape
    results = {}

    # Angular velocity
    all_ang_vel = []
    for i in range(n):
        av = _angular_velocity(quats[i], dt)
        all_ang_vel.append(av)
    ang_vel = np.concatenate(all_ang_vel)
    results["angular_velocity"] = (_stats_dict(ang_vel), ang_vel)

    # Angular acceleration
    all_ang_acc = []
    for i in range(n):
        av = _angular_velocity(quats[i], dt)
        aa = np.diff(av) / dt
        all_ang_acc.append(aa)
    ang_acc = np.concatenate(all_ang_acc)
    results["angular_acceleration"] = (_stats_dict(ang_acc), ang_acc)

    # Angular jerk
    all_jerk = []
    for i in range(n):
        av = _angular_velocity(quats[i], dt)
        jerk = np.diff(av, n=2) / (dt ** 2)
        all_jerk.append(jerk)
    jerk = np.concatenate(all_jerk)
    results["angular_jerk"] = (_stats_dict(jerk), jerk)

    # Quaternion w component (relates to rotation angle)
    w_vals = quats[:, :, 0].flatten()
    results["quaternion_w"] = (_stats_dict(w_vals), w_vals)

    # Standstill fraction (angular velocity < 0.01 rad/s)
    standstill_frac = np.mean(ang_vel < 0.01)
    results["standstill_fraction"] = standstill_frac

    # Autocorrelation of angular velocity (average across trajectories)
    max_lag = min(500, T - 2)
    autocorrs = []
    for i in range(n):
        av = _angular_velocity(quats[i], dt)
        if len(av) > max_lag:
            autocorrs.append(_autocorrelation(av, max_lag))
    if autocorrs:
        mean_autocorr = np.mean(autocorrs, axis=0)
        # Decorrelation time: first lag where autocorr drops below 1/e
        below = np.where(mean_autocorr < 1.0 / np.e)[0]
        decorr_lag = int(below[0]) if len(below) > 0 else max_lag
        decorr_time = decorr_lag * dt
    else:
        mean_autocorr = np.array([])
        decorr_time = float("nan")
    results["autocorrelation"] = (mean_autocorr, decorr_time)

    # Unit norm check
    norms = np.linalg.norm(quats, axis=-1).flatten()
    results["norm_check"] = (np.mean(norms), np.std(norms), np.max(np.abs(norms - 1.0)))

    return results


def main(
    n: int = 100,
    duration: float = 10.0,
    dt: float = 0.01,
    seed: int = 42,
    ring_dir: str = "~/Development/ring",
    ang_vel_min: float = 0.1,
    ang_vel_max: float = 3.0,
    t_min: float = 0.05,
    t_max: float = 0.30,
    delta_ang_min: float = 0.0,
    delta_ang_max: float = 6.283185307179586,
    standstill_prob: float = 0.0,
    randomized_interpolation: bool = False,
    cdf_bins_min: int = 5,
    cdf_bins_max: int | None = None,
    save_plots: str = "",
):
    """Compare quaternion trajectory statistics between mogen and ring.

    Args:
        n: Number of trajectories to generate from each system.
        duration: Duration per trajectory in seconds.
        dt: Timestep in seconds.
        seed: Random seed.
        ring_dir: Path to ring project directory.
        ang_vel_min: Min angular velocity (rad/s). In mogen this constrains
            geodesic velocity; in ring it constrains per-Euler-axis velocity.
        ang_vel_max: Max angular velocity (rad/s).
        t_min: Min keyframe interval (seconds).
        t_max: Max keyframe interval (seconds).
        delta_ang_min: Min angle change per keyframe (radians).
        delta_ang_max: Max angle change per keyframe (radians).
        standstill_prob: Probability of standstill at each keyframe.
        randomized_interpolation: Use CDF-based randomized interpolation.
        cdf_bins_min: Min CDF bins.
        cdf_bins_max: Max CDF bins (None = same as min).
        save_plots: Path to save comparison plots (empty = no plots).
    """
    params = dict(
        ang_vel_min=ang_vel_min, ang_vel_max=ang_vel_max,
        t_min=t_min, t_max=t_max,
        delta_ang_min=delta_ang_min, delta_ang_max=delta_ang_max,
        standstill_prob=standstill_prob,
        randomized_interpolation=randomized_interpolation,
        cdf_bins_min=cdf_bins_min, cdf_bins_max=cdf_bins_max,
    )

    T_steps = round(duration / dt)
    print(f"Comparing {n} trajectories ({duration}s @ dt={dt}, {T_steps} steps)")
    print(f"Parameters: ang_vel=[{ang_vel_min}, {ang_vel_max}] rad/s, "
          f"keyframe_interval=[{t_min}, {t_max}] s")
    print(f"Note: mogen BallMotion defaults differ: ang_vel=[0.2, 2.0], "
          f"keyframe_interval=[0.3, 1.5]")
    print(f"Note: ang_vel constrains geodesic velocity in mogen, "
          f"per-Euler-axis velocity in ring")
    print()

    # Generate trajectories
    print("Generating mogen trajectories...")
    mogen_quats = _generate_mogen_trajectories(n, duration, dt, seed, params)

    print("Generating ring trajectories...")
    ring_quats = _generate_ring_trajectories(n, duration, dt, seed, params, ring_dir)

    # Truncate to same length (may differ by 1 due to rounding)
    min_T = min(mogen_quats.shape[1], ring_quats.shape[1])
    mogen_quats = mogen_quats[:, :min_T]
    ring_quats = ring_quats[:, :min_T]
    print(f"Shape: mogen={mogen_quats.shape}, ring={ring_quats.shape}")

    # Compute statistics
    print("\nComputing statistics...")
    mogen_stats = _compute_all_stats(mogen_quats, dt)
    ring_stats = _compute_all_stats(ring_quats, dt)

    # Unit norm check
    m_norm = mogen_stats["norm_check"]
    r_norm = ring_stats["norm_check"]
    print(f"\nUnit norm check:")
    print(f"  mogen: mean={m_norm[0]:.8f}  std={m_norm[1]:.2e}  max_err={m_norm[2]:.2e}")
    print(f"  ring:  mean={r_norm[0]:.8f}  std={r_norm[1]:.2e}  max_err={r_norm[2]:.2e}")

    # Print comparison tables
    for stat_name in ("angular_velocity", "angular_acceleration", "angular_jerk",
                      "quaternion_w"):
        m_summary, m_vals = mogen_stats[stat_name]
        r_summary, r_vals = ring_stats[stat_name]
        wd = _wasserstein_1d(m_vals, r_vals)
        _print_table(stat_name.replace("_", " "), m_summary, r_summary, wd)

    # Standstill fraction
    print(f"\n{'=' * 64}")
    print(f"  standstill fraction (ang_vel < 0.01 rad/s)")
    print(f"{'=' * 64}")
    print(f"  mogen: {mogen_stats['standstill_fraction']:.4f}")
    print(f"  ring:  {ring_stats['standstill_fraction']:.4f}")

    # Autocorrelation / decorrelation time
    m_autocorr, m_decorr = mogen_stats["autocorrelation"]
    r_autocorr, r_decorr = ring_stats["autocorrelation"]
    print(f"\n{'=' * 64}")
    print(f"  autocorrelation decorrelation time")
    print(f"{'=' * 64}")
    print(f"  mogen: {m_decorr:.4f} s")
    print(f"  ring:  {r_decorr:.4f} s")

    # Summary
    print(f"\n{'=' * 64}")
    print(f"  SUMMARY")
    print(f"{'=' * 64}")
    summary_items = []
    for stat_name in ("angular_velocity", "angular_acceleration", "angular_jerk",
                      "quaternion_w"):
        m_summary, m_vals = mogen_stats[stat_name]
        r_summary, r_vals = ring_stats[stat_name]
        wd = _wasserstein_1d(m_vals, r_vals)
        mean_ratio = m_summary["mean"] / r_summary["mean"] if abs(r_summary["mean"]) > 1e-10 else float("inf")
        std_ratio = m_summary["std"] / r_summary["std"] if abs(r_summary["std"]) > 1e-10 else float("inf")
        label = stat_name.replace("_", " ")
        status = "CLOSE" if 0.5 < std_ratio < 2.0 else "DIFFER"
        summary_items.append((label, status, mean_ratio, std_ratio, wd))
        print(f"  {status:6s}  {label:<24s}  mean_ratio={mean_ratio:.3f}  "
              f"std_ratio={std_ratio:.3f}  W-dist={wd:.4f}")

    # Plots
    if save_plots:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print("\nmatplotlib not installed. Install with: uv sync --extra plot")
            return
        _save_plots(
            save_plots, mogen_stats, ring_stats, mogen_quats, ring_quats, dt,
        )
        print(f"\nPlots saved to {save_plots}")


def _save_plots(path, mogen_stats, ring_stats, mogen_quats, ring_quats, dt):
    """Save 6-panel comparison figure."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Quaternion Trajectory Comparison: mogen vs ring", fontsize=14)
    hist_kw = dict(bins=100, alpha=0.6, density=True)

    # 1. Angular velocity histogram
    ax = axes[0, 0]
    _, m_av = mogen_stats["angular_velocity"]
    _, r_av = ring_stats["angular_velocity"]
    ax.hist(m_av, label="mogen", color="C0", **hist_kw)
    ax.hist(r_av, label="ring", color="C1", **hist_kw)
    ax.set_xlabel("Angular velocity (rad/s)")
    ax.set_title("Angular velocity")
    ax.legend()

    # 2. Angular acceleration histogram
    ax = axes[0, 1]
    _, m_aa = mogen_stats["angular_acceleration"]
    _, r_aa = ring_stats["angular_acceleration"]
    # Clip to +-99th percentile for visibility
    clip = max(np.percentile(np.abs(m_aa), 99), np.percentile(np.abs(r_aa), 99))
    ax.hist(np.clip(m_aa, -clip, clip), label="mogen", color="C0", **hist_kw)
    ax.hist(np.clip(r_aa, -clip, clip), label="ring", color="C1", **hist_kw)
    ax.set_xlabel("Angular acceleration (rad/s^2)")
    ax.set_title("Angular acceleration")
    ax.legend()

    # 3. Quaternion w histogram with Haar reference
    ax = axes[0, 2]
    _, m_w = mogen_stats["quaternion_w"]
    _, r_w = ring_stats["quaternion_w"]
    ax.hist(m_w, label="mogen", color="C0", **hist_kw)
    ax.hist(r_w, label="ring", color="C1", **hist_kw)
    # Haar measure: P(w) = 2/pi * sqrt(1 - w^2) for |w| <= 1
    w_grid = np.linspace(-1, 1, 200)
    haar_pdf = 2.0 / np.pi * np.sqrt(np.maximum(1.0 - w_grid ** 2, 0.0))
    ax.plot(w_grid, haar_pdf, "k--", linewidth=2, label="Haar measure")
    ax.set_xlabel("Quaternion w component")
    ax.set_title("Quaternion w marginal")
    ax.legend()

    # 4. Autocorrelation curves
    ax = axes[1, 0]
    m_ac, m_decorr = mogen_stats["autocorrelation"]
    r_ac, r_decorr = ring_stats["autocorrelation"]
    max_plot = min(len(m_ac), len(r_ac), 300)
    t_lags = np.arange(max_plot) * dt
    if max_plot > 0:
        ax.plot(t_lags, m_ac[:max_plot], label=f"mogen (decorr={m_decorr:.2f}s)", color="C0")
        ax.plot(t_lags, r_ac[:max_plot], label=f"ring (decorr={r_decorr:.2f}s)", color="C1")
        ax.axhline(1.0 / np.e, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("Lag (s)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("Angular velocity autocorrelation")
    ax.legend()

    # 5. Angular jerk histogram
    ax = axes[1, 1]
    _, m_jerk = mogen_stats["angular_jerk"]
    _, r_jerk = ring_stats["angular_jerk"]
    clip = max(np.percentile(np.abs(m_jerk), 99), np.percentile(np.abs(r_jerk), 99))
    ax.hist(np.clip(m_jerk, -clip, clip), label="mogen", color="C0", **hist_kw)
    ax.hist(np.clip(r_jerk, -clip, clip), label="ring", color="C1", **hist_kw)
    ax.set_xlabel("Angular jerk (rad/s^3)")
    ax.set_title("Angular jerk")
    ax.legend()

    # 6. Example trajectory: quaternion components over time
    ax = axes[1, 2]
    t = np.arange(mogen_quats.shape[1]) * dt
    labels = ["w", "x", "y", "z"]
    for j, label in enumerate(labels):
        ax.plot(t, mogen_quats[0, :, j], color=f"C{j}", linewidth=1,
                label=f"mogen {label}")
        ax.plot(t, ring_quats[0, :, j], color=f"C{j}", linewidth=1,
                linestyle="--", label=f"ring {label}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Quaternion component")
    ax.set_title("Example trajectory (first)")
    ax.legend(fontsize=7, ncol=2)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fire.Fire(main)
