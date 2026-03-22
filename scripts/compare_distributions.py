"""Compare distributions of generated data between ring and rcmg_mujoco.

Usage:
  python scripts/compare_distributions.py <ring_dir> <mujoco_dir> [--n_max 256]

Both directories should contain seq0.pkl, seq1.pkl, ... files.
Each pickle contains (X, y) where:
  X["dt"], X["imuN"]["acc"/"gyr"], X["segN"]["dof"/"joint_params"/"parent_changed"]
  y["segN"] = (T, 4) quaternions
"""

import pickle
import sys
from pathlib import Path

import fire
import numpy as np


def _load_sequences(directory, n_max=None):
    """Load (X, y) pickle files from a directory."""
    d = Path(directory)
    files = sorted(d.glob("seq*.pkl"), key=lambda p: int(p.stem[3:]))
    if n_max:
        files = files[:n_max]
    sequences = []
    for f in files:
        with open(f, "rb") as fh:
            sequences.append(pickle.load(fh))
    return sequences


def _collect_imu(sequences, imu_name):
    """Concatenate IMU data across all sequences for a given IMU."""
    acc_list, gyr_list = [], []
    for X, _y in sequences:
        if imu_name in X:
            acc_list.append(X[imu_name]["acc"])
            gyr_list.append(X[imu_name]["gyr"])
    if not acc_list:
        return None, None
    return np.concatenate(acc_list, axis=0), np.concatenate(gyr_list, axis=0)


def _collect_quats(sequences, seg_name):
    """Concatenate quaternion targets for a given segment."""
    q_list = []
    for _X, y in sequences:
        if seg_name in y:
            q_list.append(y[seg_name])
    if not q_list:
        return None
    return np.concatenate(q_list, axis=0)


def _stats(arr, label):
    """Print summary statistics for an array."""
    print(f"  {label}: mean={arr.mean():.4f}  std={arr.std():.4f}  "
          f"min={arr.min():.4f}  max={arr.max():.4f}  "
          f"p5={np.percentile(arr, 5):.4f}  p95={np.percentile(arr, 95):.4f}")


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


def _compare_arrays(name, ring_arr, mujoco_arr, components):
    """Compare distributions of corresponding array columns."""
    print(f"\n{'=' * 60}")
    print(f"  {name}")
    print(f"{'=' * 60}")
    print(f"  ring: {len(ring_arr)} samples,  mujoco: {len(mujoco_arr)} samples")

    results = []
    for i, comp in enumerate(components):
        r = ring_arr[:, i]
        m = mujoco_arr[:, i]
        print(f"\n  --- {comp} ---")
        _stats(r, "ring  ")
        _stats(m, "mujoco")

        # Relative difference in mean and std
        mean_diff = abs(r.mean() - m.mean()) / (abs(r.mean()) + 1e-8)
        std_diff = abs(r.std() - m.std()) / (r.std() + 1e-8)
        wd = _wasserstein_1d(r, m)
        print(f"  mean_rel_diff={mean_diff:.4f}  std_rel_diff={std_diff:.4f}  wasserstein={wd:.4f}")
        results.append((comp, mean_diff, std_diff, wd))

    return results


def main(ring_dir: str, mujoco_dir: str, n_max: int = None):
    """Compare distributions of ring vs rcmg_mujoco generated data."""
    print(f"Loading ring data from {ring_dir}...")
    ring_seqs = _load_sequences(ring_dir, n_max)
    print(f"Loading mujoco data from {mujoco_dir}...")
    muj_seqs = _load_sequences(mujoco_dir, n_max)
    print(f"Loaded {len(ring_seqs)} ring sequences, {len(muj_seqs)} mujoco sequences")

    # dt distribution
    ring_dts = [X["dt"] for X, _ in ring_seqs]
    muj_dts = [X["dt"] for X, _ in muj_seqs]
    print(f"\ndt values - ring: {sorted(set(float(d) for d in ring_dts))}")
    print(f"dt values - mujoco: {sorted(set(float(d) for d in muj_dts))}")

    all_results = []

    # IMU comparison
    imus = ["imu2", "imu3", "imu4", "imu5"]
    for imu in imus:
        r_acc, r_gyr = _collect_imu(ring_seqs, imu)
        m_acc, m_gyr = _collect_imu(muj_seqs, imu)
        if r_acc is not None and m_acc is not None:
            res = _compare_arrays(f"{imu} accelerometer", r_acc, m_acc, ["ax", "ay", "az"])
            all_results.extend(res)
            res = _compare_arrays(f"{imu} gyroscope", r_gyr, m_gyr, ["gx", "gy", "gz"])
            all_results.extend(res)

    # Quaternion comparison
    segs = ["seg2", "seg3", "seg4", "seg5"]
    for seg in segs:
        r_q = _collect_quats(ring_seqs, seg)
        m_q = _collect_quats(muj_seqs, seg)
        if r_q is not None and m_q is not None:
            res = _compare_arrays(f"{seg} quaternion", r_q, m_q, ["w", "x", "y", "z"])
            all_results.extend(res)

    # Summary
    print(f"\n{'=' * 60}")
    print("  SUMMARY")
    print(f"{'=' * 60}")
    n_pass = 0
    n_total = len(all_results)
    for comp, md, sd, wd in all_results:
        status = "PASS" if sd < 0.30 else "WARN"
        if status == "PASS":
            n_pass += 1
        print(f"  {status}  {comp:12s}  std_rel_diff={sd:.3f}  wasserstein={wd:.4f}")

    print(f"\n  {n_pass}/{n_total} components within 30% std tolerance")


if __name__ == "__main__":
    fire.Fire(main)
