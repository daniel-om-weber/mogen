"""Compare distributions of generated data between ring and mogen.

Usage:
  python scripts/compare_distributions.py <ring_dir> <mujoco_dir> [--n_max 256]

Handles format differences:
  ring:   X["seg2_4Seg"]["acc"/"gyr"], y["seg2_4Seg"]
  mujoco: X["imu2"]["acc"/"gyr"],     y["seg2"]
"""

import pickle
from pathlib import Path

import fire
import numpy as np

# Mapping between ring segment names and mujoco names
_SEG_MAP = {
    "seg2_4Seg": "seg2",
    "seg3_4Seg": "seg3",
    "seg4_4Seg": "seg4",
    "seg5_4Seg": "seg5",
}
_SEG_TO_IMU = {"seg2": "imu2", "seg3": "imu3", "seg4": "imu4", "seg5": "imu5"}


def _load_sequences(directory, n_max=None):
    """Load (X, y) sequences from a directory (HDF5 or pickle)."""
    d = Path(directory)
    files = sorted(
        list(d.glob("seq*.h5")) + list(d.glob("seq*.pkl")) + list(d.glob("seq*.pickle")),
        key=lambda p: int(p.stem.replace("seq", "")),
    )
    if n_max:
        files = files[:n_max]
    sequences = []
    for f in files:
        if f.suffix == ".h5":
            from mogen import load_sample_h5
            dt, seg_data = load_sample_h5(f)
            X = {"dt": dt}
            y = {}
            for seg, data in seg_data.items():
                imu = seg.replace("seg", "imu")
                X[imu] = {"acc": data.acc, "gyr": data.gyr}
                y[seg] = data.q
            sequences.append((X, y))
        else:
            with open(f, "rb") as fh:
                sequences.append(pickle.load(fh))
    return sequences


def _detect_format(sequences):
    """Detect whether data uses ring naming (seg2_4Seg) or mujoco (imu2/seg2)."""
    X, y = sequences[0]
    if "seg2_4Seg" in X or "seg2_4Seg" in y:
        return "ring"
    return "mujoco"


def _collect_imu(sequences, seg_short, fmt):
    """Collect IMU acc/gyr for a segment across all sequences."""
    acc_list, gyr_list = [], []
    for X, _y in sequences:
        if fmt == "ring":
            ring_key = next((k for k, v in _SEG_MAP.items() if v == seg_short), None)
            if ring_key and ring_key in X and "acc" in X[ring_key]:
                acc_list.append(np.asarray(X[ring_key]["acc"]))
                gyr_list.append(np.asarray(X[ring_key]["gyr"]))
        else:
            imu_key = _SEG_TO_IMU[seg_short]
            if imu_key in X:
                acc_list.append(np.asarray(X[imu_key]["acc"]))
                gyr_list.append(np.asarray(X[imu_key]["gyr"]))
    if not acc_list:
        return None, None
    return np.concatenate(acc_list, axis=0), np.concatenate(gyr_list, axis=0)


def _collect_quats(sequences, seg_short, fmt):
    """Collect quaternion targets for a segment across all sequences."""
    q_list = []
    for _X, y in sequences:
        if fmt == "ring":
            ring_key = next((k for k, v in _SEG_MAP.items() if v == seg_short), None)
            if ring_key and ring_key in y:
                q_list.append(np.asarray(y[ring_key]))
        else:
            if seg_short in y:
                q_list.append(np.asarray(y[seg_short]))
    if not q_list:
        return None
    return np.concatenate(q_list, axis=0)


def _stats(arr, label):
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


def _compare_arrays(name, arr_a, arr_b, components):
    print(f"\n{'=' * 60}")
    print(f"  {name}")
    print(f"{'=' * 60}")
    print(f"  ring: {len(arr_a)} samples,  mujoco: {len(arr_b)} samples")

    results = []
    for i, comp in enumerate(components):
        a = arr_a[:, i]
        b = arr_b[:, i]
        print(f"\n  --- {comp} ---")
        _stats(a, "ring  ")
        _stats(b, "mujoco")

        mean_diff = abs(a.mean() - b.mean()) / (abs(a.mean()) + 1e-8)
        std_diff = abs(a.std() - b.std()) / (a.std() + 1e-8)
        wd = _wasserstein_1d(a, b)
        print(f"  mean_rel_diff={mean_diff:.4f}  std_rel_diff={std_diff:.4f}  wasserstein={wd:.4f}")
        results.append((comp, mean_diff, std_diff, wd))

    return results


def main(ring_dir: str, mujoco_dir: str, n_max: int = None):
    """Compare distributions of ring vs mogen generated data."""
    print(f"Loading ring data from {ring_dir}...")
    ring_seqs = _load_sequences(ring_dir, n_max)
    print(f"Loading mujoco data from {mujoco_dir}...")
    muj_seqs = _load_sequences(mujoco_dir, n_max)
    print(f"Loaded {len(ring_seqs)} ring sequences, {len(muj_seqs)} mujoco sequences")

    ring_fmt = _detect_format(ring_seqs)
    muj_fmt = _detect_format(muj_seqs)
    print(f"Detected formats: ring={ring_fmt}, mujoco={muj_fmt}")

    # dt distribution
    ring_dts = sorted(set(float(X["dt"]) for X, _ in ring_seqs))
    muj_dts = sorted(set(float(X["dt"]) for X, _ in muj_seqs))
    print(f"\ndt values - ring:   {[f'{d:.6f}' for d in ring_dts]}")
    print(f"dt values - mujoco: {[f'{d:.6f}' for d in muj_dts]}")

    all_results = []
    segs = ["seg2", "seg3", "seg4", "seg5"]

    # IMU comparison
    for seg in segs:
        r_acc, r_gyr = _collect_imu(ring_seqs, seg, ring_fmt)
        m_acc, m_gyr = _collect_imu(muj_seqs, seg, muj_fmt)
        if r_acc is not None and m_acc is not None:
            res = _compare_arrays(f"{seg} accelerometer", r_acc, m_acc, ["ax", "ay", "az"])
            all_results.extend(res)
            res = _compare_arrays(f"{seg} gyroscope", r_gyr, m_gyr, ["gx", "gy", "gz"])
            all_results.extend(res)
        else:
            print(f"\n  SKIP {seg} IMU: ring={'found' if r_acc is not None else 'missing'}, "
                  f"mujoco={'found' if m_acc is not None else 'missing'}")

    # Quaternion comparison
    for seg in segs:
        r_q = _collect_quats(ring_seqs, seg, ring_fmt)
        m_q = _collect_quats(muj_seqs, seg, muj_fmt)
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
