"""Compare motion distribution statistics across datasets.

Usage:
    python scripts/compare/compare_distributions.py \\
        --datasets "V2=/tmp/mogen_v2,dfjimu=/path/to/dfjimu/data,diodem,opensim=/path/to/data"

Each dataset spec is one of:
    label=/path       HDF5 directory with seq{i}.h5 files (mogen/ring format)
    dfjimu=/path      DFJIMU .mat files directory
    opensim=/path     OpenSim multi_IMU_est_comparison data directory
    diodem            DIODEM dataset (downloaded automatically via diodem package)
"""

import os

import fire
import h5py
import numpy as np
from scipy.signal import resample, welch


# ── Data loaders ─────────────────────────────────────────────────────────────

def _load_mujoco(path, n=64):
    """Load acc/gyr arrays from HDF5 sequence files."""
    segments = []
    for i in range(n):
        fpath = os.path.join(path, f"seq{i}.h5")
        if not os.path.exists(fpath):
            break
        with h5py.File(fpath, "r") as f:
            dt = float(f.attrs["dt"])
            for seg in ["seg2", "seg3", "seg4", "seg5"]:
                key_acc = f"{seg}_acc"
                key_gyr = f"{seg}_gyr"
                if key_acc in f and key_gyr in f:
                    acc = np.array(f[key_acc])
                    gyr = np.array(f[key_gyr])
                    segments.append((acc, gyr, 1.0 / dt))
    return segments


def _resample_to_100(arr, src_hz):
    if abs(src_hz - 100) < 0.5:
        return arr
    n_new = int(arr.shape[0] * 100 / src_hz)
    return resample(arr, n_new, axis=0)


def _load_dfjimu(data_dir):
    """Load DFJIMU .mat files (50 Hz -> 100 Hz)."""
    import scipy.io as sio

    files = [
        "data_1D_01", "data_1D_02", "data_1D_03", "data_1D_04", "data_1D_05",
        "data_2D_01", "data_2D_02", "data_2D_03", "data_2D_05", "data_2D_07",
        "data_3D_01", "data_3D_02", "data_3D_03", "data_3D_04", "data_3D_05",
    ]
    segments = []
    for fname in files:
        path = os.path.join(data_dir, f"{fname}.mat")
        if not os.path.exists(path):
            continue
        mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
        sensor = mat["data"].sensorData
        for acc_off, gyr_off in [(0, 3), (6, 9)]:
            acc = _resample_to_100(sensor[:, acc_off:acc_off + 3], 50)
            gyr = _resample_to_100(sensor[:, gyr_off:gyr_off + 3], 50)
            segments.append((acc, gyr, 100.0))
    return segments


def _load_diodem():
    """Load DIODEM data via the diodem package (resampled to 100 Hz)."""
    from diodem import load_data, load_all_valid_motions_in_trial

    segments = []
    for exp_id in range(1, 12):
        try:
            motions = load_all_valid_motions_in_trial(exp_id, backend="dataverse")
        except Exception:
            continue
        for motion in motions[:3]:
            try:
                data = load_data(exp_id, motion_start=motion, motion_stop=motion,
                                 resample_to_hz=100.0, backend="dataverse")
            except Exception:
                continue
            for seg_name in data:
                seg = data[seg_name]
                if "imu_rigid" in seg and "acc" in seg["imu_rigid"]:
                    acc = seg["imu_rigid"]["acc"]
                    gyr = seg["imu_rigid"]["gyr"]
                    if acc is not None and gyr is not None and len(acc) > 100:
                        segments.append((acc, gyr, 100.0))
    return segments


def _load_opensim(data_dir):
    """Load OpenSim Xsens IMU .txt files (100 Hz)."""
    import glob
    import pandas as pd

    segments = []
    for subj_dir in sorted(glob.glob(os.path.join(data_dir, "Subject*"))):
        for task in ["walking", "complexTasks"]:
            imu_dir = os.path.join(subj_dir, task, "IMU", "xsens", "LowerExtremity")
            txt_files = sorted(glob.glob(os.path.join(imu_dir, "MT_*.txt")))
            for txt_path in txt_files:
                try:
                    df = pd.read_csv(txt_path, sep="\t", skiprows=5)
                    acc = df[["Acc_X", "Acc_Y", "Acc_Z"]].values.astype(np.float64)
                    gyr = df[["Gyr_X", "Gyr_Y", "Gyr_Z"]].values.astype(np.float64)
                except Exception:
                    continue
                if len(acc) < 200:
                    continue
                segments.append((acc, gyr, 100.0))
    return segments


# ── Metrics ──────────────────────────────────────────────────────────────────

REAL_DATASET_LABELS = frozenset()  # populated dynamically in main()


def compute_metrics(segments):
    """Compute motion distribution metrics from a list of (acc, gyr, hz) tuples."""
    STILL_THRESH = 0.05

    # Standstill fraction (the one metric that uses all data)
    still_fracs = [np.mean(np.linalg.norm(g, axis=-1) < STILL_THRESH) for _, g, _ in segments]

    # All other metrics: active sections only (||gyr|| >= threshold)
    gyr_active, acc_active = [], []
    for a, g, _ in segments:
        active = np.linalg.norm(g, axis=-1) >= STILL_THRESH
        if active.any():
            gyr_active.append(np.linalg.norm(g[active], axis=-1))
            acc_active.append(np.linalg.norm(a[active], axis=-1))
    gyr_norms = np.concatenate(gyr_active)
    acc_norms = np.concatenate(acc_active)

    jerks = []
    ang_accs = []
    for a, g, hz in segments:
        dt = 1.0 / hz
        gyr_norm = np.linalg.norm(g, axis=-1)
        jerk_mag = np.linalg.norm(np.diff(a, axis=0) / dt, axis=-1)
        ang_acc_mag = np.linalg.norm(np.diff(g, axis=0) / dt, axis=-1)
        active = gyr_norm[1:] >= STILL_THRESH
        if active.any():
            jerks.append(np.median(jerk_mag[active]))
            ang_accs.append(ang_acc_mag[active])

    decorr = []
    for _, g, hz in segments[:50]:
        dt = 1.0 / hz
        gx = g[:, 0] - g[:, 0].mean()
        if np.std(gx) > 1e-6 and len(gx) > 500:
            acf = np.correlate(gx[:500], gx[:500], mode="full")
            acf = acf[499:] / max(acf[499], 1e-10)
            below = np.where(acf < 1 / np.e)[0]
            decorr.append(below[0] * dt if len(below) > 0 else 5.0)

    # PSD: only use active (non-standstill) segments
    psd_segments = []
    for _, g, _ in segments[:30]:
        gyr_norm = np.linalg.norm(g, axis=-1)
        active_mask = gyr_norm >= 0.05
        if active_mask.mean() > 0.5:  # at least half active
            psd_segments.append(g[active_mask, 0])
    psd_bands = {}
    gyr_x_concat = np.concatenate(psd_segments) if psd_segments else np.concatenate([g[:, 0] for _, g, _ in segments[:30]])
    hz = segments[0][2] if segments else 100.0
    freqs, psd = welch(gyr_x_concat, fs=hz, nperseg=min(512, len(gyr_x_concat) // 2))
    for f_lo, f_hi in [(0.1, 1), (1, 5), (5, 20)]:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        psd_bands[f"{f_lo:.1f}-{f_hi:.0f}"] = np.mean(psd[mask]) if mask.any() else 0.0

    ang_acc_all = np.concatenate(ang_accs) if ang_accs else np.array([0.0])

    return {
        "gyr_median": np.median(gyr_norms),
        "gyr_p5": np.percentile(gyr_norms, 5),
        "gyr_p95": np.percentile(gyr_norms, 95),
        "gyr_gt5": np.mean(gyr_norms > 5),
        "acc_median": np.median(acc_norms),
        "acc_p5": np.percentile(acc_norms, 5),
        "acc_p95": np.percentile(acc_norms, 95),
        "ang_acc_median": np.median(ang_acc_all),
        "ang_acc_p95": np.percentile(ang_acc_all, 95),
        "ang_acc_p99": np.percentile(ang_acc_all, 99),
        "standstill": np.mean(still_fracs),
        "jerk_median": np.median(jerks),
        "decorr_time": np.median(decorr) if decorr else 0.0,
        "psd_bands": psd_bands,
        "_gyr_norms": gyr_norms,
        "_acc_norms": acc_norms,
        "_jerk_per_seg": np.array(jerks),
        "_ang_acc": ang_acc_all,
        "_psd_freqs": freqs,
        "_psd_values": psd,
    }


def _coverage_and_distance(gen_metrics, real_metrics):
    """Compute coverage and Wasserstein distance between generated and real data."""
    from scipy.stats import wasserstein_distance as wd

    results = {}
    for name, key in [("gyr", "_gyr_norms"), ("acc", "_acc_norms"), ("jerk", "_jerk_per_seg"), ("ang_acc", "_ang_acc")]:
        gen = gen_metrics[key]
        real = real_metrics[key]

        gen_lo, gen_hi = np.percentile(gen, 1), np.percentile(gen, 99)
        real_lo, real_hi = np.percentile(real, 5), np.percentile(real, 95)
        covers = gen_lo <= real_lo and gen_hi >= real_hi

        rng = np.random.default_rng(0)
        n = 50000
        g = rng.choice(gen, size=min(n, len(gen)), replace=False)
        r = rng.choice(real, size=min(n, len(real)), replace=False)
        w = wd(g, r)

        results[name] = {"covers": covers, "wasserstein": w,
                         "gen_range": (gen_lo, gen_hi), "real_range": (real_lo, real_hi)}
    return results


# ── Main ─────────────────────────────────────────────────────────────────────

def _main_impl(datasets: str, n: int = 64):
    """Load datasets and compute metrics. Returns (all_metrics, labels, real_labels)."""
    all_metrics = {}
    real_labels = set()

    for spec in datasets.split(","):
        spec = spec.strip()
        if spec == "diodem":
            label, segments = "DIODEM", _load_diodem()
            real_labels.add(label)
        elif spec.startswith("dfjimu="):
            path = spec.split("=", 1)[1]
            label, segments = "DFJIMU", _load_dfjimu(path)
            real_labels.add(label)
        elif spec.startswith("opensim="):
            path = spec.split("=", 1)[1]
            label, segments = "OpenSim", _load_opensim(path)
            real_labels.add(label)
        elif "=" in spec:
            label, path = spec.split("=", 1)
            segments = _load_mujoco(path, n)
        else:
            print(f"Unknown dataset spec: {spec}")
            continue

        print(f"Loaded {label}: {len(segments)} segments")
        if not segments:
            print(f"  Skipping {label} (no data)")
            continue
        all_metrics[label] = compute_metrics(segments)

    if not all_metrics:
        print("No data loaded.")
        return

    # Print comparison table
    labels = list(all_metrics.keys())
    col_w = max(10, max(len(l) for l in labels) + 2)

    header = f"{'Metric':>25}"
    for l in labels:
        header += f"  {l:>{col_w}}"
    print()
    print(header)
    print("-" * len(header))

    rows = [
        ("Gyr median (rad/s)", "gyr_median", ".3f"),
        ("Gyr p5", "gyr_p5", ".3f"),
        ("Gyr p95", "gyr_p95", ".2f"),
        ("Gyr > 5 rad/s", "gyr_gt5", ".2%"),
        ("Acc median (m/s2)", "acc_median", ".2f"),
        ("Acc p5", "acc_p5", ".2f"),
        ("Acc p95", "acc_p95", ".1f"),
        ("Ang acc median (rad/s2)", "ang_acc_median", ".1f"),
        ("Ang acc p95", "ang_acc_p95", ".1f"),
        ("Ang acc p99", "ang_acc_p99", ".0f"),
        ("Standstill frac", "standstill", ".3f"),
        ("Jerk median (m/s3)", "jerk_median", ".1f"),
        ("Decorr time (s)", "decorr_time", ".3f"),
    ]
    for name, key, fmt in rows:
        line = f"{name:>25}"
        for l in labels:
            val = all_metrics[l][key]
            line += f"  {val:>{col_w}{fmt}}"
        print(line)

    print()
    print(f"{'Gyr PSD (power/Hz)':>25}")
    band_keys = list(next(iter(all_metrics.values()))["psd_bands"].keys())
    for bk in band_keys:
        line = f"{'  [' + bk + ' Hz]':>25}"
        for l in labels:
            val = all_metrics[l]["psd_bands"][bk]
            line += f"  {val:>{col_w}.4f}"
        print(line)

    # Coverage & Wasserstein
    gen_labels = [l for l in labels if l not in real_labels]

    if gen_labels and real_labels:
        print()
        print("=== Coverage & Wasserstein Distance ===")
        print("Coverage: generated [p1,p99] contains real [p5,p95]")
        print()
        for gen_l in gen_labels:
            for real_l in labels:
                if real_l not in real_labels:
                    continue
                cd = _coverage_and_distance(all_metrics[gen_l], all_metrics[real_l])
                print(f"  {gen_l} vs {real_l}:")
                for name in ["gyr", "acc", "jerk", "ang_acc"]:
                    d = cd[name]
                    cov = "YES" if d["covers"] else "NO "
                    print(f"    {name}: coverage={cov}  "
                          f"wasserstein={d['wasserstein']:.3f}  "
                          f"gen=[{d['gen_range'][0]:.2f},{d['gen_range'][1]:.2f}]  "
                          f"real=[{d['real_range'][0]:.2f},{d['real_range'][1]:.2f}]")

    return all_metrics, labels, real_labels


def _plot_distributions(all_metrics, labels, real_labels, path="distributions.pdf"):
    """Plot distribution comparisons as a multi-panel PDF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    COLORS = {
        0: "#2196F3", 1: "#F44336", 2: "#4CAF50", 3: "#FF9800",
        4: "#9C27B0", 5: "#795548", 6: "#607D8B", 7: "#E91E63",
    }

    def color_for(i, label):
        return COLORS.get(i, f"C{i}")

    def style_for(label):
        if label in real_labels:
            return {"linewidth": 2, "linestyle": "--"}
        return {"linewidth": 2.5}

    with PdfPages(path) as pdf:
        # 1. Gyr magnitude
        fig, ax = plt.subplots(figsize=(8, 4))
        bins = np.linspace(0, 10, 250)
        for i, l in enumerate(labels):
            data = all_metrics[l]["_gyr_norms"]
            hist, edges = np.histogram(data, bins=bins, density=True)
            centers = 0.5 * (edges[:-1] + edges[1:])
            ax.plot(centers, hist, label=l, color=color_for(i, l), **style_for(l))
        ax.set_xlabel("||gyr|| (rad/s)")
        ax.set_ylabel("Density")
        ax.set_title("Gyroscope Magnitude (active only)")
        ax.legend()
        ax.set_xlim(0, 10)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # 2. Acc magnitude
        fig, ax = plt.subplots(figsize=(8, 4))
        bins = np.linspace(0, 50, 250)
        for i, l in enumerate(labels):
            data = all_metrics[l]["_acc_norms"]
            hist, edges = np.histogram(data, bins=bins, density=True)
            centers = 0.5 * (edges[:-1] + edges[1:])
            ax.plot(centers, hist, label=l, color=color_for(i, l), **style_for(l))
        ax.set_xlabel("||acc|| (m/s²)")
        ax.set_ylabel("Density")
        ax.set_title("Accelerometer Magnitude (active only)")
        ax.legend()
        ax.set_xlim(0, 50)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # 3. Jerk
        fig, ax = plt.subplots(figsize=(8, 4))
        bins = np.linspace(0, 200, 250)
        for i, l in enumerate(labels):
            data = all_metrics[l]["_jerk_per_seg"]
            hist, edges = np.histogram(data, bins=bins, density=True)
            centers = 0.5 * (edges[:-1] + edges[1:])
            ax.plot(centers, hist, label=l, color=color_for(i, l), **style_for(l))
        ax.set_xlabel("Jerk median per segment (m/s³)")
        ax.set_ylabel("Density")
        ax.set_title("Jerk Distribution (active only)")
        ax.legend()
        ax.set_xlim(0, 200)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # 4. Angular acceleration
        fig, ax = plt.subplots(figsize=(8, 4))
        bins = np.linspace(0, 300, 250)
        for i, l in enumerate(labels):
            data = all_metrics[l]["_ang_acc"]
            hist, edges = np.histogram(data, bins=bins, density=True)
            centers = 0.5 * (edges[:-1] + edges[1:])
            ax.plot(centers, hist, label=l, color=color_for(i, l), **style_for(l))
        ax.set_xlabel("Angular acceleration (rad/s²)")
        ax.set_ylabel("Density")
        ax.set_title("Angular Acceleration (active only)")
        ax.legend()
        ax.set_xlim(0, 300)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # 5. PSD
        fig, ax = plt.subplots(figsize=(8, 4))
        for i, l in enumerate(labels):
            freqs = all_metrics[l]["_psd_freqs"]
            psd = all_metrics[l]["_psd_values"]
            ax.semilogy(freqs, psd, label=l, color=color_for(i, l), **style_for(l))
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD (rad²/s²/Hz)")
        ax.set_title("Gyroscope Power Spectral Density (active only)")
        ax.legend()
        ax.set_xlim(0, 25)
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    print(f"Saved plots to {path}")


def main(datasets: str, n: int = 64, plot: str = None):
    """Compare motion distributions across datasets.

    Args:
        datasets: Comma-separated dataset specs. Formats:
            label=/path    HDF5 directory (mogen output)
            dfjimu=/path   DFJIMU .mat directory
            opensim=/path  OpenSim data directory
            diodem         DIODEM (auto-downloaded)
        n: Max sequences per HDF5 dataset.
        plot: If set, save distribution plots to this PDF path.
    """
    all_metrics, labels, real_labels = _main_impl(datasets, n)
    if plot and all_metrics:
        _plot_distributions(all_metrics, labels, real_labels, plot)


if __name__ == "__main__":
    fire.Fire(main)
