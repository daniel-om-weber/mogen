# Motion Generation: Design Decisions

## Problem

The original motion generation system used 16 hand-designed discrete presets (standard, expFast, expSlow, etc.) with cosine interpolation between keyframes. This produced smooth, symmetric velocity profiles that did not generalize to real-world datasets:

- **DFJIMU robotic manipulator**: 32 deg RMSE (vs 10 deg on MuJoCo validation)
- Synthetic IMU test ruled out sensor characteristics as the cause
- The gap was confirmed to be **motion dynamics** — the training data's motion patterns did not cover the real-world distribution

Signal analysis showed the old system was too fast, too jerky, had almost no standstill periods, and had uniformly cosine-shaped velocity profiles between keyframes.

## Solution Overview

Three changes to the trajectory generation system:

1. **Beta CDF interpolation** — replaces cosine interpolation with a parametric family covering all velocity profile types
2. **Continuous per-joint parameterization** — replaces 16 discrete presets with independent random sampling per joint
3. **Log-normal sampling with acceleration cap** — concentrates density where real-world data lives while maintaining wide tails for coverage

## 1. Beta CDF Interpolation

**File**: `src/mogen/trajectory.py`

The cosine warp `w(α) = 0.5 * (1 - cos(πα))` is replaced with the Beta CDF `w(α) = I_α(a, b)`, parameterized by two values `(a, b)`.

| (a, b) | Profile type | Velocity characteristic |
|--------|-------------|------------------------|
| (1, 1) | Linear | Constant velocity |
| (1.3, 1.3) | Near-trapezoidal | Flat velocity with short ramps |
| (2, 2) | Cosine-like | Symmetric S-curve (old behavior) |
| (5, 5) | Minimum-jerk | Very smooth, flat at endpoints |
| (0.3, 0.3) | Bang-bang | Fast at edges, slow in middle |
| (0.5, 3) | Fast start, slow stop | Asymmetric |
| (3, 0.5) | Slow start, fast stop | Asymmetric |

**Design decisions:**

- **No cosine after Beta**: The Beta CDF IS the easing function. The interpolation is `f = x1 + (x2 - x1) * w(α)` (linear blend with warped alpha). Applying cosine on top would double-ease.

- **Per-segment (a, b)**: Each inter-keyframe segment draws its own random (a, b) from log-uniform [0.1, 10.0] with 30% asymmetry probability. A single trajectory can mix trapezoidal, cosine, and bang-bang segments.

- **Beta(2, 2) ≈ cosine**: The CDF `3x² - 2x³` matches `0.5(1 - cos(πx))` with max error 0.01.

- **Pure numpy implementation**: CDF computed via midpoint-rule numerical integration with n=256 grid points. The `1e-30` guard in `log(x + 1e-30)` handles singularities when a < 1 or b < 1.

- **Vectorized**: All CDF tables precomputed into `(n_segments, 256)` array, then gathered indexing warps all timesteps in one pass.

## 2. Continuous Per-Joint Parameterization

**File**: `scripts/generate/train_step1_mujoco.py`

Each joint independently samples its own motion parameters. No shared presets. All tunable constants are defined at the top of the script with descriptions.

### Per-joint parameters (sampled in `_sample_joint_motion`)

| Constant | Value | Distribution | What it controls |
|----------|-------|-------------|-----------------|
| `HINGE_VEL_CENTER` | 1.5 rad/s | log-normal, σ=1.0 | Peak angular velocity. Mode at 0.55 rad/s, matching DIODEM/OpenSim |
| `HINGE_VEL_SIGMA` | 1.0 | — | Width of velocity distribution. ±3σ: [0.075, 30] rad/s |
| `HINGE_VEL_LO/HI` | [0.001, 4π] | — | Clip bounds for near-static and fast extremes |
| `KF_LO_MIN/MAX` | [0.02, 5.0] s | log-uniform | Min keyframe interval range |
| `KF_HI_MAX` | 15.0 s | log-uniform | Max keyframe interval upper bound |
| `ROM_CENTER` | 1.0 rad | log-normal, σ=0.7 | Range of motion halfsize (~57°) |
| `ROM_LO/HI` | [0.1, 2π] | — | Clip bounds |
| `STANDSTILL_PROB_MAX` | 0.5 | uniform | Max standstill probability per keyframe |
| `STANDSTILL_ZERO_PROB` | 0.15 | — | 15% of joints have zero standstill |
| `BETA_AB_RANGE` | [0.1, 10.0] | log-uniform | Beta CDF shape parameters per segment |
| `BETA_ASYMMETRY_PROB` | 0.3 | — | 30% chance of asymmetric (a ≠ b) profiles |

### Per-sequence parameters (sampled in `sample_motion_params`)

| Constant | Value | Distribution | What it controls |
|----------|-------|-------------|-----------------|
| `FREE_VEL_CENTER` | 0.75 rad/s | log-normal, σ=1.0 | Free joint angular velocity (typically slower than hinges) |
| `FREE_TAU_CENTER` | 0.3 s | log-normal, σ=0.8 | Free joint keyframe timescale |
| `LIN_VEL_CENTER` | 0.05 m/s | log-normal, σ=0.8 | Free joint translation velocity |

### Acceleration cap

```
ANG_ACC_MAX = 75.0  # rad/s²
v = min(v, ANG_ACC_MAX * kf_lo)
```

This prevents extreme acceleration from the combination of high velocity + short keyframe interval, without limiting either parameter individually. The cap value was determined by measuring real angular accelerations:

| Dataset | Ang acc median | p95 | p99 |
|---------|---------------|-----|-----|
| DFJIMU | 8.1 | 26.7 | 44 |
| DIODEM | 6.6 | 33.3 | 59 |
| OpenSim | 11.1 | 104 | 226 |

ANG_ACC_MAX=75 is above DFJIMU/DIODEM p99 and between OpenSim p95 and p99. The cap constrains the *reference trajectory*, not the realized physics — MuJoCo's PD controller, inertia coupling, and contact forces can produce angular accelerations above the reference cap.

**Why not limit kf_lo instead?** Raising the kf_lo lower bound would prevent fast-rhythm motions entirely. The cap is a diagonal constraint in (v, kf_lo) space — it allows any rhythm speed and any velocity, just not the extreme combination. No retries, no rejection, no skewing of either marginal distribution.

**Why not a very high cap?** At cap=150, the distribution is barely affected (only 1% clipped) but produces acc p95=36 and jerk p99=640, far above any real dataset. At cap=15, 40% of joints are clipped and the gyr distribution is severely distorted. Cap=75 clips ~5% while keeping acc and jerk within 2x of real data.

### Log-normal standstill duration

**File**: `src/mogen/motion.py` — `standstill_log_normal` field on all motion dataclasses.

**File**: `src/mogen/trajectory.py` — `_sample_standstill_duration()` helper.

```python
STANDSTILL_DUR_LO = 0.3       # minimum pause
STANDSTILL_DUR_HI = 30.0      # maximum pause (rare)
STANDSTILL_DUR_CENTER = 1.0    # most pauses ~1 second
STANDSTILL_DUR_SIGMA = 0.8
```

Most pauses are ~1s (brief hesitations). The log-normal tail allows rare extended holds up to 30s. When `standstill_log_normal` is `None`, the old uniform sampling is used (backward compatible).

## Design Decisions Explained

### Why log-normal instead of log-uniform for velocity?

Log-uniform gives equal probability per decade. The mode of a log-normal is `exp(log(center) - σ²)`. With σ=2.0 (tested earlier), the mode is at 0.027 rad/s — essentially zero — creating a sharp spike at the low end of the gyr distribution regardless of the center value. With σ=1.0, the mode is at 0.55 rad/s, matching the peak of real-world datasets (DIODEM 0.79, OpenSim 0.97).

The σ parameter controls the tradeoff between density match (low σ → tight peak) and coverage (high σ → wide tails). σ=1.0 gives ±3σ range of [0.075, 30] rad/s — sufficient coverage without distorting the shape.

### Why per-joint instead of per-sequence parameters?

The original system assigned one config to all hinge joints in a chain. This meant all joints moved at the same speed and rhythm — unrealistic for both human bodies (arms vs legs) and robotic manipulators (fast wrist vs slow shoulder). Per-joint sampling produces chains where each joint has its own motion character.

### Why independent free joint parameters?

An earlier version used `trunk_vel_r` and `trunk_tau_r` (ratios relative to hinge velocity). This was a leftover from the preset system's "gait-like" configs. Independent sampling covers the same patterns naturally — when `v_free` happens to be small, you get gait-like motion. But you also get "fast trunk + slow limbs" which the ratio approach could not produce.

### Why `delta_ang_min = 0` always?

An earlier version forced minimum angular steps per keyframe (`delta_frac * rom_half`). When `delta_frac` was high and `rom_half` was small, the keyframe generator couldn't find valid steps that satisfied both the minimum step constraint and the ROM bounds, falling back to degenerate oscillation at the ROM boundary. Setting `delta_ang_min = 0` removes this failure mode.

### Why always "sigmoid" for range_of_motion_method?

The original code switched between "sigmoid" and "uniform" based on an arbitrary threshold at `rom_half = π`. "sigmoid" works for all ROM sizes — it provides a gentle centering force that becomes negligible when ROM is large. No discontinuity in behavior.

### Why `kf_lo` and `kf_hi` sampled directly?

An earlier version derived them from a single `tau` via `kf_lo = tau * 0.5, kf_hi = tau * 2.0`. This always produced a fixed 4x band — all keyframe intervals within a trajectory had a consistent rhythm. Direct sampling allows both narrow bands (consistent rhythm when kf_hi ≈ kf_lo) and wide bands (mixed fast/slow phases when kf_hi >> kf_lo), without an intermediate variable.

### Why fixed standstill duration bounds instead of coupling to timescale?

An earlier version scaled standstill duration with the keyframe timescale (`still_dur = (0.3, 2.0 + 8.0 * log(tau/0.05)/log(5.0/0.05))`). This coupled two independent concepts: how long a pause lasts should not depend on how fast the joint moves between pauses. Fixed bounds with log-normal sampling provide the full range from brief hesitations to long holds independently of motion speed.

### Why `cor_slide` uses fixed parameters?

The COR (center-of-rotation) slide joints control where the joint pivot sits, not the joint angle. Their drift rate is a separate physical phenomenon. Fixed ranges decouple them from hinge parameters.

## Metrics and Standstill Exclusion

All distribution metrics (gyr, acc, jerk, ang_acc, PSD) are computed on **active sections only** — timesteps where `||gyr|| ≥ 0.05 rad/s`. This separates the motion *quality* metrics from the standstill *fraction* metric. Without this exclusion, datasets with high standstill (DIODEM 35%, OpenSim 22%) have artificially suppressed PSD and jerk because the zeros dilute the active-motion statistics.

## Distribution Comparison (Final State)

Evaluated using `scripts/compare/compare_distributions.py` with `--plot` for visual comparison.

### Metrics (active sections only)

| Metric | Generated | DFJIMU | DIODEM | OpenSim |
|--------|-----------|--------|--------|---------|
| Gyr median (rad/s) | 0.66 | 1.46 | 0.79 | 0.97 |
| Gyr p95 | 3.31 | 3.28 | 3.32 | 5.10 |
| Acc p95 (m/s²) | 20.6 | 11.0 | 11.8 | 17.1 |
| Ang acc median (rad/s²) | 5.0 | 8.1 | 6.6 | 11.1 |
| Ang acc p95 | 42.5 | 26.7 | 33.3 | 104.0 |
| Standstill frac | 0.009 | 0.054 | 0.354 | 0.221 |
| Jerk median (m/s³) | 32.8 | 22.6 | 24.1 | 64.4 |
| PSD 0.1-1 Hz | 0.226 | 0.470 | 0.792 | 0.812 |
| PSD 1-5 Hz | 0.062 | 0.047 | 0.061 | 0.387 |

### Coverage (generated [p1,p99] contains real [p5,p95])

| | DFJIMU | DIODEM | OpenSim |
|--|--------|--------|---------|
| gyr | YES | ~YES (p1 borderline) | YES |
| acc | YES | YES | YES |
| jerk | YES | ~YES | YES |
| ang_acc | YES | YES | YES |

### Wasserstein Distance (lower = better density match)

| | DFJIMU | DIODEM | OpenSim |
|--|--------|--------|---------|
| gyr | 0.62 | **0.16** | 0.51 |
| acc | 3.29 | 3.08 | **1.98** |
| ang_acc | **4.85** | **2.89** | 16.1 |

### Progression from Old to Current

| Wasserstein | Old (16 presets) | Current | Improvement |
|-------------|------------------|---------|-------------|
| acc vs DFJIMU | 7.63 | 3.29 | 2.3x |
| acc vs OpenSim | 6.69 | 1.98 | 3.4x |
| jerk vs DFJIMU | 100 | 38 | 2.6x |
| jerk vs OpenSim | 83 | 34 | 2.4x |
| gyr vs DIODEM | 1.13 | 0.16 | 7.1x |

### Remaining Gaps

- **Standstill fraction** (0.009 vs 0.05-0.35): Real datasets have significantly more standstill. Can be increased by raising `STANDSTILL_PROB_MAX` or `STANDSTILL_DUR_CENTER`.
- **Gyr median** (0.66 vs 0.79-1.46): Generated data peaks slightly lower than real data. Increasing `HINGE_VEL_CENTER` would shift it up but also increases acc/jerk tails.
- **PSD 0.1-1 Hz** (0.23 vs 0.47-0.81): Consequence of gyr median being slightly low — less power when motion is slower.
- **OpenSim ang_acc p95** (42 vs 104): Walking heel strikes produce high angular accelerations not represented in our keyframe-based generation.

## Physics Randomization (unchanged)

- **Anchor selection**: cycles through 4 segments (seg2-seg5)
- **Body positions**: random offsets within POS_BOUNDS
- **Hinge dampings**: uniform [0.5, 10.0]
- **Joint axes**: random perpendicular primary/residual axes per segment
- **DOF types**: 50% 3-DOF, 25% 2-DOF, 25% 1-DOF per non-anchor segment
- **IMU motion artifacts** (optional): compliant spring-damper IMU attachment with log-uniform stiffness/damping

## Distribution Comparison Script

**File**: `scripts/compare/compare_distributions.py`

Reusable script for comparing motion statistics across any combination of datasets.

```bash
python scripts/compare/compare_distributions.py \
    --datasets "Generated=./data,dfjimu=/path/to/dfjimu,opensim=/path/to/opensim,diodem" \
    --plot distributions.pdf
```

**Supported dataset formats:**
- `label=/path` — HDF5 directory with mogen seq{i}.h5 files
- `dfjimu=/path` — DFJIMU .mat files
- `opensim=/path` — OpenSim multi_IMU_est_comparison data
- `diodem` — DIODEM dataset (auto-downloaded via diodem package)

**Metrics computed (all on active sections, ||gyr|| ≥ 0.05):**
- Gyroscope: median, p5, p95, fraction > 5 rad/s
- Accelerometer: median, p5, p95
- Angular acceleration: median, p95, p99
- Standstill fraction (the one metric using all data)
- Jerk (median ||d(acc)/dt||)
- Decorrelation time (gyr autocorrelation e-folding)
- PSD band power (0.1-1, 1-5, 5-20 Hz)

**Coverage and Wasserstein analysis:**
- Coverage: does generated [p1, p99] contain real [p5, p95]?
- Wasserstein distance on gyr, acc, jerk, and ang_acc distributions
- Automatically identifies generated vs real datasets based on loader type

**PDF plots** (with `--plot`):
- Gyroscope magnitude density
- Accelerometer magnitude density
- Jerk distribution
- Angular acceleration distribution
- Gyroscope PSD (log scale)
