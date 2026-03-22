# rcmg_mujoco — Status as of 2026-03-22

## What this project is

Standalone replacement for ring's JAX-based RCMG (Random Chain Motion Generator). Generates synthetic IMU training data using MuJoCo simulation. Goal: produce equivalent output to `python train_step1_generateData_v2.py 65536 ring_data --mot-art --dof-configuration "['111']"` but much faster.

## Milestone 1 progress

### Done

- **Standalone repo** at `~/Development/rcmg_mujoco/` with git, uv, 53 passing tests
- **Trajectory generation gaps closed**: CDF-based interpolation, delta_ang_min/max, sigmoid ROM method — all matching ring's 4 motion presets (standard, expSlow, expFast, hinUndHer)
- **Simulation stability**: position actuators for hinge/slide, implicit spring for root body — zero instability warnings
- **PD gains fixed**: replaced free joint with ball + 3 slides for per-DOF correct gains (see below)
- **Speed**: 256 sequences in 33s with 6 workers (ring takes ~20 hours for 65536)
- **Comparison scripts**: `compare_distributions.py` (statistical) and `compare_same_qref.py` (sample-by-sample)

### PD gain fix (this session)

**Problem**: Accelerometer std was ~35% lower than ring. Root cause: the free joint used critical damping (`kv = 2√kp = 20`) while ring uses `link_damping = 5` (4x lower). Also, `jnt_stiffness` is uniform per joint, so translation kp was 100 instead of ring's 250.

**Fix**: Replaced free joint with ball + 3 slide joints:
- Ball joint: `stiffness="100" damping="5"` in MJCF (matches ring's rotation gains)
- 3 slide joints: position actuators with `kp="250" kv="25"` (matches ring's translation gains)
- All implicit in MuJoCo's solver, no `qfrc_applied`
- Free joint support kept in simulate.py for backward compat (damping fixed to ring's values)

### Comparison results (256 sequences, ring vs rcmg_mujoco)

| Component | Before | After | Status |
|-----------|--------|-------|--------|
| Quaternions | < 1% | < 1.5% | **PASS** (16/16) |
| Gyroscopes | 13-18% | **0.4-2.5%** | **PASS** (12/12) |
| Accelerometers | 33-40% WARN | **14-24%** | **PASS** (12/12, all 40/40 within 30%) |

### Same-q_ref comparison findings

Created `compare_same_qref.py` — runs both ring and MuJoCo with the exact same reference trajectory (via subprocess to ring's virtualenv). Uses matching joint axes. Results (4 sequences, 10s each):

| IMU | MuJoCo acc std | Ring acc std | Rel diff | RMSE (m/s²) |
|-----|---------------|-------------|----------|-------------|
| imu2 | 6.57 | 7.25 | 9% | 9.0 |
| imu3 | 6.34 | 8.39 | 24% | 9.7 |
| imu4 | 6.64 | 9.46 | 30% | 10.8 |
| imu5 | 7.74 | 10.68 | 27% | 12.3 |

Gyroscope std matches within 1.5-6.5%. The gap amplifies along the chain (distal bodies accumulate more error).

### Remaining gap analysis

The ~15-30% accelerometer gap has two identified causes:

1. **Integrator difference** (dominant): MuJoCo's `implicitfast` integrator has built-in numerical damping that suppresses high-frequency oscillations. Ring's semi-implicit Euler preserves them. This acts like MuJoCo applying an implicit low-pass filter to the dynamics. The effect is visible in the same-q_ref comparison — ring produces higher-energy body trajectories even with identical inputs.

2. **Sensor processing** (not yet applied): Ring applies a Butterworth low-pass filter (13.5 Hz position cutoff, 16 Hz rotation cutoff) before computing IMU sensors. rcmg_mujoco does not. However, this would REDUCE ring's sensor values, so applying it to rcmg_mujoco would widen the gap. The filter matters for matching ring's exact output format but is not the cause of the std difference.

### Options to close the remaining gap

1. **Accept it** — 15-24% accelerometer difference may not matter for training. Distribution shapes match, only scale differs slightly. Gyroscopes and quaternions already match well.
2. **Reduce MuJoCo's numerical damping** — switch from `implicitfast` to `implicit` integrator (more accurate but slower), or increase substeps
3. **Add Butterworth filter** to match ring's sensor processing pipeline (won't close the gap but matches ring's exact output format)
4. **Scale accelerometer output** — empirical scaling factor (~1.15-1.3x) to match ring's distribution

## Key architecture decisions

- **Ball + 3 slides** for root body PD control (replaces free joint — allows per-DOF stiffness/damping)
- **Position actuators** for hinge/slide PD control (MuJoCo handles implicitly)
- **Implicit spring** (`jnt_stiffness` + `qpos_spring`) for ball joint orientation tracking
- **IMU motion artifacts**: ball + 3 slide joints with MJCF `stiffness`/`damping`, no actuators
- **Physics dt**: 0.001s (1kHz), output downsampled to random rate from [40-200 Hz]
- **COR**: `cor_pivot` body with ball+slides root + 3 COR slide joints on anchor body

## File overview

| File | Purpose |
|------|---------|
| `src/rcmg_mujoco/simulate.py` | MuJoCo simulation: ball joint spring tracking + position actuators |
| `src/rcmg_mujoco/trajectory.py` | Trajectory generation: CDF interpolation, delta_ang, sigmoid ROM |
| `src/rcmg_mujoco/motion.py` | Motion config dataclasses with all ring-equivalent parameters |
| `src/rcmg_mujoco/sensors.py` | IMU acc/gyr computation (verified identical to ring, no filtering) |
| `src/rcmg_mujoco/model.py` | MJCF model wrapper |
| `scripts/train_step1_mujoco.py` | Main generation script (ball+slides model, ring-equivalent) |
| `scripts/compare_distributions.py` | Statistical comparison between ring and mujoco outputs |
| `scripts/compare_same_qref.py` | Sample-by-sample comparison using same q_ref in both simulators |
| `scripts/_ring_sim_helper.py` | Ring simulation helper (runs in ring's virtualenv via subprocess) |
| `scripts/test_instability.py` | Quick stability check across anchors/configs |
| `docs/pipeline_differences.md` | Detailed comparison of pipeline differences |

## Ring reference data

256 ring reference sequences are at `/private/tmp/claude-501/ring_ref/` (pickle files). Generated with: `uv run python train_step1_generateData_v2.py 256 ring_ref --mot-art --dof-configuration "['111']" --seed 1` from `~/Development/ring/`.

## Git log

```
50af751 add CLAUDE.md
20d72d6 add STATUS.md summarizing current project state
f5ee04c switch to MuJoCo position actuators + implicit spring for free joint
c2834dc add CDF interpolation, delta_ang constraints, sigmoid ROM, and comparison script
69d4dca initial commit
```
