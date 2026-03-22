# rcmg_mujoco — Status as of 2026-03-22

## What this project is

Standalone replacement for ring's JAX-based RCMG (Random Chain Motion Generator). Generates synthetic IMU training data using MuJoCo simulation. Goal: produce equivalent output to `python train_step1_generateData_v2.py 65536 ring_data --mot-art --dof-configuration "['111']"` but much faster.

## Milestone 1 progress

### Done

- **Standalone repo** at `~/Development/rcmg_mujoco/` with git, uv, 52 passing tests
- **Trajectory generation gaps closed**: CDF-based interpolation, delta_ang_min/max, sigmoid ROM method — all matching ring's 4 motion presets (standard, expSlow, expFast, hinUndHer)
- **Simulation stability fixed**: Switched from explicit `qfrc_applied` PD to idiomatic MuJoCo approach:
  - `<position>` actuators for hinge/slide joints (handled by implicit solver)
  - `jnt_stiffness` + `qpos_spring` for free joint (implicit spring tracking)
  - `cor_pivot` mass increased from 0.001 to 1.0
  - Zero instability warnings now
- **Speed**: 256 sequences in 32s with 6 workers (ring takes ~20 hours for 65536)
- **Comparison script**: `scripts/compare_distributions.py` handles ring's `seg2_4Seg` naming vs mujoco's `imu2`/`seg2` naming

### Comparison results (256 sequences, ring vs rcmg_mujoco)

| Component | Count | Status | std_rel_diff |
|-----------|-------|--------|-------------|
| Quaternions | 16/16 | **PASS** | < 1% |
| Gyroscopes | 12/12 | **PASS** | 13-18% |
| Accelerometers | 0/12 | **WARN** | 33-40% |

### Open: accelerometer scale difference

Accelerometer std is consistently ~35% lower in rcmg_mujoco (std ~7 vs ~11 for ring). Root cause: the implicit spring on the free joint provides more damping than ring's explicit PD, producing smoother root-body trajectories with lower accelerations. The distribution shapes match but the scale differs.

Options to address:
1. **Reduce free joint damping** — currently at critical damping (`kv = 2*sqrt(kp)`). Lowering would allow more oscillation, closer to ring's behavior
2. **Accept the difference** — same shape, different scale; may not matter for training
3. **Tune stiffness/damping** to match ring's acc distribution empirically

## Key architecture decisions

- **Position actuators** for hinge/slide PD control (MuJoCo handles implicitly)
- **Implicit spring** (`jnt_stiffness` + `qpos_spring` updated per step) for free joint — no `qfrc_applied` anywhere
- **IMU motion artifacts**: ball + 3 slide joints with MJCF `stiffness`/`damping`, no actuators (spring-damper only)
- **Physics dt**: 0.001s (1kHz), output downsampled to random rate from [40-200 Hz]
- **COR**: `cor_pivot` body with free joint + 3 slide joints on anchor body

## File overview

| File | Purpose |
|------|---------|
| `src/rcmg_mujoco/simulate.py` | MuJoCo simulation with actuators + implicit free joint spring |
| `src/rcmg_mujoco/trajectory.py` | Trajectory generation: CDF interpolation, delta_ang, sigmoid ROM |
| `src/rcmg_mujoco/motion.py` | Motion config dataclasses with all ring-equivalent parameters |
| `src/rcmg_mujoco/sensors.py` | IMU acc/gyr computation (verified identical to ring) |
| `src/rcmg_mujoco/model.py` | MJCF model wrapper |
| `scripts/train_step1_mujoco.py` | Main generation script (equivalent to ring's train_step1_generateData_v2.py) |
| `scripts/compare_distributions.py` | Statistical comparison between ring and mujoco outputs |
| `scripts/test_instability.py` | Quick stability check across anchors/configs |
| `docs/pipeline_differences.md` | Detailed comparison of pipeline differences |

## Ring reference data

256 ring reference sequences are at `/private/tmp/claude-501/ring_ref/` (pickle files). Generated with: `uv run python train_step1_generateData_v2.py 256 ring_ref --mot-art --dof-configuration "['111']" --seed 1` from `~/Development/ring/`.

## Git log

```
f5ee04c switch to MuJoCo position actuators + implicit spring for free joint
c2834dc add CDF interpolation, delta_ang constraints, sigmoid ROM, and comparison script
69d4dca initial commit
```
