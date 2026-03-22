# Pipeline Differences: `train_step1_mujoco.py` vs `train_step1_generateData_v2.py`

Status as of 2026-03-22. Sensor math equivalence verified (17/17 tests pass).

---

## 2. Center of Rotation (`cor`) — RESOLVED

**Impact: HIGH**

Ring uses `cor=True`, replacing the 6-DOF `free` root joint with a 9-DOF `cor` joint. The extra 3 DOFs represent a translational offset for a moving center of rotation, producing richer root-body translation with a drifting pivot point.

MuJoCo now models this with an intermediate `cor_pivot` body holding the free joint plus 3 slide joints (`cor_x/y/z`) on the anchor body. The slides provide the COR offset in the body-local (rotated) frame, matching ring's `transform_mul(p3d, free)` semantics. The existing pipeline handles slides automatically in trajectory generation, joint extraction, and PD control.

- [x] Resolved: `build_chain_xml(cor=True)` adds pivot body + 3 COR slide joints

---

## 3. IMU Motion Artifacts — RESOLVED

**Impact: MEDIUM**

Ring uses `imu_motion_artifacts=True` to unfreeze IMU joints (`frozen` → `spherical` + `p3d`), creating nonrigid sensor attachment with `dynamic_simulation=True` (PD control + physics integration) and `prob_rigid=0.5`.

MuJoCo now supports this via `--imu_motion_artifacts`. Each IMU body gets a `ball` joint (rotational compliance) + 3 `slide` joints (translational compliance) with native MuJoCo `stiffness`/`damping` attributes. When enabled, simulation switches from kinematic to dynamic mode (`mj_step` with PD control on segment joints, zero PD gains on IMU joints). Stiffness/damping values are sampled from the same log-uniform ranges as ring.

- [x] Resolved: `--imu_motion_artifacts` flag adds compliant joints to IMU bodies

---

## 4. Simulation Mode: Kinematic vs Dynamic — RESOLVED

**Impact: MEDIUM** (only relevant when ring uses `--mot-art` / `dyn_sim`)

| | MuJoCo | ring (with `--mot-art`) |
|--|--------|-------------------------|
| Mode | Kinematic: sets `qpos` directly, calls `mj_forward()` | Dynamic: PD control tracking `q_ref`, `step()` |
| Physics | No forces, no inertia | Spring-damper dynamics, gravity, inertia |
| Result | Trajectory exactly matches `q_ref` | Trajectory lags/overshoots `q_ref` |

When `--imu_motion_artifacts` is enabled, MuJoCo switches to dynamic mode with PD control (matching ring's behavior). Without it, kinematic mode is preserved for exact trajectory tracking.

- [x] Resolved: dynamic simulation mode activated when `--imu_motion_artifacts` is enabled

---

## 5. Trajectory Interpolation Method — RESOLVED

**Impact: LOW-MEDIUM**

Ring's 4 presets all set `randomized_interpolation_angle=True` with `cdf_bins_min/max`, using a randomized CDF-based interpolation between keyframes.

MuJoCo now implements the same CDF-based interpolation via `_generate_cdf` and `_cdf_cos_interpolate`. Per keyframe segment, a random monotonic CDF is generated and used to warp the interpolation alpha before applying cosine interpolation. The `randomized_interpolation`, `cdf_bins_min`, and `cdf_bins_max` fields are available on all motion config types.

- [x] Resolved: CDF-based interpolation implemented and enabled in all presets

---

## 6. MotionConfig Parameter Fidelity — RESOLVED

**Impact: LOW-MEDIUM**

| Parameter | ring | MuJoCo |
|-----------|------|--------|
| `delta_ang_min/max` | Per-preset (e.g. expFast: 60–110°) | Implemented on HingeMotion/BallMotion/FreeMotion |
| `range_of_motion_hinge_method` | "sigmoid" in expSlow/expFast | Implemented: "uniform", "sigmoid", "coinflip" |
| `ang0_min/max` (initial angle) | Sampled from [-π, π] | Already matches (hardcoded in `_generate_angle_trajectory`) |
| `rom_halfsize` | Constrains motion around initial angle | Implemented on HingeMotion |
| `cdf_bins_min/max` | Controls interpolation shape | Implemented (see #5) |

- [x] Resolved: all key parameters implemented and threaded through presets

---

## 7. Joint Parameter Randomization Semantics

**Impact: LOW**

| | MuJoCo | ring |
|--|--------|------|
| What's randomized | Hinge damping, uniform [1.0, 10.0] | Joint axes (`rr_imp`), damping, spring stiffness |
| `joint_params` shape | `(1,)` — damping value | Dict with axis vectors and damping |

This follows directly from difference #1 (joint model). Not relevant for sensor data comparison — only affects training loop metadata.

- [x] Resolved: not blocking for milestone 1 (data comparison)

---

## Verified Equivalent

These aspects have been confirmed to match:

- **Sensor math**: accelerometer and gyroscope produce identical outputs for identical inputs (max diff = 0, tested with 5 test cases)
- **Gravity convention**: both use [0, 0, 9.81] (positive z = downward)
- **Quaternion convention**: y targets are world→body quaternions [w,x,y,z]
- **Output structure**: both produce `(X, y)` with `X["dt"]`, `X["imuN"]["acc"/"gyr"]`, `X["segN"]["dof"/"joint_params"/"parent_changed"]`, `y["segN"]` = (T, 4)
