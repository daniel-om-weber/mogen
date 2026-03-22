# Implementation Plan: `rcmg_mujoco`

## Context

`rcmg_mujoco` is a standalone, pip-installable Python library for generating synthetic motion data with MuJoCo contact/impact simulation. It replaces ring's JAX-based RCMG with a pure-numpy trajectory generator and MuJoCo PD-tracked forward dynamics. No dependency on ring.

The library generates training data for inertial motion tracking: random joint trajectories are PD-tracked through MuJoCo with ground contacts, producing joint angles, IMU readings, and contact forces.

## Package Layout

```
rcmg_mujoco/
  pyproject.toml
  src/rcmg_mujoco/
    __init__.py
    model.py          # MJCF wrapper + contact helpers
    motion.py         # HingeMotion, BallMotion, FreeMotion dataclasses + helpers
    trajectory.py     # Pure-numpy random trajectory generation
    simulate.py       # MuJoCo PD simulation loop
    sensors.py        # IMU computation from body transforms
    generator.py      # Generator class (trajectory + simulate + sensors)
    types.py          # Trajectory, Dataset, SensorConfig, ControlConfig
    visualize.py      # Minimal MuJoCo viewer playback
  tests/
    test_model.py
    test_motion.py
    test_trajectory.py
    test_simulate.py
    test_sensors.py
    test_generator.py
    test_io.py
```

## Implementation Steps

### Step 1: Scaffolding + types (`pyproject.toml`, `types.py`, `__init__.py`)

Create project with `src` layout. Dependencies: `mujoco>=3.0`, `numpy`, `h5py`.

**`types.py`** — all dataclasses:
- `SensorConfig(imus, joint_positions, joint_velocities, contact_forces, body_positions, body_orientations)`
- `ControlConfig(kp, kv, substeps)` — kp/kv are `float | dict[str, float]`
- `Trajectory(time, q, qd, q_ref, imu, contact_forces, body_pos, body_quat)` — all `np.ndarray | None`
- `Dataset(trajectories, model)` with `save(path)` / `load(path)` for HDF5

**Verify:** `python -c "from rcmg_mujoco import Trajectory"`

---

### Step 2: Model class (`model.py`)

Thin wrapper around MJCF XML. Stores raw XML string; mutating methods edit XML via `xml.etree.ElementTree` then recompile with `mujoco.MjModel.from_xml_string()`.

**Properties:** `joints`, `bodies`, `joint_type` (dict: name -> "hinge"|"slide"|"ball"|"free"), `nq`, `nv`, `dt`, `xml`, `mj_model`

**Contact helpers** (each modifies XML + recompiles):
- `add_ground(z, friction)` — plane geom in worldbody, `contype=1 conaffinity=1`
- `add_contact_geom(body, shape, size, pos, friction, group=3)` — collision geom on named body
- `add_obstacle(shape, size, pos, friction, name)` — static geom in worldbody
- `enable_self_collision()` — set `contype/conaffinity=1` on all geoms
- `exclude_contact(body1, body2)` — `<contact><exclude>` element

**Verify:** Load a simple MJCF, call `add_ground()`, verify model compiles and geom count increases.

---

### Step 3: Motion config (`motion.py`)

Per-joint typed dataclasses:

```python
HingeMotion(vel_range, pos_range?, keyframe_interval, standstill_prob, standstill_duration)
BallMotion(ang_vel_range, keyframe_interval, standstill_prob, standstill_duration)
FreeMotion(ang_vel_range, pos_range?, keyframe_interval, standstill_prob, standstill_duration,
           translation="physics"|"track", lin_vel_range?)
```

`FreeMotion.__post_init__` validates that `lin_vel_range` is set when `translation="track"`.

**Helpers:**
- `uniform_motion(model, vel_range, **kw)` — same config for all joints, auto-picks type from `model.joint_type`
- `group_motion(model, {glob_pattern: config, ...})` — fnmatch on joint names, raises if any joint unmatched

**Verify:** Create configs, verify type validation. `group_motion` with `"hip_*"` pattern matches correct joints.

---

### Step 4: Trajectory generation (`trajectory.py`) — most complex step

Pure-numpy reimplementation of ring's `_random.py` keyframe + cosine interpolation algorithm.

**Core function:** `generate_q_ref(motion, joint_info, duration, dt, rng) -> np.ndarray (T, nq)`

Where `joint_info` contains joint names, types, and q/v address mappings from MuJoCo model.

**Internal functions:**
- `_generate_angle_trajectory(rng, duration, dt, vel_min, vel_max, t_min, t_max, ...) -> (N,)` — port of `random_angle_over_time`. While loop: sample keyframe intervals from `Uniform[t_min, t_max]`, sample angle deltas within velocity constraints, rejection sampling with max_iter=5, cosine interpolation to regular grid.
- `_generate_position_trajectory(rng, ..., pos_min, pos_max, ...) -> (N,)` — port of `random_position_over_time`. Same structure, max_iter=100, clamp to position bounds.
- `_cos_interpolate(t, kf_times, kf_values) -> (N,)` — `(x1+x2)/2 + (x1-x2)/2 * cos(alpha*pi)`
- `_euler_to_quat(angles: (N,3)) -> (N,4)` — ZYX euler angles to `[w,x,y,z]` quaternion

**Joint-type composition in `generate_q_ref`:**
- **hinge/slide**: 1 scalar via angle/position trajectory. q_width=1.
- **ball**: 3 independent euler angles -> quaternion via `_euler_to_quat`. q_width=4.
- **free**: rotation (3 euler -> quat) + translation (3 position trajectories or zeros if `translation="physics"`). q_width=7. **MuJoCo order: `[pos(3), quat(4)]`**.

**Reference:** ring's `_random.py:21-135` (angle), `_random.py:139-271` (position), `_random.py:383-394` (cosine interp), `jcalc.py:786-1018` (joint draw functions)

**Verify:** Generate trajectory for hinge joint, check velocity within bounds via finite differences. Generate free joint trajectory, verify quaternions are unit-norm. Test standstill_prob=1.0 produces constant values.

---

### Step 5: PD simulation loop (`simulate.py`)

**Core function:** `simulate(model, q_ref, sensors?, control?) -> Trajectory`

Uses manual torque computation (`data.qfrc_applied`), not MJCF actuators — avoids modifying user's XML.

**Simulation loop:**
```python
for t in range(T):
    tau = kp * p_error(q_ref[t], data.qpos) - kv * data.qvel
    tau *= dof_mask  # zero out physics-driven free joint translation DOFs
    data.qfrc_applied[:] = tau
    for _ in range(substeps):
        mujoco.mj_step(model, data)
    # record: qpos, qvel, xpos, xquat per body, cfrc_ext
```

**PD error computation** (`_p_error_for_joint`):
- **hinge/slide**: `q_ref - q` (wrap to [-pi,pi] for hinge)
- **ball**: `axis * angle` from `quat_mul(q_ref, quat_inv(q))` — 3-vector in velocity space
- **free**: `[rot_error(3), pos_error(3)]` in qvel ordering

**Key MuJoCo index mappings:** `mj_model.jnt_qposadr[i]` and `mj_model.jnt_dofadr[i]` map joint index to qpos/qvel slices.

**MuJoCo convention for free joints:** `qpos = [pos(3), quat(4)]`, `qvel = [ang_vel(3), lin_vel(3)]`. P-error must be in qvel order.

**Physics-driven translation:** When `FreeMotion.translation="physics"`, set kp=kv=0 for the free joint's translational DOFs (indices 3,4,5 in qvel). Gravity + contacts drive translation.

**Batch:** `simulate_batch(model, q_refs, ...) -> list[Trajectory]` — uses `concurrent.futures.ProcessPoolExecutor`

**Quaternion utils (numpy):** `_quat_mul`, `_quat_inv`, `_quat_to_axis_angle`

**Reference:** ring's `pd_control.py:22-128`, `jcalc.py:1031-1049`, `finalize_fns.py:158-178` (default gains: P_rot=100, P_pos=250)

**Verify:** Constant `q_ref` for pendulum -> verify convergence. Free joint body falls under gravity when `translation="physics"`.

---

### Step 6: Sensor extraction (`sensors.py`)

Post-processing on body transform trajectories recorded during simulation.

**IMU computation** (port of ring's `sensors.py`):
- **Accelerometer:** `acc = (pos[i-n] + pos[i+n] - 2*pos[i]) / (n*dt)^2 + gravity`, rotated to local frame via quaternion. Padded at boundaries.
- **Gyroscope:** `dq = q[i+1] * inv(q[i-1])`, extract axis-angle, divide by `2*dt`. Padded.

**Contact forces:** Recorded from `data.cfrc_ext[body_id]` during simulation (shape `(6,)` = `[torque(3), force(3)]` per body per timestep).

**Function:** `compute_sensors(traj, sensor_config, body_positions, body_quaternions, dt, gravity)` — populates Trajectory fields in-place.

**Reference:** ring's `sensors.py:15-60` (acc/gyr), `sensors.py:137-179` (noise)

**Verify:** Static body -> accelerometer reads gravity in local frame, gyroscope reads zero.

---

### Step 7: Generator class (`generator.py`)

Ties trajectory generation + simulation + sensors into a single API.

```python
class Generator:
    def __init__(self, model, motion, sensors?, control?): ...
    def generate(self, n, duration, seed, n_workers?) -> Dataset: ...
    def batches(self, n, batch_size, duration, seed) -> Iterator[Dataset]: ...
    def to_folder(self, path, n, duration, seed, batch_size) -> None: ...
```

`generate` flow: for each of n sequences, call `generate_q_ref` with child RNG, then `simulate_batch` all trajectories, return `Dataset`.

**Verify:** End-to-end: create Generator with simple model, generate(n=2), verify Dataset has correct structure.

---

### Step 8: HDF5 I/O + visualization

**`Dataset.save(path)`:** Contiguous HDF5, float32. Structure:
```
/attrs: n_trajectories, model_xml
/traj_0000/time, q, qd, q_ref, imu/{body_name}, contact_forces, body_pos/{name}, body_quat/{name}
/traj_0001/...
```

**`Dataset.load(path)`:** Reconstruct Model from stored XML, rebuild Trajectory objects.

**`visualize.py`:** `playback(model, trajectory, speed=1.0)` — set `data.qpos = q[t]`, call `mj_forward`, sync viewer, sleep. Uses `mujoco.viewer.launch_passive`.

**Verify:** Save/load roundtrip preserves all arrays within float32 tolerance.

---

### Step 9: Public API (`__init__.py`)

Export: `Model`, `HingeMotion`, `BallMotion`, `FreeMotion`, `uniform_motion`, `group_motion`, `SensorConfig`, `ControlConfig`, `Trajectory`, `Dataset`, `simulate`, `simulate_batch`, `Generator`, `playback`

## End-to-End Verification

```python
import rcmg_mujoco as rm

model = rm.Model("test_pendulum.xml")
model.add_ground()
model.add_contact_geom("foot", "sphere", size=(0.02,), pos=(0, 0, -0.5))

motion = rm.uniform_motion(model, vel_range=(0.5, 3.0))
sensors = rm.SensorConfig(imus=["link1"], joint_positions=True, contact_forces=True)

gen = rm.Generator(model, motion=motion, sensors=sensors)
dataset = gen.generate(n=5, duration=5.0, seed=42)

assert len(dataset) == 5
assert dataset[0].q.shape == (500, model.nq)
assert "link1" in dataset[0].imu
assert dataset[0].contact_forces is not None

dataset.save("/tmp/test_dataset.h5")
loaded = rm.Dataset.load("/tmp/test_dataset.h5")
np.testing.assert_allclose(dataset[0].q, loaded[0].q, atol=1e-6)

rm.playback(model, dataset[0])
```

Run full test suite: `pytest rcmg_mujoco/tests/ -v`
