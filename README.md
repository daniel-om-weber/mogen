## rcmg_mujoco

[![License: Apache
2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python
Versions](https://img.shields.io/pypi/pyversions/rcmg_mujoco.png)](https://pypi.org/project/rcmg_mujoco/)

> Synthetic motion data generation with MuJoCo contact simulation.

`rcmg_mujoco` generates randomised reference trajectories for articulated
bodies and tracks them with PD-controlled MuJoCo simulations, producing
physically plausible motion datasets with full contact and sensor support.

## Key Features

- **MJCF Model Wrapping** — build simulation-ready models from any MuJoCo
  XML with automatic actuator and sensor injection.
- **Flexible Motion Configs** — per-joint control over amplitude, frequency,
  offset, and smoothness for hinge, slide, ball, and free joints.
- **PD-Controlled Simulation** — position-actuator tracking with
  joint-level gain tuning; supports quaternion PD for ball joints and
  force-based control for free joints.
- **Contact Physics** — full MuJoCo contact simulation with ground plane
  and body-body interactions.
- **Sensors and IMU** — attach accelerometers, gyroscopes, and
  magnetometers; configure noise and bias per sensor.
- **HDF5 Dataset I/O** — save and load generated datasets with metadata
  in a single HDF5 file.
- **Batch Generation** — `Generator` class for producing large datasets
  with progress tracking, auto-retry on instability, and configurable
  physics timestep fallback.

## Installation

Install the latest stable version:

```bash
pip install rcmg_mujoco
```

For development:

```bash
git clone https://github.com/daniel-om-weber/rcmg_mujoco
cd rcmg_mujoco
uv sync --extra test
```

## Quick Start

```python
import rcmg_mujoco as rm

PENDULUM_XML = """
<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <body name="link1" pos="0 0 1">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.02" fromto="0 0 0 0 0 -0.5" mass="1"/>
      <body name="link2" pos="0 0 -0.5">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <geom type="capsule" size="0.02" fromto="0 0 0 0 0 -0.5" mass="1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

model = rm.Model(PENDULUM_XML)
motion = rm.uniform_motion(model)
gen = rm.Generator(model, motion=motion)
dataset = gen.generate(n=10, duration=5.0)

traj = dataset[0]
print(traj.q.shape)      # (T, nq) — joint positions
print(traj.qd.shape)     # (T, nv) — joint velocities
print(traj.q_ref.shape)  # (T, nq) — reference trajectory
```

See [`examples/`](examples/) for more detailed tutorials.

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md)
for guidelines.

## Citation

If you use rcmg_mujoco in your research, please cite:

```text
@Misc{rcmg_mujoco,
  author = {Daniel O.M. Weber},
  title = {rcmg_mujoco -- Synthetic motion data generation with MuJoCo contact simulation},
  howpublished = {Github},
  year = {2025},
  url = {https://github.com/daniel-om-weber/rcmg_mujoco}
}
```
