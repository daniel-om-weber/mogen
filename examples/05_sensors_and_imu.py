# %% [markdown]
"""
# Sensors and IMU Data

Demonstrates how to configure sensor recording with `SensorConfig` and
access IMU, contact force, body position, and body orientation data from
generated trajectories.
"""

# %%
import numpy as np
import mogen

PENDULUM_XML = """
<mujoco>
  <option timestep="0.01" gravity="0 0 -9.81"/>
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

model = mogen.Model(PENDULUM_XML)
model.add_ground(z=0.0)
model.add_contact_geom("link2", shape="sphere", size=(0.02,))

# %% [markdown]
"""
## Configure sensors

- `imus`: list of body names for accelerometer + gyroscope data
- `contact_forces`: record external contact forces on all bodies
- `body_positions`: record world-frame positions for all bodies
- `body_orientations`: record world-frame quaternions for all bodies
"""

# %%
sensors = mogen.SensorConfig(
    imus=["link1", "link2"],
    contact_forces=True,
    body_positions=True,
    body_orientations=True,
)

motion = mogen.uniform_motion(model, vel_range=(0.5, 2.0))
gen = mogen.Generator(model, motion=motion, sensors=sensors)
dataset = gen.generate(n=2, duration=5.0, seed=42)
traj = dataset[0]

# %% [markdown]
"""
## IMU data

Each IMU entry contains `"acc"` (accelerometer, m/s^2) and `"gyr"`
(gyroscope, rad/s), both in the body-local frame.
"""

# %%
print("IMU bodies:", list(traj.imu.keys()))
for body_name in traj.imu:
    acc = traj.imu[body_name]["acc"]
    gyr = traj.imu[body_name]["gyr"]
    print(f"\n  {body_name}:")
    print(f"    acc shape: {acc.shape}, mean norm: {np.linalg.norm(acc, axis=1).mean():.2f} m/s^2")
    print(f"    gyr shape: {gyr.shape}, mean norm: {np.linalg.norm(gyr, axis=1).mean():.2f} rad/s")

# %% [markdown]
"""
## Contact forces

Shape is `(T, nbody, 6)` — for each body: `[fx, fy, fz, tx, ty, tz]`.
"""

# %%
print(f"\nContact forces shape: {traj.contact_forces.shape}")
# Sum of absolute forces across all bodies, at the last timestep
total_force = np.abs(traj.contact_forces[-1]).sum()
print(f"Total contact force at t={traj.time[-1]:.2f}s: {total_force:.2f}")

# %% [markdown]
"""
## Body positions and orientations
"""

# %%
print(f"\nBody positions — keys: {list(traj.body_pos.keys())}")
for name, pos in traj.body_pos.items():
    print(f"  {name}: shape={pos.shape}, final pos={pos[-1].round(3)}")

print(f"\nBody orientations — keys: {list(traj.body_quat.keys())}")
for name, quat in traj.body_quat.items():
    print(f"  {name}: shape={quat.shape}, final quat={quat[-1].round(3)}")

# %% [markdown]
"""
## Gravity check

For a body near rest, the accelerometer should read approximately
`[0, 0, 9.81]` (gravity in body frame, pointing up) if the body is upright.
"""

# %%
# At the first timestep, link1 is nearly upright
acc_start = traj.imu["link1"]["acc"][0]
print(f"\nlink1 accelerometer at t=0: {acc_start.round(2)}")
print(f"Expected ~[0, 0, ±9.81] for an upright body (sign depends on orientation)")
