# %% [markdown]
"""
# Quickstart

Minimal end-to-end workflow: create a model, configure motion, generate
trajectories, and inspect the results.
"""

# %%
import rcmg_mujoco as rm

# Define a simple double pendulum in MJCF XML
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

# %%
# Create uniform motion configs for all joints
motion = rm.uniform_motion(model)

# %%
# Generate 3 trajectories, each 5 seconds long
gen = rm.Generator(model, motion=motion)
dataset = gen.generate(n=3, duration=5.0)

print(f"Generated {len(dataset)} trajectories")

# %%
# Inspect the first trajectory
traj = dataset[0]

print(f"time  : {traj.time.shape}")   # (T,)
print(f"q     : {traj.q.shape}")      # (T, nq) — joint positions
print(f"qd    : {traj.qd.shape}")     # (T, nv) — joint velocities
print(f"q_ref : {traj.q_ref.shape}")  # (T, nq) — reference trajectory

# %%
# The reference trajectory is what the PD controller tries to track.
# For hinge joints, angles can wrap around, so use modular distance:
import numpy as np

diff = traj.q[:, 0] - traj.q_ref[:, 0]
error = np.abs((diff + np.pi) % (2 * np.pi) - np.pi)
print(f"Joint 'j1' tracking error — mean: {error.mean():.4f} rad, max: {error.max():.4f} rad")
