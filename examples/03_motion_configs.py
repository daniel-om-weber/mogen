# %% [markdown]
"""
# Per-Joint Motion Configuration

Shows how to configure motion on a per-joint basis using `HingeMotion`,
`BallMotion`, and `FreeMotion`, as well as convenience helpers
`uniform_motion()` and `group_motion()`.
"""

# %%
import mogen

# A model with mixed joint types: free root, ball shoulder, hinge elbow.
# Joint names use a prefix so we can demonstrate fnmatch patterns later.
MIXED_XML = """
<mujoco>
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="torso" pos="0 0 1">
      <joint name="root" type="free"/>
      <geom type="box" size="0.1 0.05 0.05" mass="5"/>
      <body name="upper_arm" pos="0.15 0 0">
        <joint name="arm_shoulder" type="ball"/>
        <geom type="capsule" size="0.02" fromto="0 0 0 0.2 0 0" mass="1"/>
        <body name="forearm" pos="0.2 0 0">
          <joint name="arm_elbow" type="hinge" axis="0 1 0"/>
          <geom type="capsule" size="0.02" fromto="0 0 0 0.2 0 0" mass="0.5"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

model = mogen.Model(MIXED_XML)
print("Joint types:", model.joint_type)

# %% [markdown]
"""
## Custom per-joint motion configs
"""

# %%
# Build a motion dict manually with custom settings per joint
motion = {
    "root": mogen.FreeMotion(
        ang_vel_range=(0.1, 0.5),
        translation="physics",  # gravity drives translation
    ),
    "arm_shoulder": mogen.BallMotion(
        ang_vel_range=(0.2, 0.5),
        keyframe_interval=(0.5, 2.0),
    ),
    "arm_elbow": mogen.HingeMotion(
        vel_range=(0.3, 1.0),
        keyframe_interval=(0.3, 1.0),
    ),
}

gen = mogen.Generator(model, motion=motion, control=mogen.ControlConfig(kp=5.0, kv=1.0))
dataset = gen.generate(n=2, duration=3.0)
traj = dataset[0]
print(f"Manual config — q shape: {traj.q.shape}")

# %% [markdown]
"""
## Standstills

Set `standstill_prob > 0` to randomly insert pauses where the joint
holds its current position.
"""

# %%
motion_with_standstills = {
    "root": mogen.FreeMotion(
        ang_vel_range=(0.1, 0.5),
        translation="physics",
        standstill_prob=0.3,
        standstill_duration=(0.5, 2.0),
    ),
    "arm_shoulder": mogen.BallMotion(
        ang_vel_range=(0.2, 0.5),
        standstill_prob=0.5,
        standstill_duration=(1.0, 3.0),
    ),
    "arm_elbow": mogen.HingeMotion(
        vel_range=(0.3, 1.0),
        standstill_prob=0.4,
        standstill_duration=(0.5, 1.5),
    ),
}

gen2 = mogen.Generator(model, motion=motion_with_standstills, control=mogen.ControlConfig(kp=5.0, kv=1.0))
dataset2 = gen2.generate(n=2, duration=5.0)
traj2 = dataset2[0]
print(f"With standstills — q shape: {traj2.q.shape}")

# %% [markdown]
"""
## `uniform_motion()` — same config for all joints

The helper auto-selects `HingeMotion`, `BallMotion`, or `FreeMotion` based
on each joint's type. Extra keyword arguments are forwarded.
"""

# %%
uniform = mogen.uniform_motion(model, vel_range=(0.3, 1.0))
print("uniform_motion keys:", list(unifomogen.keys()))
for name, cfg in unifomogen.items():
    print(f"  {name}: {type(cfg).__name__}")

# %% [markdown]
"""
## `group_motion()` — fnmatch patterns

Match joints by name patterns. Every joint must be matched by at least one
pattern, or a `ValueError` is raised.
"""

# %%
# "arm_*" matches both "arm_shoulder" and "arm_elbow"
grouped = mogen.group_motion(model, {
    "root": mogen.FreeMotion(ang_vel_range=(0.1, 0.5), translation="physics"),
    "arm_*": mogen.HingeMotion(vel_range=(0.3, 1.0)),
})
print("group_motion keys:", list(grouped.keys()))
for name, cfg in grouped.items():
    print(f"  {name}: {type(cfg).__name__}")
