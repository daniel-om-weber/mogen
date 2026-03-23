# %% [markdown]
"""
# Model Building and Contact Configuration

Demonstrates how to inspect a model's structure and progressively add
contact geometry: ground planes, foot contacts, obstacles, self-collision,
and contact exclusions.
"""

# %%
import mogen

PENDULUM_WITH_FOOT_XML = """
<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <body name="link1" pos="0 0 1">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.02" fromto="0 0 0 0 0 -0.5" mass="1"/>
      <body name="link2" pos="0 0 -0.5">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <geom type="capsule" size="0.02" fromto="0 0 0 0 0 -0.5" mass="1"/>
        <body name="foot" pos="0 0 -0.5">
          <geom type="sphere" size="0.02" mass="0.1"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

model = mogen.Model(PENDULUM_WITH_FOOT_XML)

# %%
# Inspect model structure
print("Joints    :", model.joints)
print("Bodies    :", model.bodies)
print("Joint type:", model.joint_type)
print(f"nq={model.nq}, nv={model.nv}")

# %%
# Count geoms via the underlying MuJoCo model
print(f"\nGeoms before mutations: {model.mj_model.ngeom}")

# %%
# Add a ground plane (returns self, so you can chain calls)
model.add_ground(z=0.0, friction=(1.0, 0.005, 0.0001))
print(f"Geoms after add_ground: {model.mj_model.ngeom}")

# %%
# Add a contact sphere on the foot body
model.add_contact_geom("foot", shape="sphere", size=(0.02,))
print(f"Geoms after add_contact_geom: {model.mj_model.ngeom}")

# %%
# Add a static obstacle (box) in worldbody
model.add_obstacle(shape="box", size=(0.1, 0.1, 0.1), pos=(0.3, 0.0, 0.2), name="wall")
print(f"Geoms after add_obstacle: {model.mj_model.ngeom}")

# %%
# Enable self-collision across all geoms
model.enable_self_collision()
print("Self-collision enabled")

# Exclude contact between adjacent bodies (they're always in contact)
model.exclude_contact("link1", "link2")
print("Excluded link1 <-> link2 contact")

# %%
# Method chaining: build a fresh model in one expression
model2 = (
    mogen.Model(PENDULUM_WITH_FOOT_XML)
    .add_ground(z=-0.1)
    .add_contact_geom("foot", shape="sphere", size=(0.03,))
    .add_obstacle(shape="box", size=(0.2, 0.2, 0.05), pos=(0.0, 0.0, 0.3))
    .enable_self_collision()
    .exclude_contact("link1", "link2")
)
print(f"\nChained model — geoms: {model2.mj_model.ngeom}")

# %%
# Generate a short trajectory to confirm the model works
motion = mogen.uniform_motion(model2)
gen = mogen.Generator(model2, motion=motion)
dataset = gen.generate(n=1, duration=2.0)
print(f"Trajectory shape: q={dataset[0].q.shape}")
