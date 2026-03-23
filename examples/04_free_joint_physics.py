# %% [markdown]
"""
# Free Joint Physics

Compares two modes for free-joint translation:
- `translation="physics"` — gravity drives the body (it falls freely)
- `translation="track"` — a PD controller tracks a reference trajectory

Both modes use PD tracking for orientation.
"""

# %%
import numpy as np
import mogen

FREE_BOX_XML = """
<mujoco>
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="box" pos="0 0 2">
      <joint name="root" type="free"/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

# %% [markdown]
"""
## Physics-driven translation

With `translation="physics"`, the PD controller only tracks orientation.
Translation DOFs have zero gains, so the body is in free-fall under gravity.
"""

# %%
model_phys = mogen.Model(FREE_BOX_XML)

motion_phys = {
    "root": mogen.FreeMotion(
        ang_vel_range=(0.1, 0.3),
        translation="physics",
    ),
}

# Low rotation gains to keep the simulation stable
gen_phys = mogen.Generator(
    model_phys, motion=motion_phys,
    control=mogen.ControlConfig(kp=5.0, kv=1.0),
)
ds_phys = gen_phys.generate(n=1, duration=3.0, seed=42)
traj_phys = ds_phys[0]

# Free joint qpos layout: [x, y, z, qw, qx, qy, qz]
z_phys = traj_phys.q[:, 2]
print("=== translation='physics' ===")
print(f"  z start : {z_phys[0]:.3f} m")
print(f"  z at 1s : {z_phys[100]:.3f} m")
print(f"  z at 2s : {z_phys[200]:.3f} m")
print(f"  z end   : {z_phys[-1]:.3f} m")
print(f"  (Free-fall: z decreases under gravity)")

# %% [markdown]
"""
## Tracked translation

With `translation="track"`, the PD controller tracks both position and
orientation from the generated reference trajectory. Use `pos_range` and
`lin_vel_range` to control the reference bounds and speed.
"""

# %%
model_track = mogen.Model(FREE_BOX_XML)

motion_track = {
    "root": mogen.FreeMotion(
        ang_vel_range=(0.1, 0.3),
        translation="track",
        lin_vel_range=(0.1, 0.3),
        pos_range=(1.0, 3.0),
    ),
}

gen_track = mogen.Generator(
    model_track, motion=motion_track,
    control=mogen.ControlConfig(kp=250.0, kv=5.0),
)
ds_track = gen_track.generate(n=1, duration=3.0, seed=42)
traj_track = ds_track[0]

z_track = traj_track.q[:, 2]
z_ref = traj_track.q_ref[:, 2]
print("\n=== translation='track' ===")
print(f"  z_ref range : [{z_ref.min():.3f}, {z_ref.max():.3f}] m")
print(f"  z range     : [{z_track.min():.3f}, {z_track.max():.3f}] m")
print(f"  mean |z - z_ref| : {np.abs(z_track - z_ref).mean():.3f} m")
print(f"  (PD controller keeps z near reference despite gravity)")

# %% [markdown]
"""
## Comparison
"""

# %%
print("\n=== Summary ===")
print(f"Physics mode — z falls from {z_phys[0]:.2f} to {z_phys[-1]:.2f} m (free-fall)")
print(f"Track mode   — z stays in [{z_track.min():.2f}, {z_track.max():.2f}] m (PD-tracked)")
