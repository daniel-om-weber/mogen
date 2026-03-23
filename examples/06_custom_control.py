# %% [markdown]
"""
# Custom PD Control

Demonstrates how to tune the PD controller using `ControlConfig`.
Compares the effect of proportional gain (`kp`), damping (`kv`),
per-joint gains, and integration `substeps` on tracking accuracy.

Uses a zero-gravity pendulum so that the PD controller is the only force
acting on the joints, making the effect of gain tuning clearly visible.
"""

# %%
import numpy as np
import mogen

# Zero gravity — PD is the only force, so gain effects are isolated
PENDULUM_XML = """
<mujoco>
  <option timestep="0.01" gravity="0 0 0"/>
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
motion = mogen.uniform_motion(model, vel_range=(0.5, 2.0))


def wrapped_error(q, q_ref):
    """Compute mean absolute angular error, handling angle wrapping."""
    diff = q - q_ref
    return np.abs((diff + np.pi) % (2 * np.pi) - np.pi).mean(axis=0)

# %% [markdown]
"""
## Default gains

`ControlConfig()` uses `kp=100.0` and `kv=0.0` (no damping) globally.
"""

# %%
gen_default = mogen.Generator(model, motion=motion, control=mogen.ControlConfig())
ds_default = gen_default.generate(n=1, duration=5.0, seed=0)
traj_default = ds_default[0]

err_default = wrapped_error(traj_default.q, traj_default.q_ref)
print("=== Default (kp=100, kv=0) ===")
print(f"  Mean tracking error per joint: {err_default.round(4)}")

# %% [markdown]
"""
## Adding damping — kp=100, kv=2

Damping (kv > 0) reduces oscillations and improves tracking.
"""

# %%
gen_damped = mogen.Generator(model, motion=motion, control=mogen.ControlConfig(kp=100.0, kv=2.0))
ds_damped = gen_damped.generate(n=1, duration=5.0, seed=0)
err_damped = wrapped_error(ds_damped[0].q, ds_damped[0].q_ref)
print("=== Damped (kp=100, kv=2) ===")
print(f"  Mean tracking error per joint: {err_damped.round(4)}")

# %% [markdown]
"""
## Higher stiffness — kp=200, kv=2
"""

# %%
gen_stiff = mogen.Generator(model, motion=motion, control=mogen.ControlConfig(kp=200.0, kv=2.0))
ds_stiff = gen_stiff.generate(n=1, duration=5.0, seed=0)
err_stiff = wrapped_error(ds_stiff[0].q, ds_stiff[0].q_ref)
print("=== Stiff (kp=200, kv=2) ===")
print(f"  Mean tracking error per joint: {err_stiff.round(4)}")

# %% [markdown]
"""
## Soft gains — kp=30, kv=0

Soft gains produce loose, compliant tracking.
"""

# %%
gen_soft = mogen.Generator(model, motion=motion, control=mogen.ControlConfig(kp=30.0, kv=0.0))
ds_soft = gen_soft.generate(n=1, duration=5.0, seed=0)
err_soft = wrapped_error(ds_soft[0].q, ds_soft[0].q_ref)
print("=== Soft (kp=30, kv=0) ===")
print(f"  Mean tracking error per joint: {err_soft.round(4)}")

# %% [markdown]
"""
## Per-joint gains

Use a dict to set different gains per joint. Useful when joints have
different inertias or tracking requirements.
"""

# %%
control_perjoint = mogen.ControlConfig(
    kp={"j1": 200.0, "j2": 50.0},
    kv={"j1": 2.0, "j2": 1.0},
)
gen_perjoint = mogen.Generator(model, motion=motion, control=control_perjoint)
ds_perjoint = gen_perjoint.generate(n=1, duration=5.0, seed=0)
err_perjoint = wrapped_error(ds_perjoint[0].q, ds_perjoint[0].q_ref)
print("=== Per-joint (j1: kp=200/kv=2, j2: kp=50/kv=1) ===")
print(f"  Mean tracking error per joint: {err_perjoint.round(4)}")

# %% [markdown]
"""
## Summary
"""

# %%
print("\n=== Tracking Error Summary (mean |q - q_ref|, wrapped) ===")
print(f"  Soft     (kp=30,  kv=0)        : {err_soft.mean():.4f} rad")
print(f"  Default  (kp=100, kv=0)        : {err_default.mean():.4f} rad")
print(f"  Damped   (kp=100, kv=2)        : {err_damped.mean():.4f} rad")
print(f"  Stiff    (kp=200, kv=2)        : {err_stiff.mean():.4f} rad")
print(f"  Per-joint                      : {err_perjoint.mean():.4f} rad")
