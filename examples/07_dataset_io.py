# %% [markdown]
"""
# Dataset I/O

Demonstrates saving and loading datasets, batch generation, and
saving batches to a folder. Also shows how to inspect the HDF5 file
structure directly.
"""

# %%
import tempfile
from pathlib import Path

import numpy as np
import mogen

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

model = mogen.Model(PENDULUM_XML)
motion = mogen.uniform_motion(model)
sensors = mogen.SensorConfig(imus=["link1"], contact_forces=True)
gen = mogen.Generator(model, motion=motion, sensors=sensors)

# %% [markdown]
"""
## Save and load roundtrip
"""

# %%
dataset = gen.generate(n=5, duration=3.0, seed=42)

with tempfile.TemporaryDirectory() as tmpdir:
    path = Path(tmpdir) / "dataset.h5"

    # Save
    dataset.save(path)
    print(f"Saved {len(dataset)} trajectories to {path.name}")
    print(f"File size: {path.stat().st_size / 1024:.1f} KB")

    # Load
    loaded = mogen.Dataset.load(path)
    print(f"Loaded {len(loaded)} trajectories")

    # Verify arrays match within float32 tolerance
    for i in range(len(dataset)):
        np.testing.assert_allclose(dataset[i].q, loaded[i].q, atol=1e-6)
        np.testing.assert_allclose(dataset[i].qd, loaded[i].qd, atol=1e-6)
        np.testing.assert_allclose(dataset[i].q_ref, loaded[i].q_ref, atol=1e-6)
    print("All arrays match within tolerance")

# %% [markdown]
"""
## Model XML recovery

The dataset stores the model XML, so you can reconstruct the model
from a saved file.
"""

# %%
with tempfile.TemporaryDirectory() as tmpdir:
    path = Path(tmpdir) / "with_xml.h5"
    dataset.save(path)
    loaded = mogen.Dataset.load(path)

    print(f"model_xml present: {loaded.model_xml is not None}")
    print(f"XML starts with: {loaded.model_xml[:50].strip()!r}...")

    # Reconstruct the model from the saved XML
    recovered_model = mogen.Model(loaded.model_xml)
    print(f"Recovered model — joints: {recovered_model.joints}, nq={recovered_model.nq}")

# %% [markdown]
"""
## Batch generation with `Generator.batches()`

Memory-efficient generation: yields `Dataset` chunks instead of
building everything in memory at once.
"""

# %%
print("\n=== Batch generation ===")
total_trajs = 0
for i, batch in enumerate(gen.batches(n=12, batch_size=5, duration=2.0, seed=0)):
    print(f"  Batch {i}: {len(batch)} trajectories, q shape={batch[0].q.shape}")
    total_trajs += len(batch)

print(f"Total trajectories: {total_trajs}")

# %% [markdown]
"""
## Save batches to folder with `Generator.to_folder()`

Generates and saves trajectories in batches, creating one HDF5 file
per batch.
"""

# %%
with tempfile.TemporaryDirectory() as tmpdir:
    folder = Path(tmpdir) / "batches"
    gen.to_folder(folder, n=12, duration=2.0, seed=0, batch_size=5)

    h5_files = sorted(folder.glob("*.h5"))
    print(f"\nSaved to folder: {len(h5_files)} files")
    for f in h5_files:
        ds = mogen.Dataset.load(f)
        print(f"  {f.name}: {len(ds)} trajectories, {f.stat().st_size / 1024:.1f} KB")

# %% [markdown]
"""
## Inspect HDF5 structure directly

Under the hood, datasets are stored as HDF5 files. You can use `h5py`
to inspect the structure.
"""

# %%
import h5py

with tempfile.TemporaryDirectory() as tmpdir:
    path = Path(tmpdir) / "inspect.h5"
    dataset.save(path)

    with h5py.File(path, "r") as f:
        print(f"\nHDF5 top-level attributes:")
        for key, val in f.attrs.items():
            display = val if key != "model_xml" else f"{val[:40]}..."
            print(f"  {key}: {display}")

        print(f"\nHDF5 groups: {list(f.keys())}")

        # Inspect first trajectory group
        g = f["traj_0000"]
        print(f"\ntraj_0000 datasets:")
        def _print_tree(group, indent=2):
            for key in group:
                item = group[key]
                if isinstance(item, h5py.Dataset):
                    print(f"{' ' * indent}{key}: shape={item.shape}, dtype={item.dtype}")
                else:
                    print(f"{' ' * indent}{key}/")
                    _print_tree(item, indent + 2)

        _print_tree(g)
