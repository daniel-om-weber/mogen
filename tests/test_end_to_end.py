import numpy as np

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


def test_end_to_end(tmp_path):
    model = mogen.Model(PENDULUM_WITH_FOOT_XML)
    model.add_ground()
    model.add_contact_geom("foot", "sphere", size=(0.02,), pos=(0, 0, -0.5))

    motion = mogen.uniform_motion(model, vel_range=(0.5, 3.0))
    sensors = mogen.SensorConfig(imus=["link1"], contact_forces=True)

    gen = mogen.Generator(model, motion=motion, sensors=sensors)
    dataset = gen.generate(n=5, duration=5.0, seed=42)

    assert len(dataset) == 5
    assert dataset[0].q.shape == (500, model.nq)
    assert "link1" in dataset[0].imu
    assert dataset[0].contact_forces is not None

    path = tmp_path / "test_dataset.h5"
    dataset.save(path)
    loaded = mogen.Dataset.load(path)
    np.testing.assert_allclose(dataset[0].q, loaded[0].q, atol=1e-6)
