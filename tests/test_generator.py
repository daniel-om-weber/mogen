import numpy as np

import mogen
from conftest import PENDULUM_XML


def test_generator_basic():
    model = mogen.Model(PENDULUM_XML)
    motion = mogen.uniform_motion(model, vel_range=(0.5, 3.0))
    sensors = mogen.SensorConfig(imus=["link1"])

    gen = mogen.Generator(model, motion=motion, sensors=sensors)
    dataset = gen.generate(n=2, duration=2.0, seed=42)

    assert len(dataset) == 2
    assert dataset[0].q.shape[0] == 200  # 2.0 / 0.01
    assert dataset[0].q.shape[1] == model.nq
    assert dataset[0].q_ref is not None
    assert dataset[0].imu is not None
    assert "link1" in dataset[0].imu
    assert "acc" in dataset[0].imu["link1"]
    assert "gyr" in dataset[0].imu["link1"]


def test_generator_deterministic():
    model = mogen.Model(PENDULUM_XML)
    motion = mogen.uniform_motion(model)

    gen = mogen.Generator(model, motion=motion)
    d1 = gen.generate(n=1, duration=1.0, seed=123)
    d2 = gen.generate(n=1, duration=1.0, seed=123)

    np.testing.assert_array_equal(d1[0].q, d2[0].q)


def test_generator_batches():
    model = mogen.Model(PENDULUM_XML)
    motion = mogen.uniform_motion(model)
    gen = mogen.Generator(model, motion=motion)

    batches = list(gen.batches(n=5, batch_size=2, duration=1.0, seed=0))
    assert len(batches) == 3  # 2 + 2 + 1
    assert len(batches[0]) == 2
    assert len(batches[1]) == 2
    assert len(batches[2]) == 1
