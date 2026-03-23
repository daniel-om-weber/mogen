import numpy as np

import mogen
from conftest import PENDULUM_XML


def test_save_load_roundtrip(tmp_path):
    model = mogen.Model(PENDULUM_XML)
    motion = mogen.uniform_motion(model)
    sensors = mogen.SensorConfig(imus=["link1"], contact_forces=True)

    gen = mogen.Generator(model, motion=motion, sensors=sensors)
    dataset = gen.generate(n=2, duration=1.0, seed=42)

    path = tmp_path / "test_dataset.h5"
    dataset.save(path)

    loaded = mogen.Dataset.load(path)

    assert len(loaded) == 2

    np.testing.assert_allclose(dataset[0].q, loaded[0].q, atol=1e-6)
    np.testing.assert_allclose(dataset[0].qd, loaded[0].qd, atol=1e-6)
    np.testing.assert_allclose(dataset[0].time, loaded[0].time, atol=1e-6)

    if dataset[0].q_ref is not None:
        np.testing.assert_allclose(dataset[0].q_ref, loaded[0].q_ref, atol=1e-6)

    if dataset[0].imu is not None:
        for body in dataset[0].imu:
            assert body in loaded[0].imu
            for key in dataset[0].imu[body]:
                np.testing.assert_allclose(
                    dataset[0].imu[body][key],
                    loaded[0].imu[body][key],
                    atol=1e-5,
                )

    assert loaded.model_xml is not None
