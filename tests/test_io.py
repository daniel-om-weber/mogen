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


def test_sample_h5_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    T = 100

    segments = {
        "seg2": mogen.SegmentData(
            acc=rng.standard_normal((T, 3)).astype(np.float32),
            gyr=rng.standard_normal((T, 3)).astype(np.float32),
            q=rng.standard_normal((T, 4)).astype(np.float32),
        ),
        "seg3": mogen.SegmentData(
            acc=rng.standard_normal((T, 3)).astype(np.float32),
            gyr=rng.standard_normal((T, 3)).astype(np.float32),
            q=rng.standard_normal((T, 4)).astype(np.float32),
            dof=1,
            joint_axes=np.array([0.0, 0.0, 1.0], dtype=np.float32),
        ),
        "seg4": mogen.SegmentData(
            acc=rng.standard_normal((T, 3)).astype(np.float32),
            gyr=rng.standard_normal((T, 3)).astype(np.float32),
            q=rng.standard_normal((T, 4)).astype(np.float32),
            dof=2,
            joint_axes=np.array([1, 0, 0, 0, 1, 0], dtype=np.float32),
        ),
    }
    dt = np.float32(0.01)

    path = tmp_path / "sample.h5"
    mogen.save_sample_h5(path, dt, segments)
    dt_loaded, seg_loaded = mogen.load_sample_h5(path)

    assert np.isclose(dt, dt_loaded, atol=1e-7)
    assert list(seg_loaded.keys()) == ["seg2", "seg3", "seg4"]

    for seg in segments:
        np.testing.assert_array_equal(segments[seg].acc, seg_loaded[seg].acc)
        np.testing.assert_array_equal(segments[seg].gyr, seg_loaded[seg].gyr)
        np.testing.assert_array_equal(segments[seg].q, seg_loaded[seg].q)
        assert segments[seg].dof == seg_loaded[seg].dof
        if segments[seg].joint_axes is not None:
            np.testing.assert_array_equal(
                segments[seg].joint_axes, seg_loaded[seg].joint_axes
            )
        else:
            assert seg_loaded[seg].joint_axes is None
