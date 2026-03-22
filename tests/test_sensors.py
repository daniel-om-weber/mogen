import numpy as np

from rcmg_mujoco.sensors import compute_sensors


def test_static_body_accelerometer():
    """A static body should read gravity in its local frame."""
    T = 100
    dt = 0.01
    nbody = 2

    # Body at rest, identity orientation
    body_pos = np.zeros((T, nbody, 3))
    body_pos[:, 1, 2] = 1.0  # body 1 at z=1

    body_quat = np.zeros((T, nbody, 4))
    body_quat[:, :, 0] = 1.0  # identity quaternion [w=1, x=0, y=0, z=0]

    sensors = compute_sensors(body_pos, body_quat, dt, imu_body_ids=[1])

    acc = sensors[1]["acc"]
    gyr = sensors[1]["gyr"]

    # Accelerometer should read gravity rotated to local frame
    # With identity orientation, local frame = world frame
    # gravity = [0, 0, -9.81], so acc should be [0, 0, -9.81]
    np.testing.assert_allclose(acc[T // 2], [0, 0, -9.81], atol=0.1)

    # Gyroscope should be near zero for static body
    np.testing.assert_allclose(gyr[T // 2], [0, 0, 0], atol=1e-6)


def test_sensor_shapes():
    T = 50
    nbody = 3
    dt = 0.01

    body_pos = np.zeros((T, nbody, 3))
    body_quat = np.tile(np.array([1, 0, 0, 0], dtype=float), (T, nbody, 1))

    sensors = compute_sensors(body_pos, body_quat, dt, imu_body_ids=[0, 2])

    assert 0 in sensors
    assert 2 in sensors
    assert sensors[0]["acc"].shape == (T, 3)
    assert sensors[0]["gyr"].shape == (T, 3)
    assert sensors[2]["acc"].shape == (T, 3)
    assert sensors[2]["gyr"].shape == (T, 3)
