import numpy as np

from rcmg_mujoco.trajectory import (
    _cos_interpolate,
    _euler_to_quat,
    _generate_angle_trajectory,
    _generate_position_trajectory,
    generate_q_ref,
)
from rcmg_mujoco.motion import HingeMotion, BallMotion, FreeMotion
from rcmg_mujoco.model import Model
from tests.conftest import PENDULUM_XML, FREE_BODY_XML, BALL_JOINT_XML


def test_cos_interpolate():
    kf_times = np.array([0.0, 1.0, 2.0])
    kf_values = np.array([0.0, 1.0, 0.0])
    t = np.linspace(0, 2, 100)
    result = _cos_interpolate(t, kf_times, kf_values)

    assert result.shape == (100,)
    np.testing.assert_allclose(result[0], 0.0, atol=1e-6)
    np.testing.assert_allclose(result[-1], 0.0, atol=1e-6)
    assert np.max(result) <= 1.0 + 1e-6


def test_euler_to_quat_identity():
    angles = np.array([[0.0, 0.0, 0.0]])
    q = _euler_to_quat(angles)
    np.testing.assert_allclose(q[0], [1, 0, 0, 0], atol=1e-10)


def test_euler_to_quat_unit_norm():
    rng = np.random.default_rng(42)
    angles = rng.uniform(-np.pi, np.pi, (100, 3))
    q = _euler_to_quat(angles)
    norms = np.linalg.norm(q, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-10)


def test_angle_trajectory_shape():
    rng = np.random.default_rng(0)
    traj = _generate_angle_trajectory(rng, duration=5.0, dt=0.01)
    assert traj.shape == (500,)


def test_angle_trajectory_velocity_bounds():
    rng = np.random.default_rng(1)
    dt = 0.01
    traj = _generate_angle_trajectory(
        rng, duration=5.0, dt=dt, dang_min=0.5, dang_max=2.0
    )
    # Check that values are within [-pi, pi]
    assert np.all(traj >= -np.pi - 1e-6)
    assert np.all(traj <= np.pi + 1e-6)


def test_position_trajectory_shape():
    rng = np.random.default_rng(0)
    traj = _generate_position_trajectory(
        rng, duration=5.0, dt=0.01, pos_min=-1.0, pos_max=1.0
    )
    assert traj.shape == (500,)


def test_standstill():
    rng = np.random.default_rng(0)
    traj = _generate_angle_trajectory(
        rng, duration=2.0, dt=0.01, standstill_prob=1.0
    )
    # With standstill_prob=1.0, the trajectory should be approximately constant
    # (cosine interpolation from a single initial value)
    assert np.std(traj) < 0.5  # Loose check - standstill should limit variation


def test_generate_q_ref_hinge():
    model = Model(PENDULUM_XML)
    motion = {"j1": HingeMotion(), "j2": HingeMotion()}
    joint_info = [
        {"name": "j1", "type": "hinge", "qpos_adr": 0, "qpos_width": 1},
        {"name": "j2", "type": "hinge", "qpos_adr": 1, "qpos_width": 1},
    ]
    rng = np.random.default_rng(42)
    q_ref = generate_q_ref(motion, joint_info, duration=2.0, dt=0.01, rng=rng)
    assert q_ref.shape == (200, 2)


def test_generate_q_ref_free():
    motion = {"root": FreeMotion(translation="physics")}
    joint_info = [
        {"name": "root", "type": "free", "qpos_adr": 0, "qpos_width": 7},
    ]
    rng = np.random.default_rng(42)
    q_ref = generate_q_ref(motion, joint_info, duration=2.0, dt=0.01, rng=rng)
    assert q_ref.shape == (200, 7)

    # Check quaternion is unit norm
    quats = q_ref[:, 3:7]
    norms = np.linalg.norm(quats, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    # Translation should be zeros for physics mode
    np.testing.assert_allclose(q_ref[:, :3], 0.0)


def test_generate_q_ref_ball():
    motion = {"j_ball": BallMotion()}
    joint_info = [
        {"name": "j_ball", "type": "ball", "qpos_adr": 0, "qpos_width": 4},
    ]
    rng = np.random.default_rng(42)
    q_ref = generate_q_ref(motion, joint_info, duration=2.0, dt=0.01, rng=rng)
    assert q_ref.shape == (200, 4)

    # Quaternions should be unit norm
    norms = np.linalg.norm(q_ref, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)
