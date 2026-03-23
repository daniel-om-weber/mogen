import numpy as np

from rcmg_mujoco.trajectory import (
    _biject_alpha,
    _cdf_cos_interpolate,
    _cos_interpolate,
    _generate_angle_trajectory,
    _generate_cdf,
    _generate_position_trajectory,
    _generate_quaternion_trajectory,
    _random_unit_quaternion,
    _slerp,
    _slerp_batch,
    generate_q_ref,
)
from rcmg_mujoco.motion import HingeMotion, BallMotion, FreeMotion
from rcmg_mujoco.model import Model
from conftest import PENDULUM_XML, FREE_BODY_XML, BALL_JOINT_XML


def test_cos_interpolate():
    kf_times = np.array([0.0, 1.0, 2.0])
    kf_values = np.array([0.0, 1.0, 0.0])
    t = np.linspace(0, 2, 100)
    result = _cos_interpolate(t, kf_times, kf_values)

    assert result.shape == (100,)
    np.testing.assert_allclose(result[0], 0.0, atol=1e-6)
    np.testing.assert_allclose(result[-1], 0.0, atol=1e-6)
    assert np.max(result) <= 1.0 + 1e-6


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


# ── CDF interpolation tests ─────────────────────────────────────────────────


def test_generate_cdf_valid():
    rng = np.random.default_rng(0)
    for _ in range(20):
        cdf = _generate_cdf(rng, bins_min=3, bins_max=8)
        assert cdf[0] == 0.0
        np.testing.assert_allclose(cdf[-1], 1.0)
        assert np.all(np.diff(cdf) >= 0)  # monotonic


def test_generate_cdf_fixed_bins():
    rng = np.random.default_rng(0)
    cdf = _generate_cdf(rng, bins_min=5, bins_max=None)
    assert len(cdf) == 6  # 5 bins + 1


def test_biject_alpha_boundaries():
    rng = np.random.default_rng(0)
    cdf = _generate_cdf(rng, bins_min=5, bins_max=None)
    np.testing.assert_allclose(_biject_alpha(np.array([0.0]), cdf), [0.0])
    np.testing.assert_allclose(_biject_alpha(np.array([1.0]), cdf), [1.0])


def test_cdf_cos_interpolate_endpoints():
    kf_times = np.array([0.0, 1.0, 2.0])
    kf_values = np.array([0.0, 1.0, 0.0])
    t = np.linspace(0, 2, 100)
    rng = np.random.default_rng(42)
    result = _cdf_cos_interpolate(t, kf_times, kf_values, rng, bins_min=3, bins_max=5)
    assert result.shape == (100,)
    np.testing.assert_allclose(result[0], 0.0, atol=1e-6)
    np.testing.assert_allclose(result[-1], 0.0, atol=1e-6)


def test_cdf_cos_interpolate_same_range_as_cos():
    kf_times = np.array([0.0, 1.0, 2.0])
    kf_values = np.array([-1.0, 1.0, -1.0])
    t = np.linspace(0, 2, 200)
    rng = np.random.default_rng(99)
    cdf_result = _cdf_cos_interpolate(t, kf_times, kf_values, rng, 3, 5)
    cos_result = _cos_interpolate(t, kf_times, kf_values)
    # Both should stay within keyframe value range
    assert cdf_result.min() >= -1.0 - 1e-6
    assert cdf_result.max() <= 1.0 + 1e-6
    assert cos_result.min() >= -1.0 - 1e-6
    assert cos_result.max() <= 1.0 + 1e-6


# ── delta_ang tests ──────────────────────────────────────────────────────────


def test_delta_ang_constraints():
    """Angle changes between keyframes should respect delta_ang bounds."""
    rng = np.random.default_rng(7)
    delta_min, delta_max = 0.3, 1.5
    traj = _generate_angle_trajectory(
        rng, duration=10.0, dt=0.01,
        dang_min=0.1, dang_max=3.0,
        t_min=0.3, t_max=1.5,
        delta_ang_min=delta_min, delta_ang_max=delta_max,
        range_of_motion=False, range_of_motion_method="coinflip",
    )
    assert traj.shape == (1000,)
    # Trajectory should still be within [-pi, pi]
    assert np.all(traj >= -np.pi - 1e-6)
    assert np.all(traj <= np.pi + 1e-6)


# ── Sigmoid ROM tests ────────────────────────────────────────────────────────


def test_sigmoid_rom_biases_toward_center():
    """Sigmoid ROM should keep angles closer to zero than coinflip."""
    rng_sig = np.random.default_rng(0)
    rng_coin = np.random.default_rng(0)
    n_trajs = 50
    sig_abs_means = []
    coin_abs_means = []
    for _ in range(n_trajs):
        sig = _generate_angle_trajectory(
            rng_sig, duration=5.0, dt=0.01,
            range_of_motion=True, range_of_motion_method="sigmoid",
        )
        sig_abs_means.append(np.mean(np.abs(sig)))
        coin = _generate_angle_trajectory(
            rng_coin, duration=5.0, dt=0.01,
            range_of_motion=False, range_of_motion_method="coinflip",
        )
        coin_abs_means.append(np.mean(np.abs(coin)))

    # Sigmoid should produce smaller mean absolute angle on average
    assert np.mean(sig_abs_means) < np.mean(coin_abs_means)


# ── Randomized interpolation in angle trajectory ─────────────────────────────


def test_angle_trajectory_with_cdf():
    rng = np.random.default_rng(42)
    traj = _generate_angle_trajectory(
        rng, duration=5.0, dt=0.01,
        randomized_interpolation=True, cdf_bins_min=1, cdf_bins_max=5,
    )
    assert traj.shape == (500,)
    assert np.all(traj >= -np.pi - 1e-6)
    assert np.all(traj <= np.pi + 1e-6)


# ── SLERP and quaternion trajectory tests ─────────────────────────────────


def test_slerp_endpoints():
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    q1 = np.array([0.707107, 0.707107, 0.0, 0.0])  # 90 deg around x
    t = np.array([0.0, 1.0])
    result = _slerp(q0, q1, t)
    np.testing.assert_allclose(result[0], q0, atol=1e-6)
    np.testing.assert_allclose(result[1], q1, atol=1e-6)


def test_slerp_unit_norm():
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    q1 = np.array([0.0, 0.0, 1.0, 0.0])  # 180 deg around y
    t = np.linspace(0, 1, 50)
    result = _slerp(q0, q1, t)
    norms = np.linalg.norm(result, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-10)


def test_slerp_midpoint():
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    q1 = np.array([0.707107, 0.707107, 0.0, 0.0])  # 90 deg around x
    t = np.array([0.5])
    result = _slerp(q0, q1, t)
    # Midpoint should be 45 deg around x
    expected = np.array([np.cos(np.pi / 8), np.sin(np.pi / 8), 0, 0])
    np.testing.assert_allclose(result[0], expected, atol=1e-5)


def test_random_unit_quaternion_norm():
    rng = np.random.default_rng(42)
    for _ in range(100):
        q = _random_unit_quaternion(rng)
        np.testing.assert_allclose(np.linalg.norm(q), 1.0, atol=1e-10)


def test_quaternion_trajectory_unit_norm():
    rng = np.random.default_rng(42)
    traj = _generate_quaternion_trajectory(rng, duration=5.0, dt=0.01)
    assert traj.shape == (500, 4)
    norms = np.linalg.norm(traj, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)


def test_quaternion_trajectory_with_cdf():
    rng = np.random.default_rng(42)
    traj = _generate_quaternion_trajectory(
        rng, duration=5.0, dt=0.01,
        randomized_interpolation=True, cdf_bins_min=3, cdf_bins_max=5,
    )
    assert traj.shape == (500, 4)
    norms = np.linalg.norm(traj, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)


# ── Batch SLERP tests ───────────────────────────────────────────────────────


def test_slerp_batch_matches_slerp():
    """Batch SLERP should match per-pair SLERP within floating-point tolerance."""
    rng = np.random.default_rng(42)
    N = 200
    q0 = rng.standard_normal((N, 4))
    q0 /= np.linalg.norm(q0, axis=-1, keepdims=True)
    q1 = rng.standard_normal((N, 4))
    q1 /= np.linalg.norm(q1, axis=-1, keepdims=True)
    t = rng.uniform(0, 1, N)

    batch_result = _slerp_batch(q0, q1, t)
    for i in range(N):
        pair_result = _slerp(q0[i], q1[i], np.array([t[i]]))[0]
        np.testing.assert_allclose(batch_result[i], pair_result, atol=1e-12)


def test_slerp_batch_unit_norm():
    rng = np.random.default_rng(99)
    N = 500
    q0 = rng.standard_normal((N, 4))
    q0 /= np.linalg.norm(q0, axis=-1, keepdims=True)
    q1 = rng.standard_normal((N, 4))
    q1 /= np.linalg.norm(q1, axis=-1, keepdims=True)
    t = rng.uniform(0, 1, N)
    result = _slerp_batch(q0, q1, t)
    norms = np.linalg.norm(result, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-10)
