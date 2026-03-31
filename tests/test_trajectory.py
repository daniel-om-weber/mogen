import numpy as np

from mogen.trajectory import (
    _beta_interpolate,
    _build_beta_cdf,
    _build_beta_cdfs_for_segments,
    _generate_angle_trajectory,
    _generate_position_trajectory,
    _generate_quaternion_trajectory,
    _random_unit_quaternion,
    _sample_standstill_duration,
    _slerp,
    _slerp_batch,
    _warp_alpha_beta,
    generate_q_ref,
)
from mogen.motion import HingeMotion, BallMotion, FreeMotion
from mogen.model import Model
from conftest import PENDULUM_XML, FREE_BODY_XML, BALL_JOINT_XML


# ── Beta CDF tests ──────────────────────────────────────────────────────────


def test_beta_cdf_identity():
    """Beta(1,1) should be the identity (linear)."""
    cdf = _build_beta_cdf(1.0, 1.0)
    x = np.linspace(0, 1, len(cdf))
    np.testing.assert_allclose(cdf, x, atol=1e-6)


def test_beta_cdf_approx_cosine():
    """Beta(2,2) should closely approximate cosine warp."""
    cdf = _build_beta_cdf(2.0, 2.0)
    x = np.linspace(0, 1, len(cdf))
    cos_warp = 0.5 * (1 - np.cos(np.pi * x))
    np.testing.assert_allclose(cdf, cos_warp, atol=0.02)


def test_beta_cdf_boundaries():
    """CDF should be 0 at start and 1 at end for all parameter values."""
    for a, b in [(0.1, 0.1), (0.5, 3.0), (5.0, 5.0), (10.0, 0.3)]:
        cdf = _build_beta_cdf(a, b)
        assert cdf[0] == 0.0
        np.testing.assert_allclose(cdf[-1], 1.0)
        assert np.all(np.diff(cdf) >= 0)  # monotonic


def test_beta_cdf_symmetric():
    """Beta(a,a) should be symmetric around 0.5."""
    for a in [0.5, 2.0, 5.0]:
        cdf = _build_beta_cdf(a, a)
        np.testing.assert_allclose(cdf[128], 0.5, atol=0.01)


# ── Beta interpolation tests ────────────────────────────────────────────────


def test_beta_interpolate_endpoints():
    kf_times = np.array([0.0, 1.0, 2.0])
    kf_values = np.array([0.0, 1.0, 0.0])
    t = np.linspace(0, 2, 100)
    rng = np.random.default_rng(42)
    result = _beta_interpolate(t, kf_times, kf_values, rng)

    assert result.shape == (100,)
    np.testing.assert_allclose(result[0], 0.0, atol=1e-6)
    np.testing.assert_allclose(result[-1], 0.0, atol=1e-6)
    assert np.max(result) <= 1.0 + 1e-6


def test_beta_interpolate_stays_in_range():
    kf_times = np.array([0.0, 1.0, 2.0])
    kf_values = np.array([-1.0, 1.0, -1.0])
    t = np.linspace(0, 2, 200)
    rng = np.random.default_rng(99)
    result = _beta_interpolate(t, kf_times, kf_values, rng)
    assert result.min() >= -1.0 - 1e-6
    assert result.max() <= 1.0 + 1e-6


# ── Angle trajectory tests ──────────────────────────────────────────────────


def test_angle_trajectory_shape():
    rng = np.random.default_rng(0)
    traj = _generate_angle_trajectory(rng, duration=5.0, dt=0.01)
    assert traj.shape == (500,)


def test_angle_trajectory_within_pi():
    rng = np.random.default_rng(1)
    traj = _generate_angle_trajectory(
        rng, duration=5.0, dt=0.01, dang_min=0.5, dang_max=2.0
    )
    assert np.all(traj >= -np.pi - 1e-6)
    assert np.all(traj <= np.pi + 1e-6)


def test_angle_trajectory_with_beta():
    rng = np.random.default_rng(42)
    traj = _generate_angle_trajectory(
        rng, duration=5.0, dt=0.01,
        ab_range=(0.1, 10.0), asymmetry_prob=0.3,
    )
    assert traj.shape == (500,)
    assert np.all(traj >= -np.pi - 1e-6)
    assert np.all(traj <= np.pi + 1e-6)


# ── Position trajectory tests ───────────────────────────────────────────────


def test_position_trajectory_shape():
    rng = np.random.default_rng(0)
    traj = _generate_position_trajectory(
        rng, duration=5.0, dt=0.01, pos_min=-1.0, pos_max=1.0
    )
    assert traj.shape == (500,)


# ── Standstill tests ────────────────────────────────────────────────────────


def test_standstill():
    rng = np.random.default_rng(0)
    traj = _generate_angle_trajectory(
        rng, duration=2.0, dt=0.01, standstill_prob=1.0
    )
    assert np.std(traj) < 0.5


# ── generate_q_ref tests ────────────────────────────────────────────────────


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

    quats = q_ref[:, 3:7]
    norms = np.linalg.norm(quats, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    np.testing.assert_allclose(q_ref[:, :3], 0.0)


def test_generate_q_ref_ball():
    motion = {"j_ball": BallMotion()}
    joint_info = [
        {"name": "j_ball", "type": "ball", "qpos_adr": 0, "qpos_width": 4},
    ]
    rng = np.random.default_rng(42)
    q_ref = generate_q_ref(motion, joint_info, duration=2.0, dt=0.01, rng=rng)
    assert q_ref.shape == (200, 4)

    norms = np.linalg.norm(q_ref, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)


# ── delta_ang tests ──────────────────────────────────────────────────────────


def test_delta_ang_constraints():
    rng = np.random.default_rng(7)
    traj = _generate_angle_trajectory(
        rng, duration=10.0, dt=0.01,
        dang_min=0.1, dang_max=3.0,
        t_min=0.3, t_max=1.5,
        delta_ang_min=0.3, delta_ang_max=1.5,
        range_of_motion=False, range_of_motion_method="coinflip",
    )
    assert traj.shape == (1000,)
    assert np.all(traj >= -np.pi - 1e-6)
    assert np.all(traj <= np.pi + 1e-6)


# ── Sigmoid ROM tests ────────────────────────────────────────────────────────


def test_sigmoid_rom_biases_toward_center():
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

    assert np.mean(sig_abs_means) < np.mean(coin_abs_means)


# ── SLERP and quaternion trajectory tests ────────────────────────────────────


def test_slerp_endpoints():
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    q1 = np.array([0.707107, 0.707107, 0.0, 0.0])
    t = np.array([0.0, 1.0])
    result = _slerp(q0, q1, t)
    np.testing.assert_allclose(result[0], q0, atol=1e-6)
    np.testing.assert_allclose(result[1], q1, atol=1e-6)


def test_slerp_unit_norm():
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    q1 = np.array([0.0, 0.0, 1.0, 0.0])
    t = np.linspace(0, 1, 50)
    result = _slerp(q0, q1, t)
    norms = np.linalg.norm(result, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-10)


def test_slerp_midpoint():
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    q1 = np.array([0.707107, 0.707107, 0.0, 0.0])
    t = np.array([0.5])
    result = _slerp(q0, q1, t)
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


def test_quaternion_trajectory_with_beta():
    rng = np.random.default_rng(42)
    traj = _generate_quaternion_trajectory(
        rng, duration=5.0, dt=0.01,
        ab_range=(0.1, 10.0), asymmetry_prob=0.3,
    )
    assert traj.shape == (500, 4)
    norms = np.linalg.norm(traj, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)


# ── Batch SLERP tests ───────────────────────────────────────────────────────


def test_slerp_batch_matches_slerp():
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


# ── Beta CDF shape diversity tests ──────────────────────────────────────────


def test_beta_cdf_bang_bang_shape():
    """Beta(0.3, 0.3) should have steep edges and flat middle (bang-bang)."""
    cdf = _build_beta_cdf(0.3, 0.3)
    # Slope at edges should be much steeper than at midpoint
    slope_start = (cdf[5] - cdf[0]) / (5 / 255)
    slope_mid = (cdf[130] - cdf[126]) / (4 / 255)
    assert slope_start > 3 * slope_mid


def test_beta_cdf_min_jerk_shape():
    """Beta(5, 5) should have flat edges and steep middle (minimum-jerk)."""
    cdf = _build_beta_cdf(5.0, 5.0)
    slope_start = (cdf[5] - cdf[0]) / (5 / 255)
    slope_mid = (cdf[130] - cdf[126]) / (4 / 255)
    assert slope_mid > 10 * slope_start


def test_beta_cdf_asymmetric():
    """Beta(0.5, 3) should be front-loaded (fast start, slow end)."""
    cdf = _build_beta_cdf(0.5, 3.0)
    # At alpha=0.25, more than 50% of travel should be done
    assert cdf[64] > 0.5


def test_beta_cdf_extreme_params():
    """Extreme parameters should still produce valid CDFs."""
    for a, b in [(0.1, 0.1), (0.1, 10.0), (10.0, 0.1), (10.0, 10.0)]:
        cdf = _build_beta_cdf(a, b)
        assert cdf[0] == 0.0
        np.testing.assert_allclose(cdf[-1], 1.0)
        assert np.all(np.diff(cdf) >= -1e-10)  # monotonic


# ── Per-segment CDF building and asymmetry ──────────────────────────────────


def test_build_beta_cdfs_for_segments_shape():
    rng = np.random.default_rng(0)
    tables = _build_beta_cdfs_for_segments(rng, 10, (0.1, 10.0), 0.3)
    assert tables.shape == (10, 256)
    for s in range(10):
        assert tables[s, 0] == 0.0
        np.testing.assert_allclose(tables[s, -1], 1.0)


def test_build_beta_cdfs_segments_diversity():
    """Different segments should get different CDF shapes."""
    rng = np.random.default_rng(42)
    tables = _build_beta_cdfs_for_segments(rng, 50, (0.1, 10.0), 0.3)
    # CDF values at midpoint should vary across segments
    mid_values = tables[:, 128]
    assert mid_values.std() > 0.05


def test_build_beta_cdfs_asymmetry_prob():
    """With asymmetry_prob=1.0, all segments should have asymmetric CDFs."""
    rng = np.random.default_rng(0)
    tables = _build_beta_cdfs_for_segments(rng, 50, (0.1, 10.0), 1.0)
    mid_values = tables[:, 128]
    # Asymmetric CDFs don't have CDF(0.5) = 0.5 in general
    # At least some should deviate significantly from 0.5
    assert np.any(np.abs(mid_values - 0.5) > 0.1)


def test_build_beta_cdfs_symmetric_when_no_asymmetry():
    """With asymmetry_prob=0.0, all CDFs should be symmetric (a=b)."""
    rng = np.random.default_rng(0)
    tables = _build_beta_cdfs_for_segments(rng, 20, (0.1, 10.0), 0.0)
    # Symmetric Beta CDF always has CDF(0.5) = 0.5
    mid_values = tables[:, 128]
    np.testing.assert_allclose(mid_values, 0.5, atol=0.02)


# ── Warp alpha vectorized ───────────────────────────────────────────────────


def test_warp_alpha_beta_boundaries():
    """Warping alpha=0 and alpha=1 should return 0 and 1."""
    rng = np.random.default_rng(0)
    tables = _build_beta_cdfs_for_segments(rng, 3, (0.1, 10.0), 0.3)
    seg_idx = np.array([0, 1, 2])
    alpha_zero = np.array([0.0, 0.0, 0.0])
    alpha_one = np.array([1.0, 1.0, 1.0])
    np.testing.assert_allclose(_warp_alpha_beta(seg_idx, alpha_zero, tables), 0.0, atol=1e-6)
    np.testing.assert_allclose(_warp_alpha_beta(seg_idx, alpha_one, tables), 1.0, atol=1e-6)


def test_warp_alpha_beta_monotonic():
    """Warped alpha should be monotonically increasing for each segment."""
    rng = np.random.default_rng(0)
    tables = _build_beta_cdfs_for_segments(rng, 1, (0.1, 10.0), 0.0)
    alpha = np.linspace(0, 1, 100)
    seg_idx = np.zeros(100, dtype=int)
    warped = _warp_alpha_beta(seg_idx, alpha, tables)
    assert np.all(np.diff(warped) >= -1e-10)


# ── Standstill log-normal duration ──────────────────────────────────────────


def test_sample_standstill_duration_uniform():
    """Without log_normal, should sample uniformly from [t_min, t_max]."""
    rng = np.random.default_rng(0)
    durations = [_sample_standstill_duration(rng, 1.0, 5.0, None) for _ in range(1000)]
    durations = np.array(durations)
    assert np.all(durations >= 1.0)
    assert np.all(durations <= 5.0)
    # Uniform should have roughly equal density across range
    assert np.mean(durations) > 2.5
    assert np.mean(durations) < 3.5


def test_sample_standstill_duration_log_normal():
    """With log_normal, should concentrate near center with long tail."""
    rng = np.random.default_rng(0)
    durations = [_sample_standstill_duration(rng, 0.3, 30.0, (1.0, 0.8)) for _ in range(1000)]
    durations = np.array(durations)
    assert np.all(durations >= 0.3)
    assert np.all(durations <= 30.0)
    # Median should be near 1.0 (the center)
    assert np.median(durations) > 0.5
    assert np.median(durations) < 2.0
    # Should have some long pauses in the tail
    assert np.max(durations) > 5.0


def test_sample_standstill_duration_log_normal_clips():
    """Log-normal should respect the clip bounds."""
    rng = np.random.default_rng(0)
    # Very high center with tight bounds should clip
    durations = [_sample_standstill_duration(rng, 1.0, 2.0, (10.0, 0.5)) for _ in range(100)]
    durations = np.array(durations)
    assert np.all(durations >= 1.0)
    assert np.all(durations <= 2.0)


# ── Standstill in trajectory with log-normal ────────────────────────────────


def test_angle_trajectory_standstill_log_normal():
    """Trajectory with standstill_log_normal should produce pauses."""
    rng = np.random.default_rng(42)
    traj = _generate_angle_trajectory(
        rng, duration=10.0, dt=0.01,
        standstill_prob=0.5,
        standstill_t_min=0.3, standstill_t_max=30.0,
        standstill_log_normal=(1.0, 0.8),
    )
    assert traj.shape == (1000,)
    # With high standstill_prob, there should be segments of constant value
    diffs = np.abs(np.diff(traj))
    zero_diffs = np.sum(diffs < 1e-10)
    assert zero_diffs > 50  # at least some standstill timesteps


# ── Position trajectory with beta ───────────────────────────────────────────


def test_position_trajectory_with_beta():
    rng = np.random.default_rng(42)
    traj = _generate_position_trajectory(
        rng, duration=5.0, dt=0.01,
        pos_min=-1.0, pos_max=1.0,
        ab_range=(0.1, 10.0), asymmetry_prob=0.3,
    )
    assert traj.shape == (500,)
    assert traj.min() >= -1.0 - 0.1  # slight overshoot possible from interpolation
    assert traj.max() <= 1.0 + 0.1
