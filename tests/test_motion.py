import pytest

import rcmg_mujoco as rm


def test_hinge_motion_defaults():
    m = rm.HingeMotion()
    assert m.vel_range == (0.2, 3.0)
    assert m.standstill_prob == 0.0
    assert m.delta_ang_min == 0.0
    assert m.delta_ang_max == pytest.approx(2 * 3.141592653589793)
    assert m.range_of_motion is True
    assert m.range_of_motion_method == "uniform"
    assert m.randomized_interpolation is False
    assert m.cdf_bins_min == 5
    assert m.cdf_bins_max is None


def test_ball_motion_defaults():
    m = rm.BallMotion()
    assert m.ang_vel_range == (0.2, 2.0)
    assert m.delta_ang_min == 0.0
    assert m.randomized_interpolation is False


def test_free_motion_defaults():
    m = rm.FreeMotion()
    assert m.delta_ang_min == 0.0
    assert m.randomized_interpolation is False
    assert m.cdf_bins_min == 5


def test_free_motion_physics():
    m = rm.FreeMotion(translation="physics")
    assert m.translation == "physics"


def test_free_motion_track_requires_lin_vel():
    with pytest.raises(ValueError, match="lin_vel_range must be set"):
        rm.FreeMotion(translation="track")


def test_free_motion_track_ok():
    m = rm.FreeMotion(translation="track", lin_vel_range=(0.1, 1.0))
    assert m.lin_vel_range == (0.1, 1.0)


def test_free_motion_invalid_translation():
    with pytest.raises(ValueError, match="translation must be"):
        rm.FreeMotion(translation="invalid")


def test_uniform_motion(pendulum_xml):
    model = rm.Model(pendulum_xml)
    motion = rm.uniform_motion(model, vel_range=(0.5, 3.0))
    assert set(motion.keys()) == {"j1", "j2"}
    assert isinstance(motion["j1"], rm.HingeMotion)
    assert motion["j1"].vel_range == (0.5, 3.0)


def test_group_motion(pendulum_xml):
    model = rm.Model(pendulum_xml)
    motion = rm.group_motion(model, {"j*": rm.HingeMotion(vel_range=(1.0, 2.0))})
    assert set(motion.keys()) == {"j1", "j2"}


def test_group_motion_unmatched(pendulum_xml):
    model = rm.Model(pendulum_xml)
    with pytest.raises(ValueError, match="not matched"):
        rm.group_motion(model, {"j1": rm.HingeMotion()})
