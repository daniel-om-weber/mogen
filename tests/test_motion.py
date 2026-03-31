import pytest

import mogen


def test_hinge_motion_defaults():
    m = mogen.HingeMotion()
    assert m.vel_range == (0.2, 3.0)
    assert m.standstill_prob == 0.0
    assert m.delta_ang_min == 0.0
    assert m.delta_ang_max == pytest.approx(2 * 3.141592653589793)
    assert m.range_of_motion is True
    assert m.range_of_motion_method == "uniform"
    assert m.beta_ab_range == (2.0, 2.0)
    assert m.beta_asymmetry_prob == 0.0
    assert m.standstill_log_normal is None


def test_ball_motion_defaults():
    m = mogen.BallMotion()
    assert m.ang_vel_range == (0.2, 2.0)
    assert m.delta_ang_min == 0.0
    assert m.beta_ab_range == (2.0, 2.0)


def test_free_motion_defaults():
    m = mogen.FreeMotion()
    assert m.delta_ang_min == 0.0
    assert m.beta_ab_range == (2.0, 2.0)
    assert m.standstill_log_normal is None


def test_free_motion_physics():
    m = mogen.FreeMotion(translation="physics")
    assert m.translation == "physics"


def test_free_motion_track_requires_lin_vel():
    with pytest.raises(ValueError, match="lin_vel_range must be set"):
        mogen.FreeMotion(translation="track")


def test_free_motion_track_ok():
    m = mogen.FreeMotion(translation="track", lin_vel_range=(0.1, 1.0))
    assert m.lin_vel_range == (0.1, 1.0)


def test_free_motion_invalid_translation():
    with pytest.raises(ValueError, match="translation must be"):
        mogen.FreeMotion(translation="invalid")


def test_uniform_motion(pendulum_xml):
    model = mogen.Model(pendulum_xml)
    motion = mogen.uniform_motion(model, vel_range=(0.5, 3.0))
    assert set(motion.keys()) == {"j1", "j2"}
    assert isinstance(motion["j1"], mogen.HingeMotion)
    assert motion["j1"].vel_range == (0.5, 3.0)


def test_group_motion(pendulum_xml):
    model = mogen.Model(pendulum_xml)
    motion = mogen.group_motion(model, {"j*": mogen.HingeMotion(vel_range=(1.0, 2.0))})
    assert set(motion.keys()) == {"j1", "j2"}


def test_group_motion_unmatched(pendulum_xml):
    model = mogen.Model(pendulum_xml)
    with pytest.raises(ValueError, match="not matched"):
        mogen.group_motion(model, {"j1": mogen.HingeMotion()})
