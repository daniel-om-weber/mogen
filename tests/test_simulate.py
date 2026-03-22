import numpy as np

import rcmg_mujoco as rm
from conftest import PENDULUM_XML, FREE_BODY_XML, BALL_SLIDES_XML, MULTI_FREE_XML


def test_simulate_constant_reference():
    """A constant q_ref should lead to convergence near the reference."""
    model = rm.Model(PENDULUM_XML)
    T = 200
    q_ref = np.zeros((T, 2))
    q_ref[:, 0] = 0.3  # constant angle for j1
    q_ref[:, 1] = -0.2  # constant angle for j2

    traj, _, _ = rm.simulate(model, q_ref)

    assert traj.q.shape == (T, 2)
    assert traj.qd.shape == (T, 2)

    # After some time, should converge near reference
    np.testing.assert_allclose(traj.q[-1], q_ref[-1], atol=0.15)


def test_simulate_free_joint_gravity():
    """Free joint body should fall under gravity when translation='physics'."""
    model = rm.Model(FREE_BODY_XML)
    model.add_ground(z=0.0)
    T = 100
    nq = model.nq  # 7 for free joint

    # Reference: hold orientation, zero translation (physics drives it)
    q_ref = np.zeros((T, nq))
    q_ref[:, 2] = 1.0  # z=1 initial pos
    q_ref[:, 3] = 1.0  # w=1 (identity quat)

    motion = {"root": rm.FreeMotion(translation="physics")}
    traj, _, _ = rm.simulate(model, q_ref, motion=motion)

    # The body should have fallen (z position decreased)
    initial_z = traj.q[0, 2]
    final_z = traj.q[-1, 2]
    assert final_z < initial_z


def test_simulate_ball_slides():
    """Ball + slides body should track reference position and orientation."""
    model = rm.Model(BALL_SLIDES_XML)
    T = 200
    nq = model.nq  # 7: 3 slides + 4 ball quat

    # Reference: slides at specific positions, ball at identity quaternion
    q_ref = np.zeros((T, nq))
    q_ref[:, 0] = 0.1   # x = 0.1
    q_ref[:, 1] = 0.0   # y = 0
    q_ref[:, 2] = 1.0   # z = 1
    q_ref[:, 3] = 1.0   # quat w = 1 (identity)

    traj, _, _ = rm.simulate(model, q_ref)

    # Position should converge near reference
    np.testing.assert_allclose(traj.q[-1, :3], q_ref[-1, :3], atol=0.2)
    # Quaternion w should remain close to 1
    assert traj.q[-1, 3] > 0.9


def test_simulate_records_shapes():
    model = rm.Model(PENDULUM_XML)
    T = 50
    q_ref = np.zeros((T, 2))

    sensors = rm.SensorConfig(
        body_positions=True,
        body_orientations=True,
        contact_forces=True,
    )
    traj, body_pos, body_quat = rm.simulate(model, q_ref, sensors=sensors)

    assert traj.time.shape == (T,)
    assert traj.q.shape == (T, 2)
    assert body_pos.shape == (T, model.mj_model.nbody, 3)
    assert body_quat.shape == (T, model.mj_model.nbody, 4)
    assert traj.contact_forces.shape == (T, model.mj_model.nbody, 6)


def test_simulate_thread_safety():
    """simulate_batch with workers should not mutate the original model."""
    model = rm.Model(FREE_BODY_XML)
    T = 50
    nq = model.nq
    q_ref = np.zeros((T, nq))
    q_ref[:, 2] = 1.0
    q_ref[:, 3] = 1.0

    orig_stiffness = model.mj_model.jnt_stiffness.copy()
    orig_damping = model.mj_model.dof_damping.copy()

    motion = {"root": rm.FreeMotion(translation="physics")}
    results = rm.simulate_batch(
        model, [q_ref, q_ref], motion=motion, n_workers=2
    )

    assert len(results) == 2
    np.testing.assert_array_equal(model.mj_model.jnt_stiffness, orig_stiffness)
    np.testing.assert_array_equal(model.mj_model.dof_damping, orig_damping)


def test_simulate_multiple_free_joints():
    """Both free joint bodies should fall under gravity independently."""
    model = rm.Model(MULTI_FREE_XML)
    T = 100
    nq = model.nq  # 14 for two free joints

    q_ref = np.zeros((T, nq))
    # Body 1: pos (0,0,2), identity quat
    q_ref[:, 2] = 2.0
    q_ref[:, 3] = 1.0
    # Body 2: pos (1,0,2), identity quat
    q_ref[:, 7] = 1.0
    q_ref[:, 9] = 2.0
    q_ref[:, 10] = 1.0

    motion = {
        "root1": rm.FreeMotion(translation="physics"),
        "root2": rm.FreeMotion(translation="physics"),
    }
    traj, _, _ = rm.simulate(model, q_ref, motion=motion)

    # Both bodies should have fallen
    assert traj.q[-1, 2] < 2.0   # body1 z
    assert traj.q[-1, 9] < 2.0   # body2 z
