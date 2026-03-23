import mogen


def test_model_from_xml(pendulum_xml):
    model = mogen.Model(pendulum_xml)
    assert model.nq == 2
    assert model.nv == 2
    assert set(model.joints) == {"j1", "j2"}
    assert model.joint_type == {"j1": "hinge", "j2": "hinge"}


def test_model_bodies(pendulum_xml):
    model = mogen.Model(pendulum_xml)
    assert "link1" in model.bodies
    assert "link2" in model.bodies


def test_add_ground(pendulum_xml):
    model = mogen.Model(pendulum_xml)
    ngeom_before = model.mj_model.ngeom
    model.add_ground()
    assert model.mj_model.ngeom == ngeom_before + 1


def test_add_contact_geom(pendulum_xml):
    model = mogen.Model(pendulum_xml)
    ngeom_before = model.mj_model.ngeom
    model.add_contact_geom("link2", "sphere", size=(0.02,), pos=(0, 0, -0.5))
    assert model.mj_model.ngeom == ngeom_before + 1


def test_add_obstacle(pendulum_xml):
    model = mogen.Model(pendulum_xml)
    ngeom_before = model.mj_model.ngeom
    model.add_obstacle("box", size=(0.1, 0.1, 0.01), pos=(0.5, 0, 0), name="wall")
    assert model.mj_model.ngeom == ngeom_before + 1


def test_exclude_contact(pendulum_xml):
    model = mogen.Model(pendulum_xml)
    model.exclude_contact("link1", "link2")
    # Just verify it compiles without error
    assert model.mj_model is not None


def test_free_joint(free_body_xml):
    model = mogen.Model(free_body_xml)
    assert model.nq == 7
    assert model.nv == 6
    assert model.joint_type == {"root": "free"}


def test_ball_joint(ball_joint_xml):
    model = mogen.Model(ball_joint_xml)
    assert model.nq == 4
    assert model.nv == 3
    assert model.joint_type == {"j_ball": "ball"}


def test_add_imu_sensors(pendulum_xml):
    import mujoco

    model = mogen.Model(pendulum_xml)
    model.add_imu_sensors(["link1", "link2"])

    mj = model.mj_model
    # Sensors should be findable
    for body in ["link1", "link2"]:
        acc_id = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_SENSOR, f"acc_{body}")
        gyr_id = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_SENSOR, f"gyr_{body}")
        assert acc_id >= 0
        assert gyr_id >= 0

    # Calling again should not duplicate
    model.add_imu_sensors(["link1"])
    assert model.mj_model.nsensor == 4  # 2 acc + 2 gyr
