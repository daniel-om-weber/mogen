import pytest


PENDULUM_XML = """
<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <body name="link1" pos="0 0 1">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.02" fromto="0 0 0 0 0 -0.5" mass="1"/>
      <body name="link2" pos="0 0 -0.5">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <geom type="capsule" size="0.02" fromto="0 0 0 0 0 -0.5" mass="1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position joint="j1" kp="100"/>
    <position joint="j2" kp="100"/>
  </actuator>
</mujoco>
"""

FREE_BODY_XML = """
<mujoco>
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="box" pos="0 0 1">
      <joint name="root" type="free"/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

BALL_SLIDES_XML = """
<mujoco>
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="box" pos="0 0 1">
      <joint name="root_x" type="slide" axis="1 0 0"/>
      <joint name="root_y" type="slide" axis="0 1 0"/>
      <joint name="root_z" type="slide" axis="0 0 1"/>
      <joint name="root_ball" type="ball" stiffness="100" damping="5"/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="root_x" kp="250" kv="25"/>
    <position joint="root_y" kp="250" kv="25"/>
    <position joint="root_z" kp="250" kv="25"/>
  </actuator>
</mujoco>
"""

MULTI_FREE_XML = """
<mujoco>
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="box1" pos="0 0 2">
      <joint name="root1" type="free"/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
    <body name="box2" pos="1 0 2">
      <joint name="root2" type="free"/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

BALL_JOINT_XML = """
<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <body name="link1" pos="0 0 1">
      <joint name="j_ball" type="ball"/>
      <geom type="sphere" size="0.05" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture
def pendulum_xml():
    return PENDULUM_XML


@pytest.fixture
def free_body_xml():
    return FREE_BODY_XML


@pytest.fixture
def ball_slides_xml():
    return BALL_SLIDES_XML


@pytest.fixture
def multi_free_xml():
    return MULTI_FREE_XML


@pytest.fixture
def ball_joint_xml():
    return BALL_JOINT_XML
