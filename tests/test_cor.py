"""Tests for center-of-rotation (COR) pivot body + slide joints."""

import sys
from pathlib import Path

import mujoco
import numpy as np

# Add scripts directory so we can import the training script helpers
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "generate"))

from train_step1_mujoco import build_chain_xml  # noqa: E402

import mogen  # noqa: E402
from mogen.generator import _extract_joint_info  # noqa: E402
from mogen.trajectory import generate_q_ref  # noqa: E402


def test_cor_produces_10_qpos():
    """COR=True gives 3 (root slides) + 4 (ball) + 3 (cor slides) = 10 root qpos."""
    xml_cor = build_chain_xml(anchor_idx=0, dt=0.01, cor=True)
    model_cor = mogen.Model(xml_cor)
    joint_info_cor = _extract_joint_info(model_cor.mj_model)

    xml_no_cor = build_chain_xml(anchor_idx=0, dt=0.01, cor=False)
    model_no_cor = mogen.Model(xml_no_cor)
    joint_info_no_cor = _extract_joint_info(model_no_cor.mj_model)

    nq_cor = sum(j["qpos_width"] for j in joint_info_cor)
    nq_no_cor = sum(j["qpos_width"] for j in joint_info_no_cor)

    # COR adds 3 slide DOFs
    assert nq_cor == nq_no_cor + 3

    # Verify the 3 COR slides exist
    cor_joints = [j for j in joint_info_cor if j["name"].startswith("cor_")]
    assert len(cor_joints) == 3
    assert all(j["type"] == "slide" for j in cor_joints)


def test_cor_slide_names_and_types():
    """Verify COR slide joint names and that root uses ball + slides on cor_pivot."""
    xml = build_chain_xml(anchor_idx=0, dt=0.01, cor=True)
    model = mogen.Model(xml)

    assert "cor_x" in model.joint_type
    assert "cor_y" in model.joint_type
    assert "cor_z" in model.joint_type
    assert model.joint_type["cor_x"] == "slide"
    assert model.joint_type["cor_y"] == "slide"
    assert model.joint_type["cor_z"] == "slide"
    assert model.joint_type["root_ball"] == "ball"
    assert model.joint_type["root_x"] == "slide"
    assert model.joint_type["root_y"] == "slide"
    assert model.joint_type["root_z"] == "slide"

    # cor_pivot body exists
    assert "cor_pivot" in model.bodies


def test_cor_trajectory_starts_at_zero():
    """COR slide trajectories should start at initial_pos=0."""
    xml = build_chain_xml(anchor_idx=0, dt=0.01, cor=True)
    model = mogen.Model(xml)
    joint_info = _extract_joint_info(model.mj_model)

    motion = {}
    for name, typ in model.joint_type.items():
        if typ == "ball" and name == "root_ball":
            motion[name] = mogen.BallMotion(
                ang_vel_range=(0.1, 1.0),
                keyframe_interval=(0.3, 1.0),
            )
        elif typ == "slide" and name.startswith("root_"):
            motion[name] = mogen.HingeMotion(
                vel_range=(0.01, 0.1),
                pos_range=(-0.5, 0.5),
                keyframe_interval=(0.3, 1.0),
                range_of_motion=False,
            )
        elif typ == "slide" and name.startswith("cor_"):
            motion[name] = mogen.HingeMotion(
                vel_range=(0.00001, 0.5),
                pos_range=(-0.4, 0.4),
                keyframe_interval=(0.2, 2.0),
                initial_pos=0.0,
            )
        elif typ == "hinge":
            motion[name] = mogen.HingeMotion(vel_range=(0.1, 3.0))

    rng = np.random.default_rng(42)
    q_ref = generate_q_ref(motion, joint_info, duration=5.0, dt=0.01, rng=rng)

    # Check that COR slides start at 0
    for ji in joint_info:
        if ji["name"].startswith("cor_"):
            adr = ji["qpos_adr"]
            assert abs(q_ref[0, adr]) < 1e-6, (
                f"{ji['name']} should start at 0, got {q_ref[0, adr]}"
            )


def test_cor_slide_values_within_bounds():
    """COR slide values should stay within ±0.4."""
    xml = build_chain_xml(anchor_idx=0, dt=0.01, cor=True)
    model = mogen.Model(xml)
    joint_info = _extract_joint_info(model.mj_model)

    motion = {}
    for name, typ in model.joint_type.items():
        if typ == "ball" and name == "root_ball":
            motion[name] = mogen.BallMotion(
                ang_vel_range=(0.1, 1.0),
                keyframe_interval=(0.3, 1.0),
            )
        elif typ == "slide" and name.startswith("root_"):
            motion[name] = mogen.HingeMotion(
                vel_range=(0.01, 0.1),
                pos_range=(-0.5, 0.5),
                keyframe_interval=(0.3, 1.0),
                range_of_motion=False,
            )
        elif typ == "slide" and name.startswith("cor_"):
            motion[name] = mogen.HingeMotion(
                vel_range=(0.00001, 0.5),
                pos_range=(-0.4, 0.4),
                keyframe_interval=(0.2, 2.0),
                initial_pos=0.0,
            )
        elif typ == "hinge":
            motion[name] = mogen.HingeMotion(vel_range=(0.1, 3.0))

    rng = np.random.default_rng(42)
    q_ref = generate_q_ref(motion, joint_info, duration=5.0, dt=0.01, rng=rng)

    for ji in joint_info:
        if ji["name"].startswith("cor_"):
            adr = ji["qpos_adr"]
            vals = q_ref[:, adr]
            assert np.all(vals >= -0.4 - 1e-6), f"{ji['name']} min={vals.min()}"
            assert np.all(vals <= 0.4 + 1e-6), f"{ji['name']} max={vals.max()}"


def test_cor_position_differs_from_no_cor():
    """COR and non-COR models should produce different anchor body positions."""
    rng_cor = np.random.default_rng(99)
    rng_nocor = np.random.default_rng(99)

    # COR model
    xml_cor = build_chain_xml(anchor_idx=0, dt=0.01, cor=True)
    mj_cor = mujoco.MjModel.from_xml_string(xml_cor)
    d_cor = mujoco.MjData(mj_cor)

    # Set a non-zero COR offset
    joint_info_cor = _extract_joint_info(mj_cor)
    for ji in joint_info_cor:
        if ji["name"] == "cor_x":
            d_cor.qpos[ji["qpos_adr"]] = 0.1
        elif ji["name"] == "cor_y":
            d_cor.qpos[ji["qpos_adr"]] = 0.05
        elif ji["name"] == "cor_z":
            d_cor.qpos[ji["qpos_adr"]] = -0.02

    mujoco.mj_forward(mj_cor, d_cor)
    seg2_id_cor = mujoco.mj_name2id(mj_cor, mujoco.mjtObj.mjOBJ_BODY, "seg2")
    pos_cor = d_cor.xpos[seg2_id_cor].copy()

    # Non-COR model
    xml_nocor = build_chain_xml(anchor_idx=0, dt=0.01, cor=False)
    mj_nocor = mujoco.MjModel.from_xml_string(xml_nocor)
    d_nocor = mujoco.MjData(mj_nocor)
    mujoco.mj_forward(mj_nocor, d_nocor)
    seg2_id_nocor = mujoco.mj_name2id(mj_nocor, mujoco.mjtObj.mjOBJ_BODY, "seg2")
    pos_nocor = d_nocor.xpos[seg2_id_nocor].copy()

    # With non-zero COR offsets, positions should differ
    assert not np.allclose(pos_cor, pos_nocor, atol=1e-6)


def test_cor_all_anchor_indices():
    """COR should work for all 4 anchor indices without errors."""
    for anchor_idx in range(4):
        xml = build_chain_xml(anchor_idx=anchor_idx, dt=0.01, cor=True)
        model = mogen.Model(xml)
        joint_info = _extract_joint_info(model.mj_model)

        # Should always have root (ball + 3 slides) + 3 cor slides
        names = {j["name"] for j in joint_info}
        assert "root_ball" in names
        assert "root_x" in names
        assert "root_y" in names
        assert "root_z" in names
        assert "cor_x" in names
        assert "cor_y" in names
        assert "cor_z" in names
