"""Ring simulation helper — runs in ring's virtualenv.

Called by compare_same_qref.py via subprocess. Takes a q_ref trajectory
(in mogen format) and runs ring's PD-controlled simulation.

Usage (from ring project dir):
    uv run python /path/to/_ring_sim_helper.py <input.npz> <output.npz>
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import ring
from ring.algorithms.generator.motion_artifacts import (
    inject_subsystems,
    imu_reference_link_name,
)
from ring.algorithms.generator.pd_control import _unroll_dynamics_pd_control


# Ring XML for 4-segment chain (matches mogen's default geometry).
# Uses joint="free" (not cor) for simplicity. Segments use rr_imp joints.
CHAIN_XML = """\
<x_xy model="comparison">
  <options dt="{dt}" gravity="0.0 0.0 9.81"/>
  <worldbody>
    <body joint="free" name="seg2" pos="0.2 0.0 0.0"
          damping="5.0 5.0 5.0 25.0 25.0 25.0">
      <geom pos="0.1 0.0 0.0" mass="1.0" type="box" dim="0.2 0.05 0.05"/>
      <body joint="frozen" name="imu2" pos="0.1 0.0 0.035">
        <geom mass="0.1" type="box" dim="0.05 0.03 0.02"/>
      </body>
      <body joint="rr_imp" name="seg3" pos="0.2 0.0 0.0" damping="3.0 3.0">
        <geom pos="0.1 0.0 0.0" mass="1.0" type="box" dim="0.2 0.05 0.05"/>
        <body joint="frozen" name="imu3" pos="0.1 0.0 0.035">
          <geom mass="0.1" type="box" dim="0.05 0.03 0.02"/>
        </body>
        <body joint="rr_imp" name="seg4" pos="0.2 0.0 0.0" damping="3.0 3.0">
          <geom pos="0.1 0.0 0.0" mass="1.0" type="box" dim="0.2 0.05 0.05"/>
          <body joint="frozen" name="imu4" pos="0.1 0.0 0.035">
            <geom mass="0.1" type="box" dim="0.05 0.03 0.02"/>
          </body>
          <body joint="rr_imp" name="seg5" pos="0.2 0.0 0.0" damping="3.0 3.0">
            <geom pos="0.1 0.0 0.0" mass="1.0" type="box" dim="0.2 0.05 0.05"/>
            <body joint="frozen" name="imu5" pos="0.1 0.0 0.035">
              <geom mass="0.1" type="box" dim="0.05 0.03 0.02"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</x_xy>"""


def _mujoco_to_ring_qref(q_mj: np.ndarray) -> np.ndarray:
    """Convert q_ref from mujoco layout to ring layout.

    mujoco (no COR): [pos_x, pos_y, pos_z, qw, qx, qy, qz, hinges...]
    ring:            [qw, qx, qy, qz, pos_x, pos_y, pos_z, hinges...]
    """
    q_ring = np.zeros_like(q_mj)
    q_ring[:, 0:4] = q_mj[:, 3:7]   # quaternion
    q_ring[:, 4:7] = q_mj[:, 0:3]   # position
    q_ring[:, 7:] = q_mj[:, 7:]     # hinge angles (same order)
    return q_ring


def _set_rr_imp_axes(ring_sys, joint_axes, rr_segments):
    """Override rr_imp joint axes to match mujoco's axes."""
    jp = ring_sys.links.joint_params
    rr_axes = jp["rr_imp"]["joint_axes"]
    rr_res = jp["rr_imp"]["residual"]
    for i, seg in enumerate(rr_segments):
        link_idx = ring_sys.name_to_idx(seg)
        rr_axes = rr_axes.at[link_idx].set(jnp.array(joint_axes[i, 0]))
        rr_res = rr_res.at[link_idx].set(jnp.array(joint_axes[i, 1]))
    new_jp = {**jp, "rr_imp": {"joint_axes": rr_axes, "residual": rr_res}}
    return ring_sys.replace(
        links=ring_sys.links.replace(joint_params=new_jp)
    )


def main(input_path: str, output_path: str):
    data = np.load(input_path, allow_pickle=True)
    q_ref_mj = data["q_ref"]
    dt = float(data["dt"])
    joint_axes = data["joint_axes"]  # shape (3, 2, 3): 3 segments, (pri, res), xyz
    rr_segments = ["seg3", "seg4", "seg5"]

    # Build ring system
    xml = CHAIN_XML.format(dt=dt)
    ring_sys = ring.System.create(xml)
    ring_sys = _set_rr_imp_axes(ring_sys, joint_axes, rr_segments)

    # Convert q_ref to ring format
    q_ref_ring = jnp.array(_mujoco_to_ring_qref(q_ref_mj))

    # P-gains matching ring's defaults (rot=100, pos=250, hinge=100)
    # Free joint: 3 rot + 3 pos DOFs; each rr_imp: 2 DOFs
    P_rot, P_pos, P_hinge = 100.0, 250.0, 100.0
    P = jnp.array(
        [P_rot] * 3 + [P_pos] * 3 +  # free joint
        [P_hinge] * 2 +               # seg3 rr_imp
        [P_hinge] * 2 +               # seg4 rr_imp
        [P_hinge] * 2                  # seg5 rr_imp
    )

    # Handle motion artifacts
    sys_q_ref = None
    if "imu_sd" in data:
        imu_sd = data["imu_sd"]  # shape (n_imus, 4): rot_stif, rot_damp, pos_stif, pos_damp
        imu_names = ring_sys.findall_imus()

        # Save original system for PD controller, minus frozen IMU bodies.
        # The frozen joints have 0 qpos DOFs, but after injection the same
        # body names get p3d joints (3 DOFs) — causing a shape mismatch in
        # _initial_q_is_q_ref. Deleting them makes the PD controller ignore
        # artifact joints entirely (driven by spring-damper only).
        sys_q_ref = ring_sys.delete_system(list(imu_names))

        # Inject spherical + p3d joints on IMU bodies
        ring_sys = inject_subsystems(ring_sys, pos_min_max=0.0, disable_warning=True)

        # Re-set rr_imp axes (zeroed by inject_subsystems)
        ring_sys = _set_rr_imp_axes(ring_sys, joint_axes, rr_segments)

        # Set per-IMU stiffness/damping
        idx_map = ring_sys.idx_map("d")
        stiffness = ring_sys.link_spring_stiffness
        damping = ring_sys.link_damping
        for i, imu in enumerate(imu_names):
            rot_stif, rot_damp, pos_stif, pos_damp = imu_sd[i]
            # _imu body: spherical joint (rotation)
            ref_slice = idx_map[imu_reference_link_name(imu)]
            stiffness = stiffness.at[ref_slice].set(jnp.ones(3) * rot_stif)
            damping = damping.at[ref_slice].set(jnp.ones(3) * rot_damp)
            # imu body: p3d joint (translation)
            imu_slice = idx_map[imu]
            stiffness = stiffness.at[imu_slice].set(jnp.ones(3) * pos_stif)
            damping = damping.at[imu_slice].set(jnp.ones(3) * pos_damp)
        ring_sys = ring_sys.replace(
            link_spring_stiffness=stiffness, link_damping=damping,
        )
        print(f"Artifacts enabled: {len(imu_names)} IMUs, system nq={ring_sys.q_size()}")

    # Run PD-controlled simulation
    states = _unroll_dynamics_pd_control(ring_sys, q_ref_ring, P, sys_q_ref=sys_q_ref)

    # Extract body transforms: (T, nlinks, 3) and (T, nlinks, 4)
    body_pos = np.array(states.x.pos)
    body_rot = np.array(states.x.rot)  # ring quaternion: world→body (eps→link)

    # Map ring link names to indices
    ring_link_names = [ring_sys.idx_to_name(i) for i in range(ring_sys.num_links())]

    np.savez(
        output_path,
        body_pos=body_pos,
        body_rot=body_rot,
        link_names=ring_link_names,
        dt=dt,
    )
    print(f"Ring simulation complete: {body_pos.shape[0]} steps, {len(ring_link_names)} bodies")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <input.npz> <output.npz>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
