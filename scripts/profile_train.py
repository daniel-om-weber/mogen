"""Profile train_step1_mujoco to find bottlenecks.

Usage: uv run python scripts/profile_train.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from line_profiler import LineProfiler

from train_step1_mujoco import _generate_one, _make_motion_presets, build_chain_xml
from rcmg_mujoco.simulate import simulate
from rcmg_mujoco.trajectory import generate_q_ref

profiler = LineProfiler()
profiler.add_function(_generate_one)
profiler.add_function(simulate)
profiler.add_function(generate_q_ref)
profiler.add_function(build_chain_xml)


def run():
    motion_presets = _make_motion_presets()
    for i in range(4):
        _generate_one(
            anchor_idx=i % 4,
            config_name="standard",
            hz=100.0,
            seed=i,
            motion_presets=motion_presets,
            n_timesteps=6000,  # 150s * 40Hz (min sampling rate)
            randomize_positions=True,
            randomize_joint_params=True,
            imu_motion_artifacts=True,
            prob_rigid=0.5,
            all_rigid_or_flex=False,
        )


profiler.runcall(run)
profiler.print_stats(output_unit=1e-3, stripzeros=True)
