"""Quick test to isolate the instability source."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from train_step1_mujoco import _generate_one, _make_motion_presets

presets = _make_motion_presets()

print("=== Kinematic (no motion artifacts) ===")
for anchor in range(4):
    X, y = _generate_one(anchor_idx=anchor, config_name='standard', hz=100, seed=42,
                         motion_presets=presets, n_timesteps=1000,
                         imu_motion_artifacts=False)
    max_acc = max(abs(X[k]['acc']).max() for k in ['imu2','imu3','imu4','imu5'] if k in X)
    print(f'  anchor={anchor}: max_acc={max_acc:.1f}')

print("\n=== Dynamic with RIGID IMUs (prob_rigid=1.0) ===")
for anchor in range(4):
    X, y = _generate_one(anchor_idx=anchor, config_name='standard', hz=100, seed=42,
                         motion_presets=presets, n_timesteps=1000,
                         imu_motion_artifacts=True, prob_rigid=1.0)
    max_acc = max(abs(X[k]['acc']).max() for k in ['imu2','imu3','imu4','imu5'] if k in X)
    print(f'  anchor={anchor}: max_acc={max_acc:.1f}')

print("\n=== Dynamic with FLEXIBLE IMUs (prob_rigid=0.0) ===")
for anchor in range(4):
    X, y = _generate_one(anchor_idx=anchor, config_name='standard', hz=100, seed=42,
                         motion_presets=presets, n_timesteps=1000,
                         imu_motion_artifacts=True, prob_rigid=0.0)
    max_acc = max(abs(X[k]['acc']).max() for k in ['imu2','imu3','imu4','imu5'] if k in X)
    print(f'  anchor={anchor}: max_acc={max_acc:.1f}')
