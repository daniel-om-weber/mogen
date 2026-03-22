from __future__ import annotations

import math
from dataclasses import dataclass
from fnmatch import fnmatch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rcmg_mujoco.model import Model

_TWO_PI = 2 * math.pi


@dataclass
class HingeMotion:
    vel_range: tuple[float, float] = (0.2, 3.0)
    pos_range: tuple[float, float] | None = None
    keyframe_interval: tuple[float, float] = (0.3, 1.5)
    standstill_prob: float = 0.0
    standstill_duration: tuple[float, float] = (0.5, 5.0)
    initial_pos: float | None = None
    delta_ang_min: float = 0.0
    delta_ang_max: float = _TWO_PI
    range_of_motion: bool = True
    range_of_motion_method: str = "uniform"
    rom_halfsize: float = _TWO_PI
    randomized_interpolation: bool = False
    cdf_bins_min: int = 5
    cdf_bins_max: int | None = None


@dataclass
class BallMotion:
    ang_vel_range: tuple[float, float] = (0.2, 2.0)
    keyframe_interval: tuple[float, float] = (0.3, 1.5)
    standstill_prob: float = 0.0
    standstill_duration: tuple[float, float] = (0.5, 5.0)
    delta_ang_min: float = 0.0
    delta_ang_max: float = _TWO_PI
    randomized_interpolation: bool = False
    cdf_bins_min: int = 5
    cdf_bins_max: int | None = None


@dataclass
class FreeMotion:
    ang_vel_range: tuple[float, float] = (0.2, 2.0)
    pos_range: tuple[float, float] | None = None
    keyframe_interval: tuple[float, float] = (0.3, 1.5)
    standstill_prob: float = 0.0
    standstill_duration: tuple[float, float] = (0.5, 5.0)
    translation: str = "physics"
    lin_vel_range: tuple[float, float] | None = None
    delta_ang_min: float = 0.0
    delta_ang_max: float = _TWO_PI
    randomized_interpolation: bool = False
    cdf_bins_min: int = 5
    cdf_bins_max: int | None = None

    def __post_init__(self):
        if self.translation not in ("physics", "track"):
            raise ValueError(
                f"translation must be 'physics' or 'track', got '{self.translation}'"
            )
        if self.translation == "track" and self.lin_vel_range is None:
            raise ValueError("lin_vel_range must be set when translation='track'")


# Slide joints use the same scalar trajectory parameters as hinge joints
SlideMotion = HingeMotion

MotionConfig = HingeMotion | BallMotion | FreeMotion


def uniform_motion(
    model: Model,
    vel_range: tuple[float, float] = (0.2, 3.0),
    **kwargs,
) -> dict[str, MotionConfig]:
    jt = model.joint_type
    result: dict[str, MotionConfig] = {}
    for name, typ in jt.items():
        if typ == "hinge":
            result[name] = HingeMotion(vel_range=vel_range, **kwargs)
        elif typ == "slide":
            result[name] = SlideMotion(vel_range=vel_range, **kwargs)
        elif typ == "ball":
            result[name] = BallMotion(ang_vel_range=vel_range, **kwargs)
        elif typ == "free":
            result[name] = FreeMotion(ang_vel_range=vel_range, **kwargs)
    return result


def group_motion(
    model: Model,
    groups: dict[str, MotionConfig],
) -> dict[str, MotionConfig]:
    jt = model.joint_type
    result: dict[str, MotionConfig] = {}
    unmatched = set(jt.keys())

    for pattern, config in groups.items():
        for joint_name in jt:
            if fnmatch(joint_name, pattern):
                result[joint_name] = config
                unmatched.discard(joint_name)

    if unmatched:
        raise ValueError(f"Joints not matched by any pattern: {unmatched}")

    return result
