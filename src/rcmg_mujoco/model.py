from __future__ import annotations

import copy

import mujoco
import numpy as np

_GEOM_TYPE_MAP = {
    "plane": mujoco.mjtGeom.mjGEOM_PLANE,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "ellipsoid": mujoco.mjtGeom.mjGEOM_ELLIPSOID,
    "mesh": mujoco.mjtGeom.mjGEOM_MESH,
}


def _pad_size(size: tuple[float, ...]) -> list[float]:
    """Pad geom size to 3 elements (MjSpec requires exactly 3)."""
    s = list(size)
    while len(s) < 3:
        s.append(0.0)
    return s[:3]


def _find_body(parent: mujoco._specs.MjsBody, name: str) -> mujoco._specs.MjsBody | None:
    """Recursively find a body by name in the spec tree."""
    for b in parent.bodies:
        if b.name == name:
            return b
        found = _find_body(b, name)
        if found is not None:
            return found
    return None


def _iter_geoms(parent: mujoco._specs.MjsBody):
    """Recursively yield all geoms under a body (including nested bodies)."""
    yield from parent.geoms
    for b in parent.bodies:
        yield from _iter_geoms(b)


class Model:
    def __init__(self, xml_or_path: str):
        if xml_or_path.strip().startswith("<"):
            self._spec = mujoco.MjSpec.from_string(xml_or_path)
        else:
            self._spec = mujoco.MjSpec.from_file(xml_or_path)
        self._mj_model = self._spec.compile()

    @property
    def xml(self) -> str:
        return self._spec.to_xml()

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def dt(self) -> float:
        return self._mj_model.opt.timestep

    @property
    def nq(self) -> int:
        return self._mj_model.nq

    @property
    def nv(self) -> int:
        return self._mj_model.nv

    @property
    def joints(self) -> list[str]:
        return [
            mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, i)
            for i in range(self._mj_model.njnt)
        ]

    @property
    def bodies(self) -> list[str]:
        return [
            mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, i)
            for i in range(self._mj_model.nbody)
        ]

    @property
    def joint_type(self) -> dict[str, str]:
        _type_map = {
            mujoco.mjtJoint.mjJNT_FREE: "free",
            mujoco.mjtJoint.mjJNT_BALL: "ball",
            mujoco.mjtJoint.mjJNT_SLIDE: "slide",
            mujoco.mjtJoint.mjJNT_HINGE: "hinge",
        }
        result = {}
        for i in range(self._mj_model.njnt):
            name = mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, i)
            result[name] = _type_map[self._mj_model.jnt_type[i]]
        return result

    def _recompile(self) -> None:
        self._mj_model = self._spec.compile()

    def add_ground(
        self, z: float = 0.0, friction: tuple[float, ...] = (1.0, 0.005, 0.0001)
    ) -> Model:
        g = self._spec.worldbody.add_geom()
        g.name = "_ground"
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [10, 10, 0.1]
        g.pos = [0, 0, z]
        g.friction = list(friction)
        g.contype = 1
        g.conaffinity = 1
        self._recompile()
        return self

    def add_contact_geom(
        self,
        body: str,
        shape: str = "sphere",
        size: tuple[float, ...] = (0.02,),
        pos: tuple[float, ...] = (0.0, 0.0, 0.0),
        friction: tuple[float, ...] = (1.0, 0.005, 0.0001),
        group: int = 3,
    ) -> Model:
        body_spec = _find_body(self._spec.worldbody, body)
        if body_spec is None:
            raise ValueError(f"Body '{body}' not found in XML")
        g = body_spec.add_geom()
        g.name = f"_contact_{body}_{shape}"
        g.type = _GEOM_TYPE_MAP[shape]
        g.size = _pad_size(size)
        g.pos = list(pos)
        g.friction = list(friction)
        g.contype = 1
        g.conaffinity = 1
        g.group = group
        self._recompile()
        return self

    def add_obstacle(
        self,
        shape: str = "box",
        size: tuple[float, ...] = (0.1, 0.1, 0.1),
        pos: tuple[float, ...] = (0.0, 0.0, 0.0),
        friction: tuple[float, ...] = (1.0, 0.005, 0.0001),
        name: str | None = None,
    ) -> Model:
        g = self._spec.worldbody.add_geom()
        if name is not None:
            g.name = name
        g.type = _GEOM_TYPE_MAP[shape]
        g.size = _pad_size(size)
        g.pos = list(pos)
        g.friction = list(friction)
        g.contype = 1
        g.conaffinity = 1
        self._recompile()
        return self

    def enable_self_collision(self) -> Model:
        for geom in _iter_geoms(self._spec.worldbody):
            geom.contype = 1
            geom.conaffinity = 1
        self._recompile()
        return self

    def exclude_contact(self, body1: str, body2: str) -> Model:
        exc = self._spec.add_exclude()
        exc.bodyname1 = body1
        exc.bodyname2 = body2
        self._recompile()
        return self

    def add_imu_sensors(self, bodies: list[str]) -> Model:
        """Add accelerometer and gyroscope sensors for the given bodies.

        Creates a site on each body and adds accelerometer/gyro sensor
        elements following the naming convention acc_{body}, gyr_{body}
        (matched by simulate() for native sensor readout).
        """
        existing_sensor_names = {s.name for s in self._spec.sensors}
        for body_name in bodies:
            body_spec = _find_body(self._spec.worldbody, body_name)
            if body_spec is None:
                raise ValueError(f"Body '{body_name}' not found in XML")

            site_name = f"imu_site_{body_name}"
            # Add site if it doesn't exist
            existing_sites = {s.name for s in body_spec.sites}
            if site_name not in existing_sites:
                site = body_spec.add_site()
                site.name = site_name
                site.pos = [0, 0, 0]

            acc_name = f"acc_{body_name}"
            if acc_name not in existing_sensor_names:
                acc = self._spec.add_sensor()
                acc.type = mujoco.mjtSensor.mjSENS_ACCELEROMETER
                acc.name = acc_name
                acc.objtype = mujoco.mjtObj.mjOBJ_SITE
                acc.objname = site_name
                existing_sensor_names.add(acc_name)

            gyr_name = f"gyr_{body_name}"
            if gyr_name not in existing_sensor_names:
                gyr = self._spec.add_sensor()
                gyr.type = mujoco.mjtSensor.mjSENS_GYRO
                gyr.name = gyr_name
                gyr.objtype = mujoco.mjtObj.mjOBJ_SITE
                gyr.objname = site_name
                existing_sensor_names.add(gyr_name)

        self._recompile()
        return self

    def copy(self) -> Model:
        new = object.__new__(Model)
        new._spec = mujoco.MjSpec.from_string(self._spec.to_xml())
        new._mj_model = new._spec.compile()
        return new
