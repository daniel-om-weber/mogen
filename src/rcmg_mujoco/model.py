from __future__ import annotations

import copy
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


class Model:
    def __init__(self, xml_or_path: str):
        if xml_or_path.strip().startswith("<"):
            self._xml = xml_or_path
        else:
            with open(xml_or_path) as f:
                self._xml = f.read()
        self._compile()

    def _compile(self) -> None:
        self._mj_model = mujoco.MjModel.from_xml_string(self._xml)

    @property
    def xml(self) -> str:
        return self._xml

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

    def _tree(self) -> ET.ElementTree:
        return ET.ElementTree(ET.fromstring(self._xml))

    def _update_xml(self, tree: ET.ElementTree) -> None:
        self._xml = ET.tostring(tree.getroot(), encoding="unicode")
        self._compile()

    def add_ground(
        self, z: float = 0.0, friction: tuple[float, ...] = (1.0, 0.005, 0.0001)
    ) -> Model:
        tree = self._tree()
        root = tree.getroot()
        worldbody = root.find("worldbody")
        if worldbody is None:
            worldbody = ET.SubElement(root, "worldbody")
        ET.SubElement(
            worldbody,
            "geom",
            type="plane",
            size="10 10 0.1",
            pos=f"0 0 {z}",
            friction=" ".join(str(f) for f in friction),
            contype="1",
            conaffinity="1",
            name="_ground",
        )
        self._update_xml(tree)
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
        tree = self._tree()
        root = tree.getroot()
        body_elem = self._find_body(root, body)
        if body_elem is None:
            raise ValueError(f"Body '{body}' not found in XML")
        ET.SubElement(
            body_elem,
            "geom",
            type=shape,
            size=" ".join(str(s) for s in size),
            pos=" ".join(str(p) for p in pos),
            friction=" ".join(str(f) for f in friction),
            contype="1",
            conaffinity="1",
            group=str(group),
            name=f"_contact_{body}_{shape}",
        )
        self._update_xml(tree)
        return self

    def add_obstacle(
        self,
        shape: str = "box",
        size: tuple[float, ...] = (0.1, 0.1, 0.1),
        pos: tuple[float, ...] = (0.0, 0.0, 0.0),
        friction: tuple[float, ...] = (1.0, 0.005, 0.0001),
        name: str | None = None,
    ) -> Model:
        tree = self._tree()
        root = tree.getroot()
        worldbody = root.find("worldbody")
        if worldbody is None:
            worldbody = ET.SubElement(root, "worldbody")
        attrs = dict(
            type=shape,
            size=" ".join(str(s) for s in size),
            pos=" ".join(str(p) for p in pos),
            friction=" ".join(str(f) for f in friction),
            contype="1",
            conaffinity="1",
        )
        if name is not None:
            attrs["name"] = name
        ET.SubElement(worldbody, "geom", **attrs)
        self._update_xml(tree)
        return self

    def enable_self_collision(self) -> Model:
        tree = self._tree()
        root = tree.getroot()
        for geom in root.iter("geom"):
            geom.set("contype", "1")
            geom.set("conaffinity", "1")
        self._update_xml(tree)
        return self

    def exclude_contact(self, body1: str, body2: str) -> Model:
        tree = self._tree()
        root = tree.getroot()
        contact = root.find("contact")
        if contact is None:
            contact = ET.SubElement(root, "contact")
        ET.SubElement(contact, "exclude", body1=body1, body2=body2)
        self._update_xml(tree)
        return self

    def add_imu_sensors(self, bodies: list[str]) -> Model:
        """Add accelerometer and gyroscope sensors for the given bodies.

        Creates a site on each body and adds accelerometer/gyro sensor
        elements following the naming convention acc_{body}, gyr_{body}
        (matched by simulate() for native sensor readout).
        """
        tree = self._tree()
        root = tree.getroot()
        sensor_elem = root.find("sensor")
        if sensor_elem is None:
            sensor_elem = ET.SubElement(root, "sensor")
        for body in bodies:
            body_elem = self._find_body(root, body)
            if body_elem is None:
                raise ValueError(f"Body '{body}' not found in XML")
            site_name = f"imu_site_{body}"
            # Skip if site already exists
            existing = [s for s in body_elem.iter("site") if s.get("name") == site_name]
            if not existing:
                ET.SubElement(body_elem, "site", name=site_name, pos="0 0 0")
            acc_name = f"acc_{body}"
            gyr_name = f"gyr_{body}"
            # Skip if sensors already exist
            existing_sensors = {s.get("name") for s in sensor_elem}
            if acc_name not in existing_sensors:
                ET.SubElement(sensor_elem, "accelerometer", name=acc_name, site=site_name)
            if gyr_name not in existing_sensors:
                ET.SubElement(sensor_elem, "gyro", name=gyr_name, site=site_name)
        self._update_xml(tree)
        return self

    @staticmethod
    def _find_body(root: ET.Element, name: str) -> ET.Element | None:
        for body in root.iter("body"):
            if body.get("name") == name:
                return body
        return None

    def copy(self) -> Model:
        new = object.__new__(Model)
        new._xml = self._xml
        new._mj_model = copy.deepcopy(self._mj_model)
        return new
