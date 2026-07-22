"""Validate AMR4WD asset structure without Isaac Sim."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path


URDF_PATH = Path(__file__).resolve().parents[1] / "assets" / "amr4wd_research_platform.urdf"


def test_urdf_parses_and_has_four_driven_wheels() -> None:
    root = ET.parse(URDF_PATH).getroot()
    joints = {joint.attrib["name"]: joint for joint in root.findall("joint")}
    wheel_joints = sorted(name for name in joints if name.endswith("_wheel_joint"))
    assert wheel_joints == [
        "front_left_wheel_joint",
        "front_right_wheel_joint",
        "rear_left_wheel_joint",
        "rear_right_wheel_joint",
    ]
    assert all(joints[name].attrib["type"] == "continuous" for name in wheel_joints)


def test_urdf_has_required_sensor_frames_and_no_missing_joint_links() -> None:
    root = ET.parse(URDF_PATH).getroot()
    links = {link.attrib["name"] for link in root.findall("link")}
    assert {"base_link", "lidar_frame", "camera_frame", "imu_frame"} <= links
    for joint in root.findall("joint"):
        assert joint.find("parent").attrib["link"] in links
        assert joint.find("child").attrib["link"] in links


def test_wheel_limits_are_present_for_safe_physics_import() -> None:
    root = ET.parse(URDF_PATH).getroot()
    for joint in root.findall("joint"):
        if joint.attrib["name"].endswith("_wheel_joint"):
            limit = joint.find("limit")
            assert limit is not None
            assert float(limit.attrib["effort"]) > 0.0
            assert float(limit.attrib["velocity"]) > 0.0


def test_wheel_geometry_matches_amr4wd_kinematic_contract() -> None:
    root = ET.parse(URDF_PATH).getroot()
    joints = {
        joint.attrib["name"]: joint
        for joint in root.findall("joint")
        if joint.attrib["name"].endswith("_wheel_joint")
    }
    origins = {
        name: tuple(float(value) for value in joint.find("origin").attrib["xyz"].split())
        for name, joint in joints.items()
    }
    track = origins["front_left_wheel_joint"][1] - origins["front_right_wheel_joint"][1]
    wheelbase = origins["front_left_wheel_joint"][0] - origins["rear_left_wheel_joint"][0]
    assert track == 0.47
    assert wheelbase == 0.43
    assert all(joint.find("axis").attrib["xyz"] == "0 1 0" for joint in joints.values())

    links = {link.attrib["name"]: link for link in root.findall("link")}
    radii = []
    for wheel_link in (
        "front_left_wheel",
        "front_right_wheel",
        "rear_left_wheel",
        "rear_right_wheel",
    ):
        cylinder = links[wheel_link].find("collision/geometry/cylinder")
        radii.append(float(cylinder.attrib["radius"]))
    assert radii == [0.13, 0.13, 0.13, 0.13]
