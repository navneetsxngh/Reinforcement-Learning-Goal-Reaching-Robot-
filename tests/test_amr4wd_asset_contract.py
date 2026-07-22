"""Keep URDF and Python AMR4WD contracts synchronized."""

from __future__ import annotations

from src.isaac_lab.amr4wd_asset import (
    AMR4WD_LEFT_WHEEL_JOINTS,
    AMR4WD_RIGHT_WHEEL_JOINTS,
    AMR4WD_URDF_PATH,
    AMR4WD_WHEEL_JOINTS,
)


def test_asset_contract_has_urdf_and_four_unique_wheels() -> None:
    assert AMR4WD_URDF_PATH.is_file()
    assert len(AMR4WD_WHEEL_JOINTS) == 4
    assert len(set(AMR4WD_WHEEL_JOINTS)) == 4
    assert set(AMR4WD_LEFT_WHEEL_JOINTS + AMR4WD_RIGHT_WHEEL_JOINTS) == set(AMR4WD_WHEEL_JOINTS)
