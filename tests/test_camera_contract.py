"""Tests for the O1-O4 camera contract.

These tests check *documented arithmetic and conventions*, not the layout of the
delivered FITS planes. The layout properties stay unresolved, and the tests assert
that the contract keeps saying so.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from galfold import camera_contract as cc


class TestPublishedDirections:
    def test_o5_is_the_antipode_of_o4(self):
        assert cc.antipodal_deviation_deg("O4", "O5") < 1e-6

    def test_directions_are_unit_vectors(self):
        for view in cc.R2_VIEWS + (cc.CONTROL_VIEW,):
            assert np.linalg.norm(cc.observer_direction(view)) == pytest.approx(1.0)

    def test_theta_is_measured_from_positive_z(self):
        # O4 has theta = 30.46 deg, so its observer sits in the +z hemisphere.
        assert cc.observer_direction("O4")[2] == pytest.approx(math.cos(math.radians(30.457794)))
        # O3 has theta = 109.84 deg, so it sits below the plane.
        assert cc.observer_direction("O3")[2] < 0

    def test_phi_is_measured_from_positive_x_toward_positive_y(self):
        x, y, _ = cc.observer_direction("O1")  # phi = +99.8 deg -> x<0, y>0
        assert x < 0 and y > 0

    def test_five_orientations_are_well_separated(self):
        views = list(cc.R2_VIEWS) + [cc.CONTROL_VIEW]
        separations = []
        for i, a in enumerate(views):
            for b in views[i + 1:]:
                cos = float(np.dot(cc.observer_direction(a), cc.observer_direction(b)))
                separations.append(math.degrees(math.acos(max(-1.0, min(1.0, cos)))))
        assert min(separations) > 20.0  # an optimised spread, not five copies of one direction

    def test_line_of_sight_opposes_the_observer(self):
        for view in cc.R2_VIEWS:
            assert np.allclose(cc.line_of_sight(view), -cc.observer_direction(view))

    def test_unknown_view_is_refused(self):
        with pytest.raises(KeyError, match="no published observer position"):
            cc.observer_direction("O9")


class TestCameraBasis:
    def test_basis_is_orthonormal_with_positive_determinant(self):
        for view in cc.R2_VIEWS:
            basis = cc.camera_basis(view)
            assert np.allclose(basis.T @ basis, np.eye(3), atol=1e-12)
            assert np.linalg.det(basis) == pytest.approx(1.0, abs=1e-12)

    def test_third_column_is_the_line_of_sight(self):
        for view in cc.R2_VIEWS:
            assert np.allclose(cc.camera_basis(view)[:, 2], cc.line_of_sight(view))

    def test_roll_rotates_in_plane_and_preserves_handedness(self):
        base = cc.camera_basis("O2")
        rolled = cc.camera_basis("O2", roll_deg=37.0)
        assert np.allclose(rolled[:, 2], base[:, 2])
        assert np.linalg.det(rolled) == pytest.approx(1.0, abs=1e-12)
        assert not np.allclose(rolled[:, 0], base[:, 0])

    def test_quarter_turn_swaps_right_and_up(self):
        base = cc.camera_basis("O1")
        rolled = cc.camera_basis("O1", roll_deg=90.0)
        assert np.allclose(rolled[:, 0], base[:, 1], atol=1e-12)
        assert np.allclose(rolled[:, 1], -base[:, 0], atol=1e-12)

    def test_parity_is_recorded_as_a_reflection_not_a_rotation(self):
        assert np.linalg.det(cc.camera_basis("O1", parity=-1)) == pytest.approx(-1.0)
        with pytest.raises(ValueError, match="parity"):
            cc.camera_basis("O1", parity=0)


class TestScaleAndFov:
    def test_dr2_sampling_arithmetic(self):
        assert cc.N_PIXELS_DR2 == 800
        assert cc.FOV_FULL_KPC / 2.0 == cc.FOV_HALF_KPC == 40.0

    def test_fov_semantics_are_stated_not_assumed(self):
        assert "full extent in the documentation" in cc.contract()["imaging"]["fov_semantics"]
        assert "HALF-extent" in cc.contract()["imaging"]["fov_semantics"]


class TestVerdictHonesty:
    def test_geometry_is_not_verified(self):
        assert cc.geometry_verified() is False
        assert cc.verdict() == "PARTIAL"

    def test_layout_properties_remain_unresolved(self):
        unresolved = set(cc.unresolved_properties())
        for name in ("roll", "parity_handedness", "line_of_sight_sign", "galaxy_centering", "image_axis_order"):
            assert name in unresolved

    def test_documented_quantities_are_marked_documented_not_verified_by_test(self):
        statuses = cc.PROPERTY_STATUS
        assert statuses["observer_directions"]["status"] == "documented"
        assert statuses["o5_antipodal_to_o4"]["status"] == "derived"
        assert statuses["roll"]["status"] == "unresolved"

    def test_contract_blocks_geometry_dependent_operations(self):
        payload = cc.contract()
        assert payload["verdict"] == "PARTIAL" and payload["geometry_verified"] is False
        assert any("projection loss" in item for item in payload["blocked_operations"])
        assert payload["unresolved"]

    def test_contract_records_the_published_angles(self):
        payload = cc.contract()
        for view in cc.R2_VIEWS:
            theta, phi = cc.OBSERVER_ANGLES_DEG[view]
            assert payload["views"][view]["theta_deg"] == theta
            assert payload["views"][view]["phi_deg"] == phi
            assert payload["views"][view]["camera_basis_det"] == pytest.approx(1.0, abs=1e-12)
        assert payload["control_view"]["antipodal_deviation_deg"] < 1e-6

    def test_assumed_roll_and_parity_are_flagged_in_every_view(self):
        for view, payload in cc.contract()["views"].items():
            assert "NOT resolved" in payload["roll_parity_status"]
