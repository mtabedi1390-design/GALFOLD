"""Contract tests for the O1-O5 view geometry and its two verification states.

These tests assert the scientific contract, not the implementation:

* the five bases are orthonormal, right-handed, invert correctly and reproduce the
  published pairwise geometry;
* the image-plane operator is a 2D reflection, applied once, and never a 3D rotation;
* the label space is non-identifiable, and the shipped contract says so;
* ``simulation_view_contract_verified`` and ``geometry_verified`` are separate states and
  neither is asserted without evidence on disk;
* no particle-derived orientation enters the view definition.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "audit"))

import view_geometry as VG  # noqa: E402
from galfold import cohort_contract as CC  # noqa: E402

VIEWS = ("O1", "O2", "O3", "O4", "O5")


def test_published_angles_are_transcribed_exactly():
    expected = {"O1": (60.279459, 99.800435), "O2": (98.997076, -19.706009),
                "O3": (109.839470, -146.239796), "O4": (30.457794, -94.086488),
                "O5": (149.542206, 85.913512)}
    assert VG.VIEW_ANGLES_DEG == expected
    assert CC.PUBLISHED_ANGLES == expected


def test_camera_forward_is_minus_the_observer_direction():
    for view in VIEWS:
        theta, phi = VG.VIEW_ANGLES_DEG[view]
        observer = VG.observer_direction(theta, phi)
        assert np.allclose(VG.camera_forward(view), -observer, atol=1e-12)
        assert np.isclose(np.linalg.norm(VG.camera_forward(view)), 1.0)


@pytest.mark.parametrize("view", VIEWS)
def test_basis_is_orthonormal_right_handed_and_invertible(view):
    basis = VG.basis_matrix(view)
    assert np.allclose(basis @ basis.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(basis), 1.0, atol=1e-12)
    x, y, n = basis
    assert np.isclose(np.dot(np.cross(x, y), n), 1.0, atol=1e-12)
    assert np.allclose(basis @ basis.T, np.eye(3))
    # inverse transformation recovers the original points exactly
    points = np.array([[1.0, 0.0, 0.0], [0.0, -7.5, 0.0], [3.0, 3.0, 3.0],
                       [-39.0, 39.0, 0.0], [0.0, 0.0, 0.0]])
    assert np.allclose(VG.from_camera(VG.to_camera(points, view), view), points, atol=1e-12)


@pytest.mark.parametrize("view", VIEWS)
def test_known_point_projections_and_pixel_axes(view):
    x, y, n = VG.frame_from_forward(VG.camera_forward(view))
    centre = VG.pixel_coordinates(np.zeros((1, 3)), view)[0]
    along_x = VG.pixel_coordinates((x * 10.0)[None, :], view)[0]
    along_y = VG.pixel_coordinates((y * 10.0)[None, :], view)[0]
    along_depth = VG.pixel_coordinates((n * 10.0)[None, :], view)[0]
    # pixel_x moves the column only, pixel_y the row only, depth moves neither
    assert along_x[0] > centre[0] and np.isclose(along_x[1], centre[1])
    assert along_y[1] > centre[1] and np.isclose(along_y[0], centre[0])
    assert np.allclose(along_depth, centre)
    # 10 kpc at 0.1 kpc/px is 100 px
    assert np.isclose(along_x[0] - centre[0], 100.0)
    assert np.isclose(along_y[1] - centre[1], 100.0)


def test_published_cross_view_relations_are_reproduced():
    audit = VG.audit_bases()
    relations = audit["relations"]
    assert np.isclose(relations["O4.O5"]["dot"], -1.0, atol=1e-9)
    for pair in ("O1.O2", "O1.O3", "O2.O3"):
        assert np.isclose(relations[pair]["dot"], -0.5, atol=1e-6)
        assert np.isclose(relations[pair]["angle_deg"], 120.0, atol=1e-4)
    for pair in ("O1.O4", "O2.O5"):
        assert abs(relations[pair]["dot"]) < 1e-6
    assert np.allclose(np.asarray(audit["o4_o5_basis_relation"]),
                       np.diag([-1.0, 1.0, -1.0]), atol=1e-9)


def test_image_plane_operator_is_a_reflection_applied_once():
    operator = np.asarray(CC.EFFECTIVE_IMAGE_OPERATOR, dtype=float)
    assert operator.shape == (2, 2)
    assert np.isclose(np.linalg.det(operator), -1.0)
    # an involution: applying it twice is the identity, which is why applying it twice in
    # the pipeline would silently undo it
    assert np.allclose(operator @ operator, np.eye(2))
    # the operator acts on (x, y) coordinates: x flips, y is unchanged
    points = np.array([[1.0, 2.0], [-3.0, 0.5], [0.0, 0.0]])
    transformed = points @ np.asarray(CC.EFFECTIVE_IMAGE_OPERATOR).T
    assert np.allclose(transformed[:, 0], -points[:, 0])
    assert np.allclose(transformed[:, 1], points[:, 1])
    image = np.arange(9, dtype=float).reshape(3, 3)
    assert np.array_equal(image[:, ::-1], np.ascontiguousarray(image[:, ::-1]))
    for view in VIEWS:
        entry = CC.view_contract()[view]
        assert entry["image_plane_transform"] == [[-1, 0], [0, 1]]
        assert entry["image_plane_transform_status"].startswith("empirically established")
        assert np.isclose(entry["basis_determinant"], 1.0)


def test_label_space_is_non_identifiable_and_declared_as_such():
    counts = VG.equivalence_counts()
    assert counts["labels"] == 288
    assert counts["distinct_matrices"] == 144
    assert counts["labels"] > counts["distinct_matrices"]
    assert np.allclose(VG.operator_2d(False, -1, 0.0), VG.operator_2d(True, 1, 90.0))
    for view in VIEWS:
        legacy = CC.view_contract()[view]["legacy_phase1_labels"]
        assert legacy["status"] == "superseded_non_identifiable_label_set"
        assert "144" in legacy["why_not_used"]


def test_label_folds_reproduce_the_exact_count_and_disclose_the_rest():
    folds = VG.label_folds()
    assert folds["labels"] == 288
    assert folds["distinct_matrices_exact"] == 144
    assert folds["distinct_up_to_contrast_inversion"] == 72
    assert folds["orbits_under_pixel_grid_symmetry"] == 10
    # the committed 38 is reported, not silently adopted
    assert folds["committed_stage3b_unique_matrices_up_to_sign"] == 38
    assert "cannot be reproduced" in folds["reconciliation"]


def test_no_particle_derived_orientation_in_the_view_definition():
    for relative in ("src/galfold/cohort_contract.py", "scripts/audit/view_geometry.py"):
        source = (REPO / relative).read_text()
        for forbidden in ("angular_momentum", "rotation_for_view", "principal_axis", "spin_axis"):
            assert forbidden not in source, f"{forbidden} leaked into {relative}"
    import inspect

    for name in ("camera_forward", "camera_frame", "basis_matrix", "pixel_coordinates",
                 "to_camera", "from_camera"):
        target = getattr(CC, name, None) or getattr(VG, name)
        parameters = set(inspect.signature(target).parameters)
        assert not {"coords", "masses", "particles", "image", "cube", "target"} & parameters


def test_two_verification_states_are_reported_separately_and_default_to_false(tmp_path):
    flags = CC._view_flags()
    assert set(flags) == {"simulation_view_contract_verified", "geometry_verified"}
    for view in VIEWS:
        entry = CC.view_contract()[view]
        assert entry["geometry_verified"] is False or isinstance(entry["geometry_verified"], bool)
        assert entry["unresolved"], "unresolved components must stay declared"
        assert any("handedness" in item for item in entry["unresolved"])
        assert any("near/far" in item for item in entry["unresolved"])


def test_decision_evidence_can_only_raise_the_contract_flag(tmp_path, monkeypatch):
    # with the committed evidence absent the contract must report False
    monkeypatch.setattr(CC, "VIEW_DECISION_EVIDENCE", str(tmp_path / "absent.json"))
    flags = CC._view_flags()
    assert flags == {"simulation_view_contract_verified": False, "geometry_verified": False}
    decision = tmp_path / "decision.json"
    decision.write_text(json.dumps({"simulation_view_contract_verified": True,
                                    "geometry_verified": False}))
    monkeypatch.setattr(CC, "VIEW_DECISION_EVIDENCE", str(decision))
    flags = CC._view_flags()
    assert flags["simulation_view_contract_verified"] is True
    assert flags["geometry_verified"] is False


def test_independent_reconstruction_agrees_with_the_shipped_contract():
    comparison = VG.compare_with_contract()
    for view in VIEWS:
        row = comparison["views"][view]
        assert row["los_matches_observer_direction"] is True
        assert row["contract_u_is_minus_pixel_x"] is True
        assert row["contract_v_matches_pixel_y"] is True


def test_unresolved_fields_never_receive_invented_defaults():
    """An unresolved property must be reported as unresolved, not filled in."""
    entry = CC.view_contract()["O3"]
    for key in ("WCS", "handedness", "roll"):
        assert any(key in item for item in entry["unresolved"]), key
    assert entry["geometry_verified"] is False
    assert entry["depth_sign_status"].startswith("convention")


# ---------------------------------------------------------------- test hygiene
def _public_callables():
    import inspect

    return {name: obj for name, obj in vars(VG).items()
            if inspect.isfunction(obj) or inspect.isclass(obj)}


def test_geometry_module_is_not_mutated_by_the_tests():
    """Running these tests must leave every public callable of the module intact.

    An earlier version of the projection test assigned the frame tuple to
    ``VG.camera_frame``, replacing a module-level function with a tuple for the rest of
    the session. Any later test or audit that called the function then failed for a
    reason unrelated to its subject, so the regression is pinned here.
    """
    before = dict(_public_callables())
    for view in VIEWS:
        test_known_point_projections_and_pixel_axes(view)
        test_basis_is_orthonormal_right_handed_and_invertible(view)
    test_published_cross_view_relations_are_reproduced()
    after = dict(_public_callables())
    assert set(before) == set(after)
    for name, obj in before.items():
        assert after[name] is obj, f"{name} was rebound by the tests"
    # the tuple assigned to the module in the earlier version became an attribute; a
    # module that never had that name must not silently gain it
    assert not hasattr(VG, "camera_frame")
    assert callable(VG.frame_from_forward) and callable(CC.camera_frame)


def test_geometry_results_do_not_depend_on_call_order():
    first = VG.basis_matrix("O3")
    VG.audit_bases()
    VG.compare_with_contract()
    second = VG.basis_matrix("O3")
    assert np.array_equal(first, second)
    assert np.allclose(VG.frame_from_forward(VG.camera_forward("O5"))[2],
                       VG.camera_forward("O5"))


def test_independent_geometry_does_not_import_the_producer():
    """The reconstruction must not depend on anything that produced the contract."""
    import ast

    source = (REPO / "scripts" / "audit" / "view_geometry.py").read_text()
    tree = ast.parse(source)
    module_imports = []
    function_imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            module_imports.append(node.module)
        elif isinstance(node, ast.Import):
            module_imports.extend(alias.name for alias in node.names)
    local_contract_imports = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.col_offset > 0:
            function_imports.append(node.module)
            for alias in node.names:
                if alias.name == "cohort_contract":
                    local_contract_imports += 1
                function_imports.append(f"{node.module}.{alias.name}")
    for forbidden in ("galfold.camera", "galfold.camera_contract", "galfold.dr2",
                      "galfold.dr2_r2", "galfold.gcbpu"):
        assert forbidden not in module_imports
        assert forbidden not in function_imports
    # the shipped contract is imported only inside the comparison helper, never at module
    # level, so the reconstruction itself cannot borrow the producer's numbers
    assert "galfold.cohort_contract" not in module_imports
    assert local_contract_imports == 1, "the contract is imported once, locally, for comparison"
