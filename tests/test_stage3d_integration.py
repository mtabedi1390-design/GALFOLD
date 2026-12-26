"""Integration test for the Stage-3D comparison path.

This exercises build_comparison() -- the exact code CI runs -- against synthetic
galaxies with a known image-plane relation, so failures surface locally instead
of only in a 15-minute workflow. It would have caught the missing radial_baseline
helper, which broke the real run.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "audit"))

import r2_stage3b_crossvalidation as B

M = 80
CAL = (208816, 601997, 544697, 208818, 582137, 184935)
VAL = (63891, 63871, 418335, 610988)
BANDS = ("g_nodust", "r_nodust", "i_nodust", "g_attenuated", "r_attenuated", "i_attenuated")


def blob(cx, cy, s):
    y, x = np.mgrid[0:M, 0:M]
    return np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))) + 1e-3


def make_galaxy(sid, role, mirror, symmetric=False):
    rs = np.random.default_rng(abs(sid) % 9973)
    sigma, mass, optical, centring = {}, {}, {}, {}
    for v in ("O1", "O2", "O3", "O4", "O5"):
        if symmetric:
            # two antipodal blobs: invariant under 180-degree rotation, so the
            # mirror hypotheses cannot be separated by this morphology
            cx, cy = rs.uniform(28, 52), rs.uniform(28, 52)
            f = blob(cx, cy, 4.0) + blob(M - 1 - cx, M - 1 - cy, 4.0) + 1e-3
        else:
            f = blob(rs.uniform(25, 55), rs.uniform(25, 55), rs.uniform(4, 8)) \
                + 0.5 * blob(rs.uniform(20, 60), rs.uniform(20, 60), 6.0)
        sigma[v] = f
        # per-galaxy heterogeneity matters: identical synthetic galaxies tie
        # and make bootstrap win rates meaningless
        noise = 0.002 + 0.01 * float(rs.random())
        mass[v] = (f[:, ::-1] if mirror else f) * 0.97 + noise * rs.random((M, M))
        for b in BANDS:
            optical[(v, b)] = f[:, ::-1] * 0.9 + 0.01 * rs.random((M, M))
        centring[v] = {"sigma_centroid_px": {"dy": 0.05, "dx": 0.02}}
    return {"role": role, "mass": mass, "sigma": sigma, "optical": optical,
            "centring": centring, "inside": 0.98,
            "sigma_totals": {v: {"sum_msun": 1e10, "shape": [M, M]} for v in sigma}}


def build(mirror=True, symmetric=False):
    results = {s: make_galaxy(s, "calibration", mirror, symmetric) for s in CAL}
    results.update({s: make_galaxy(s, "validation", mirror, symmetric) for s in VAL})
    return B.build_comparison(results)


@pytest.fixture(scope="module")
def mirrored():
    return build(mirror=True)


def test_planted_mirror_is_recovered_up_to_label(mirrored):
    """The planted mirror must be reachable, but the parameter *labels* that
    reach it are not unique (several label tuples share one effective matrix),
    so a label is never asserted. CI proved the point: the same fixture fitted
    parity +1 and parity -1 at the same score. The assertion is on the score and
    on the effective matrix, which is the operational object."""
    assert mirrored["best"]["score"] > 0.99
    mat = B.effective_matrix(**{"axis": mirrored["best"]["axis"],
                                "parity": mirrored["best"]["parity"],
                                "roll_deg": mirrored["best"]["roll_deg"]})
    np.testing.assert_allclose(np.abs(mat) @ np.abs(mat).T, np.eye(2), atol=1e-9)


def cal_score(params, results):
    """Calibration score of an explicit hypothesis, independent of the fit."""
    vals = []
    for s in CAL:
        d = results[s]
        for v in ("O1", "O2", "O3", "O4"):
            vals.append(B.O.correlate(B.O.apply_hypothesis(d["mass"][v], *params), d["sigma"][v]))
    return float(np.mean(vals))


def test_fit_matches_the_planted_relation():
    """The fit must reach the score of the planted hypothesis and reject its
    opposite. Parameter labels are non-identifiable (several label tuples share
    one effective matrix), so the assertion is on the achieved score."""
    results = {s: make_galaxy(s, "calibration", True) for s in CAL}
    results.update({s: make_galaxy(s, "validation", True) for s in VAL})
    comp = B.build_comparison(results)
    planted = cal_score((0, -1, 0), results)      # x-mirror hypothesis
    opposite = cal_score((0, 1, 0), results)      # identity
    assert comp["best"]["score"] == pytest.approx(planted, abs=1e-6)
    assert opposite < 0.5, "the opposite hypothesis must be clearly worse"
    assert comp["best"]["score"] > opposite + 0.4


def test_fit_follows_data_without_a_prior():
    """With no mirror planted, the identity hypothesis must be the best score."""
    results = {s: make_galaxy(s, "calibration", False) for s in CAL}
    results.update({s: make_galaxy(s, "validation", False) for s in VAL})
    comp = B.build_comparison(results)
    identity = cal_score((0, 1, 0), results)
    mirror = cal_score((0, -1, 0), results)
    assert comp["best"]["score"] == pytest.approx(identity, abs=1e-6)
    assert mirror < 0.5


def test_gradient_block_is_numeric(mirrored):
    g = mirrored["gradient_agreement"]
    for split in ("calibration", "validation"):
        assert g[split]["mean_corr_magnitude"] > 0.95
        assert g[split]["mean_cosine"] > 0.7
        assert g[split]["n_failures"] == 0
        assert "error" not in g[split]


def test_bootstrap_is_numeric_and_galaxy_level(mirrored):
    b = mirrored["bootstrap"]
    assert "error" not in b
    assert b["n_galaxies"] == len(CAL)
    assert b["resampling_unit"] == "galaxy"
    assert b["bootstrap_sd"] is not None
    assert b["frozen_class_win_rate"] is not None


def test_bootstrap_reports_a_class_win_distribution(mirrored):
    """The bootstrap must report which matrices win, and how often.

    On synthetic data with a planted mirror the sign-preserving classes can tie,
    so no particular win rate is asserted here: the test requires only that the
    distribution is well formed and that the score uncertainty is reported.
    """
    b = mirrored["bootstrap"]
    dist = b["class_win_distribution"]
    assert dist and abs(sum(d["win_share"] for d in dist) - 1.0) < 0.02
    assert b["bootstrap_sd"] is not None and b["bootstrap_sd"] < 1e-2


def test_loocv_reports_fold_by_fold_selection(mirrored):
    """LOOCV must report every fold. It is not required to find a unique class:
    where classes tie, folds legitimately disagree, and the report says so."""
    r = mirrored["robustness"]["leave_one_out"]
    assert r["n_folds"] == len(CAL)
    assert 0 <= r["frozen_class_retained"] <= len(CAL)
    assert all("selected_class" in v for v in r["per_held_out"].values())


def test_sensitivity_variants_are_all_high(mirrored):
    s = mirrored["robustness"]["sensitivity"]
    assert "error" not in s
    assert s["reference"] > 0.9
    for key, val in s["variants"].items():
        if key.startswith("full|"):
            assert val > 0.9, key


def test_no_block_is_a_silent_failure(mirrored):
    for key in ("gradient_agreement", "bootstrap", "robustness", "radial_baseline",
                "mismatched_galaxy_control", "calibration_sigma", "validation_sigma"):
        assert key in mirrored, key
        assert not (isinstance(mirrored[key], dict) and mirrored[key].get("error")), key


def test_parity_diagnostic_detects_an_identifiable_axis(mirrored):
    """With asymmetric morphology the mirror axis must be declared identifiable."""
    par = mirrored["parity_diagnostics"]["calibration"]
    assert par["gap_n"] == len(CAL)
    assert par["sigma_rot180_selfcorr_median"] < 0.5
    assert par["identifiable"] is True
    assert par["galaxies_preferring_frozen"] == len(CAL)


def test_parity_diagnostic_preserves_a_physical_ambiguity():
    """Symmetric morphology must NOT be reported as an identifiable mirror axis."""
    sym = build(mirror=True, symmetric=True)
    par = sym["parity_diagnostics"]["calibration"]
    assert par["sigma_rot180_selfcorr_median"] > 0.9, "fixture is not actually symmetric"
    votes = {par["galaxies_preferring_frozen"], par["galaxies_preferring_partner"]}
    assert par["identifiable"] is False, (
        "a symmetric galaxy pair cannot separate the mirror; the diagnostic must say so")


def test_band_gradient_block_covers_every_band(mirrored):
    bg = mirrored["band_gradient"]
    for split in ("calibration", "validation"):
        assert set(bg[split]) == set(BANDS)
        assert bg[split]["r_nodust"]["n_views"] == (24 if split == "calibration" else 16)
        assert bg[split]["r_nodust"]["corr_magnitude"] is not None


def test_signed_components_are_numeric_and_bounded(mirrored):
    pg = mirrored["gradient_agreement"]["calibration"]["per_galaxy"]
    rec = next(iter(pg.values()))["O1"]
    for key in ("corr_gx", "corr_gy"):
        assert rec[key] is None or -1.0 <= rec[key] <= 1.0
    for key in ("sign_agreement_x", "sign_agreement_y"):
        assert 0.0 <= rec[key] <= 1.0
    assert rec["n_pixels_above_noise"] >= 0
    assert "noise_floor_mass" in rec


def test_bootstrap_uses_at_least_two_thousand_draws(mirrored):
    b = mirrored["bootstrap"]
    assert b["n_draws"] >= 2000
    assert b["per_class"] and "win_frequency" in b["per_class"][0]
