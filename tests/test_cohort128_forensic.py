"""Audit tests for the Cohort-128 evidence package.

These tests read the committed evidence and the audit module, not the producer's
summariser, so they keep checking the science after the acquisition code changes.
Every assertion is a contract that the forensic mission names explicitly.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "audit"))

import cohort128_forensic as F  # noqa: E402
import cohort128_reacquire as R  # noqa: E402

EVIDENCE = ROOT / "docs" / "evidence" / "cohort128"


@pytest.fixture(scope="module")
def evidence():
    return {
        "selection": json.loads((EVIDENCE / "selection.json").read_text()),
        "split": json.loads((EVIDENCE / "split.json").read_text()),
        "summary": json.loads((EVIDENCE / "cohort_summary.json").read_text()),
        "manifest": F.load_manifest(EVIDENCE / "manifest.jsonl"),
        "records": {int(p.stem): json.loads(p.read_text())
                    for p in sorted((EVIDENCE / "galaxies").glob("*.json"))},
    }


# ------------------------------------------------------- identity and coverage
def test_128_unique_galaxies_all_at_snapshot_99(evidence):
    records = evidence["records"]
    assert len(records) == 128
    assert sorted(records) == sorted(int(r["subhalo_id"]) for r in evidence["selection"]["selected"])
    assert {int(r.get("snapshot")) for r in records.values()} == {99}
    assert {int(r.get("snapshot")) for r in evidence["selection"]["selected"]} == {99}


def test_no_reserved_camera_audit_galaxy_enters_the_cohort(evidence):
    reserved = set(F.RESERVED)
    assert not reserved & set(evidence["records"])
    assert not reserved & set(int(r["subhalo_id"]) for r in evidence["selection"]["selected"])
    split_ids = {i for p in evidence["split"]["partitions"].values() for i in p["subhalo_ids"]}
    assert not reserved & split_ids
    # the reservation is the ten-galaxy audit split, stated independently here
    assert sorted(reserved) == [63871, 63891, 184935, 208816, 208818,
                                418335, 544697, 582137, 601997, 610988]


def test_archive_checksums_are_distinct_and_present(evidence):
    hashes = [(r.get("dr2") or {}).get("archive_sha256") for r in evidence["records"].values()]
    assert all(h and len(h) == 64 for h in hashes)
    assert len(set(hashes)) == 128


def test_counts_reconcile_with_the_report(evidence):
    result = F.audit_counts(evidence["manifest"], evidence["selection"],
                            evidence["split"], evidence["summary"])
    assert result["verdict"] == "PASS"
    for key, expected in F.EXPECTED.items():
        assert result["measured"][key] == expected, key
    retry = result["retry_analysis"]
    assert retry["all_retried_ids_are_selected"] is True
    assert retry["retried_ids_still_failing"] == []
    assert result["consistency"]["selection_equals_split_membership"] is True


def test_retries_are_retries_not_substitutions(evidence):
    """Extra attempts must all be repeat visits to an already-selected galaxy."""
    manifest = evidence["manifest"]
    per_id = {}
    for row in manifest:
        per_id.setdefault(int(row["subhalo_id"]), 0)
        per_id[int(row["subhalo_id"])] += 1
    extra = sum(n - 1 for n in per_id.values())
    assert extra == 35
    assert set(per_id) == set(evidence["records"])
    assert all(n >= 1 for n in per_id.values())


# ------------------------------------------------------------- DR2 integrity
def test_band_view_dust_coverage_is_complete(evidence):
    result = F.audit_dr2(evidence["records"])
    assert result["coverage"]["attenuated"]["cells_present"] == 3200
    assert result["coverage"]["nodust"]["cells_present"] == 3200
    assert result["member_counts"] == {"294": 128}
    assert result["image_shapes"] == {"(800, 800)": 128}
    assert result["malformed_members"]["n_galaxies"] == 0
    assert result["wcs"]["ctype_present"] is False


def test_intensity_and_mass_units_stay_separate(evidence):
    """MJy/sr intensity must never be recorded as, or converted into, a mass map."""
    for sid, rec in evidence["records"].items():
        units = set((rec.get("dr2") or {}).get("units_present") or [])
        assert "MJy/sr" in units, sid
        assert any("Msun/pc2" in u for u in units), sid
        for view, entry in (rec.get("cross_pipeline") or {}).items():
            if entry.get("published_bunit"):
                assert "MJy" not in entry["published_bunit"]
        # the record keeps the optical products' unit explicit and separate
        assert (rec.get("dr2") or {}).get("units_present")


def test_duplicate_members_are_detected(evidence):
    result = F.audit_dr2(evidence["records"])
    # the archives carry every product twice; a detector that finds none is broken
    assert result["duplicate_product_classes_per_archive"]["median"] > 0
    assert result["zero_filling"]["detected"] is False


def test_member_classification_distinguishes_products_and_dust():
    assert R.classify_member("TNG7_O1_SDSS_r.fits")["product"] == "broadband_intensity"
    assert R.classify_member("TNG7_O1_SDSS_r.fits")["nodust"] is False
    assert R.classify_member("TNG7_O1_SDSS_r_nodust.fits")["nodust"] is True
    smass = R.classify_member("TNG7_O1_SDSS_r_stellarmass.fits")
    assert smass["product"] == "stellar_mass_map"
    assert R.classify_member("TNG07_O5_SDSS_z.fits")["view"] == "O5"
    assert R.classify_member("notes.txt") is None


# --------------------------------------------------------- particle contract
def test_star_and_wind_populations_are_separated(evidence):
    result = F.audit_particles(evidence["records"])
    pop = result["populations"]
    assert pop["genuine_star_particles"] == 110263350
    assert pop["wind_particles"] == 2185
    assert pop["galaxies_with_wind"] == 40
    assert pop["wind_mass_msun"] < pop["genuine_star_mass_msun"] * 1e-3


def test_wind_particles_are_exactly_the_negative_formation_times(evidence):
    """SFT<=0 must be the wind population, and SFT>0 the genuine one."""
    for sid, rec in evidence["records"].items():
        part = rec.get("particle") or {}
        wind_n = int(((part.get("populations") or {}).get("C_wind") or {}).get("n") or 0)
        stats = part.get("formation_time_stats") or {}
        if not stats:
            continue
        if wind_n == 0:
            assert stats["min"] > 0, sid
            assert stats["n_negative"] == 0, sid
        else:
            assert stats["n_negative"] == wind_n, sid
            assert stats["min"] <= 0, sid


def test_catalogue_residuals_reproduce_at_full_precision(evidence):
    result = F.audit_particles(evidence["records"])
    ppm = result["catalogue_reconciliation_ppm"]
    assert ppm["n"] == 128
    assert ppm["median"] == pytest.approx(0.58138, abs=1e-4)
    assert ppm["max"] == pytest.approx(4.7914, abs=1e-3)
    assert ppm["uses_exact_masses"] is True


def test_unit_provenance_comes_from_the_header_and_is_self_consistent(evidence):
    result = F.audit_particles(evidence["records"])
    assert result["units"]["galaxies_with_complete_units"] == 128
    assert result["units"]["n_issues"] == 0
    for rec in evidence["records"].values():
        u = (rec.get("particle") or {}).get("units") or {}
        assert u["hubble"] == pytest.approx(0.6774)
        # box_kpc must follow box_ckpch * a / h rather than a hardcoded constant
        assert u["box_kpc"] == pytest.approx(u["box_ckpch"] / u["hubble"] * u["scale_factor"],
                                            rel=1e-9)


def test_projection_retention_and_conservation(evidence):
    proj = F.audit_particles(evidence["records"])["projection"]
    med = proj["retention_median"]
    assert med["O1"] == pytest.approx(0.9974575, abs=1e-6)
    assert med["O4"] == pytest.approx(0.997611, abs=1e-6)
    assert max(proj["conservation_residual_abs_max"].values()) < 1e-4
    # the mass outside the aperture is reported, not hidden by renormalisation
    assert proj["renormalised"] is False
    assert 0.002 < proj["mass_outside_fov_fraction_median"]["O1"] < 0.003


# ----------------------------------------------------- cross-pipeline results
def test_xmirror_result_reproduces_from_per_galaxy_values(evidence):
    result = F.audit_cross_pipeline(evidence["records"])
    for view in F.VIEWS:
        entry = result["per_view"][view]
        assert entry["n_compared"] == 128, view
        assert entry["median_corr_xmirror"] == pytest.approx(0.999993, abs=1e-6), view
        assert 0.92 < entry["median_corr_direct"] < 0.95, view
        assert entry["n_xmirror_wins"] == 128, view
        assert 1.0000 < entry["median_mass_ratio"] < 1.0001, view


def test_pixel_area_is_applied_exactly_once(evidence):
    result = F.audit_cross_pipeline(evidence["records"])
    assert result["pixel_area"]["applied_once"] is True
    assert result["pixel_area"]["expected_pc2"] == pytest.approx(1e4)
    assert set(result["pixel_area"]["value_counts"]) == {"10000.0"}


def test_downsample_targets_the_requested_size_and_conserves_mass():
    """800 -> 80 must give 80x80 block means, not 10x10, and preserve the sum."""
    img = np.arange(800 * 800, dtype=float).reshape(800, 800)
    out = R.downsample_to(img, 80)
    assert out.shape == (80, 80)
    assert out[0, 0] == pytest.approx(img[:10, :10].mean())
    assert out.sum() == pytest.approx(img.mean() * 6400)
    flat = np.ones((800, 800))
    assert R.downsample_to(flat, 80).sum() == pytest.approx(6400)
    for bad in (0, -1, 70, 1600):
        with pytest.raises(ValueError):
            R.downsample_to(img, bad)


def test_dihedral_search_covers_the_frozen_matrix():
    img = np.zeros((80, 80))
    img[10, 30] = 1.0
    variants = R.dihedral_maps(img)
    assert len(variants) == 8
    # the frozen operational transform is the x-mirror: [[-1,0],[0,1]]
    assert np.array_equal(variants["mirror_x"], img[:, ::-1])
    assert np.argwhere(variants["mirror_x"] == 1)[0].tolist() == [10, 49]


def test_cic_deposition_conserves_mass():
    rng = np.random.default_rng(7)
    n = 500
    u = rng.uniform(-30, 30, n)
    v = rng.uniform(-30, 30, n)
    mass = rng.uniform(0.5, 2.0, n)
    grid, inside, deposited = R.cic_map(u, v, mass, 80, 80.0)
    assert grid.shape == (80, 80)
    assert inside == pytest.approx(mass.sum(), rel=1e-12)
    assert deposited == pytest.approx(inside, rel=1e-9)


# ------------------------------------------------------------------- split
def test_split_reproduces_exactly_from_seed_and_selection(evidence):
    result = F.audit_split(evidence["split"], evidence["selection"], evidence["records"])
    assert result["independent_recomputation"]["same_membership"] is True
    assert result["independent_recomputation"]["matches_committed"] is True
    assert result["committed"]["membership_sha256"].startswith("cb7cd759")
    assert result["integrity"]["each_galaxy_in_exactly_one_partition"] is True
    assert result["integrity"]["covers_all_validated"] is True
    assert result["integrity"]["reserved_ids_present"] == []
    assert result["committed"]["counts"] == {"train": 89, "val": 21, "test": 18}


def test_split_is_galaxy_level_so_no_view_can_leak():
    """Membership is ids, so a galaxy's views and products cannot straddle partitions."""
    split = json.loads((EVIDENCE / "split.json").read_text())
    for part in split["partitions"].values():
        assert all(isinstance(i, int) for i in part["subhalo_ids"])
    all_ids = [i for p in split["partitions"].values() for i in p["subhalo_ids"]]
    assert len(all_ids) == len(set(all_ids)) == 128
    assert split["assignment_unit"].startswith("subhalo id")


def test_split_changes_when_the_seed_changes(evidence):
    a = F.recompute_split(evidence["selection"], seed=2027)
    b = F.recompute_split(evidence["selection"], seed=2028)
    assert a["membership_sha256"] != b["membership_sha256"]


# -------------------------------------------------- record schema / robustness
def test_per_galaxy_records_have_a_uniform_schema(evidence):
    required = {"subhalo_id", "snapshot", "stage", "validated", "particle", "dr2"}
    for sid, rec in evidence["records"].items():
        assert required <= set(rec), (sid, required - set(rec))
        assert rec["validated"] is True, sid
        assert rec["stage"] == "validated", sid
        part = rec["particle"]
        assert {"populations", "catalogue", "reconciliation", "views", "units"} <= set(part), sid


def test_missing_or_incomplete_records_are_handled_not_crashed(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({"subhalo_id": 1, "validated": False,
                                    "stage": "particle_failed", "error": "cutout HTTP 504"}) + "\n")
    rows = F.load_manifest(manifest)
    latest = F.latest_by_id(rows)
    assert latest[1]["validated"] is False
    assert F.audit_particles({})["populations"]["genuine_star_particles"] == 0
    assert F.audit_dr2({})["coverage"]["attenuated"]["cells_present"] == 0
    # an unparsable manifest line must be surfaced, never silently dropped
    manifest.write_text("{not json}\n")
    parsed = F.load_manifest(manifest)
    assert "__parse_error__" in parsed[0]


def test_summary_generation_is_idempotent(tmp_path):
    """Regenerating a summary twice from the same records must give identical bytes."""
    sys.path.insert(0, str(ROOT / "scripts" / "data"))
    import cohort128 as producer

    out = tmp_path
    (out / "galaxies").mkdir()
    manifest = out / "manifest.jsonl"
    manifest.write_text(json.dumps({"subhalo_id": 3, "stage": "validated", "validated": True,
                                    "duration_s": 12.0, "snapshot": 99,
                                    "raw_peak_bytes": 1000}) + "\n")
    (out / "galaxies" / "3.json").write_text(json.dumps(
        {"subhalo_id": 3, "validated": True, "stage": "validated", "snapshot": 99,
         "particle": {"populations": {"B_stars": {"n": 10, "mass_msun": 1e9},
                                      "C_wind": {"n": 0, "mass_msun": 0.0}},
                      "catalogue": {"mass_stars_msun": 1e9}, "views": {}, "units": {}},
         "dr2": {"band_view_completeness": {v: {b: {"attenuated": True, "nodust": True}
                                               for b in F.BANDS} for v in F.VIEWS},
                 "archive_bytes": 500, "n_members": 294, "malformed": []}}))
    args = type("A", (), {"count": 128, "max_gb": 10})()
    first = producer._summarise(out, manifest, [{"subhalo_id": 3}], {"source": "test"}, args, 1.0)
    second = producer._summarise(out, manifest, [{"subhalo_id": 3}], {"source": "test"}, args, 1.0)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_training_interface_is_declared_incompatible():
    """The loader must not silently consume this cohort under different semantics."""
    result = F.audit_training_interface(ROOT)
    assert result["can_consume_without_semantic_change"] is False
    ids = {i["id"] for i in result["incompatibilities"]}
    assert {"F1", "F2", "F3"} <= ids


def test_selection_positions_include_tercile_endpoints():
    """The audited truth: the position formula anchors at 0 and n-1.

    The first cohort's recorded policy text called these "interior quantiles",
    which was inaccurate. The behaviour is intentional and must not silently
    change, because the acquired cohort depends on it.
    """
    sys.path.insert(0, str(ROOT / "scripts" / "data"))
    import cohort128 as producer

    positions = producer._interior_positions(381, 43)
    assert positions[0] == 0 and positions[-1] == 380
    assert len(positions) == 43 and positions == sorted(positions)
    assert producer._interior_positions(10, 1) == [5]
    # no seed is accepted by the selection at all
    import inspect
    assert "seed" not in inspect.signature(producer.select_cohort).parameters


def test_cic_map_refuses_mismatched_arrays():
    """Real data found this: u,v over all particles while mass was genuine-only."""
    with pytest.raises(ValueError):
        R.cic_map(np.zeros(10), np.zeros(10), np.zeros(9), 80, 80.0)


def test_cic_map_places_mass_at_the_expected_pixel():
    grid, inside, deposited = R.cic_map(np.array([0.0]), np.array([0.0]),
                                        np.array([2.0]), 80, 80.0)
    assert deposited == pytest.approx(2.0)
    assert grid[40, 40] == pytest.approx(1.0) or grid[39:41, 39:41].sum() == pytest.approx(2.0)
