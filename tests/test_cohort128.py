"""Tests for Cohort-128 selection, member classification and DR2 inventory."""
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "audit"))
sys.path.insert(0, str(REPO / "scripts" / "data"))

import cohort128 as C

fits = pytest.importorskip("astropy.io.fits")


def make_catalogue(n=400, reserved=(208816, 601997, 544697, 208818, 582137, 184935,
                                    63891, 63871, 418335, 610988)):
    rows = []
    for i in range(n):
        sid = reserved[i] if i < len(reserved) else 1000 + i
        rows.append({"subhalo_id": sid, "stellar_mass": 1e9 * (1 + i), "gas_mass": 0.1,
                     "dm_mass": 1.0, "sfr": 0.01})
    return rows


# ------------------------------------------------------------- selection policy
def test_selection_is_deterministic():
    cat = make_catalogue()
    a = C.select_cohort(cat, 128)
    b = C.select_cohort(cat, 128)
    assert [r["subhalo_id"] for r in a] == [r["subhalo_id"] for r in b]


def test_reserved_camera_audit_galaxies_are_never_selected():
    cat = make_catalogue()
    chosen = {r["subhalo_id"] for r in C.select_cohort(cat, 128)}
    assert not (chosen & set(C.RESERVED)), "a reserved camera-audit galaxy leaked into the cohort"


def test_selection_respects_count_and_uniqueness():
    cat = make_catalogue()
    sel = C.select_cohort(cat, 128)
    assert len(sel) == 128
    ids = [r["subhalo_id"] for r in sel]
    assert len(ids) == len(set(ids))


def test_selection_spans_all_three_mass_terciles():
    cat = make_catalogue()
    sel = C.select_cohort(cat, 120)
    terciles = [r["mass_tercile"] for r in sel if r["mass_tercile"]]
    assert set(terciles) == {1, 2, 3}
    counts = {t: terciles.count(t) for t in (1, 2, 3)}
    assert max(counts.values()) - min(counts.values()) <= 1


def test_selection_excludes_nonpositive_mass():
    cat = make_catalogue(n=50)
    cat.append({"subhalo_id": 999999, "stellar_mass": 0.0})
    chosen = {r["subhalo_id"] for r in C.select_cohort(cat, 10)}
    assert 999999 not in chosen


def test_every_selected_row_carries_a_rationale():
    for row in C.select_cohort(make_catalogue(), 128):
        assert row["selection_rationale"]
        assert row["reserved_camera_audit"] is False


def test_selection_record_pins_seed_and_reserved_set():
    rec = C.selection_record(128, C.RESERVED)
    assert rec["seed"] == C.SELECTION_SEED
    assert rec["reserved_count"] == 10
    assert len(rec["reserved_sha256"]) == 64


# --------------------------------------------------------- member classification
@pytest.mark.parametrize("name,expect", [
    ("skirt_atlas2_63891/TNG63891_O1_SDSS_i.fits", ("broadband_intensity", "O1", "i", False)),
    ("skirt_atlas2_63891/TNG63891_O1_SDSS_i_nodust.fits", ("broadband_intensity", "O1", "i", True)),
    ("skirt_atlas2_63891/TNG063891_O5_SDSS_u.fits", ("broadband_intensity", "O5", "u", False)),
    ("skirt_atlas2_63891/TNG63891_O3_SDSS_z_nodust.fits", ("broadband_intensity", "O3", "z", True)),
    ("skirt_atlas2_63891/TNG63891_O2_stellarmass.fits", ("stellar_mass_map", "O2", None, False)),
])
def test_classify_member(name, expect):
    got = C.classify_member(name)
    assert (got["product"], got["view"], got["band"], got["nodust"]) == expect


def test_classify_member_ignores_non_fits():
    assert C.classify_member("readme.txt") is None


# ------------------------------------------------------------------- inventory
def _fits_bytes(shape=(64, 64), value=1.0, bunit="MJy/sr", ctype=False):
    data = np.full(shape, value, dtype=np.float32)
    hdu = fits.PrimaryHDU(data)
    hdu.header["BUNIT"] = bunit
    if ctype:
        hdu.header["CTYPE1"] = "RA---TAN"
    buf = io.BytesIO()
    hdu.writeto(buf)
    return buf.getvalue()


def build_archive(path: Path, malformed=True, duplicate=True):
    sid = 63891
    members = {
        f"skirt_atlas2_{sid}/TNG{sid}_O1_SDSS_i.fits": _fits_bytes(value=2.0),
        f"skirt_atlas2_{sid}/TNG{sid}_O1_SDSS_i_nodust.fits": _fits_bytes(value=1.5),
        f"skirt_atlas2_{sid}/TNG{sid}_O2_SDSS_u.fits": _fits_bytes(value=0.5),
        f"skirt_atlas2_{sid}/TNG{sid}_O2_stellarmass.fits": _fits_bytes(value=3.0, bunit="Msun/kpc^2"),
        f"skirt_atlas2_{sid}/README.txt": b"not a fits file",
    }
    if duplicate:
        members[f"skirt_atlas2_{sid}/TNG0{sid}_O1_SDSS_i.fits"] = _fits_bytes(value=2.0)
    with tarfile.open(path, "w:gz") as tar:
        for name, blob in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))
        if malformed:
            bad = b"not really a fits"
            info = tarfile.TarInfo(f"skirt_atlas2_{sid}/TNG{sid}_O4_SDSS_g.fits")
            info.size = len(bad)
            tar.addfile(info, io.BytesIO(bad))
    return path


def test_inventory_records_every_member_with_checksum(tmp_path):
    arc = build_archive(tmp_path / "a.tar.gz")
    inv = C.dr2_inventory(arc)
    assert inv["n_members"] == 7
    assert all(len(m["sha256"]) == 64 for m in inv["members"])
    assert inv["archive_sha256"] == C._sha256(arc)


def test_inventory_reports_units_and_absence_honestly(tmp_path):
    inv = C.dr2_inventory(build_archive(tmp_path / "a.tar.gz"))
    assert "MJy/sr" in inv["units_present"]
    comp = inv["band_view_completeness"]
    assert comp["O1"]["i"]["nodust"] is True
    assert comp["O1"]["i"]["attenuated"] is True
    assert comp["O5"]["z"]["attenuated"] is False, "absent products must read as absent, not zero"
    assert comp["O2"]["u"]["attenuated"] is True


def test_inventory_flags_malformed_members(tmp_path):
    inv = C.dr2_inventory(build_archive(tmp_path / "a.tar.gz"))
    assert inv["malformed"], "a truncated FITS must be reported, not skipped silently"
    assert any("O4" in m["member"] for m in inv["malformed"])


def test_inventory_detects_duplicate_products(tmp_path):
    inv = C.dr2_inventory(build_archive(tmp_path / "a.tar.gz"))
    dupes = [d for d in inv["duplicate_products"] if d["product"] == "broadband_intensity"
             and d["view"] == "O1" and d["band"] == "i"]
    assert dupes and dupes[0]["count"] == 2


def test_inventory_records_stellar_mass_maps_separately(tmp_path):
    inv = C.dr2_inventory(build_archive(tmp_path / "a.tar.gz"))
    assert inv["n_stellar_mass_maps"] == 1
    sm = inv["stellar_mass_maps"][0]
    assert sm["bunit"] == "Msun/kpc^2"
    assert sm["shape"] == [64, 64]


def test_inventory_finite_fraction_and_dimensions(tmp_path):
    inv = C.dr2_inventory(build_archive(tmp_path / "a.tar.gz"))
    img = next(m for m in inv["members"] if m.get("view") == "O1" and m.get("band") == "i")
    assert img["shape"] == [64, 64]
    assert img["finite_fraction"] == 1.0
    assert img["bunit"] == "MJy/sr"
    assert img["has_ctype"] is False, "DR2 carries no CTYPE; that must be recorded, not invented"


def test_corr_helper():
    a = np.arange(100, dtype=float).reshape(10, 10)
    assert C._corr(a, a) == pytest.approx(1.0, abs=1e-9)
    assert C._corr(a, a[:, ::-1]) is None or abs(C._corr(a, a[:, ::-1])) <= 1.0


def test_downsample_targets_the_requested_size():
    """The argument is the target side length, never the block size.

    The first real cohort run passed a target of 80 for an 800x800 published map
    into a helper that interpreted it as a block size, produced a 10x10 array and
    failed to broadcast against the 80x80 projection. The earlier test asserted
    the block-size reading, which is why it passed while the pipeline did not.
    """
    img = np.arange(800 * 800, dtype=float).reshape(800, 800)
    out = C._downsample_to(img, 80)
    assert out.shape == (80, 80)
    # exact block means, not a reshape artefact
    block = img[:10, :10]
    assert out[0, 0] == pytest.approx(block.mean())
    assert C._downsample_to(np.ones((800, 800)), 80).shape == (80, 80)
    assert C._downsample_to(np.ones((80, 80)), 8).shape == (8, 8)


@pytest.mark.parametrize("size", [0, -1, 81, 1600])
def test_downsample_rejects_impossible_targets(size):
    with pytest.raises(ValueError):
        C._downsample_to(np.ones((800, 800)), size)


def test_downsample_refuses_non_integer_ratios():
    with pytest.raises(ValueError):
        C._downsample_to(np.ones((800, 800)), 70)


def test_stellar_mass_maps_skip_members_without_a_parseable_view(tmp_path):
    """A stellar-mass member whose name carries no view must not poison sorting.

    On the second real run a member with an unparseable view reached a sorted()
    call and raised TypeError between str and None, discarding four otherwise
    sound acquisitions.
    """
    import tarfile
    from astropy.io import fits
    import io as _io

    buf = _io.BytesIO()
    def _fits(name, shape=(8, 8)):
        hdu = fits.PrimaryHDU(np.ones(shape, dtype=float))
        hdu.header["BUNIT"] = "Msun/pc**2"
        b = _io.BytesIO()
        fits.HDUList([hdu]).writeto(b)
        return name, b.getvalue()

    members = [_fits("TNG7_O1_SDSS_r_stellarmass.fits"),
               _fits("TNG7_stellarmass.fits"),          # no view at all
               _fits("TNG7_O3_SDSS_g_stellarmass.fits")]
    with tarfile.open(tmp_path / "a.tar.gz", "w:gz") as tar:
        for name, blob in members:
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            tar.addfile(info, _io.BytesIO(blob))

    smaps = C._read_stellar_mass_maps(tmp_path / "a.tar.gz")
    assert sorted(k for k in smaps if k) == ["O1", "O3"]
    assert None not in smaps
    inv = C.dr2_inventory(tmp_path / "a.tar.gz")
    assert inv["n_stellar_mass_maps"] == 3
    assert any(k.startswith("stellar_mass_map") for k in inv["member_classes"])
    # a stellar-mass map is not broadband intensity, so it must not fill the grid
    assert inv["band_view_completeness"]["O1"]["r"] == {"attenuated": False, "nodust": False}


def test_stellar_mass_map_wins_over_a_band_token():
    """'...SDSS_r_stellarmass.fits' is a stellar-mass map, not an r-band image."""
    cls = C.classify_member("TNG7_O1_SDSS_r_stellarmass.fits")
    assert cls["product"] == "stellar_mass_map"
    assert cls["view"] == "O1"
    assert C.classify_member("TNG7_O1_SDSS_r.fits")["product"] == "broadband_intensity"
    assert C.classify_member("TNG7_O1_SDSS_r_nodust.fits")["product"] == "broadband_intensity"


def test_pixel_area_conversion_matches_units():
    """Published surface densities are converted with a declared pixel area."""
    area = C._pixel_area_for("Msun/pc2", 0.1)
    assert area["unit"] == "pc^2" and area["value"] == pytest.approx(1e4)
    assert C._pixel_area_for("Msun/pc**2", 0.1)["value"] == pytest.approx(1e4)
    assert C._pixel_area_for("Msun/kpc^2", 0.1)["unit"] == "kpc^2"
    assert C._pixel_area_for("Msun/kpc^2", 0.1)["value"] == pytest.approx(0.01)
    # an unknown unit is refused, never guessed
    assert C._pixel_area_for("MJy/sr", 0.1) is None
    assert C._pixel_area_for("", 0.1) is None


def test_projection_constants_do_not_drift_from_the_frozen_orchestrator():
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "scripts" / "audit"))
    import r2_stage3_orchestrator as O
    assert C.PIXEL_KPC == O.PIXEL_KPC
    assert C.N_PIX == O.N_PIX


def test_qa_aggregates_summarise_validated_records_only():
    def rec(sid, valid, corr_x, corr_d, ratio, wind_n=0, retention=0.99, resid=1e-6):
        return {
            "subhalo_id": sid, "validated": valid, "stage": "validated" if valid else "exception",
            "selection": {"mass_tercile": 1},
            "particle": {"views": {v: {"mass_fraction_inside": retention,
                                       "conservation_residual": resid} for v in C.VIEWS},
                         "populations": {"B_stars": {"n": 100, "mass_msun": 1e9},
                                         "C_wind": {"n": wind_n, "mass_msun": float(wind_n)},
                                         "wind_mass_fraction": wind_n / 1e3,
                                         "decomposition_residual_msun": 0.0},
                         "reconciliation": {"stellar_relative_residual": 1e-9,
                                            "wind_explains_discrepancy": True}},
            "cross_pipeline": {v: {"status": "compared", "corr_xmirror": corr_x,
                                   "corr_direct": corr_d, "mass_ratio": ratio} for v in C.VIEWS},
            "dr2": {"archive_bytes": 1e8, "n_members": 294, "malformed": [], "n_stellar_mass_maps": 7,
                    "units_present": ["MJy/sr", "Msun/pc2"], "image_shapes": [[800, 800]]},
        }

    qa = C._qa_aggregates([rec(1, True, 0.9999, 0.99, 1.0002, wind_n=2),
                           rec(2, True, 0.9998, 0.98, 0.9998, wind_n=0),
                           rec(3, False, None, None, None)])
    assert qa["stage_taxonomy"] == {"validated": 2, "exception": 1}
    assert qa["cross_pipeline_vs_published_stellarmass"]["O1"]["n_compared"] == 2
    assert qa["cross_pipeline_vs_published_stellarmass"]["O1"]["n_wins_xmirror"] == 2
    assert qa["cross_pipeline_vs_published_stellarmass"]["O1"]["median_corr_xmirror"] == pytest.approx(0.99985)
    assert qa["populations"]["genuine_stars_total"] == 200
    assert qa["populations"]["n_galaxies_with_wind_particles"] == 1
    assert qa["retention_mass_fraction_inside"]["O3"]["median"] == pytest.approx(0.99)
    assert qa["dr2"]["galaxies_without_stellar_mass_maps"] == 0
    assert qa["selection_of_validated"]["tercile_counts"] == {"1": 2}


def test_manifest_retry_counts_once(tmp_path):
    """A galaxy that failed then succeeded must not be counted as a failure."""
    out = tmp_path
    (out / "galaxies").mkdir()
    manifest = out / "manifest.jsonl"
    rows = [
        {"subhalo_id": 5, "stage": "exception", "validated": False},
        {"subhalo_id": 5, "stage": "validated", "validated": True, "duration_s": 20.0},
        {"subhalo_id": 6, "stage": "exception", "validated": False, "duration_s": 9.0},
    ]
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for sid in (5, 6):
        (out / "galaxies" / f"{sid}.json").write_text(json.dumps(
            {"subhalo_id": sid, "validated": sid == 5, "stage": "validated" if sid == 5 else "exception",
             "dr2": {"band_view_completeness": {v: {b: {"attenuated": True, "nodust": True}
                                                   for b in C.BANDS} for v in C.VIEWS}}}))
    summary = C._summarise(out, manifest, [{"subhalo_id": 5}, {"subhalo_id": 6}],
                           {"source": "test"}, type("A", (), {"count": 128, "max_gb": 10})(), 1.0)
    assert summary["counts"]["attempted"] == 2
    assert summary["counts"]["attempts_total"] == 3
    assert summary["counts"]["distinct_validated"] == 1
    assert summary["counts"]["incomplete_or_failed"] == 1
    assert summary["completeness"]["band_present_any_view"]["r"] == 1


@pytest.mark.parametrize("err,expected", [
    ("cutout HTTP 504", True),
    ("cutout HTTP 403", True),
    ("cutout HTTP 429", True),
    ("<urlopen error timed out>", True),
    ("cutout HTTP 404", False),
    ("no PartType4; top=[]", False),
    ("array integrity checks failed", False),
    (None, False),
])
def test_retryable_classification(err, expected):
    """Transport failures are retried; an absent product is not."""
    assert C._retryable(err) is expected


def test_failure_stages_reach_the_taxonomy(tmp_path):
    """Failures must appear in the stage taxonomy, not vanish with the successes."""
    out = tmp_path
    (out / "galaxies").mkdir()
    manifest = out / "manifest.jsonl"
    rows = [{"subhalo_id": 1, "stage": "validated", "validated": True, "duration_s": 20.0},
            {"subhalo_id": 2, "stage": "particle_failed", "validated": False,
             "error": "cutout HTTP 504"}]
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "galaxies" / "1.json").write_text(json.dumps(
        {"subhalo_id": 1, "validated": True, "stage": "validated",
         "dr2": {"band_view_completeness": {v: {b: {"attenuated": True, "nodust": True}
                                               for b in C.BANDS} for v in C.VIEWS}}}))
    (out / "galaxies" / "2.json").write_text(json.dumps(
        {"subhalo_id": 2, "validated": False, "stage": "particle_failed",
         "error": "cutout HTTP 504"}))
    summary = C._summarise(out, manifest, [{"subhalo_id": 1}, {"subhalo_id": 2}],
                           {"source": "test"}, type("A", (), {"count": 128, "max_gb": 10})(), 1.0)
    assert summary["qa"]["stage_taxonomy"] == {"validated": 1, "particle_failed": 1}
    assert summary["counts"]["distinct_validated"] == 1


def test_split_is_deterministic_disjoint_and_complete():
    rows = [{"subhalo_id": 1000 + i, "mass_tercile": (i % 3) + 1} for i in range(128)]
    s1 = C.make_split(rows)
    s2 = C.make_split(list(reversed(rows)))          # input order must not matter
    assert s1["membership_sha256"] == s2["membership_sha256"] == s1["membership_sha256"]
    ids = [i for p in s1["partitions"].values() for i in p["subhalo_ids"]]
    assert len(ids) == len(set(ids)) == 128
    assert set(ids) == {r["subhalo_id"] for r in rows}
    assert s1["n_total"] == 128
    assert s1["training_performed"] is False
    # a galaxy-level split keeps every product together by construction
    assert all(isinstance(i, int) for i in ids)


def test_split_is_stratified_and_excludes_the_audit_galaxies():
    rows = [{"subhalo_id": 3000 + i, "mass_tercile": (i % 3) + 1} for i in range(120)]
    split = C.make_split(rows)
    comp = [split["partitions"]["train"]["tercile_composition"].get(str(t), 0) for t in (1, 2, 3)]
    assert max(comp) - min(comp) <= 1
    reserved = sorted(C.RESERVED)
    assert all(r not in split["partitions"][p]["subhalo_ids"]
               for p in split["partitions"] for r in reserved)
    with pytest.raises(ValueError):
        C.make_split([{"subhalo_id": reserved[0], "mass_tercile": 1}])


def test_split_seed_changes_membership():
    rows = [{"subhalo_id": 5000 + i, "mass_tercile": (i % 3) + 1} for i in range(60)]
    a = C.make_split(rows, seed=1)
    b = C.make_split(rows, seed=2)
    assert a["membership_sha256"] != b["membership_sha256"]
    assert a["n_total"] == b["n_total"] == 60


def test_records_without_the_validated_flag_still_count():
    """Twelve records predate the flag; the QA must read them, not drop them."""
    rec = {"subhalo_id": 1, "stage": "validated", "particle": {}, "dr2": {}, "cross_pipeline": {}}
    qa = C._qa_aggregates([rec])
    assert qa["stage_taxonomy"] == {"validated": 1}
    assert "median_abs_stellar_relative_residual_ppm" in qa["catalogue_reconciliation"]


def test_stellar_residual_uses_exact_masses_not_the_rounded_field():
    rec = {"particle": {"populations": {"B_stars": {"mass_msun": 1.0000008e9}},
                        "catalogue": {"mass_stars_msun": 1.0e9},
                        # the orchestrator's rounded field would say 0.0
                        "reconciliation": {"stellar_relative_residual": -0.0}}}
    ppm = C._stellar_residual_ppm([rec])
    assert ppm[0] == pytest.approx(0.8, abs=1e-6)
    qa = C._qa_aggregates([{"validated": True, "stage": "validated",
                            "particle": rec["particle"], "dr2": {}, "cross_pipeline": {}}])
    assert qa["catalogue_reconciliation"]["max_abs_stellar_relative_residual_ppm"] == pytest.approx(0.8, abs=1e-6)
    assert qa["catalogue_reconciliation"]["exact_masses_available"] == 1


def test_stellar_residual_is_none_when_the_catalogue_mass_is_missing():
    rec = {"particle": {"populations": {"B_stars": {"mass_msun": 1e9}}, "catalogue": {}}}
    assert C._stellar_residual_ppm([rec]) == [None]


def test_completeness_counts_bands_and_views_separately(tmp_path):
    out = tmp_path
    (out / "galaxies").mkdir()
    manifest = out / "manifest.jsonl"
    manifest.write_text(json.dumps({"subhalo_id": 1, "stage": "validated",
                                    "validated": True, "snapshot": 99}) + "\n")
    comp = {v: {b: {"attenuated": b in ("r", "i"), "nodust": b == "r"} for b in C.BANDS}
            for v in C.VIEWS}
    (out / "galaxies" / "1.json").write_text(json.dumps(
        {"subhalo_id": 1, "validated": True, "stage": "validated", "snapshot": 99,
         "dr2": {"band_view_completeness": comp, "archive_sha256": "ab" * 32,
                 "n_duplicate_products": 288, "malformed": []}}))
    summary = C._summarise(out, manifest, [{"subhalo_id": 1}], {"source": "test"},
                           type("A", (), {"count": 128, "max_gb": 10})(), 1.0)
    assert summary["completeness"]["band_by_view"]["O1"]["r"] == {"attenuated": 1, "nodust": 1}
    assert summary["completeness"]["band_by_view"]["O1"]["u"] == {"attenuated": 0, "nodust": 0}
    assert summary["completeness"]["band_present_any_view"]["r"] == 1
    assert summary["completeness"]["band_present_any_view"]["u"] == 0
    assert summary["identity"]["distinct_archive_sha256"] == 1
    assert summary["identity"]["snapshots"] == [99]
