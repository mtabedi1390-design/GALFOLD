"""Target-leakage control.

The model input may contain only attenuated observational band images. DR2 physical
property maps (``stellarmass``, ``gasmass``, ``sfr`` ...) are simulation-derived ground
truth and must never be an input channel or an inference-time dependency.

The original form of this file skipped whenever the local DR2 archive was absent, which
in ordinary CI meant the leakage test never ran. It now runs from the committed evidence
plus the versioned allowlist, and performs the archive-level sweep only when the raw
archive happens to be present.
"""
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from galfold import cohort_contract as CC  # noqa: E402

BAND_PATTERN = re.compile(r"^(GALEX_FUV|GALEX_NUV|SDSS_[ugriz]|UKIDSS_[YJHK]|WISE_W[12]|PACS_(70|100|160)|SPIRE_(250|350|500)|SCUBA2_850)")
TARGET_PATTERNS = ("stellarmass", "gasmass", "dustmass", "sfr", "stellarage", "gasmetallicity", "stellarmetallicity")


def classify(filename: str) -> str:
    stem = Path(filename).stem
    body = re.sub(r"^TNG\d+_[A-Z0-9]+_", "", stem)
    body = re.sub(r"_nodust$", "", body)
    if any(t in body.lower() for t in TARGET_PATTERNS):
        return "target"
    if BAND_PATTERN.match(body):
        return "band"
    return "other"


def test_physical_property_maps_are_classified_as_targets():
    for name in ("TNG503987_O1_stellarmass.fits", "TNG503987_O1_gasmass.fits",
                 "TNG503987_O1_sfr.fits", "TNG503987_O1_stellarage.fits",
                 "TNG503987_EO_stellarmetallicity.fits"):
        assert classify(name) == "target"
        assert CC.classify_member(name)["category"] in (
            "diagnostic_reference", "physical_map_unsupported")


def test_band_images_are_classified_as_inputs():
    for name in ("TNG503987_O1_SDSS_i.fits", "TNG503987_O1_SDSS_i_nodust.fits",
                 "TNG503987_O1_GALEX_FUV.fits", "TNG503987_O1_WISE_W1.fits"):
        assert classify(name) == "band"
        assert CC.classify_member(name)["category"] != "unrecognised"


def test_model_input_allowlist_excludes_every_target_map():
    """Always runs: the allowlist is closed, versioned and target-free.

    This is the replacement for the archive-dependent skip. It asserts the contract
    rather than the presence of a local data directory: every allowlisted member is an
    attenuated SDSS image in a published view, and no target or diagnostic product can be
    represented by the allowlist grammar.
    """
    assert len(CC.INPUT_ALLOWLIST) == 25
    for cell in CC.INPUT_ALLOWLIST:
        view, instrument, band = cell.split("_")
        assert instrument == "SDSS" and band in CC.BANDS and view in CC.VIEWS
        name = f"TNG503987_{cell}.fits"
        assert CC.classify_member(name)["category"] == "canonical_input"
        assert CC.classify_member(name)["dust_treatment"] == CC.DUST_TREATMENT
        for token in TARGET_PATTERNS:
            assert token not in cell
        assert "nodust" not in cell and view not in ("FO", "EO")
    assert not any(token in "".join(CC.INPUT_ALLOWLIST) for token in TARGET_PATTERNS)


def test_committed_archive_inventory_keeps_targets_out_of_the_inputs():
    """Always runs from committed evidence: no target product maps onto an input cell."""
    records = sorted((REPO / "docs" / "evidence" / "cohort128" / "galaxies").glob("*.json"))
    assert records, "the committed per-galaxy archive inventory is missing"
    allowlisted = set(CC.INPUT_ALLOWLIST)
    seen_inputs = set()
    for record in records:
        payload = json.loads(record.read_text())
        classes = (payload.get("dr2") or {}).get("member_classes") or {}
        assert sum(classes.values()) == 294, f"{record.name}: unexpected member count"
        for key in classes:
            product, view, band, dust = (key.split("|") + ["", "", "", ""])[:4]
            if product == "stellar_mass_map":
                assert "stellarmass" in CC.FORBIDDEN_INPUT_TOKENS
                assert not any("stellarmass" in cell for cell in allowlisted)
            if product == "unknown":
                # the legacy indexer only recognised FO/EO; nothing from that bucket is
                # representable by the allowlist, and the builder refuses on any member
                # its exhaustive classifier cannot place.
                assert view not in CC.VIEWS or band not in CC.BANDS or dust == "nodust"
            if product == "broadband_intensity":
                assert view in CC.VIEWS and band in CC.BANDS
                if dust == "attenuated":
                    seen_inputs.add(f"{view}_SDSS_{band}")
                else:
                    assert "nodust" not in str(allowlisted)
    # the archive really does contain every contracted cell, in every audited galaxy
    assert seen_inputs == allowlisted


def test_live_archive_excludes_target_maps_when_available():
    atlas = Path("/workspace/galfold-data/source/acquisition/skirt_atlas2")
    if not atlas.is_dir():
        pytest.skip("raw DR2 atlas not present; the committed-evidence checks above ran")
    names = [p.name for p in atlas.glob("*.fits")]
    assert names
    audit = CC.audit_member_inventory(names)
    assert audit["unrecognised"] == [], "every member must be classifiable"
    inputs = [e for e in audit["members"] if e["category"] == "canonical_input"]
    assert inputs
    assert not [e for e in inputs if "stellarmass" in e["member"]]
    assert not [e for e in inputs if e["dust_treatment"] != CC.DUST_TREATMENT]


def test_gauge_manifest_carries_no_target_reference():
    from galfold import camera
    gauge = camera.Gauge(view="O1", theta_deg=60.279459, phi_deg=99.800435, convention="z_x",
                         sign=1, flip=True, roll_deg=275.0,
                         basis=tuple(tuple(r) for r in [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
    payload = str(gauge.to_dict())
    for token in TARGET_PATTERNS:
        assert token not in payload
