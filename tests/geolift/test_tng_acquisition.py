"""Authenticated TNG acquisition (Actions-side) and real-data tier contracts.

The acquisition script is the only component that touches ``TNG_API_KEY``;
these tests pin (a) deterministic mass-stratified cohort selection, (b) HTTP
failure classification by cause (never "assume the key is invalid"), (c) a
closed fail when the key is absent, (d) the end-to-end raw cutout -> canonical
catalog (genuine stars only) -> manifest path with a fake endpoint, and (e)
that no credential value ever reaches an output file. They also pin the
real-data tier's domain handling: stars outside the reconstruction box are
excluded (never clipped onto the edge cells) and the enclosed fraction is
recorded.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="PyTorch is required for the GeoLift data contracts")
import h5py  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
# Seven of the 60 PartType4 entries are wind-phase; catalogue/API stellar mass
# must match the 53 genuine stars (SFT>0), not the all-PartType4 sum.
FAKE_MASS_MSUN = 53 * 8.5e-4 * 1e10 / 0.6774


def _load_acquirer():
    spec = importlib.util.spec_from_file_location(
        "acquire_tng_cohort", REPO / "scripts" / "data" / "acquire_tng_cohort.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_fake_cutout(path: Path, subhalo_id: int, n: int = 60, seed: int = 0) -> None:
    rng = np.random.default_rng(seed + subhalo_id)
    with h5py.File(path, "w") as fh:
        header = fh.create_group("Header")
        header.attrs["HubbleParam"] = 0.6774
        header.attrs["Time"] = 1.0
        header.attrs["Redshift"] = 0.0
        grp = fh.create_group("PartType4")
        grp.create_dataset("Coordinates", data=rng.normal(0.0, 3.0, (n, 3)))
        grp.create_dataset("Masses", data=np.full(n, 8.5e-4))  # 1e10 Msun/h units
        sft = rng.uniform(0.2, 1.0, n)
        # wind-phase stars carry NEGATIVE formation times in real TNG50-1 cutouts
        # (e.g. -0.238): the genuine-star filter must remove them, never the galaxy
        sft[:7] = -rng.uniform(0.01, 0.9, 7)
        grp.create_dataset("GFM_StellarFormationTime", data=sft)
        grp.create_dataset("ParticleIDs", data=np.arange(n, dtype=np.int64) + subhalo_id * 1000)


def test_select_cohort_is_deterministic_and_mass_stratified():
    acq = _load_acquirer()
    catalogue = [{"subhalo_id": i, "stellar_mass": 10.0 + i * 0.001} for i in range(1000)]
    a = acq.select_cohort(catalogue, 40, seed=1)
    b = acq.select_cohort(catalogue, 40, seed=1)
    assert [r["subhalo_id"] for r in a] == [r["subhalo_id"] for r in b]
    assert len(a) == 40 and len(a) == len({r["subhalo_id"] for r in a})
    masses = np.array([r["stellar_mass"] for r in a])
    # every mass decile of the parent sample is represented
    covered = {min(9, int((m - 10.0) * 10)) for m in masses}
    assert covered == set(range(10))
    assert acq.select_cohort(catalogue, 40, seed=2)  # other seeds still valid


@pytest.mark.parametrize("status,expected,retries_expected", [
    (401, "authentication_rejected", 1), (403, "permission_denied", 5),
    (404, "object_not_found", 1), (429, "rate_limited", 5), (503, "server_error", 5)])
def test_fetch_cutout_classifies_endpoint_failures_by_cause(monkeypatch, tmp_path, status, expected, retries_expected):
    acq = _load_acquirer()
    import requests

    calls = {"n": 0}

    class FakeResponse:
        def __init__(self, status_code):
            self.status_code = status_code
            self.headers = {}
            self.text = "endpoint said no"
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def iter_content(self, chunk_size):
            return iter(())

    def fake_get(url, **kwargs):
        calls["n"] += 1
        assert kwargs["headers"]["api-key"] == "not-a-real-key"
        return FakeResponse(status)

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(acq.time, "sleep", lambda s: None)
    destination = tmp_path / "never_written.hdf5"
    rec = acq.fetch_cutout(17, destination, "not-a-real-key")
    assert rec["failure"] == expected and rec["http_status"] == status
    assert calls["n"] == retries_expected
    assert "not-a-real-key" not in json.dumps(rec)
    assert not destination.exists()
    assert not destination.with_name(destination.name + ".part").exists()


def test_acquisition_without_key_fails_closed(tmp_path, monkeypatch):
    acq = _load_acquirer()
    monkeypatch.delenv("TNG_API_KEY", raising=False)
    rc = acq.main(["--out", str(tmp_path / "out"), "--raw-dir", str(tmp_path / "raw")])
    assert rc == 3
    assert not list(tmp_path.iterdir()) or not any((tmp_path / "out").iterdir())


def test_acquisition_end_to_end_with_fake_endpoint(tmp_path, monkeypatch):
    acq = _load_acquirer()
    catalogue = [{"subhalo_id": i, "stellar_mass": FAKE_MASS_MSUN * (1 + 0.001 * i)} for i in range(6)]
    monkeypatch.setattr(acq.C, "fetch_catalogue", lambda cache: catalogue)
    seen = []

    def fake_fetch(subhalo_id, dest, key):
        assert key == "unit-test-key"  # the key reaches the request only
        seen.append(subhalo_id)
        _write_fake_cutout(dest, subhalo_id)
        return {"http_status": 200, "bytes": dest.stat().st_size, "attempts": 1}

    monkeypatch.setattr(acq, "fetch_cutout", fake_fetch)
    monkeypatch.setattr(acq, "verify_authentication", lambda key: {"http_status": 200, "simulation": "TNG50-1"})
    monkeypatch.setattr(acq, "validate_subhalo", lambda sid, key: {
        "snap": 99, "len_stars_api": 60, "mass_stars_api_1e10Msun_per_h": 53 * 8.5e-4, "api_metadata_complete": True})
    monkeypatch.setenv("TNG_API_KEY", "unit-test-key")
    out, raw = tmp_path / "ds", tmp_path / "raw"
    rc = acq.main(["--out", str(out), "--raw-dir", str(raw), "--cohort-size", "4"])
    assert rc == 0 and len(seen) == 4
    files = sorted(out.glob("*.hdf5"))
    assert len(files) == 4 and not list(raw.glob("*.hdf5"))  # raw scratch cleaned
    info = json.loads((out / "dataset_info.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    assert info["acquired"] == 4 and info["failed"] == 0
    assert info["wind_phase_excluded_total"] == 4 * 7 and info["genuine_star_filter"] == "GFM_StellarFormationTime>0"
    # credential never reaches any output file
    for p in out.iterdir():
        assert "unit-test-key" not in p.read_bytes().decode("latin-1") if p.suffix == ".json" else True
    # catalogs pass the strict genuine-star contract
    from galfold.adapters.hdf5 import CanonicalHDF5Adapter
    cat = CanonicalHDF5Adapter(files[0]).load_catalog(require_genuine_stars=True)
    assert cat.genuine_stars_proven and (cat.stellar_formation_time > 0).all()
    assert manifest["galaxies"][files[0].stem]["status"] == "acquired"
    g = manifest["galaxies"][files[0].stem]
    assert g["mass_consistent"] and g["mass_consistency_rel_err_catalog"] < 1e-3 and g["n_wind_phase_raw"] == 7
    assert abs(g["mass_consistency_rel_err_api"]) < 1e-9 and g["api_metadata_complete"]
    assert 0.0 < g["mass_fraction_in_box_24kpc"] <= 1.0 and g["r_half_genuine_kpc"] > 0
    val = json.loads((out / "dataset_validation.json").read_text())
    assert val["passed"] and not val["credential_in_outputs"] and val["galaxies_checked"] == 4
    assert info["content_declaration"]["content_class"] == "intrinsic_stellar_particle_catalogs"
    assert not any(info["content_declaration"]["contains"][k] for k in ("skirt_images", "projected_mass_maps", "synthetic_particles"))
    assert info["authentication_check"]["http_status"] == 200


def test_authentication_rejection_stops_before_any_download(tmp_path, monkeypatch):
    acq = _load_acquirer()
    calls = []
    monkeypatch.setattr(acq, "fetch_cutout", lambda *a, **k: calls.append(1))
    monkeypatch.setattr(acq, "verify_authentication", lambda key: (_ for _ in ()).throw(
        acq.HttpFailure(403, "/api/TNG50-1/", "Failed session auth")))
    monkeypatch.setenv("TNG_API_KEY", "unit-test-key")
    out = tmp_path / "ds"
    rc = acq.main(["--out", str(out), "--raw-dir", str(tmp_path / "raw")])
    assert rc == 4 and calls == [] and not list(out.glob("*.hdf5"))


def test_mass_inconsistent_galaxy_is_excluded(tmp_path, monkeypatch):
    acq = _load_acquirer()
    catalogue = [{"subhalo_id": i, "stellar_mass": FAKE_MASS_MSUN * 1.3} for i in range(3)]
    monkeypatch.setattr(acq.C, "fetch_catalogue", lambda cache: catalogue)
    monkeypatch.setattr(acq, "verify_authentication", lambda key: {"http_status": 200})
    # the catalogue reports a stellar mass 30% above the cutout: inconsistent -> excluded, never published
    monkeypatch.setattr(acq, "validate_subhalo", lambda sid, key: {
        "snap": 99, "len_stars_api": 60, "mass_stars_api_1e10Msun_per_h": 53 * 8.5e-4, "api_metadata_complete": True})
    monkeypatch.setattr(acq, "fetch_cutout", lambda sid, dest, key: (_write_fake_cutout(dest, sid),
                                                                     {"http_status": 200, "bytes": 1, "attempts": 1})[1])
    monkeypatch.setenv("TNG_API_KEY", "unit-test-key")
    out = tmp_path / "ds"
    rc = acq.main(["--out", str(out), "--raw-dir", str(tmp_path / "raw"), "--cohort-size", "3"])
    assert rc == 2  # nothing valid acquired
    manifest = json.loads((out / "manifest.json").read_text())
    # inconsistent candidates are recorded as rejections with their cause, never as cohort members
    assert manifest["galaxies"] == {} and len(manifest["rejected"]) == 3
    assert all(g["status"] == "failed" and not g["mass_consistent"] for g in manifest["rejected"].values())
    assert {g["failure_class"] for g in manifest["rejected"].values()} == {"mass_inconsistent"}
    assert manifest["failed"] == 3 and manifest["candidates_rejected"] == 3 and not list(out.glob("*.hdf5"))


def test_completeness_verification_detects_corruption(tmp_path, monkeypatch):
    acq = _load_acquirer()
    cat = [{"subhalo_id": i, "stellar_mass": FAKE_MASS_MSUN} for i in range(2)]
    monkeypatch.setattr(acq.C, "fetch_catalogue", lambda cache: cat)
    monkeypatch.setattr(acq, "verify_authentication", lambda key: {"http_status": 200})
    monkeypatch.setattr(acq, "validate_subhalo", lambda sid, key: {
        "snap": 99, "len_stars_api": 60, "mass_stars_api_1e10Msun_per_h": 53 * 8.5e-4, "api_metadata_complete": True})
    monkeypatch.setattr(acq, "fetch_cutout", lambda sid, dest, key: (_write_fake_cutout(dest, sid),
                                                                     {"http_status": 200, "bytes": 1, "attempts": 1})[1])
    monkeypatch.setenv("TNG_API_KEY", "unit-test-key")
    out = tmp_path / "ds"
    assert acq.main(["--out", str(out), "--raw-dir", str(tmp_path / "raw"), "--cohort-size", "2"]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert acq.verify_completeness(out, manifest, "unit-test-key")["passed"]
    target = next(out.glob("*.hdf5"))
    data = bytearray(target.read_bytes()); data[-64:] = b"\x00" * 64; target.write_bytes(bytes(data))
    ver = acq.verify_completeness(out, manifest, "unit-test-key")
    assert not ver["passed"] and any("sha256" in p or "Error" in p for p in ver["problems"])
    assert ver["credential_in_outputs"] is False


def test_out_of_box_stars_are_excluded_not_clipped():
    from galfold.geolift.particle import level_mass_grid
    coords = np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [0.0, -60.0, 0.0]])
    masses = np.array([1.0, 5.0, 7.0])
    vol = level_mass_grid(coords, masses, 4, 16.0)
    assert vol.sum() == 1.0 and vol[2, 2, 2] == 1.0
    assert vol[3].sum() == 0.0 and vol[:, 0, :].sum() == 0.0


def test_raw_cutout_dataset_records_in_box_fraction_and_domain(tmp_path):
    from galfold.geolift.data import RawCutoutDataset
    from galfold.adapters.tng_raw import convert_raw_cutout
    raw = tmp_path / "raw.hdf5"
    rng = np.random.default_rng(3)
    with h5py.File(raw, "w") as fh:
        header = fh.create_group("Header")
        header.attrs["HubbleParam"], header.attrs["Time"], header.attrs["Redshift"] = 0.6774, 1.0, 0.0
        grp = fh.create_group("PartType4")
        n = 200
        x = rng.normal(0.0, 2.0, (n, 3))
        x[:20] += np.array([40.0, 0.0, 0.0])  # a bound outlying population beyond the box
        grp.create_dataset("Coordinates", data=x)
        grp.create_dataset("Masses", data=np.full(n, 8.5e-4))
        grp.create_dataset("GFM_StellarFormationTime", data=rng.uniform(0.2, 1.0, n))
    conv = convert_raw_cutout(raw, tmp_path / "7.hdf5", subhalo_id=7)
    canon = tmp_path / "canon"; canon.mkdir()
    convert_raw_cutout(raw, canon / "7.hdf5", subhalo_id=7)
    item = None
    for split in ("train", "validation", "test"):
        ds = RawCutoutDataset(str(canon), split=split, target_grid=8, image_size=8, half_extent=16.0)
        if len(ds):
            item = ds[0]
            break
    assert item is not None
    pb = item["particles"]
    assert (np.abs(pb.coords_kpc) < 16.0).all()
    assert 0.0 < pb.meta["mass_fraction_in_box"] < 1.0
    assert pb.meta["n_genuine_stars_total"] == conv["n_genuine_stars"]
    assert item["volume"].sum() == pytest.approx(pb.masses_msun.sum(), rel=1e-5)
    assert ds.half_extent == 16.0


def test_build_payload_appends_validated_dataset_source(tmp_path, monkeypatch):
    from scripts.kaggle.build_payload import main
    monkeypatch.setenv("KAGGLE_KERNEL_ID", "owner/kernel-slug")
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"mode": "geolift_train", "dataset_sources": []}))
    template = REPO / "infra" / "kaggle" / "remote_runner.py"
    out = tmp_path / "payload"
    commit = "a" * 40
    assert main(["--config", str(cfg), "--template", str(template), "--output", str(out),
                 "--commit", commit, "--dataset-source", "owner/galfold-tng50-cutouts"]) == 0
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == ["owner/galfold-tng50-cutouts"]
    with pytest.raises(SystemExit):
        main(["--config", str(cfg), "--template", str(template), "--output", str(tmp_path / "p2"),
              "--commit", commit, "--dataset-source", "not a handle"])


def test_validate_subhalo_tolerates_official_key_styles(monkeypatch):
    acq = _load_acquirer()
    docs = {}
    monkeypatch.setattr(acq, "_get_json", lambda path, key: docs[path])
    docs["/TNG50-1/snapshots/99/subhalos/1/"] = {"snap": 99, "len_STARS": 5, "mass_STARS": 0.01}  # official style
    r = acq.validate_subhalo(1, "k")
    assert r["snap"] == 99 and r["len_stars_api"] == 5 and r["mass_stars_api_1e10Msun_per_h"] == 0.01
    assert r["api_metadata_complete"]
    # Actual documented flattened API payload uses lowercase top-level keys.
    docs["/TNG50-1/snapshots/99/subhalos/5/"] = {"snap": 99, "len_stars": 5, "mass_stars": 0.01}
    r = acq.validate_subhalo(5, "k")
    assert r["snap"] == 99 and r["len_stars_api"] == 5
    assert r["mass_stars_api_1e10Msun_per_h"] == 0.01 and r["api_metadata_complete"]
    docs["/TNG50-1/snapshots/99/subhalos/2/"] = {"id": 2}  # no metadata: not rejected, recorded as incomplete
    r = acq.validate_subhalo(2, "k")
    assert r["api_metadata_complete"] is False and r["mass_stars_api_1e10Msun_per_h"] is None
    docs["/TNG50-1/snapshots/99/subhalos/3/"] = {"snap": 98, "len_STARS": 5, "mass_STARS": 0.01}
    with pytest.raises(ValueError, match="not at snapshot"):
        acq.validate_subhalo(3, "k")
    docs["/TNG50-1/snapshots/99/subhalos/4/"] = {"snap": 99, "len_STARS": 0, "mass_STARS": 0.0}
    with pytest.raises(ValueError, match="no stellar particles"):
        acq.validate_subhalo(4, "k")


def test_validate_subhalo_rejects_nonfinite_or_nonpositive_api_stellar_mass(monkeypatch):
    acq = _load_acquirer()
    docs = {}
    monkeypatch.setattr(acq, "_get_json", lambda path, key: docs[path])
    for mass in (0.0, -0.1, float("nan"), float("inf")):
        docs["/TNG50-1/snapshots/99/subhalos/8/"] = {
            "snap": 99, "len_stars": 5, "mass_stars": mass,
        }
        with pytest.raises(ValueError, match="invalid API stellar mass"):
            acq.validate_subhalo(8, "k")



def test_partial_cohort_fails_closed_even_when_some_galaxies_are_valid(tmp_path, monkeypatch):
    acq = _load_acquirer()
    catalogue = [{"subhalo_id": i, "stellar_mass": FAKE_MASS_MSUN} for i in range(2)]
    monkeypatch.setattr(acq.C, "fetch_catalogue", lambda cache: catalogue)
    monkeypatch.setattr(acq, "verify_authentication", lambda key: {"http_status": 200})
    monkeypatch.setattr(acq, "validate_subhalo", lambda sid, key: {
        "snap": 99, "len_stars_api": 60,
        "mass_stars_api_1e10Msun_per_h": 53 * 8.5e-4,
        "api_metadata_complete": True,
    })
    monkeypatch.setattr(acq, "fetch_cutout", lambda sid, dest, key: (
        _write_fake_cutout(dest, sid), {"http_status": 200, "bytes": 1, "attempts": 1}
    )[1])
    monkeypatch.setenv("TNG_API_KEY", "unit-test-key")
    out = tmp_path / "ds"
    rc = acq.main([
        "--out", str(out), "--raw-dir", str(tmp_path / "raw"), "--cohort-size", "3"
    ])
    assert rc == 5
    info = json.loads((out / "dataset_info.json").read_text())
    validation = json.loads((out / "dataset_validation.json").read_text())
    # both available galaxies are valid (no candidate was rejected) but one cohort
    # slot stays unfilled: failed counts missing slots, candidates_rejected counts rejections
    assert info["acquired"] == 2 and info["failed"] == 1 and info["candidates_rejected"] == 0
    assert validation["passed"] is False
    assert any("requested cohort size 3" in p for p in validation["problems"])
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["requested"] == 3 and manifest["acquired"] == 2 and manifest["failed"] == 1


def test_raw_validation_keeps_wind_phase_flags_and_rejects_future_formation(tmp_path):
    """Real TNG50-1 cutouts carry a few PartType4 entries with NEGATIVE
    GFM_StellarFormationTime (wind-phase flags, e.g. -0.238). The raw validation
    must accept and count them (the conversion's genuine-star filter removes
    them) instead of rejecting the galaxy; only a scale factor above the
    snapshot's own is impossible."""
    acq = _load_acquirer()
    path = tmp_path / "618318_cutout.hdf5"
    _write_fake_cutout(path, 618318)
    rec = acq.validate_raw_cutout(path)
    assert rec["n_wind_phase_raw"] == 7 and rec["sft_min"] < 0.0
    assert rec["mass_wind_phase_1e10Msun_per_h"] == pytest.approx(7 * 8.5e-4)
    conv = acq.convert_raw_cutout(path, tmp_path / "618318.hdf5", subhalo_id=618318)
    assert conv["n_genuine_stars"] == 53 and conv["n_wind_removed"] == 7
    with h5py.File(path, "r+") as fh:
        fh["PartType4/GFM_StellarFormationTime"][0] = 1.0 + 1e-3
    with pytest.raises(ValueError, match="above the snapshot scale factor"):
        acq.validate_raw_cutout(path)


def test_multi_session_acquisition_resumes_and_verify_only_needs_no_key(tmp_path, monkeypatch):
    """A session with a quota of new galaxies stops there (exit 6, explicit partial
    verdict); the next session reuses every verified catalog (no duplicate download)
    and completes the cohort; verify-only re-validates without key or network."""
    acq = _load_acquirer()
    catalogue = [{"subhalo_id": i, "stellar_mass": FAKE_MASS_MSUN} for i in range(6)]
    monkeypatch.setattr(acq.C, "fetch_catalogue", lambda cache: catalogue)
    monkeypatch.setattr(acq, "verify_authentication", lambda key: {"http_status": 200})
    monkeypatch.setattr(acq, "validate_subhalo", lambda sid, key: {
        "snap": 99, "len_stars_api": 60, "mass_stars_api_1e10Msun_per_h": 53 * 8.5e-4, "api_metadata_complete": True})
    fetched = []

    def fake_fetch(subhalo_id, dest, key):
        fetched.append(subhalo_id)
        _write_fake_cutout(dest, subhalo_id)
        return {"http_status": 200, "bytes": dest.stat().st_size, "attempts": 1}

    monkeypatch.setattr(acq, "fetch_cutout", fake_fetch)
    monkeypatch.setenv("TNG_API_KEY", "unit-test-key")
    out, raw = tmp_path / "ds", tmp_path / "raw"
    rc = acq.main(["--out", str(out), "--raw-dir", str(raw), "--cohort-size", "4", "--workers", "1", "--max-new", "2"])
    assert rc == 6 and fetched == [0, 2]
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["acquired"] == 2 and manifest["failed"] == 2 and manifest["stopped_at_max_new"] is True
    validation = json.loads((out / "dataset_validation.json").read_text())
    assert validation["passed"] is False and any("partial cohort" in p for p in validation["problems"])
    rc = acq.main(["--out", str(out), "--raw-dir", str(raw), "--cohort-size", "4", "--workers", "1"])
    assert rc == 0 and sorted(fetched) == [0, 2, 3, 5] and len(set(fetched)) == 4
    assert json.loads((out / "dataset_validation.json").read_text())["passed"] is True
    monkeypatch.delenv("TNG_API_KEY")
    monkeypatch.setattr(acq, "fetch_cutout", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    monkeypatch.setattr(acq, "verify_authentication", lambda key: (_ for _ in ()).throw(AssertionError("auth")))
    (out / "dataset_validation.json").unlink()
    assert acq.main(["--out", str(out), "--raw-dir", str(raw), "--cohort-size", "4", "--verify-only"]) == 0
    verified = json.loads((out / "dataset_validation.json").read_text())
    assert verified["passed"] is True and verified["galaxies_checked"] == 4 and verified["credential_in_outputs"] is False
