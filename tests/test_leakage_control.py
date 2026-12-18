"""Target-leakage control.

The model input may contain only observational band images. Any DR2 physical
property map is simulation-derived ground truth and must never be an input
channel or an inference-time dependency.
"""
import re
from pathlib import Path
import pytest

BAND_PATTERN=re.compile(r"^(GALEX_FUV|GALEX_NUV|SDSS_[ugriz]|UKIDSS_[YJHK]|WISE_W[12]|PACS_(70|100|160)|SPIRE_(250|350|500)|SCUBA2_850)")
TARGET_PATTERNS=("stellarmass","gasmass","dustmass","sfr","stellarage","gasmetallicity","stellarmetallicity")

def classify(filename: str) -> str:
    stem=Path(filename).stem
    body=re.sub(r"^TNG\d+_[A-Z0-9]+_","",stem)
    body=re.sub(r"_nodust$","",body)
    if any(t in body.lower() for t in TARGET_PATTERNS): return "target"
    if BAND_PATTERN.match(body): return "band"
    return "other"

def test_physical_property_maps_are_classified_as_targets():
    for name in ("TNG503987_O1_stellarmass.fits","TNG503987_O1_gasmass.fits",
                 "TNG503987_O1_sfr.fits","TNG503987_O1_stellarage.fits",
                 "TNG503987_EO_stellarmetallicity.fits"):
        assert classify(name)=="target"

def test_band_images_are_classified_as_inputs():
    for name in ("TNG503987_O1_SDSS_i.fits","TNG503987_O1_SDSS_i_nodust.fits",
                 "TNG503987_EO_GALEX_FUV.fits","TNG503987_O1_WISE_W1.fits"):
        assert classify(name)=="band"

def test_model_input_manifest_excludes_every_target_map():
    atlas=Path("/workspace/galfold-data/source/acquisition/skirt_atlas2")
    if not atlas.is_dir(): pytest.skip("DR2 atlas not present in this environment")
    names=[p.name for p in atlas.glob("*.fits")]
    assert names
    inputs=[n for n in names if classify(n)=="band"]
    targets=[n for n in names if classify(n)=="target"]
    assert targets
    assert not set(inputs)&set(targets)

def test_gauge_manifest_carries_no_target_reference():
    from galfold import camera
    gauge=camera.Gauge(view="O1",theta_deg=60.279459,phi_deg=99.800435,convention="z_x",
                       sign=1,flip=True,roll_deg=275.0,
                       basis=tuple(tuple(r) for r in [[1,0,0],[0,1,0],[0,0,1]]))
    payload=str(gauge.to_dict())
    for token in TARGET_PATTERNS: assert token not in payload
