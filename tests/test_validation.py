"""Tests for projected-map validation utilities.

These use analytic maps so every statistic has a known answer. They do not
validate the SKIRT Atlas pairing itself; that requires DR2 products and is gated
separately.
"""
import numpy as np
import pytest
from galfold.validation import compare_maps, radial_profile, smooth_map

def gaussian_blob(n=64,sigma=5.0,amplitude=1.0,cx=None,cy=None):
    centre=(n-1)/2.0; cx=centre if cx is None else cx; cy=centre if cy is None else cy
    yy,xx=np.mgrid[0:n,0:n]
    return amplitude*np.exp(-((xx-cx)**2+(yy-cy)**2)/(2*sigma**2))

def test_smoothing_conserves_total_signal():
    image=gaussian_blob(amplitude=3.0); smoothed=smooth_map(image,2.0)
    assert smoothed.shape==image.shape
    assert float(smoothed.sum())==pytest.approx(float(image.sum()),rel=1e-10)

def test_smoothing_zero_sigma_returns_input():
    image=gaussian_blob()
    assert np.array_equal(smooth_map(image,0),image)

def test_smoothing_rejects_invalid_input():
    with pytest.raises(ValueError): smooth_map(np.zeros((4,4)),-1.0)
    with pytest.raises(ValueError): smooth_map(np.array([[np.nan,1.0],[1.0,1.0]]),1.0)
    with pytest.raises(ValueError): smooth_map(np.zeros((0,0)),1.0)

def test_identical_maps_compare_perfectly():
    image=gaussian_blob(); result=compare_maps(image,image.copy(),sigma_pixels=2.0)
    assert result.pearson_r==pytest.approx(1.0,abs=1e-12)
    assert result.normalized_rms==pytest.approx(0.0,abs=1e-12)
    assert result.mass_ratio==pytest.approx(1.0,rel=1e-12)
    assert result.centroid_offset_pixels==pytest.approx(0.0,abs=1e-9)

def test_mass_ratio_recovers_a_global_scale_factor():
    image=gaussian_blob(); scaled=2.5*image
    result=compare_maps(scaled,image,sigma_pixels=1.0)
    assert result.mass_ratio==pytest.approx(2.5,rel=1e-12)
    assert result.pearson_r==pytest.approx(1.0,abs=1e-10)

def test_centroid_offset_recovers_a_known_shift():
    reference=gaussian_blob(cx=30.0,cy=30.0); shifted=gaussian_blob(cx=33.0,cy=34.0)
    result=compare_maps(shifted,reference,sigma_pixels=2.0)
    assert result.centroid_offset_pixels==pytest.approx(5.0,abs=0.05)

def test_radial_profile_of_a_centred_blob_peaks_at_small_radius():
    image=gaussian_blob(n=128,sigma=8.0); profile=radial_profile(image,(0.0,128.0),bins=16)
    assert profile["cumulative_fraction"][-1]==pytest.approx(1.0,rel=1e-12)
    half_index=int(np.searchsorted(profile["cumulative_fraction"],0.5))
    assert 0<=half_index<6
    assert np.all(np.diff(profile["cumulative_fraction"])>=-1e-12)

def test_radial_profile_rejects_non_square_maps():
    with pytest.raises(ValueError): radial_profile(np.zeros((4,5)),(0.0,1.0))

def test_valid_mask_restricts_the_comparison():
    image=gaussian_blob(n=32); other=image.copy(); other[:,:16]+=100.0
    mask=np.ones_like(image,dtype=bool); mask[:,:16]=False
    masked=compare_maps(other,image,sigma_pixels=1.0,valid_mask=mask)
    unmasked=compare_maps(other,image,sigma_pixels=1.0)
    assert masked.normalized_rms<unmasked.normalized_rms
    assert masked.valid_pixels==int(mask.sum())

def test_compare_maps_rejects_shape_mismatch():
    with pytest.raises(ValueError): compare_maps(np.zeros((4,4)),np.zeros((4,5)),sigma_pixels=1.0)

def test_empty_mask_is_rejected():
    image=gaussian_blob(n=8)
    with pytest.raises(ValueError): compare_maps(image,image,sigma_pixels=1.0,valid_mask=np.zeros_like(image,dtype=bool))
