import numpy as np
import pytest

from src.vegetation_indices import compute_ndvi, ndvi


def test_hand_calculation_from_plan():
    # (0.56 - 0.12) / (0.56 + 0.12) = 0.44 / 0.68
    assert ndvi(np.array([0.12]), np.array([0.56]))[0] == pytest.approx(0.6470588, abs=1e-7)


@pytest.mark.parametrize("red, nir, expected", [
    (0.05, 0.45, 0.8),          # dense canopy
    (0.20, 0.30, 0.2),          # bare soil
    (0.30, 0.10, -0.5),         # NIR below red (water-like)
    (0.0, 0.40, 1.0),           # red exactly zero: still defined
])
def test_known_values(red, nir, expected):
    assert ndvi(np.array([red]), np.array([nir]))[0] == pytest.approx(expected, abs=1e-6)


def test_equal_bands_give_zero():
    result = ndvi(np.full((2, 2), 0.25), np.full((2, 2), 0.25))
    assert np.array_equal(result, np.zeros((2, 2), dtype=np.float32))


def test_output_is_float32_and_keeps_shape():
    result = ndvi(np.full((3, 4), 0.1, dtype=np.float32), np.full((3, 4), 0.5, dtype=np.float32))
    assert result.dtype == np.float32 and result.shape == (3, 4)


def test_masked_pixels_are_nan_and_counted():
    valid = np.array([True, False, True])
    result = compute_ndvi(np.array([0.1, 0.1, 0.1]), np.array([0.5, 0.5, 0.5]), valid)
    assert np.isnan(result.ndvi[1]) and np.isfinite(result.ndvi[[0, 2]]).all()
    assert result.counts()["masked"] == 1 and result.counts()["computed"] == 2


def test_zero_and_near_zero_denominator_are_flagged_not_divided():
    red = np.array([0.0, 0.0002, 0.3])
    nir = np.array([0.0, 0.0003, 0.3])
    result = compute_ndvi(red, nir)
    assert np.isnan(result.ndvi[:2]).all()
    assert result.ndvi[2] == 0
    assert result.small_denominator.tolist() == [True, True, False]


def test_custom_minimum_denominator():
    red, nir = np.array([0.0002]), np.array([0.0003])
    assert ndvi(red, nir, min_denominator=1e-4)[0] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        ndvi(red, nir, min_denominator=0)


def test_non_finite_inputs_are_flagged():
    red = np.array([np.nan, 0.1, np.inf, 0.1])
    nir = np.array([0.5, np.nan, 0.5, -np.inf])
    result = compute_ndvi(red, nir)
    assert np.isnan(result.ndvi).all()
    assert result.nonfinite_input.all()
    assert result.counts()["nonfinite_input"] == 4


def test_non_finite_input_on_masked_pixel_is_not_double_counted():
    result = compute_ndvi(np.array([np.nan]), np.array([0.5]), np.array([False]))
    assert result.counts()["masked"] == 1 and result.counts()["nonfinite_input"] == 0


def test_out_of_range_results_are_flagged_not_clipped():
    # A negative red reflectance pushes NDVI above 1.
    result = compute_ndvi(np.array([-0.05, 0.1]), np.array([0.4, 0.5]))
    assert np.isnan(result.ndvi[0]) and result.out_of_range.tolist() == [True, False]
    assert np.isfinite(result.ndvi[1])


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shapes differ"):
        ndvi(np.zeros((2, 2)), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="Valid mask"):
        ndvi(np.zeros((2, 2)), np.zeros((2, 2)), valid=np.ones(4, bool))


def test_inputs_are_not_modified():
    red, nir = np.array([0.1, np.nan]), np.array([0.5, 0.5])
    before = red.copy()
    ndvi(red, nir)
    np.testing.assert_array_equal(red, before)
