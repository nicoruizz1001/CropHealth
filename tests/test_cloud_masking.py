import numpy as np
import pytest

from src import cloud_masking as cm


def scene(scl):
    scl = np.array(scl, dtype=np.uint8)
    shape = scl.shape
    return scl, np.ones(shape, np.uint8), np.full(shape, 0.05), np.full(shape, 0.4)


def test_dilate_square_neighbourhood():
    mask = np.zeros((5, 5), bool)
    mask[2, 2] = True
    one = cm.dilate(mask, 1)
    assert one.sum() == 9 and one[1:4, 1:4].all()
    two = cm.dilate(mask, 2)
    assert two.all()
    assert cm.dilate(mask, 0).sum() == 1


def test_dilate_at_edges_and_does_not_modify_input():
    mask = np.zeros((3, 4), bool)
    mask[0, 0] = True
    before = mask.copy()
    out = cm.dilate(mask, 1)
    assert out.sum() == 4 and out[:2, :2].all()
    np.testing.assert_array_equal(mask, before)
    with pytest.raises(ValueError):
        cm.dilate(mask, -1)


def test_allowlist_keeps_vegetation_and_bare_soil_only():
    scl, dm, red, nir = scene([[4, 5, 2, 6, 7, 11, 1, 0]])
    dm[0, 7] = 0
    result = cm.build_mask(scl, dm, red, nir)
    assert result.reason.tolist() == [[cm.VALID, cm.VALID, cm.EXCLUDED_CLASS, cm.EXCLUDED_CLASS,
                                       cm.EXCLUDED_CLASS, cm.EXCLUDED_CLASS, cm.EXCLUDED_CLASS,
                                       cm.NO_DATA]]


@pytest.mark.parametrize("cls", [3, 8, 9, 10])
def test_cloud_shadow_and_cirrus_are_obstructions(cls):
    scl, dm, red, nir = scene([[cls, 4]])
    result = cm.build_mask(scl, dm, red, nir)
    assert result.reason.tolist() == [[cm.CLOUD_OR_SHADOW, cm.VALID]]


def test_buffer_dilates_obstruction_not_valid_mask():
    scl, dm, red, nir = scene([[4, 4, 4, 4, 4, 9, 4]])
    result = cm.build_mask(scl, dm, red, nir, buffer_pixels=2)
    assert result.reason.tolist() == [[0, 0, 0, cm.NEAR_CLOUD, cm.NEAR_CLOUD, cm.CLOUD_OR_SHADOW,
                                       cm.NEAR_CLOUD]]
    # The undilated mask is preserved for QA.
    assert result.obstruction.sum() == 1 and result.obstruction_dilated.sum() == 4
    # Valid pixels can only be lost by dilation, never gained.
    base = cm.build_mask(scl, dm, red, nir, buffer_pixels=0)
    assert not (result.valid & ~base.valid).any()


def test_buffer_does_not_relabel_other_exclusions():
    scl, dm, red, nir = scene([[6, 9, 0]])
    dm[0, 2] = 0
    result = cm.build_mask(scl, dm, red, nir, buffer_pixels=1)
    # Water stays EXCLUDED_CLASS, so NEAR_CLOUD counts only valid pixels lost to the buffer.
    assert result.reason.tolist() == [[cm.EXCLUDED_CLASS, cm.CLOUD_OR_SHADOW, cm.NO_DATA]]


def test_cloud_scl_without_data_is_not_an_obstruction():
    scl, dm, red, nir = scene([[9, 4]])
    dm[0, 0] = 0
    result = cm.build_mask(scl, dm, red, nir, buffer_pixels=1)
    assert result.reason.tolist() == [[cm.NO_DATA, cm.VALID]]


def test_nonfinite_and_out_of_range_reflectance():
    scl, dm, red, nir = scene([[4, 4, 4, 4]])
    red[0, 0] = np.nan
    nir[0, 1] = 1.9
    red[0, 2] = -0.01
    result = cm.build_mask(scl, dm, red, nir)
    assert result.reason.tolist() == [[cm.NONFINITE, cm.OUT_OF_RANGE, cm.OUT_OF_RANGE, cm.VALID]]


def test_counts_cover_every_reason_and_honour_region():
    scl, dm, red, nir = scene([[4, 9, 2, 5]])
    result = cm.build_mask(scl, dm, red, nir)
    counts = result.counts()
    assert set(counts) == set(cm.REASONS.values())
    assert counts["valid"] == 2 and counts["cloud_or_shadow"] == 1
    assert sum(counts.values()) == 4
    region = np.array([[True, True, False, False]])
    assert result.counts(region)["valid"] == 1


def test_configurable_classes_and_validation():
    scl, dm, red, nir = scene([[4, 5]])
    vegetation_only = cm.build_mask(scl, dm, red, nir, valid_scl=(4,))
    assert vegetation_only.reason.tolist() == [[cm.VALID, cm.EXCLUDED_CLASS]]
    with pytest.raises(ValueError, match="both valid"):
        cm.build_mask(scl, dm, red, nir, valid_scl=(4, 9))
    with pytest.raises(ValueError, match="shapes differ"):
        cm.build_mask(scl, dm, red[:, :1], nir)
