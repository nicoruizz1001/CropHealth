from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import rasterio
from shapely.geometry import box

from src import review_imagery as review


def test_seeded_groups_are_stable_and_only_use_original_eligible_cases():
    rows = []
    for split in review.TESTS:
        for group, size in [("both", 4), ("rule_only", 1), ("forest_only", 3),
                            ("neither", 15), ("unavailable", 4)]:
            for i in range(size):
                rows.append(dict(split=split, field_id=f"{split}-{group}-{i}", period_start="2025-07-01",
                                 eligible=group != "unavailable", agreement=group))
    cases = pd.DataFrame(rows)
    sample = review.sample_cases(cases, 42)
    pd.testing.assert_frame_equal(sample, review.sample_cases(cases.iloc[::-1], 42))
    assert not sample.equals(review.sample_cases(cases, 43))
    assert sample.field_id.is_unique and sample.case_id.is_unique
    for split in review.TESTS:
        assert sample[sample.split == split].agreement.value_counts().to_dict() == {
            "both": 2, "neither": 2, "forest_only": 2, "rule_only": 1}
    with pytest.raises(ValueError, match="original"):
        review.sample_cases(cases.assign(event_id=0), 42)
    with pytest.raises(ValueError, match="unique"):
        review.sample_cases(pd.concat([cases, cases]), 42)


def test_context_and_rejected_observations_do_not_enter_composite():
    dates = pd.date_range("2025-06-04", periods=10, freq="2D")
    rows = pd.DataFrame(dict(field_id="a", acquisition_date=dates, valid_fraction=1.,
                             quality_pass=~dates.isin(dates[[2, 3, 8]]), temporal_dip=dates == dates[6],
                             ndvi_median=[.2, .3, .2, .15, .7, .8, .1, .6, .9, .95]))
    case = SimpleNamespace(case_id="R01", field_id="a", period_start=dates[3],
                           period_end=dates[7] + pd.Timedelta(days=1), ndvi_median=.7)
    frames = review.review_dates(case, rows.iloc[::-1])
    assert frames.role.tolist() == ["Before", "Low quality", "Used", "Used", "Dip", "Used", "After"]
    assert frames.acquisition_date.tolist() == list(dates[[1, 3, 4, 5, 6, 7, 9]])
    case.ndvi_median = .8
    with pytest.raises(ValueError, match="frozen period median"):
        review.review_dates(case, rows)


def test_notes_require_same_field_images_and_rubric():
    case = SimpleNamespace(field_id="field", period_start="2025-06-01", period_end="2025-06-10")
    frames = pd.DataFrame(dict(acquisition_date=[pd.Timestamp("2025-06-05")], role=["Used"]))
    manifest = {"observations": {"2025-06-05": {"files": {"reflectance": {"sha256": "rgb"}}}}}
    files = {"ndvi": {"sha256": "ndvi"}, "mask": {"sha256": "mask"}}
    summary = {"2025-06-05": {"files": files}}

    def sample():
        key = review.evidence_key(case, frames, manifest, summary, "geometry")
        return pd.DataFrame({"case_id": ["R01"], "evidence_key": [key]})

    notes = sample().assign(**{k: "observed" for k in review.RUBRIC})
    pd.testing.assert_frame_equal(review.attach_notes(sample(), notes), notes)
    with pytest.raises(ValueError, match="notes"):
        review.attach_notes(sample(), notes.assign(timing=" "))
    case.field_id = "other"
    with pytest.raises(ValueError, match="notes"):
        review.attach_notes(sample(), notes)
    case.field_id = "field"
    files["mask"]["sha256"] = "different"
    with pytest.raises(ValueError, match="notes"):
        review.attach_notes(sample(), notes)


def test_panel_counts_only_interior_mask_pixels(tmp_path):
    mask = np.full((6, 6), review.CLOUD_OR_SHADOW, dtype="uint8")
    mask[1:5, 1:5] = review.VALID
    mask[2, 2:4] = review.NEAR_CLOUD
    mask[3, 2] = review.CLOUD_OR_SHADOW
    files = {}
    for key, values in [("mask", mask[None]), ("ndvi", np.ones((1, 6, 6), dtype="float32")),
                        ("reflectance", np.ones((3, 6, 6), dtype="float32"))]:
        path = tmp_path / f"{key}.tif"
        files[key] = {"path": path}
        with rasterio.open(path, "w", driver="GTiff", width=6, height=6, count=len(values),
                           dtype=values.dtype, transform=rasterio.transform.from_origin(0, 60, 10, 10)) as dst:
            dst.write(values)
    case = SimpleNamespace(case_id="R01", period_start=pd.Timestamp("2025-06-01"),
                           period_end=pd.Timestamp("2025-06-10"))
    frames = pd.DataFrame(dict(acquisition_date=[case.period_start], role=["Used"],
                               valid_fraction=[13 / 16], ndvi_median=[1.]))
    manifest = {"observations": {"2025-06-01": {"files": files}}}
    summary = {"2025-06-01": {"files": files}}
    args = (case, frames, box(0, 0, 60, 60), box(10, 10, 50, 50), manifest, summary)
    review.render(*args, tmp_path / "panel.png")
    assert (tmp_path / "panel.png").is_file()
    assert frames.cloud_shadow_pixels.tolist() == [1]
    assert frames.buffer_pixels.tolist() == [2]
    frames["valid_fraction"] = 1.
    with pytest.raises(ValueError, match="coverage"):
        review.render(*args, tmp_path / "invalid.png")
    assert not (tmp_path / "invalid.png").exists()
