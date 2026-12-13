"""Tests for the Phase 2 field inventory on a synthetic 10 m EPSG:5070 grid."""

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Polygon, box

from src.field_selection import overlap_pairs, pixel_counts, polygonal, select_fields

CRS = "EPSG:5070"
CORN, SOY, NO_DATA = 1, 5, 81


@pytest.fixture
def raster(tmp_path):
    """A 2000 x 1000 m grid: corn west of x=1000, soybeans east, and a no-data block."""
    data = np.full((100, 200), CORN, dtype="uint8")
    data[:, 100:] = SOY
    data[10:40, 5:35] = NO_DATA  # x 50-350 m, y 600-900 m
    path = tmp_path / "cdl.tif"
    with rasterio.open(
        path, "w", driver="GTiff", width=200, height=100, count=1, dtype="uint8",
        crs=CRS, transform=from_origin(0, 1000, 10, 10),
    ) as dst:
        dst.write(data, 1)
    with rasterio.open(path) as src:
        yield src


@pytest.fixture
def project():
    return {
        "study_area": {"analysis_crs": CRS},
        "crop": {"cdl_class": CORN},
        "thresholds": {
            "minimum_field_area_ha": 5,
            "field_inset_m": 10,
            "minimum_interior_pixels": 100,
            "minimum_corn_fraction": 0.90,
            "minimum_cdl_coverage": 0.95,
        },
        "field_sample": {"maximum_count": 100, "pilot_count": 1},
        "random_seed": 42,
    }


def make_csb(rows):
    records = [
        {"csbid": csbid, "objectid": n, **{f"cdl{y}": CORN for y in range(2018, 2026)},
         "geometry": geometry}
        for n, (csbid, geometry) in enumerate(rows)
    ]
    return gpd.GeoDataFrame(records, crs=CRS)


AOI = gpd.GeoDataFrame(geometry=[box(0, 0, 2000, 1000)], crs=CRS)


# polygonal -----------------------------------------------------------------

def test_polygonal_repairs_self_intersecting_bowtie():
    bowtie = Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])
    repaired = polygonal(bowtie)
    assert repaired.is_valid
    assert isinstance(repaired, MultiPolygon)
    assert repaired.area == pytest.approx(50)


def test_polygonal_drops_non_polygon_parts():
    mixed = GeometryCollection([box(0, 0, 1, 1), LineString([(5, 5), (6, 6)])])
    result = polygonal(mixed)
    assert result.geom_type in ("Polygon", "MultiPolygon")
    assert result.area == pytest.approx(1)


def test_polygonal_handles_empty_and_none():
    assert polygonal(None).is_empty
    assert polygonal(LineString([(0, 0), (1, 1)])).is_empty


# pixel_counts --------------------------------------------------------------

def test_pixel_counts_uses_pixel_centers(raster):
    # 60-340 m contains centers 65..335: 28 x 28 pixels, all corn.
    assert pixel_counts(raster, box(60, 60, 340, 340), CORN) == (784, 784, 784)


def test_pixel_counts_excludes_no_data_codes(raster):
    # Straddles the no-data block (y 600-900) and plain corn (y 900-1000).
    corn, valid, expected = pixel_counts(raster, box(50, 600, 350, 1000), CORN)
    assert expected == 30 * 40
    assert valid == corn == 30 * 10


def test_pixel_counts_mixed_crops(raster):
    corn, valid, expected = pixel_counts(raster, box(900, 0, 1100, 100), CORN)
    assert (corn, valid, expected) == (100, 200, 200)


def test_pixel_counts_off_raster_lowers_coverage_not_corn_fraction(raster):
    # Half of this box lies east of the 2000 m raster edge.
    corn, valid, expected = pixel_counts(raster, box(1900, 0, 2100, 100), SOY)
    assert expected == 200
    assert valid == corn == 100


# overlap_pairs -------------------------------------------------------------

def test_overlap_pairs_ignores_shared_edges_and_reports_area_overlaps():
    geometries = gpd.GeoSeries(
        [box(0, 0, 10, 10), box(10, 0, 20, 10), box(15, 5, 25, 15), box(100, 100, 110, 110)],
        crs=CRS,
    )
    assert sorted(map(tuple, overlap_pairs(geometries))) == [(1, 2)]


# select_fields -------------------------------------------------------------

@pytest.fixture
def csb():
    return make_csb([
        ("A", box(50, 50, 350, 350)),        # 9 ha corn: selected
        ("A", box(60, 60, 300, 300)),        # duplicate source ID, smaller: dropped
        ("E", box(150, 150, 400, 400)),      # 6.25 ha corn overlapping A: dropped
        ("H", box(500, 50, 800, 350)),       # 9 ha corn: selected
        ("B", box(1100, 50, 1400, 350)),     # soybeans: fails corn fraction
        ("C", box(500, 500, 600, 600)),      # 1 ha: fails area
        ("G", box(50, 600, 350, 900)),       # over no-data block: fails coverage
        ("F", box(1800, 600, 2100, 900)),    # crosses AOI edge: not whole
    ])


def test_select_fields_applies_every_filter(csb, raster, project):
    fields, interiors, counts = select_fields(csb, AOI, raster, project)
    assert counts == {
        "source_features": 8,
        "whole_fields": 7,
        "unique_area_candidates": 5,
        "quality_candidates": 3,
        "eligible_nonoverlapping": 2,
        "selected": 2,
        "pilot": 1,
    }
    assert set(fields.source_id) == {"A", "H"}
    assert set(fields.field_id) == {"CSB1825-A", "CSB1825-H"}


def test_select_fields_outputs_are_consistent(csb, raster, project):
    fields, interiors, _ = select_fields(csb, AOI, raster, project)
    row = fields.set_index("source_id").loc["A"]
    assert row.area_ha == pytest.approx(9)
    assert (row.corn_pixels, row.valid_cdl_pixels, row.interior_pixels) == (784, 784, 784)
    assert row.corn_fraction == row.cdl_coverage == 1
    assert row.crop_class == CORN

    assert list(fields.sample_rank) == [1, 2]
    assert fields.is_pilot.tolist() == [True, False]
    # Interior rows line up with original rows and sit 10 m inside them.
    for original, interior in zip(fields.geometry, interiors.geometry):
        assert interior.within(original)
        assert original.boundary.distance(interior) == pytest.approx(10)
    assert fields.centroid_lon.between(-180, 180).all()
    assert fields.centroid_lat.between(-90, 90).all()


def test_select_fields_overlap_keeps_larger_field(raster, project):
    csb = make_csb([("small", box(150, 150, 400, 400)), ("large", box(50, 50, 350, 350))])
    fields, _, counts = select_fields(csb, AOI, raster, project)
    assert counts["quality_candidates"] == 2
    assert fields.source_id.tolist() == ["large"]


def test_select_fields_is_reproducible(csb, raster, project):
    first, _, _ = select_fields(csb, AOI, raster, project)
    second, _, _ = select_fields(csb, AOI, raster, project)
    assert first.field_id.tolist() == second.field_id.tolist()


def test_select_fields_sample_spreads_out(raster, project):
    # Nine identical corn fields on a 3 x 3 grid; the first two picks must not be neighbours.
    rows = [
        (f"F{i}{j}", box(x, y, x + 250, y + 250))
        for i, x in enumerate((20, 360, 700)) for j, y in enumerate((20, 360, 700))
    ]
    fields, _, _ = select_fields(make_csb(rows), AOI, raster, project)
    c = fields.geometry.centroid
    assert c.iloc[0].distance(c.iloc[1]) > 900


def test_select_fields_raises_when_nothing_qualifies(raster, project):
    csb = make_csb([("B", box(1100, 50, 1400, 350))])
    with pytest.raises(ValueError, match="No fields passed"):
        select_fields(csb, AOI, raster, project)


def test_select_fields_rejects_missing_source_id(raster, project):
    csb = make_csb([("", box(50, 50, 350, 350))])
    with pytest.raises(ValueError, match="source ID is missing"):
        select_fields(csb, AOI, raster, project)
