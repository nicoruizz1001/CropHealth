import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from src import block_benchmark as bb


def test_blocks_chain_neighbours_within_the_distance():
    fields = gpd.GeoDataFrame({"field_id": list("abcd")}, geometry=[
        box(0, 0, 100, 100), box(150, 0, 250, 100), box(300, 0, 400, 100), box(451, 0, 500, 100)], crs=5070)
    blocks = bb.field_blocks(fields, 50)
    assert blocks["a"] == blocks["b"] == blocks["c"] != blocks["d"]


def test_folds_never_split_a_block_and_are_reproducible():
    blocks = pd.Series([0] * 6 + [1, 1, 2, 3, 4, 5], index=[f"f{i:02}" for i in range(12)])
    folds = bb.assign_folds(blocks, 3, 42)
    assert folds.groupby(blocks).nunique().eq(1).all() and folds.nunique() == 3
    pd.testing.assert_series_equal(folds, bb.assign_folds(blocks, 3, 42))
    with pytest.raises(ValueError, match="blocks"):
        bb.assign_folds(blocks, 9, 42)


def test_budget_cutoff_is_exact_and_excludes_noncandidates():
    values = np.array([0.5, 0.4, 0.3, -np.inf])
    for budget, expected in ((0, 0), (1, 1), (2, 2), (3, 3), (4, 3)):
        assert (values > bb.budget_cutoff(values, budget)).sum() == expected
    assert (np.array([0.5, 0.5, 0.1]) > bb.budget_cutoff(np.array([0.5, 0.5, 0.1]), 1)).sum() == 0


def test_severity_applies_each_methods_own_gate():
    rows = pd.DataFrame(dict(anomaly=[-0.2, -0.2, -0.04], robust_z=[-3.0, -1.0, -5.0], forest=[0.5, 0.6, 0.9]))
    rules = dict(robust_z_threshold=-2.0)
    assert bb.severity(rows, "rule", rules, 0.05).tolist() == [0.2, -np.inf, 0.04]
    assert bb.severity(rows, "gap", rules, 0.05).tolist() == [0.2, 0.2, 0.04]
    assert bb.severity(rows, "robust_z", rules, 0.05).tolist() == [3.0, 1.0, 5.0]
    assert bb.severity(rows, "forest", rules, 0.05).tolist() == [0.5, 0.6, -np.inf]


def test_event_outcomes_need_consecutive_hits():
    pairs = pd.DataFrame([dict(event_id=e, version=v, offset=i, field_id="a", duration=3, magnitude=0.1)
                          for e in "xy" for v in ("injected", "original") for i in range(3)])
    flags = np.array([1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0], dtype=bool)
    out = bb.event_outcomes(pairs, flags, 2).set_index("event_id")
    assert out.loc["x", ["warning", "persistent", "net_new"]].tolist() == [True, False, True]
    assert out.loc["y", ["warning", "persistent", "net_new"]].tolist() == [True, True, False]


def test_held_out_values_cannot_change_a_folds_cutoffs(monkeypatch):
    rng = np.random.default_rng(0)
    ids = [f"f{i:02}" for i in range(24)]
    periods = pd.date_range("2025-05-31", periods=5, freq="10D")
    series = pd.DataFrame([dict(field_id=f, period_start=p, period_end=p + pd.Timedelta(days=9),
                                ndvi_median=0.7 + rng.normal(0, 0.05), season_stage="active",
                                valid_observations=1, mean_valid_fraction=1.0, max_valid_fraction=1.0)
                           for f in ids for p in periods])
    spread = pd.DataFrame(dict(field_id=series.field_id, period_start=series.period_start,
                               within_field_spread=0.1, contributing_dates=1)).set_index(["field_id", "period_start"])
    rules = dict(active_start="2025-06-01", active_end="2025-08-31", minimum_peers=5, mad_floor=0.001,
                 anomaly_threshold=-0.15, robust_z_threshold=-2.0, persistent_periods=2)
    settings = dict(rules=rules, start="2025-04-01", gap=0.05, budgets=[0.1], magnitudes=[0.1], durations=[1, 2],
                    forest=dict(n_estimators=10, n_jobs=1), inner_folds=2, seed=1)
    blocks = pd.Series(range(24), index=ids)
    test = ids[:6]
    _, _, cutoffs = bb.run_fold(series, spread, blocks, test, settings)
    changed = series.copy()
    changed.loc[changed.field_id.isin(test), "ndvi_median"] = 0.1
    originals, pairs, again = bb.run_fold(changed, spread, blocks, test, settings)
    assert cutoffs == again
    assert set(originals.field_id) == set(pairs.field_id) == set(test)
