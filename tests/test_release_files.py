import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from src.anomaly_detection import PERSISTENT
from src.release_files import case_fields


def test_case_study_uses_the_largest_episode_and_nearest_clean_field():
    fields = gpd.GeoDataFrame(dict(field_id=list("abcde")), crs=32615,
                              geometry=[box(x, 0, x + 1, 1) for x in (0, 100, 2, 5, 9)])
    starts = pd.to_datetime(["2025-06-10", "2025-06-20"])
    status = dict(a=["watch", PERSISTENT], b=["watch", PERSISTENT], c=["watch", "normal"],
                  d=["normal", "insufficient data"], e=["normal", "normal"])
    alerts = pd.DataFrame([
        dict(field_id=f, period_start=s, season_stage="active", alert_status=a,
             persistence=int(a == "watch") + 2 * (a == PERSISTENT), anomaly=-0.4 if f == "a" else -0.2)
        for f, values in status.items() for s, a in zip(starts, values)])
    assert case_fields(alerts, fields) == ("a", "e", 8.0)
