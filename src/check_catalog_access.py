"""Make a small authenticated Catalog API request for the Ames pilot area."""

from __future__ import annotations

import json

import requests

from src.auth import SentinelHubAuth


CATALOG_SEARCH_URL = "https://sh.dataspace.copernicus.eu/catalog/v1/search"


def search_pilot_observations() -> list[dict]:
    """Return one page of Sentinel-2 L2A metadata over Ames in June 2025."""
    auth = SentinelHubAuth()
    response = requests.post(
        CATALOG_SEARCH_URL,
        headers={
            "Authorization": f"Bearer {auth.get_access_token()}",
            "Content-Type": "application/json",
        },
        json={
            "collections": ["sentinel-2-l2a"],
            "datetime": "2025-06-01T00:00:00Z/2025-06-30T23:59:59Z",
            "bbox": [-93.70, 41.96, -93.58, 42.05],
            "limit": 1,
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    return payload.get("features", [])


def main() -> None:
    try:
        items = search_pilot_observations()
    except requests.RequestException as exc:
        raise SystemExit(f"Catalog request failed: {exc}") from exc

    print(f"Catalog API returned {len(items)} observation(s).")
    for item in items:
        properties = item.get("properties", {})
        print(
            json.dumps(
                {
                    "collection": item.get("collection"),
                    "id": item.get("id"),
                    "datetime": properties.get("datetime"),
                    "eo:cloud_cover": properties.get("eo:cloud_cover"),
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
