from unittest.mock import Mock

import pytest

from src.auth import SentinelHubAuth
from src import check_catalog_access


def test_auth_requires_both_credentials(monkeypatch):
    monkeypatch.delenv("SH_CLIENT_ID", raising=False)
    monkeypatch.delenv("SH_CLIENT_SECRET", raising=False)
    monkeypatch.setattr("src.auth.load_dotenv", lambda _path: None)

    with pytest.raises(RuntimeError, match="SH_CLIENT_ID and SH_CLIENT_SECRET"):
        SentinelHubAuth()


def test_auth_reuses_unexpired_access_token(monkeypatch):
    monkeypatch.setenv("SH_CLIENT_ID", "test-client")
    monkeypatch.setenv("SH_CLIENT_SECRET", "test-secret")
    auth = SentinelHubAuth()
    auth._oauth.fetch_token = Mock(
        return_value={"access_token": "test-access-token", "expires_in": 3600}
    )

    assert auth.get_access_token() == "test-access-token"
    assert auth.get_access_token() == "test-access-token"
    auth._oauth.fetch_token.assert_called_once()


def test_catalog_smoke_search_requests_one_sentinel_l2a_item(monkeypatch):
    auth = Mock()
    auth.get_access_token.return_value = "test-access-token"
    monkeypatch.setattr(check_catalog_access, "SentinelHubAuth", lambda: auth)
    response = Mock()
    response.json.return_value = {"features": [{"id": "item-1"}]}
    monkeypatch.setattr(check_catalog_access.requests, "post", Mock(return_value=response))

    items = check_catalog_access.search_pilot_observations()

    assert items == [{"id": "item-1"}]
    args, kwargs = check_catalog_access.requests.post.call_args
    assert args[0] == "https://sh.dataspace.copernicus.eu/catalog/v1/search"
    assert kwargs["json"]["collections"] == ["sentinel-2-l2a"]
    assert kwargs["json"]["limit"] == 1
    assert kwargs["headers"]["Authorization"] == "Bearer test-access-token"
    response.raise_for_status.assert_called_once()
