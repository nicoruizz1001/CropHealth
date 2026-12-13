"""OAuth authentication for Copernicus Data Space Sentinel Hub APIs."""

from __future__ import annotations

import time
from pathlib import Path

from dotenv import load_dotenv
from oauthlib.oauth2 import BackendApplicationClient
from requests_oauthlib import OAuth2Session


TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/"
    "protocol/openid-connect/token"
)
TOKEN_REFRESH_MARGIN_SECONDS = 60


class SentinelHubAuth:
    """Fetch and cache a CDSE OAuth access token in memory."""

    def __init__(self, client_id: str | None = None, client_secret: str | None = None):
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")

        import os

        self.client_id = client_id or os.getenv("SH_CLIENT_ID")
        self.client_secret = client_secret or os.getenv("SH_CLIENT_SECRET")
        if not self.client_id or not self.client_secret:
            raise RuntimeError(
                "Set both SH_CLIENT_ID and SH_CLIENT_SECRET in the project .env file."
            )

        client = BackendApplicationClient(client_id=self.client_id)
        self._oauth = OAuth2Session(client=client)
        self._access_token: str | None = None
        self._expires_at = 0.0

    def get_access_token(self) -> str:
        """Return a valid access token, requesting one when the cache expires."""
        if (
            self._access_token is not None
            and time.time() < self._expires_at - TOKEN_REFRESH_MARGIN_SECONDS
        ):
            return self._access_token

        token = self._oauth.fetch_token(
            token_url=TOKEN_URL,
            client_secret=self.client_secret,
            include_client_id=True,
        )
        self._access_token = token["access_token"]
        self._expires_at = float(token.get("expires_at", 0)) or (
            time.time() + float(token.get("expires_in", 0))
        )
        return self._access_token
