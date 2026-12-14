"""Shared HTTP helpers for the CDSE Sentinel Hub Catalog and Process APIs."""

from __future__ import annotations

import time

import requests

CATALOG_SEARCH_URL = "https://sh.dataspace.copernicus.eu/catalog/v1/search"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"

RETRY_STATUS = {429, 500, 502, 503, 504}


class QuotaError(RuntimeError):
    """The service keeps refusing requests for rate or quota reasons."""


def post_with_retries(
    session: requests.Session,
    auth,
    url: str,
    payload: dict,
    *,
    accept: str | None = None,
    max_attempts: int = 5,
    backoff_seconds: float = 2.0,
    timeout: float = 120,
    sleep=time.sleep,
) -> requests.Response:
    """POST with a fresh bearer token, retrying transient failures with exponential backoff.

    429 and 5xx responses and connection errors are retried at most ``max_attempts`` times.
    ``accept`` is sent only when given, because the Catalog API rejects a plain JSON Accept.
    A ``Retry-After`` header takes precedence over the computed delay. Other 4xx responses
    fail immediately because repeating an invalid request only spends quota.
    """
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            headers = {"Authorization": f"Bearer {auth.get_access_token()}"}
            if accept:
                headers["Accept"] = accept
            response = session.post(url, json=payload, headers=headers, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_error = exc
            delay = backoff_seconds * 2 ** (attempt - 1)
        else:
            if response.status_code not in RETRY_STATUS:
                if not response.ok:
                    raise requests.HTTPError(
                        f"{response.status_code} from {url}: {response.text[:500]}",
                        response=response,
                    )
                return response
            last_error = requests.HTTPError(
                f"{response.status_code} from {url}: {response.text[:200]}", response=response
            )
            retry_after = response.headers.get("Retry-After")
            try:
                delay = float(retry_after)
                # CDSE's rate limiter reports milliseconds, unlike standard HTTP.
                if response.status_code == 429 and url in (PROCESS_URL, CATALOG_SEARCH_URL):
                    delay /= 1000
                    if delay > timeout:
                        raise QuotaError("Retry interval exceeds the request timeout.")
            except (TypeError, ValueError):
                delay = backoff_seconds * 2 ** (attempt - 1)
        if attempt < max_attempts:
            sleep(delay)

    if isinstance(last_error, requests.HTTPError) and last_error.response is not None \
            and last_error.response.status_code == 429:
        raise QuotaError(f"Rate or quota limit persisted after {max_attempts} attempts.") \
            from last_error
    raise last_error  # type: ignore[misc]
