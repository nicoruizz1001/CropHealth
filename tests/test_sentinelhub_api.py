from unittest.mock import Mock

import pytest
import requests

from src.sentinelhub_api import PROCESS_URL, QuotaError, post_with_retries


def response(status, headers=None):
    item = Mock(status_code=status, headers=headers or {}, text="body", ok=status < 400)
    return item


@pytest.fixture
def auth():
    return Mock(get_access_token=Mock(return_value="token"))


def test_returns_first_success_with_bearer_token(auth):
    session = Mock(post=Mock(return_value=response(200)))
    result = post_with_retries(session, auth, "https://x", {"a": 1}, accept="application/tar")
    assert result.status_code == 200
    headers = session.post.call_args.kwargs["headers"]
    assert headers == {"Authorization": "Bearer token", "Accept": "application/tar"}


def test_omits_accept_header_by_default(auth):
    session = Mock(post=Mock(return_value=response(200)))
    post_with_retries(session, auth, "https://x", {})
    assert session.post.call_args.kwargs["headers"] == {"Authorization": "Bearer token"}


def test_retries_transient_errors_with_backoff_and_retry_after(auth):
    session = Mock(post=Mock(side_effect=[
        response(503), requests.ConnectionError(), response(429, {"Retry-After": "7"}),
        response(200),
    ]))
    sleeps = []
    result = post_with_retries(session, auth, "https://x", {}, backoff_seconds=1,
                               sleep=sleeps.append)
    assert result.status_code == 200
    assert sleeps == [1, 2, 7.0]


def test_client_errors_fail_without_retry(auth):
    session = Mock(post=Mock(return_value=response(400)))
    with pytest.raises(requests.HTTPError, match="400"):
        post_with_retries(session, auth, "https://x", {}, sleep=lambda _: None)
    assert session.post.call_count == 1


def test_cdse_rate_limit_uses_milliseconds(auth):
    session = Mock(post=Mock(side_effect=[
        response(429, {"Retry-After": "3400"}), response(200),
    ]))
    sleeps = []
    post_with_retries(session, auth, PROCESS_URL, {}, sleep=sleeps.append)
    assert sleeps == [3.4]


def test_persistent_rate_limit_raises_quota_error(auth):
    session = Mock(post=Mock(return_value=response(429)))
    with pytest.raises(QuotaError):
        post_with_retries(session, auth, "https://x", {}, max_attempts=3, sleep=lambda _: None)
    assert session.post.call_count == 3


def test_persistent_server_error_is_raised_after_bounded_attempts(auth):
    session = Mock(post=Mock(return_value=response(502)))
    with pytest.raises(requests.HTTPError, match="502"):
        post_with_retries(session, auth, "https://x", {}, max_attempts=2, sleep=lambda _: None)
    assert session.post.call_count == 2
