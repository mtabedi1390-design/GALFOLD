import io
import json
from urllib.error import HTTPError

import pytest

# The provider reads credentials from the OS credential store. Environments
# installed with only `.[test]` (without the `model-mesh` extra) skip this
# module instead of failing on the missing `keyring` dependency.
pytest.importorskip("keyring", reason="keyring not installed (extra: model-mesh)")

from galfold.providers.sensenova_international import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL_ID,
    SenseNovaConfig,
    SenseNovaInternationalAdapter,
)


class FakeResponse:
    status = 200
    headers = {"Content-Type": "application/json"}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        return json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()


def test_request_uses_configured_endpoint_headers_and_limits(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["auth"] = request.get_header("Authorization")
        seen["timeout"] = timeout
        seen["payload"] = json.loads(request.data)
        return FakeResponse()

    monkeypatch.setattr("galfold.providers.sensenova_international.keyring.get_password", lambda *args: "dummy-test-key")
    monkeypatch.setattr("galfold.providers.sensenova_international.urlopen", fake_urlopen)
    cfg = SenseNovaConfig(model_id="custom-model", base_url="https://example.test/v1", timeout_seconds=7, max_output_tokens=16)
    result = SenseNovaInternationalAdapter(cfg).chat([{"role": "user", "content": "hi"}])
    assert result.ok and result.content == "ok"
    assert result.model_id == "custom-model" and result.status_code == 200
    assert result.latency_ms >= 0
    assert seen["url"] == "https://example.test/v1/chat/completions"
    assert seen["auth"] == "Bearer dummy-test-key"
    assert seen["timeout"] == 7
    assert seen["payload"]["max_tokens"] == 16


def test_missing_credential_returns_sanitized_result_without_http(monkeypatch):
    monkeypatch.setattr("galfold.providers.sensenova_international.keyring.get_password", lambda *args: None)
    monkeypatch.setattr("galfold.providers.sensenova_international.urlopen", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError()))
    result = SenseNovaInternationalAdapter().chat([{"role": "user", "content": "hi"}])
    assert not result.ok
    assert result.error == "credential_not_configured"
    assert result.status_code is None
    assert result.model_id == DEFAULT_MODEL_ID


def test_credential_store_failure_is_sanitized(monkeypatch):
    def broken_keyring(*args):
        raise RuntimeError("credential backend detail")

    monkeypatch.setattr("galfold.providers.sensenova_international.keyring.get_password", broken_keyring)
    result = SenseNovaInternationalAdapter().chat([{"role": "user", "content": "hi"}])
    assert not result.ok and result.error == "credential_store_error"
    assert result.status_code is None


def test_http_error_is_classified_without_exposing_body_or_headers(monkeypatch):
    def fake_urlopen(request, timeout):
        raise HTTPError(request.full_url, 401, "unauthorized", {}, io.BytesIO(b"sensitive body"))

    monkeypatch.setattr("galfold.providers.sensenova_international.keyring.get_password", lambda *args: "dummy-test-key")
    monkeypatch.setattr("galfold.providers.sensenova_international.urlopen", fake_urlopen)
    result = SenseNovaInternationalAdapter().chat([{"role": "user", "content": "hi"}])
    assert not result.ok
    assert result.status_code == 401
    assert result.error == "authentication_error"
    assert result.content is None


def test_malformed_response_is_sanitized(monkeypatch):
    class BadResponse(FakeResponse):
        def read(self):
            return b'{"choices": []}'

    monkeypatch.setattr("galfold.providers.sensenova_international.keyring.get_password", lambda *args: "dummy-test-key")
    monkeypatch.setattr("galfold.providers.sensenova_international.urlopen", lambda *args, **kwargs: BadResponse())
    result = SenseNovaInternationalAdapter().chat([{"role": "user", "content": "hi"}])
    assert not result.ok and result.error == "empty_choices"
    assert DEFAULT_BASE_URL == "https://token.sensenova.ai/v1"


def test_response_outcome_classification(monkeypatch):
    """Exercise response classifications without making network requests."""

    from galfold.providers.sensenova_international import (
        SenseNovaInternationalAdapter,
    )

    cases = [
        (b"not-json", "invalid_json"),
        (b'{"choices":[]}', "empty_choices"),
        (
            json.dumps({
                "choices": [{
                    "message": {"content": "partial"},
                    "finish_reason": "length"
                }]
            }).encode(),
            "token_limit_reached",
        ),
        (
            json.dumps({
                "choices": [{
                    "message": {"reasoning": "internal"},
                    "finish_reason": "stop"
                }]
            }).encode(),
            "reasoning_only_or_truncated",
        ),
        (b"[]", "unexpected_response_schema"),
    ]

    class RawResponse(FakeResponse):
        def __init__(self, raw):
            self.raw = raw

        def read(self):
            return self.raw

    monkeypatch.setattr(
        "galfold.providers.sensenova_international.keyring.get_password",
        lambda *args: "dummy-test-key",
    )

    for raw, expected_error in cases:
        monkeypatch.setattr(
            "galfold.providers.sensenova_international.urlopen",
            lambda request, timeout, payload=raw: RawResponse(payload),
        )

        result = SenseNovaInternationalAdapter().chat(
            [{"role": "user", "content": "test"}]
        )

        assert not result.ok
        assert result.error == expected_error
        assert result.content is None


def test_configuration_validation():
    try:
        SenseNovaConfig(base_url="http://insecure.example")
    except ValueError:
        pass
    else:
        raise AssertionError("HTTP endpoint must be rejected")
