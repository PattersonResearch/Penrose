from __future__ import annotations

from io import BytesIO
from urllib.error import HTTPError

import pytest

from penrose import llm
from penrose.failures import TransientProviderFailure


def _provider() -> llm.OpenAICompatProvider:
    return llm.OpenAICompatProvider(api_key="unit-key", base_url="https://provider.invalid/v1")


def test_provider_marks_5xx_transient_without_exposing_body(monkeypatch) -> None:
    body = b'{"error":"secret provider diagnostic"}'
    error = HTTPError("https://provider.invalid", 503, "down", {}, BytesIO(body))
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda *args, **kwargs: (_ for _ in ()).throw(error))

    with pytest.raises(TransientProviderFailure) as caught:
        _provider().complete("model", [{"role": "user", "content": "test"}])

    assert caught.value.cause is error
    assert "secret provider diagnostic" not in caught.value.operator_message


@pytest.mark.parametrize("status", [400, 401, 403])
def test_provider_does_not_label_or_retry_permanent_http_errors(monkeypatch, status) -> None:
    calls = 0

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise HTTPError("https://provider.invalid", status, "rejected", {}, BytesIO(b"private"))

    monkeypatch.setattr(llm.urllib.request, "urlopen", fail)
    with pytest.raises(RuntimeError) as caught:
        _provider().complete("model", [{"role": "user", "content": "test"}])

    assert not isinstance(caught.value, TransientProviderFailure)
    assert calls == 1


def test_call_json_retries_only_typed_transient_failures(monkeypatch) -> None:
    attempts = 0

    def transient_then_ok(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise TransientProviderFailure()
        return llm.LLMResponse("{}", "unit", 0, 0, 0.0, 0.0)

    monkeypatch.setattr(llm, "call", transient_then_ok)
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)
    parsed, _response = llm.call_json("claim_extractor", [], _max_attempts=3)
    assert parsed == {}
    assert attempts == 3

    attempts = 0

    def permanent(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        raise RuntimeError("HTTP 401")

    monkeypatch.setattr(llm, "call", permanent)
    with pytest.raises(RuntimeError, match="401"):
        llm.call_json("claim_extractor", [], _max_attempts=3)
    assert attempts == 1
