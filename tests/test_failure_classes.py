"""classify() sorts every backend error into Transient, RunStop or FileRefused."""

import pytest
import requests

from file_index.failures import FileRefused, RunStop, Transient, classify
from file_index.ollama_client import OllamaError, OllamaNotRunning


def _http_error(status, headers=None):
    resp = requests.Response()
    resp.status_code = status
    resp.headers.update(headers or {})
    return requests.HTTPError(f"{status} error", response=resp)


@pytest.mark.parametrize(
    "exc",
    [
        requests.ConnectionError("refused"),
        requests.Timeout("slow"),
        requests.ReadTimeout("slow"),
        OllamaNotRunning("down"),
        _http_error(408),
        _http_error(429),
        _http_error(502),
        _http_error(503),
        _http_error(504),
    ],
)
def test_outage_errors_are_transient(exc):
    assert isinstance(classify(exc), Transient)


def test_missing_model_stops_the_run():
    assert isinstance(classify(_http_error(404)), RunStop)


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("bad json"),
        RuntimeError("boom"),
        OllamaError("unexpected response"),
        _http_error(400),
        _http_error(500),
        requests.HTTPError("no response attached"),
    ],
)
def test_everything_else_is_the_files_fault(exc):
    assert isinstance(classify(exc), FileRefused)


def test_classified_instances_pass_through_unchanged():
    for exc in (Transient("t"), RunStop("r"), FileRefused("f")):
        assert classify(exc) is exc


def test_message_names_the_original_type_and_keeps_the_cause():
    original = ValueError("bad json")
    result = classify(original)
    assert str(result) == "ValueError: bad json"
    assert result.__cause__ is original


def test_retry_after_seconds_are_read():
    result = classify(_http_error(429, {"Retry-After": "7"}))
    assert result.retry_after == 7.0


def test_retry_after_http_date_is_read(monkeypatch):
    monkeypatch.setattr("file_index.failures.time.time", lambda: 1_700_000_000.0)
    result = classify(_http_error(503, {"Retry-After": "Tue, 14 Nov 2023 22:14:30 GMT"}))
    assert result.retry_after == pytest.approx(70.0)


@pytest.mark.parametrize("header", ["", "soon", "-5"])
def test_unusable_retry_after_is_ignored(header):
    result = classify(_http_error(503, {"Retry-After": header}))
    assert isinstance(result, Transient)
    assert not result.retry_after
