"""Failure classes shared by every model backend.

The queue never inspects `requests` types: it asks `classify` which of three
things went wrong and reacts to that.
"""

from __future__ import annotations

import email.utils
import time

import requests

from .ollama_client import OllamaNotRunning

TRANSIENT_STATUSES = frozenset({408, 429, 502, 503, 504})
RUN_STOP_STATUSES = frozenset({404})


class Transient(Exception):
    """The backend is unreachable or busy; the file is fine, retry later."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class RunStop(Exception):
    """Every file would fail the same way; stop the run."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class FileRefused(Exception):
    """This file, not the backend, is the problem; counts toward `retries`."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _retry_after_seconds(response: requests.Response | None) -> float | None:
    if response is None:
        return None
    raw = response.headers.get("Retry-After")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    return max(0.0, when.timestamp() - time.time())


def classify(exc: BaseException) -> Transient | RunStop | FileRefused:
    if isinstance(exc, Transient | RunStop | FileRefused):
        return exc
    if isinstance(exc, requests.HTTPError):
        status = exc.response.status_code if exc.response is not None else None
        if status in TRANSIENT_STATUSES:
            result: Transient | RunStop | FileRefused = Transient(
                _describe(exc), _retry_after_seconds(exc.response)
            )
        elif status in RUN_STOP_STATUSES:
            result = RunStop(_describe(exc))
        else:
            result = FileRefused(_describe(exc))
    elif isinstance(exc, requests.ConnectionError | requests.Timeout | OllamaNotRunning):
        result = Transient(_describe(exc))
    else:
        result = FileRefused(_describe(exc))
    result.__cause__ = exc
    return result
