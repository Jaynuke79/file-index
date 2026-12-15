"""`deep` reports why a run stopped and what is waiting out an outage."""

import signal

import pytest
from typer.testing import CliRunner

from file_index import cli
from file_index.index import PENDING_DEEP
from file_index.ollama_client import OllamaClient
from file_index.queue import Tier2Worker


@pytest.fixture
def deep_env(tmp_env, monkeypatch):
    cfg, index, root = tmp_env
    path = root / "a.jpg"
    path.write_bytes(b"x")
    fid = index.upsert_file(str(path), "h", 1, 1.0, "image/jpeg", "image")
    index.enqueue(fid, 2, PENDING_DEEP, "image", 1.0)
    index.commit()
    monkeypatch.setattr(cli, "_load", lambda: (cfg, index))
    monkeypatch.setattr(OllamaClient, "unload_all", lambda self: 0)
    monkeypatch.setattr(cli, "_prewarm_previews_step", lambda cfg, stop: None)
    previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    yield index
    for sig, handler in previous.items():
        signal.signal(sig, handler)


def test_a_stopped_run_prints_its_reason_and_exits_nonzero(deep_env, monkeypatch):
    monkeypatch.setattr(
        Tier2Worker,
        "run",
        lambda self, **kw: {"done": 0, "failed": 0, "stopped": "model unreachable: refused"},
    )

    result = CliRunner().invoke(cli.app, ["deep"])

    assert result.exit_code == 1
    assert "stopped: model unreachable: refused" in result.output


def test_a_clean_run_exits_zero(deep_env, monkeypatch):
    monkeypatch.setattr(
        Tier2Worker, "run", lambda self, **kw: {"done": 1, "failed": 0, "stopped": None}
    )

    result = CliRunner().invoke(cli.app, ["deep"])

    assert result.exit_code == 0, result.output
    assert "stopped" not in result.output


def test_deep_reports_waiting_items_instead_of_an_empty_queue(deep_env, monkeypatch):
    index = deep_env
    qid = index.db.execute("SELECT id FROM queue").fetchone()["id"]
    index.defer(qid, "transient: down", 600, PENDING_DEEP)
    index.commit()
    ran = []
    monkeypatch.setattr(Tier2Worker, "run", lambda self, **kw: ran.append(1))

    result = CliRunner().invoke(cli.app, ["deep"])

    assert result.exit_code == 0
    assert "1 waiting for retry after a model outage" in result.output
    assert "queue is empty" not in result.output
    assert not ran


def test_status_lists_waiting_items(deep_env):
    index = deep_env
    qid = index.db.execute("SELECT id FROM queue").fetchone()["id"]
    index.defer(qid, "transient: down", 600, PENDING_DEEP)
    index.commit()

    result = CliRunner().invoke(cli.app, ["status"])

    assert result.exit_code == 0, result.output
    assert "1 waiting for retry after a model outage" in result.output
