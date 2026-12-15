"""A model outage defers files with backoff instead of burning their retries,
and a run stops once the model is clearly down."""

import threading
import time
from unittest.mock import MagicMock

import pytest
import requests

import file_index.queue as queue_mod
from file_index.failures import RunStop
from file_index.index import PENDING_DEEP, PENDING_SUMMARY
from file_index.queue import BREAKER_THRESHOLD, OUTAGE_GIVE_UP, Tier2Worker

IMAGE_JSON = {
    "description": "a thing",
    "ocr_text": "",
    "type": "photo",
    "objects": [],
    "people_count": 0,
    "inferred_context": "",
}


def _add_image(index, root, name, mtime=100.0):
    path = root / name
    path.write_bytes(b"fake image")
    fid = index.upsert_file(str(path), f"h-{name}", 10, mtime, "image/jpeg", "image")
    index.enqueue(fid, 2, PENDING_DEEP, "image", mtime)
    index.commit()
    return fid


def _add_summary_video(index, root, name, mtime=100.0):
    path = root / name
    path.write_bytes(b"fake video")
    fid = index.upsert_file(str(path), f"h-{name}", 10, mtime, "video/mp4", "video")
    index.enqueue(fid, 2, PENDING_SUMMARY, "video", mtime)
    index.store_content(fid, "video_scenes", "video-1.0", f"[00:00 - 00:05] scene of {name}")
    index.commit()
    return fid


def _worker(cfg, index, client=None):
    worker = Tier2Worker(cfg, index, client=client or MagicMock())
    worker.embedder = MagicMock()
    worker.embedder.embed_chunks.side_effect = lambda chunks: chunks
    return worker


def _queue_row(index, fid):
    return index.db.execute("SELECT * FROM queue WHERE file_id=? AND tier=2", (fid,)).fetchone()


def _fail_images_with(monkeypatch, exc_factory):
    calls = []

    def analyze(client, model, path, prepared=None):
        calls.append(path.name)
        raise exc_factory()

    monkeypatch.setattr(queue_mod.image_ex, "analyze_image", analyze)
    return calls


def _http_error(status):
    resp = requests.Response()
    resp.status_code = status
    return requests.HTTPError(f"{status}", response=resp)


def test_outage_defers_the_file_instead_of_burning_retries(tmp_env, monkeypatch):
    cfg, index, root = tmp_env
    fid = _add_image(index, root, "a.jpg")
    _fail_images_with(monkeypatch, lambda: requests.ConnectionError("refused"))

    result = _worker(cfg, index).run()

    row = _queue_row(index, fid)
    assert (row["status"], row["retries"], row["outage_count"]) == (PENDING_DEEP, 0, 1)
    assert row["not_before"] > time.time()
    assert row["error"].startswith("transient:")
    assert result == {"done": 0, "failed": 0, "stopped": None}


def test_run_stops_after_the_breaker_threshold(tmp_env, monkeypatch):
    cfg, index, root = tmp_env
    fids = [_add_image(index, root, f"{i}.jpg", mtime=100.0 + i) for i in range(6)]
    calls = _fail_images_with(monkeypatch, lambda: requests.ConnectionError("refused"))

    result = _worker(cfg, index).run()

    assert len(calls) == BREAKER_THRESHOLD
    assert result["failed"] == 0
    assert result["stopped"].startswith("model unreachable")
    rows = [_queue_row(index, f) for f in fids]
    assert sorted(r["outage_count"] for r in rows) == [0, 0, 0, 1, 1, 1]
    assert all(r["status"] == PENDING_DEEP and r["retries"] == 0 for r in rows)


def test_deferred_items_stay_queued_for_the_next_run(tmp_env, monkeypatch):
    cfg, index, root = tmp_env
    fid = _add_image(index, root, "a.jpg")
    _fail_images_with(monkeypatch, lambda: requests.Timeout("slow"))
    worker = _worker(cfg, index)
    worker.run()
    assert worker.pending_count() == 1
    assert index.next_pending(tier=2) is None
    index.db.execute("UPDATE queue SET not_before=? WHERE file_id=?", (time.time() - 1, fid))

    monkeypatch.setattr(
        queue_mod.image_ex, "analyze_image", lambda *a, **k: (IMAGE_JSON, "raw", False)
    )
    result = _worker(cfg, index).run()

    assert result == {"done": 1, "failed": 0, "stopped": None}
    row = _queue_row(index, fid)
    assert (row["status"], row["outage_count"], row["not_before"]) == ("done", 0, None)


def test_a_success_resets_the_breaker(tmp_env, monkeypatch):
    cfg, index, root = tmp_env
    for i in range(6):
        _add_image(index, root, f"{i}.jpg", mtime=100.0 + i)
    outcomes = iter([True, False] * 3)

    def analyze(client, model, path, prepared=None):
        if next(outcomes):
            raise requests.ConnectionError("refused")
        return IMAGE_JSON, "raw", False

    monkeypatch.setattr(queue_mod.image_ex, "analyze_image", analyze)

    result = _worker(cfg, index).run()

    assert result == {"done": 3, "failed": 0, "stopped": None}


def test_whisper_completions_do_not_reset_the_breaker(tmp_env):
    cfg, index, _root = tmp_env
    worker = _worker(cfg, index)
    worker._consecutive_transient = BREAKER_THRESHOLD - 1

    from concurrent.futures import Future

    done = Future()
    done.set_result({"language": "en", "duration": 1.0, "segments": []})
    fid = index.upsert_file("/x/a.mp3", "h", 1, 1.0, "audio/mpeg", "audio")
    index.enqueue(fid, 2, "pending_transcript", "audio", 1.0)
    item = index.peek_pending(tier=2, status="pending_transcript")[0]
    worker._drain_transcripts({item["id"]: (done, item)}, wait=False)

    assert worker._consecutive_transient == BREAKER_THRESHOLD - 1
    _failed, stop = worker._record_failure(item, requests.ConnectionError("refused"))
    assert isinstance(stop, RunStop)


def test_a_finished_model_call_resets_the_breaker(tmp_env):
    cfg, index, _root = tmp_env
    worker = _worker(cfg, index)
    worker._consecutive_transient = BREAKER_THRESHOLD - 1
    worker._ollama_ok()
    assert worker._consecutive_transient == 0


def _item_with_outages(index, root, count):
    fid = _add_image(index, root, "slow.jpg")
    index.db.execute("UPDATE queue SET outage_count=? WHERE file_id=?", (count, fid))
    index.commit()
    return fid, index.next_pending(tier=2)


def test_a_file_that_always_times_out_on_a_healthy_model_ends_failed(tmp_env):
    cfg, index, root = tmp_env
    fid, item = _item_with_outages(index, root, OUTAGE_GIVE_UP)
    worker = _worker(cfg, index)
    worker._ollama_calls_ok = 1

    for expected_retries in (1, 2):
        worker._record_failure(item, requests.Timeout("slow"))
        row = _queue_row(index, fid)
        assert (row["retries"], row["outage_count"], row["status"]) == (
            expected_retries,
            OUTAGE_GIVE_UP,
            PENDING_DEEP,
        )
        assert row["not_before"] is None
    failed, stop = worker._record_failure(item, requests.Timeout("slow"))

    assert (failed, stop) == (1, None)
    row = _queue_row(index, fid)
    assert row["status"] == "failed"
    assert "healthy" in row["error"]
    assert index.db.execute("SELECT tier2_status FROM files WHERE id=?", (fid,)).fetchone()[0] == (
        "failed"
    )


def test_a_real_outage_never_gives_up(tmp_env):
    cfg, index, root = tmp_env
    fid, item = _item_with_outages(index, root, OUTAGE_GIVE_UP)
    worker = _worker(cfg, index)

    worker._record_failure(item, requests.ConnectionError("refused"))

    row = _queue_row(index, fid)
    assert (row["retries"], row["outage_count"]) == (0, OUTAGE_GIVE_UP + 1)
    assert row["not_before"] > time.time()


def test_backoff_grows_with_each_deferral(tmp_env):
    cfg, index, root = tmp_env
    fid, _ = _item_with_outages(index, root, 0)
    worker = _worker(cfg, index)
    delays = []
    for _ in range(3):
        item = index.db.execute(
            "SELECT q.*, f.path FROM queue q JOIN files f ON f.id=q.file_id WHERE q.file_id=?",
            (fid,),
        ).fetchone()
        worker._record_failure(item, requests.ConnectionError("refused"))
        delays.append(_queue_row(index, fid)["not_before"] - time.time())
        worker._consecutive_transient = 0
    assert 24 <= delays[0] <= 36
    assert 48 <= delays[1] <= 72
    assert 96 <= delays[2] <= 144


def test_retry_after_longer_than_backoff_wins(tmp_env):
    cfg, index, root = tmp_env
    fid, item = _item_with_outages(index, root, 0)
    resp = requests.Response()
    resp.status_code = 429
    resp.headers["Retry-After"] = "900"
    _worker(cfg, index)._record_failure(item, requests.HTTPError("429", response=resp))
    assert _queue_row(index, fid)["not_before"] - time.time() > 800


def test_a_per_file_error_still_burns_retries_to_failed(tmp_env, monkeypatch):
    cfg, index, root = tmp_env
    fid = _add_image(index, root, "a.jpg")
    _fail_images_with(monkeypatch, lambda: ValueError("bad vlm output"))

    result = _worker(cfg, index).run()

    row = _queue_row(index, fid)
    assert (row["status"], row["retries"], row["outage_count"]) == ("failed", 3, 0)
    assert result["failed"] == 1 and result["stopped"] is None


def test_summary_outage_keeps_the_item_in_pending_summary(tmp_env):
    cfg, index, root = tmp_env
    fid = _add_summary_video(index, root, "a.mp4")
    client = MagicMock()
    client.generate.side_effect = requests.ConnectionError("refused")

    result = _worker(cfg, index, client).run()

    row = _queue_row(index, fid)
    assert (row["status"], row["retries"], row["outage_count"]) == (PENDING_SUMMARY, 0, 1)
    assert result == {"done": 0, "failed": 0, "stopped": None}


def test_a_stop_in_the_sweep_stores_finished_summaries_and_leaves_the_rest(tmp_env):
    cfg, index, root = tmp_env
    cfg.deep.summary_workers = 1
    fids = [_add_summary_video(index, root, f"{i}.mp4", mtime=100.0 - i) for i in range(4)]
    client = MagicMock()
    answers = iter(["first summary", "second summary", _http_error(404)])

    def generate(model, prompt, **kwargs):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    client.generate.side_effect = generate

    result = _worker(cfg, index, client).run()

    assert result["done"] == 2 and result["failed"] == 0
    assert "404" in result["stopped"]
    assert [index.get_content(f, "video_summary") != [] for f in fids] == [True, True, False, False]
    third, fourth = (_queue_row(index, f) for f in fids[2:])
    assert (third["status"], third["retries"], third["outage_count"]) == (PENDING_SUMMARY, 0, 0)
    assert fourth["status"] == PENDING_SUMMARY


def test_summaries_in_flight_when_the_sweep_stops_are_still_stored(tmp_env):
    cfg, index, root = tmp_env
    cfg.deep.summary_workers = 2
    fids = [_add_summary_video(index, root, f"{i}.mp4", mtime=100.0 - i) for i in range(2)]
    client = MagicMock()
    arrivals = []
    lock = threading.Lock()
    first_failed = threading.Event()

    def generate(model, prompt, **kwargs):
        with lock:
            arrivals.append(1)
            is_first = len(arrivals) == 1
        if is_first:
            first_failed.set()
            raise _http_error(404)
        assert first_failed.wait(5)
        time.sleep(0.2)
        return "late but finished"

    client.generate.side_effect = generate

    result = _worker(cfg, index, client).run()

    assert result["done"] == 1
    assert result["stopped"] is not None
    stored = [bool(index.get_content(f, "video_summary")) for f in fids]
    assert sorted(stored) == [False, True]
    statuses = sorted(_queue_row(index, f)["status"] for f in fids)
    assert statuses == ["done", PENDING_SUMMARY]


def test_run_always_reports_a_stopped_key(tmp_env):
    cfg, index, _root = tmp_env
    assert _worker(cfg, index).run() == {"done": 0, "failed": 0, "stopped": None}


@pytest.mark.parametrize("count", [0, 3])
def test_outage_count_is_the_backoff_exponent_only(count):
    delay = queue_mod._outage_delay(count, None)
    assert 30 * 2**count * 0.8 <= delay <= 30 * 2**count * 1.2


def test_backoff_is_capped(tmp_env):
    assert queue_mod._outage_delay(40, None) <= queue_mod.OUTAGE_MAX_DELAY_S * 1.2


def test_an_outage_reaches_the_dispatcher_through_the_real_image_analysis(tmp_env):
    from PIL import Image

    cfg, index, root = tmp_env
    path = root / "real.jpg"
    Image.new("RGB", (32, 32), "red").save(path)
    fid = index.upsert_file(str(path), "h-real", 10, 100.0, "image/jpeg", "image")
    index.enqueue(fid, 2, PENDING_DEEP, "image", 100.0)
    index.commit()
    client = MagicMock()
    client.generate.side_effect = requests.ConnectionError("refused")

    result = _worker(cfg, index, client).run()

    row = _queue_row(index, fid)
    assert (row["status"], row["retries"], row["outage_count"]) == (PENDING_DEEP, 0, 1)
    assert result["failed"] == 0


def test_run_reports_an_unreachable_ollama_instead_of_raising(tmp_env):
    from file_index.ollama_client import OllamaNotRunning

    cfg, index, root = tmp_env
    fid = _add_image(index, root, "a.jpg")
    client = MagicMock()
    client.require.side_effect = OllamaNotRunning("Ollama is not reachable at http://x")

    result = _worker(cfg, index, client).run()

    assert result == {"done": 0, "failed": 0, "stopped": "Ollama is not reachable at http://x"}
    assert _queue_row(index, fid)["retries"] == 0


def test_healthy_calls_before_an_outage_do_not_make_deferrals_give_up(tmp_env):
    cfg, index, root = tmp_env
    other = _add_image(index, root, "other.jpg", mtime=50.0)
    other_item = index.db.execute(
        "SELECT q.*, f.path FROM queue q JOIN files f ON f.id=q.file_id WHERE q.file_id=?",
        (other,),
    ).fetchone()
    fid, item = _item_with_outages(index, root, OUTAGE_GIVE_UP)
    worker = _worker(cfg, index)
    worker._ollama_ok()
    worker._record_failure(other_item, requests.ConnectionError("refused"))

    worker._record_failure(item, requests.ConnectionError("refused"))

    row = _queue_row(index, fid)
    assert (row["retries"], row["outage_count"]) == (0, OUTAGE_GIVE_UP + 1)
