"""An outage during a video must not store the video with holes in its
captions: failed captions get one more try, then the video is deferred."""

import itertools
from unittest.mock import MagicMock

import pytest
import requests

import file_index.queue as queue_mod
from file_index.extractors import video as video_ex
from file_index.failures import RunStop, Transient
from file_index.index import PENDING_DEEP
from file_index.queue import Tier2Worker


@pytest.fixture(autouse=True)
def _ffmpeg_present(monkeypatch):
    monkeypatch.setattr(queue_mod.shutil, "which", lambda name: "/usr/bin/ffmpeg")


@pytest.fixture
def video_item(tmp_env, monkeypatch):
    cfg, index, root = tmp_env
    path = root / "clip.mp4"
    path.write_bytes(b"fake video")
    fid = index.upsert_file(str(path), "h1", 10, 1000.0, "video/mp4", "video")
    index.enqueue(fid, 2, PENDING_DEEP, "video", 1000.0)
    index.commit()
    monkeypatch.setattr(video_ex, "detect_scenes", lambda p, i: [(0.0, 5.0), (5.0, 10.0)])
    monkeypatch.setattr(
        video_ex, "extract_frame", lambda p, ts, out: (out.write_bytes(b"x"), out)[1]
    )
    monkeypatch.setattr(video_ex, "extract_audio_track", lambda p, out: None)
    monkeypatch.setattr(video_ex, "frame_dhash", lambda p: None)
    return cfg, index, path, fid


def _process(path, client):
    return video_ex.process_video(
        path, client, vision_model="v", agent_model="a", summarize=False, transcribe=False
    )


def _scripted_client(script):
    """`script` maps the 1-based call number to an exception to raise; every
    other call returns a caption naming its call number."""
    counter = itertools.count(1)
    client = MagicMock()

    def generate(model, prompt, images=None, **kwargs):
        n = next(counter)
        if n in script:
            raise script[n]
        return f"cap{n}"

    client.generate.side_effect = generate
    return client


def _http_error(status):
    resp = requests.Response()
    resp.status_code = status
    return requests.HTTPError(str(status), response=resp)


def test_every_caption_failing_in_an_outage_raises_transient(video_item):
    _cfg, _index, path, _fid = video_item
    client = MagicMock()
    client.generate.side_effect = requests.ConnectionError("refused")

    with pytest.raises(Transient):
        _process(path, client)


def test_a_caption_that_succeeds_on_retry_keeps_its_place(video_item):
    _cfg, _index, path, _fid = video_item
    client = _scripted_client({1: requests.ConnectionError("blip")})

    result = _process(path, client)

    assert [s["captions"] for s in result["scenes"]] == [["cap5", "cap2"], ["cap3", "cap4"]]


def test_a_caption_that_fails_the_retry_too_defers_the_video(video_item):
    _cfg, _index, path, _fid = video_item
    client = _scripted_client({1: requests.Timeout("slow"), 5: requests.Timeout("slow")})

    with pytest.raises(Transient):
        _process(path, client)


def test_a_missing_model_stops_the_run_before_transient_errors(video_item):
    _cfg, _index, path, _fid = video_item
    client = _scripted_client(
        {1: requests.ConnectionError("blip"), 2: _http_error(404), 5: _http_error(404)}
    )

    with pytest.raises(RunStop):
        _process(path, client)


def test_a_per_frame_failure_keeps_todays_behaviour(video_item):
    _cfg, _index, path, _fid = video_item
    client = _scripted_client({1: ValueError("bad frame")})

    result = _process(path, client)

    assert [s["captions"] for s in result["scenes"]] == [["cap2"], ["cap3", "cap4"]]
    assert client.generate.call_count == 4


def test_the_worker_defers_a_video_whose_model_went_away(video_item):
    cfg, index, _path, fid = video_item
    worker = Tier2Worker(cfg, index, client=MagicMock())
    worker.client.generate.side_effect = requests.ConnectionError("refused")
    worker.embedder = MagicMock()
    worker.embedder.embed_chunks.side_effect = lambda chunks: chunks

    result = worker.run()

    row = index.db.execute("SELECT * FROM queue WHERE file_id=?", (fid,)).fetchone()
    assert (row["status"], row["retries"], row["outage_count"]) == (PENDING_DEEP, 0, 1)
    assert index.get_content(fid, "video_scenes") == []
    assert result == {"done": 0, "failed": 0, "stopped": None}


def test_the_worker_does_not_store_a_video_with_a_hole_after_a_partial_outage(video_item):
    cfg, index, _path, fid = video_item
    client = _scripted_client({2: requests.ConnectionError("x"), 5: requests.ConnectionError("x")})
    worker = Tier2Worker(cfg, index, client=client)
    worker.embedder = MagicMock()
    worker.embedder.embed_chunks.side_effect = lambda chunks: chunks

    worker.run()

    assert index.get_content(fid, "video_scenes") == []
    row = index.db.execute("SELECT * FROM queue WHERE file_id=?", (fid,)).fetchone()
    assert (row["retries"], row["outage_count"]) == (0, 1)
