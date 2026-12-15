"""A transcription failure is never reported as a finished file, and a
missing transcriber stops the run before it touches anything."""

import subprocess
import sys
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import file_index.queue as queue_mod
from file_index.extractors import audio as audio_ex
from file_index.extractors import video as video_ex
from file_index.index import PENDING_DEEP, PENDING_SUMMARY, PENDING_TRANSCRIPT
from file_index.queue import Tier2Worker

TRANSCRIPT = {
    "language": "en",
    "duration": 4.0,
    "segments": [{"start": 0.0, "end": 4.0, "text": "hello there"}],
    "text": "hello there",
}


@pytest.fixture(autouse=True)
def _ffmpeg_present(monkeypatch):
    monkeypatch.setattr(queue_mod.shutil, "which", lambda name: "/usr/bin/ffmpeg")


def _add(index, root, name, kind, status=PENDING_DEEP, mtime=100.0):
    path = root / name
    path.write_bytes(b"fake media")
    fid = index.upsert_file(str(path), f"h-{name}", 10, mtime, f"{kind}/x", kind)
    index.enqueue(fid, 2, status, kind, mtime)
    index.commit()
    return fid, path


def _worker(cfg, index):
    worker = Tier2Worker(cfg, index, client=MagicMock())
    worker.embedder = MagicMock()
    worker.embedder.embed_chunks.side_effect = lambda chunks: chunks
    return worker


def _row(index, fid):
    return index.db.execute("SELECT * FROM queue WHERE file_id=?", (fid,)).fetchone()


def _future(result=None, error=None):
    fut = Future()
    if error:
        fut.set_exception(error)
    else:
        fut.set_result(result)
    return fut


def _in_flight(index, fid, fut):
    item = index.peek_pending(tier=2, status=PENDING_TRANSCRIPT, limit=50)
    item = next(r for r in item if r["file_id"] == fid)
    return item["id"], (fut, item)


def test_a_failed_transcription_is_not_advanced_to_summary(tmp_env):
    cfg, index, root = tmp_env
    fid, _ = _add(index, root, "a.mp3", "audio", PENDING_TRANSCRIPT)
    worker = _worker(cfg, index)

    failed, stop = worker._drain_transcripts(
        dict([_in_flight(index, fid, _future(error=RuntimeError("decode error")))]), wait=False
    )

    row = _row(index, fid)
    assert (failed, stop) == (0, None)
    assert (row["status"], row["retries"]) == (PENDING_TRANSCRIPT, 1)
    assert "decode error" in row["error"]
    assert index.get_content(fid, "whisper") == []


def test_three_failed_transcriptions_end_failed_and_visible(tmp_env):
    cfg, index, root = tmp_env
    fid, _ = _add(index, root, "a.mp3", "audio", PENDING_TRANSCRIPT)
    worker = _worker(cfg, index)

    results = [
        worker._drain_transcripts(
            dict([_in_flight(index, fid, _future(error=RuntimeError("decode error")))]),
            wait=False,
        )
        for _ in range(3)
    ]

    assert [r[0] for r in results] == [0, 0, 1]
    assert _row(index, fid)["status"] == "failed"
    tier2 = index.db.execute("SELECT tier2_status FROM files WHERE id=?", (fid,)).fetchone()
    assert tier2[0] == "failed"


def test_silence_still_finishes_without_a_stored_row(tmp_env, monkeypatch):
    cfg, index, root = tmp_env
    fid, _ = _add(index, root, "quiet.mp3", "audio")
    monkeypatch.setattr(
        audio_ex,
        "transcribe",
        lambda *a, **k: {"language": "en", "duration": 3.0, "segments": [], "text": ""},
    )

    result = _worker(cfg, index).run()

    assert result == {"done": 1, "failed": 0, "stopped": None}
    assert _row(index, fid)["status"] == "done"
    assert index.get_content(fid, "whisper") == []


def test_missing_faster_whisper_raises_a_run_stopping_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(audio_ex.TranscriberUnavailable, match="faster-whisper"):
        audio_ex.transcribe(Path("/x/a.mp3"), "model-never-cached-here")


def test_a_whisper_model_that_cannot_load_stops_the_run(monkeypatch):
    class Broken:
        def __init__(self, *a, **k):
            raise OSError("corrupt weights")

    monkeypatch.setitem(sys.modules, "faster_whisper", MagicMock(WhisperModel=Broken))
    with pytest.raises(audio_ex.TranscriberUnavailable, match="could not load whisper model"):
        audio_ex.transcribe(Path("/x/a.mp3"), "another-uncached-model", device="cpu")


def test_run_refuses_to_start_when_audio_is_queued_and_whisper_is_missing(tmp_env, monkeypatch):
    cfg, index, root = tmp_env
    fid, _ = _add(index, root, "a.mp3", "audio")
    image_fid, _ = _add(index, root, "b.jpg", "image")
    monkeypatch.setattr(queue_mod.importlib.util, "find_spec", lambda name: None)
    worker = _worker(cfg, index)

    result = worker.run()

    assert result["done"] == 0 and result["failed"] == 0
    assert "faster-whisper" in result["stopped"] and "1 audio/video" in result["stopped"]
    worker.client.generate.assert_not_called()
    for f in (fid, image_fid):
        row = _row(index, f)
        assert (row["status"], row["retries"]) == (PENDING_DEEP, 0)


def test_missing_whisper_does_not_block_a_queue_without_audio(tmp_env, monkeypatch):
    cfg, index, root = tmp_env
    _add(index, root, "b.jpg", "image")
    monkeypatch.setattr(queue_mod.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(
        queue_mod.image_ex,
        "analyze_image",
        lambda *a, **k: (
            {"description": "x", "ocr_text": "", "type": "photo", "objects": []},
            "raw",
            False,
        ),
    )
    assert _worker(cfg, index).run()["stopped"] is None


def test_whisper_vanishing_mid_run_stops_without_touching_the_item(tmp_env, monkeypatch):
    cfg, index, root = tmp_env
    fid, _ = _add(index, root, "a.mp3", "audio")

    def gone(*a, **k):
        raise audio_ex.TranscriberUnavailable("whisper went away")

    monkeypatch.setattr(audio_ex, "transcribe", gone)

    result = _worker(cfg, index).run()

    assert result["stopped"] == "whisper went away"
    row = _row(index, fid)
    assert (row["status"], row["retries"]) == (PENDING_TRANSCRIPT, 0)
    assert index.get_content(fid, "whisper") == []


def test_stopping_stores_every_finished_transcript_and_reports_the_first_reason(tmp_env):
    cfg, index, root = tmp_env
    broken, _ = _add(index, root, "a.mp3", "audio", PENDING_TRANSCRIPT, mtime=1.0)
    fine, _ = _add(index, root, "b.mp3", "audio", PENDING_TRANSCRIPT, mtime=2.0)
    also_broken, _ = _add(index, root, "c.mp3", "audio", PENDING_TRANSCRIPT, mtime=3.0)
    worker = _worker(cfg, index)
    in_flight = dict(
        [
            _in_flight(index, broken, _future(error=audio_ex.TranscriberUnavailable("first"))),
            _in_flight(index, fine, _future(TRANSCRIPT)),
            _in_flight(
                index, also_broken, _future(error=audio_ex.TranscriberUnavailable("second"))
            ),
        ]
    )

    failed, stop = worker._drain_transcripts(in_flight, wait=False)

    assert (failed, stop.reason) == (0, "first")
    assert in_flight == {}
    assert index.get_content(fine, "whisper")
    assert _row(index, fine)["status"] == PENDING_SUMMARY
    for f in (broken, also_broken):
        row = _row(index, f)
        assert (row["status"], row["retries"]) == (PENDING_TRANSCRIPT, 0)


def test_missing_ffmpeg_is_not_mistaken_for_a_video_without_audio(tmp_path, monkeypatch):
    def no_ffmpeg(*a, **k):
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr(video_ex.subprocess, "run", no_ffmpeg)
    with pytest.raises(audio_ex.TranscriberUnavailable, match="ffmpeg"):
        video_ex.extract_audio_track(tmp_path / "v.mp4", tmp_path / "out.wav")


def test_an_ffmpeg_error_still_means_no_audio_track(tmp_path, monkeypatch):
    def failing(*a, **k):
        raise subprocess.CalledProcessError(1, "ffmpeg")

    monkeypatch.setattr(video_ex.subprocess, "run", failing)
    assert video_ex.extract_audio_track(tmp_path / "v.mp4", tmp_path / "out.wav") is None


@pytest.fixture
def inline_video(tmp_env, monkeypatch):
    cfg, index, root = tmp_env
    cfg.deep.defer_video_summaries = False
    fid, path = _add(index, root, "clip.mp4", "video")
    monkeypatch.setattr(video_ex, "detect_scenes", lambda p, i: [(0.0, 5.0)])
    monkeypatch.setattr(
        video_ex, "extract_frame", lambda p, ts, out: (out.write_bytes(b"x"), out)[1]
    )
    monkeypatch.setattr(video_ex, "frame_dhash", lambda p: None)
    monkeypatch.setattr(
        video_ex, "extract_audio_track", lambda p, out: (out.write_bytes(b"x" * 100), out)[1]
    )
    worker = _worker(cfg, index)
    worker.client.generate.return_value = "a caption"
    return cfg, index, fid, path, worker


def test_inline_whisper_failure_keeps_captions_and_defers_the_transcript(inline_video, monkeypatch):
    _cfg, index, fid, path, worker = inline_video

    def boom(*a, **k):
        raise RuntimeError("whisper exploded")

    monkeypatch.setattr(audio_ex, "transcribe", boom)

    outcome = worker._process(index.next_pending(tier=2), path, None)

    assert outcome == "defer_transcript"
    assert index.get_content(fid, "video_scenes")
    assert index.get_content(fid, "video_transcript") == []
    assert index.get_content(fid, "video_summary") == []


def test_inline_missing_ffmpeg_audio_demux_defers_the_transcript(inline_video, monkeypatch):
    _cfg, index, fid, path, worker = inline_video

    def no_ffmpeg(p, out):
        raise audio_ex.TranscriberUnavailable("ffmpeg could not be run")

    monkeypatch.setattr(video_ex, "extract_audio_track", no_ffmpeg)

    outcome = worker._process(index.next_pending(tier=2), path, None)

    assert outcome == "defer_transcript"
    assert index.get_content(fid, "video_scenes")


def test_inline_transcription_that_works_still_summarizes(inline_video, monkeypatch):
    _cfg, index, fid, path, worker = inline_video
    monkeypatch.setattr(audio_ex, "transcribe", lambda *a, **k: TRANSCRIPT)

    outcome = worker._process(index.next_pending(tier=2), path, None)

    assert outcome is None
    assert index.get_content(fid, "video_transcript")
    assert index.get_content(fid, "video_summary")


def test_run_refuses_to_start_when_audio_is_queued_and_ffmpeg_is_missing(tmp_env, monkeypatch):
    cfg, index, root = tmp_env
    fid, _ = _add(index, root, "a.mp3", "audio")
    vid, _ = _add(index, root, "v.mp4", "video")
    image_fid, _ = _add(index, root, "b.jpg", "image")
    monkeypatch.setattr(queue_mod.shutil, "which", lambda name: None)
    worker = _worker(cfg, index)

    result = worker.run()

    assert result["done"] == 0 and result["failed"] == 0
    assert "ffmpeg" in result["stopped"] and "2 audio/video" in result["stopped"]
    worker.client.generate.assert_not_called()
    for f in (fid, vid, image_fid):
        row = _row(index, f)
        assert (row["status"], row["retries"]) == (PENDING_DEEP, 0)


def test_missing_ffmpeg_does_not_block_a_queue_without_audio(tmp_env, monkeypatch):
    cfg, index, root = tmp_env
    _add(index, root, "b.jpg", "image")
    monkeypatch.setattr(queue_mod.shutil, "which", lambda name: None)
    monkeypatch.setattr(
        queue_mod.image_ex,
        "analyze_image",
        lambda *a, **k: (
            {"description": "x", "ocr_text": "", "type": "photo", "objects": []},
            "raw",
            False,
        ),
    )
    assert _worker(cfg, index).run() == {"done": 1, "failed": 0, "stopped": None}
