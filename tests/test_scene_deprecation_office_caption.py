import warnings

import pytest

from file_index.extractors import video as video_ex
from file_index.web import CAPTION_STAGES, Store


def test_detect_scenes_uses_scenedetect_result_without_deprecation(tmp_path, monkeypatch):
    scenedetect = pytest.importorskip("scenedetect")
    from scenedetect import FrameTimecode

    scenes = [
        (FrameTimecode(0, fps=25.0), FrameTimecode(125, fps=25.0)),
        (FrameTimecode(125, fps=25.0), FrameTimecode(300, fps=25.0)),
    ]
    monkeypatch.setattr(scenedetect, "detect", lambda *a, **k: scenes)
    monkeypatch.setattr(
        video_ex,
        "probe_duration",
        lambda p: pytest.fail("fixed-interval fallback must not run"),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        result = video_ex.detect_scenes(tmp_path / "clip.mp4")
    assert result == [(0.0, 5.0), (5.0, 12.0)]


def test_office_caption_shown_and_not_counted_as_real_caption(tmp_env):
    cfg, index, root = tmp_env
    fid = index.upsert_file(
        str(root / "report.docx"), "h1", 5, 100.0, "application/msword", "office"
    )
    index.store_content(fid, "office", "office-1.0", "quarterly budget notes")
    fid_img = index.upsert_file(str(root / "a.png"), "h2", 5, 50.0, "image/png", "image")
    index.store_content(fid_img, "vlm_image", "image-1.2", "a red door")
    index.commit()

    store = Store(cfg.db_path)
    files = {f["id"]: f for f in store.list_files()["files"]}
    assert files[fid]["caption"] == "quarterly budget notes"
    assert files[fid]["caption_stage"] == "office"
    assert store.summary()["captioned"] == 1
    assert {f["id"] for f in store.list_files(captioned_only=True)["files"]} == {fid_img}


def test_real_caption_stages_stay_first_four_and_office_outranks_text():
    assert CAPTION_STAGES[:4] == ("vlm_image", "video_summary", "audio_summary", "pdf_scan_vlm")
    assert CAPTION_STAGES.index("office") < CAPTION_STAGES.index("text")
