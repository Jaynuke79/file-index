"""Tests for the browse web UI: Store queries and the HTTP endpoints."""

import json
import shutil
import subprocess
import threading
import time
import urllib.request

import pytest

from file_index.web import Store, _fts_escape, make_server

pytestmark_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg not installed"
)


@pytest.fixture
def populated(tmp_env):
    """Index with one captioned image, one video, one text file, one deleted."""
    cfg, index, root = tmp_env

    from PIL import Image

    img_path = root / "cat.png"
    Image.new("RGB", (64, 48), (200, 120, 40)).save(img_path)

    fid_img = index.upsert_file(
        str(img_path), "h1", img_path.stat().st_size, 100.0, "image/png", "image"
    )
    index.store_content(
        fid_img,
        "vlm_image",
        "image-1.2",
        "A ginger cat sleeping on a windowsill",
        meta={
            "description": "A ginger cat sleeping on a windowsill in the sun",
            "ocr_text": "",
            "type": "photo",
            "objects": ["cat", "windowsill"],
            "people_count": 0,
            "inferred_context": "pet photo",
        },
    )
    index.set_tier_status(fid_img, 2, "done")

    fid_vid = index.upsert_file(str(root / "clip.mp4"), "h2", 10, 200.0, "video/mp4", "video")
    index.store_content(fid_vid, "video_summary", "video-1.0", "A short match of Smite")

    fid_txt = index.upsert_file(str(root / "notes.txt"), "h3", 5, 300.0, "text/plain", "text")
    index.store_content(fid_txt, "text", "text-1.0", "meeting notes about taxes")

    fid_gone = index.upsert_file(str(root / "gone.png"), "h4", 5, 400.0, "image/png", "image")
    # captioned BEFORE deletion: must not count toward summary()["captioned"]
    index.store_content(fid_gone, "vlm_image", "image-1.2", "an old screenshot")
    index.mark_deleted(fid_gone)

    index.commit()
    return cfg, {"img": fid_img, "vid": fid_vid, "txt": fid_txt, "gone": fid_gone}


def test_fts_escape_neutralizes_syntax():
    assert _fts_escape('cat AND "dog" OR (x)') == '"cat" "AND" """dog""" "OR" "(x)"'


def test_summary(populated):
    cfg, _ = populated
    s = Store(cfg.db_path).summary()
    assert s["kinds"] == {"image": 1, "video": 1, "text": 1}
    assert s["total"] == 3
    assert s["captioned"] == 2  # vlm_image + video_summary; plain text is not a caption stage


def test_list_files_captions_and_order(populated):
    cfg, ids = populated
    r = Store(cfg.db_path).list_files()
    assert r["total"] == 3
    by_id = {f["id"]: f for f in r["files"]}
    assert ids["gone"] not in by_id
    # vlm meta description is preferred over the flattened body
    assert by_id[ids["img"]]["caption"].startswith(
        "A ginger cat sleeping on a windowsill in the sun"
    )
    assert by_id[ids["img"]]["vlm_type"] == "photo"
    assert by_id[ids["vid"]]["caption_stage"] == "video_summary"
    # newest mtime first
    assert [f["id"] for f in r["files"]] == [ids["txt"], ids["vid"], ids["img"]]


def test_list_files_filters(populated):
    cfg, ids = populated
    store = Store(cfg.db_path)
    r = store.list_files(kind="image")
    assert [f["id"] for f in r["files"]] == [ids["img"]]
    r = store.list_files(captioned_only=True)
    assert {f["id"] for f in r["files"]} == {ids["img"], ids["vid"]}
    r = store.list_files(limit=1)
    assert r["total"] == 3 and len(r["files"]) == 1


def test_search(populated):
    cfg, ids = populated
    store = Store(cfg.db_path)
    r = store.list_files(q="ginger cat")
    assert [f["id"] for f in r["files"]] == [ids["img"]]
    r = store.list_files(q="smite", kind="text")
    assert r["total"] == 0
    # hostile FTS syntax must not raise
    assert store.list_files(q='"unbalanced AND NEAR(')["total"] == 0


def test_file_detail(populated):
    cfg, ids = populated
    store = Store(cfg.db_path)
    d = store.file_detail(ids["img"])
    stages = {c["stage"]: c for c in d["content"]}
    assert stages["vlm_image"]["meta"]["objects"] == ["cat", "windowsill"]
    assert store.file_detail(999999) is None
    assert store.file_detail(ids["gone"]) is None


@pytest.fixture
def server(populated):
    cfg, ids = populated
    srv = make_server(cfg, host="127.0.0.1", port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", ids
    srv.shutdown()
    srv.server_close()


def _get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        resp = urllib.request.urlopen(req)
        return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def test_http_index_and_api(server):
    base, ids = server
    status, _headers, body = _get(base + "/")
    assert status == 200 and b"<title>file-index</title>" in body

    status, _, body = _get(base + "/api/files?kind=image")
    assert status == 200
    data = json.loads(body)
    assert data["total"] == 1 and data["files"][0]["id"] == ids["img"]

    status, _, _ = _get(base + "/api/file/999999")
    assert status == 404


def test_http_thumb(server):
    base, ids = server
    status, headers, body = _get(f"{base}/thumb/{ids['img']}")
    assert status == 200
    assert headers["Content-Type"] == "image/jpeg"
    assert body[:2] == b"\xff\xd8"  # JPEG magic
    # missing on disk (clip.mp4 was never created)
    status, _, _ = _get(f"{base}/thumb/{ids['vid']}")
    assert status == 404


def test_http_media_and_ranges(server):
    base, ids = server
    status, headers, body = _get(f"{base}/media/{ids['img']}")
    assert status == 200 and headers["Content-Type"] == "image/png"
    full = body

    status, headers, body = _get(f"{base}/media/{ids['img']}", {"Range": "bytes=0-3"})
    assert status == 206
    assert body == full[:4]
    assert headers["Content-Range"] == f"bytes 0-3/{len(full)}"

    status, _, body = _get(f"{base}/media/{ids['img']}", {"Range": f"bytes={len(full) - 2}-"})
    assert status == 206 and body == full[-2:]

    status, _, _ = _get(f"{base}/media/{ids['img']}", {"Range": f"bytes={len(full) + 10}-"})
    assert status == 416

    # malformed range (start > end) is ignored: full 200 response
    status, headers, body = _get(f"{base}/media/{ids['img']}", {"Range": "bytes=500-100"})
    assert status == 200
    assert body == full
    assert int(headers["Content-Length"]) == len(full)

    # deleted files are never served
    status, _, _ = _get(f"{base}/media/{ids['gone']}")
    assert status == 404


@pytest.fixture
def previews(tmp_env):
    """Index with a real HEIC photo and a real .mov clip on disk — the two
    formats browsers can't render/play natively, needing server-side preview
    transcoding (see PREVIEW_IMAGE_EXTS / PREVIEW_VIDEO_EXTS in web.py)."""
    cfg, index, root = tmp_env

    import pillow_heif
    from PIL import Image

    pillow_heif.register_heif_opener()
    heic_path = root / "photo.heic"
    Image.new("RGB", (64, 48), (40, 160, 90)).save(heic_path, format="HEIF", quality=80)
    fid_heic = index.upsert_file(
        str(heic_path), "h1", heic_path.stat().st_size, 100.0, "image/heic", "image"
    )

    fid_mov = None
    if shutil.which("ffmpeg"):
        mov_path = root / "clip.mov"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=64x48:rate=10:duration=1",
                "-pix_fmt",
                "yuv420p",
                str(mov_path),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
        fid_mov = index.upsert_file(
            str(mov_path), "h2", mov_path.stat().st_size, 200.0, "video/quicktime", "video"
        )

    index.commit()
    srv = make_server(cfg, host="127.0.0.1", port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", {"heic": fid_heic, "mov": fid_mov}, cfg
    srv.shutdown()
    srv.server_close()


def test_http_media_transcodes_heic_to_jpeg(previews):
    base, ids, cfg = previews
    status, headers, body = _get(f"{base}/media/{ids['heic']}")
    assert status == 200
    assert headers["Content-Type"] == "image/jpeg"
    assert body[:2] == b"\xff\xd8"  # JPEG magic
    # cached under previews/, keyed like thumbs/
    assert list((cfg.data_dir / "previews").glob("*.jpg"))


@pytestmark_ffmpeg
def test_http_media_transcodes_mov_to_mp4(previews):
    base, ids, cfg = previews
    status, headers, body = _get(f"{base}/media/{ids['mov']}")
    assert status == 200
    assert headers["Content-Type"] == "video/mp4"
    assert body[4:8] in (b"ftyp",)  # MP4 container signature
    cached = list((cfg.data_dir / "previews").glob("*.mp4"))
    assert cached
    # Range requests work against the cached mp4, same as any other media
    status, headers, _ = _get(f"{base}/media/{ids['mov']}", {"Range": "bytes=0-9"})
    assert status == 206
    assert headers["Content-Range"] == f"bytes 0-9/{cached[0].stat().st_size}"


@pytestmark_ffmpeg
def test_preview_status_polls_pending_then_ready(previews):
    """api/preview kicks off a background transcode and reports progress; a
    media request after "ready" is served straight from the cache."""
    base, ids, cfg = previews
    status, _, body = _get(f"{base}/api/preview/{ids['mov']}")
    assert status == 200
    first = json.loads(body)["status"]
    assert first in ("pending", "ready")  # tiny clip may finish very fast

    deadline = time.monotonic() + 60
    st = first
    while st == "pending" and time.monotonic() < deadline:
        time.sleep(0.2)
        _, _, body = _get(f"{base}/api/preview/{ids['mov']}")
        st = json.loads(body)["status"]
    assert st == "ready"
    assert list((cfg.data_dir / "previews").glob("*.mp4"))

    status, headers, _ = _get(f"{base}/media/{ids['mov']}")
    assert status == 200 and headers["Content-Type"] == "video/mp4"


def test_preview_status_unknown_id_404(previews):
    base, _ids, _cfg = previews
    status, _, _ = _get(f"{base}/api/preview/999999")
    assert status == 404


def test_preview_path_native_formats_need_no_preview(tmp_path):
    from file_index.web import preview_path

    native = tmp_path / "a.mp4"
    native.write_bytes(b"x")
    assert preview_path(tmp_path, 1, native) is None
    mov = tmp_path / "b.mov"
    mov.write_bytes(b"x")
    assert preview_path(tmp_path, 2, mov) == tmp_path / f"2-{int(mov.stat().st_mtime)}.mp4"


def test_preview_manager_builds_once_across_threads(tmp_path, monkeypatch):
    """Concurrent ensure() calls for one key run a single build; the rest wait
    for it and return the same cached result."""
    from file_index import web

    calls = []

    def fake_make_preview(src, out):
        calls.append(src)
        time.sleep(0.2)
        out.write_bytes(b"x")
        return out

    monkeypatch.setattr(web, "_make_preview", fake_make_preview)
    mgr = web.PreviewManager()
    src, out = tmp_path / "a.mov", tmp_path / "1-100.mp4"
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(mgr.ensure(src, out))) for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1
    assert results == [out] * 4


def test_preview_manager_remembers_failure(tmp_path, monkeypatch):
    from file_index import web

    monkeypatch.setattr(web, "_make_preview", lambda src, out: None)
    mgr = web.PreviewManager()
    src, out = tmp_path / "a.mov", tmp_path / "1-100.mp4"
    assert mgr.ensure(src, out) is None
    assert mgr.status_and_kick(src, out) == "failed"  # no retry loop


@pytestmark_ffmpeg
def test_prewarm_builds_previews_without_requests(tmp_env):
    """A server started with prewarm=True transcodes .mov previews in the
    background before anyone opens the file."""
    cfg, index, root = tmp_env

    mov_path = root / "clip.mov"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x48:rate=10:duration=1",
            "-pix_fmt",
            "yuv420p",
            str(mov_path),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    index.upsert_file(
        str(mov_path), "h1", mov_path.stat().st_size, 100.0, "video/quicktime", "video"
    )
    index.commit()

    srv = make_server(cfg, host="127.0.0.1", port=0, prewarm=True)
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if list((cfg.data_dir / "previews").glob("*.mp4")):
                break
            time.sleep(0.2)
        assert list((cfg.data_dir / "previews").glob("*.mp4"))
        # progress is reported for the control panel
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            st = srv.RequestHandlerClass.prewarm_state.snapshot()
            if not st["active"]:
                break
            time.sleep(0.1)
        assert st["total"] == 1 and st["done"] == 1 and st["built"] == 1
    finally:
        srv.prewarm_stop.set()
        srv.server_close()


def test_prune_previews_removes_only_stale_entries(tmp_path):
    from file_index.web import prune_previews

    preview_dir = tmp_path / "previews"
    preview_dir.mkdir()
    (preview_dir / "1-100.jpg").write_bytes(b"x")
    (preview_dir / "2-200.mp4").write_bytes(b"x")
    (preview_dir / "3-300.jpg").write_bytes(b"x")

    removed = prune_previews(preview_dir, live_keys={"1-100", "3-300"})
    assert removed == 1
    remaining = {p.name for p in preview_dir.iterdir()}
    assert remaining == {"1-100.jpg", "3-300.jpg"}


def test_browse_without_index_errors_and_creates_no_db(tmp_path, monkeypatch):
    """`browse` on a fresh machine must say "run scan first", not create an
    empty db (constructing Index would create the file and defeat the check)."""
    from typer.testing import CliRunner

    from file_index import cli
    from file_index.config import Config

    cfg = Config()
    cfg.roots = [tmp_path]
    cfg.data_dir = tmp_path / "state"
    cfg.data_dir.mkdir()
    monkeypatch.setattr(cli, "load_config", lambda: cfg)

    result = CliRunner().invoke(cli.app, ["browse", "--no-open"])
    assert result.exit_code == 1
    assert "scan" in result.output
    assert not cfg.db_path.exists()


def test_host_header_validation_blocks_rebinding(server):
    """A request whose Host header names a foreign domain (DNS rebinding)
    must be rejected even though it reaches the loopback socket."""
    import http.client

    base, _ids = server
    port = int(base.rsplit(":", 1)[1])

    def get_with_host(host_header):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("GET", "/api/summary", skip_host=True)
        conn.putheader("Host", host_header)
        conn.endheaders()
        resp = conn.getresponse()
        status, body = resp.status, resp.read()
        conn.close()
        return status, body

    status, body = get_with_host("evil.example.com")
    assert status == 403
    assert b"api" not in body or b"kinds" not in body  # no data leaked

    status, _ = get_with_host(f"attacker.net:{port}")
    assert status == 403

    # legitimate spellings still work
    assert get_with_host(f"127.0.0.1:{port}")[0] == 200
    assert get_with_host(f"localhost:{port}")[0] == 200


def test_non_loopback_bind_skips_host_filtering(populated):
    """Binding beyond loopback is an explicit exposure choice; Host filtering
    can't enumerate the machine's names, so it is disabled (with a CLI warning)."""
    import http.client

    cfg, _ids = populated
    srv = make_server(cfg, host="0.0.0.0", port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = srv.server_address[1]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("GET", "/api/summary", skip_host=True)
        conn.putheader("Host", "some-lan-name.local")
        conn.endheaders()
        assert conn.getresponse().status == 200
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_browse_warns_on_non_loopback_host(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from file_index import cli, web
    from file_index.config import Config
    from file_index.index import Index

    cfg = Config()
    cfg.roots = [tmp_path]
    cfg.data_dir = tmp_path / "state"
    cfg.data_dir.mkdir()
    Index(cfg.db_path).close()  # index exists so browse proceeds
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    served = {}
    monkeypatch.setattr(web, "serve", lambda *a, **k: served.setdefault("called", True))

    result = CliRunner().invoke(cli.app, ["browse", "--host", "0.0.0.0", "--no-open"])
    assert result.exit_code == 0
    assert "WARNING" in result.output and "unauthenticated" in result.output
    assert served.get("called")

    result = CliRunner().invoke(cli.app, ["browse", "--no-open"])  # loopback: quiet
    assert "WARNING" not in result.output
