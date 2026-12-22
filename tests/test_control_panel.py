"""The control panel: settings edits, job control, and the guards around them.

The browse server was read-only by design. These tests pin the guards that make
writes acceptable — loopback-only, CSRF-gated, whitelist-validated — as much as
they pin the features.
"""

import json
import threading
import urllib.error
import urllib.request

import pytest

from file_index import control
from file_index.config import Config, load_config
from file_index.control import SettingsError
from file_index.jobs import JobError, JobRunner
from file_index.web import make_server

# ---------- settings layer ----------


@pytest.fixture
def cfg(tmp_path):
    c = Config()
    root = tmp_path / "root"
    root.mkdir()
    c.roots = [root]
    c.data_dir = tmp_path / "state"
    c.data_dir.mkdir()
    c.config_path = tmp_path / "config.yaml"
    c.save()
    return c


def test_add_and_remove_root_persists_to_config(cfg, tmp_path):
    extra = tmp_path / "photos"
    extra.mkdir()

    added = control.add_root(cfg, str(extra))

    assert added == str(extra.resolve())
    assert load_config(cfg.config_path).roots == [p for p in (cfg.roots[0], extra.resolve())]
    control.remove_root(cfg, str(extra))
    assert load_config(cfg.config_path).roots == [cfg.roots[0]]


def test_add_root_rejects_bad_input(cfg, tmp_path):
    with pytest.raises(SettingsError, match="not a directory"):
        control.add_root(cfg, str(tmp_path / "nope"))
    f = tmp_path / "file.txt"
    f.write_text("x")
    with pytest.raises(SettingsError, match="not a directory"):
        control.add_root(cfg, str(f))
    with pytest.raises(SettingsError, match="already indexed"):
        control.add_root(cfg, str(cfg.roots[0]))


def test_add_root_rejects_overlap_with_existing(cfg, tmp_path):
    """A parent or child of an existing root would double-index its files."""
    child = cfg.roots[0] / "sub"
    child.mkdir()
    with pytest.raises(SettingsError, match="already covered"):
        control.add_root(cfg, str(child))
    with pytest.raises(SettingsError, match="already contains"):
        control.add_root(cfg, str(tmp_path))


def test_cannot_remove_the_last_root(cfg):
    with pytest.raises(SettingsError, match="at least one root"):
        control.remove_root(cfg, str(cfg.roots[0]))


def test_exclude_add_and_remove(cfg):
    n = len(cfg.excludes)
    control.add_exclude(cfg, "**/scratch/**")
    assert "**/scratch/**" in load_config(cfg.config_path).excludes
    with pytest.raises(SettingsError, match="already excluded"):
        control.add_exclude(cfg, "**/scratch/**")
    control.remove_exclude(cfg, "**/scratch/**")
    assert len(load_config(cfg.config_path).excludes) == n
    with pytest.raises(SettingsError, match="not in the exclude list"):
        control.remove_exclude(cfg, "**/never/**")


def test_update_section_validates_and_persists(cfg):
    changed = control.update_section(
        cfg, "deep", {"video_frames_per_scene": "1", "video_dedup_distance": 9}
    )
    assert changed == {"video_frames_per_scene": 1, "video_dedup_distance": 9}
    reloaded = load_config(cfg.config_path)
    assert reloaded.deep.video_frames_per_scene == 1
    assert reloaded.deep.video_dedup_distance == 9
    # a no-op patch writes nothing
    assert control.update_section(cfg, "deep", {"video_dedup_distance": 9}) == {}


def test_update_section_rejects_unknown_and_bad_values(cfg):
    with pytest.raises(SettingsError, match="not editable"):
        control.update_section(cfg, "deep", {"roots": "/etc"})
    with pytest.raises(SettingsError, match="unknown settings section"):
        control.update_section(cfg, "secrets", {"x": 1})
    with pytest.raises(SettingsError, match="deep.video_max_scenes must be an integer >= 0"):
        control.update_section(cfg, "deep", {"video_max_scenes": "lots"})
    with pytest.raises(SettingsError, match="deep.prefetch_files must be an integer between 0"):
        control.update_section(cfg, "deep", {"prefetch_files": -1})


def test_directory_listing_returns_dirs_only(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "file.txt").write_text("x")

    d = control.list_directory(str(tmp_path))

    assert d["dirs"] == ["a", "b"]  # no files, no dotdirs
    assert d["path"] == str(tmp_path.resolve())
    assert d["parent"] == str(tmp_path.parent)
    with pytest.raises(SettingsError):
        control.list_directory(str(tmp_path / "file.txt"))


# ---------- job runner ----------


def test_job_runs_and_captures_output():
    runner = JobRunner()
    # exercise the real machinery with a harmless command
    from file_index import jobs as jobs_mod

    jobs_mod.RUNNABLE["_test"] = ["--help"]
    try:
        job = runner.start("_test")
        for _ in range(200):
            if not job.running:
                break
            threading.Event().wait(0.05)
        assert not job.running
        assert job.returncode == 0
        assert any("Usage" in line or "usage" in line for line in job.output)
    finally:
        jobs_mod.RUNNABLE.pop("_test", None)


def test_unknown_job_is_refused():
    with pytest.raises(JobError, match="unknown job"):
        JobRunner().start("rm -rf /")


def test_only_one_job_at_a_time():
    from file_index import jobs as jobs_mod

    runner = JobRunner()
    jobs_mod.RUNNABLE["_sleep"] = ["--help"]
    try:
        job = runner.start("_sleep")
        if job.running:  # racy by nature; only assert when still up
            with pytest.raises(JobError, match="already running"):
                runner.start("_sleep")
        runner.stop(job.id, force=True)
    finally:
        jobs_mod.RUNNABLE.pop("_sleep", None)


def test_stop_unknown_job():
    with pytest.raises(JobError, match="no job"):
        JobRunner().stop(999)


# ---------- HTTP surface ----------


@pytest.fixture
def server(tmp_env):
    cfg, index, _root = tmp_env
    cfg.save()
    index.commit()
    srv = make_server(cfg, host="127.0.0.1", port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    handler = srv.RequestHandlerClass
    yield base, handler, cfg
    srv.shutdown()
    srv.server_close()


def _req(url, method="GET", body=None, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_post_without_csrf_is_refused(server, tmp_path):
    base, _handler, cfg = server
    cfg.save()
    newdir = tmp_path / "new"
    newdir.mkdir()

    status, body = _req(
        f"{base}/api/roots", "POST", {"path": str(newdir)}, {"Content-Type": "application/json"}
    )

    assert status == 403
    assert "CSRF" in body["error"]
    assert load_config(cfg.config_path).roots == cfg.roots  # unchanged


def test_prewarm_status_and_stop(server):
    base, handler, _cfg = server

    status, body = _req(f"{base}/api/prewarm")
    assert status == 200
    assert body == {
        "active": False,
        "stopping": False,
        "total": 0,
        "done": 0,
        "built": 0,
        "current": "",
    }

    # stop is a write: CSRF-gated like every other POST
    status, body = _req(
        f"{base}/api/prewarm/stop", "POST", {}, {"Content-Type": "application/json"}
    )
    assert status == 403

    status, body = _req(
        f"{base}/api/prewarm/stop",
        "POST",
        {},
        {"Content-Type": "application/json", "X-CSRF-Token": handler.csrf_token},
    )
    assert status == 200
    assert handler.prewarm_stop.is_set()  # pre-warm thread will exit at next check


def test_post_with_csrf_succeeds(server, tmp_path):
    base, handler, cfg = server
    newdir = tmp_path / "extra"
    newdir.mkdir()

    status, body = _req(
        f"{base}/api/roots",
        "POST",
        {"path": str(newdir)},
        {"Content-Type": "application/json", "X-CSRF-Token": handler.csrf_token},
    )

    assert status == 200, body
    assert str(newdir.resolve()) in [str(r) for r in load_config(cfg.config_path).roots]


def test_page_embeds_the_token(server):
    base, handler, _cfg = server
    with urllib.request.urlopen(base + "/") as r:
        page = r.read().decode()
    assert handler.csrf_token in page
    assert "__CSRF_TOKEN__" not in page  # placeholder substituted
    assert "WRITABLE" not in page
    assert "Read-only" not in page


def test_settings_and_status_endpoints(server):
    base, _handler, cfg = server
    status, s = _req(base + "/api/settings")
    assert status == 200
    assert "writable" not in s
    assert s["roots"] == [str(r) for r in cfg.roots]
    assert "video_dedup_distance" in s["editable"]["deep"]

    status, st = _req(base + "/api/status")
    assert status == 200
    assert "queue" in st and "kinds" in st and "failures" in st


def test_fs_endpoint_lists_directories(server, tmp_path):
    base, _handler, _cfg = server
    (tmp_path / "pickme").mkdir()
    status, d = _req(base + "/api/fs?path=" + str(tmp_path))
    assert status == 200
    assert "pickme" in d["dirs"]


def test_settings_errors_are_reported_as_400(server):
    base, handler, _cfg = server
    status, body = _req(
        f"{base}/api/roots",
        "POST",
        {"path": "/does/not/exist"},
        {"Content-Type": "application/json", "X-CSRF-Token": handler.csrf_token},
    )
    assert status == 400
    assert "not a directory" in body["error"]


def test_unknown_post_route_is_404(server):
    base, handler, _cfg = server
    status, _ = _req(
        f"{base}/api/nope",
        "POST",
        {},
        {"Content-Type": "application/json", "X-CSRF-Token": handler.csrf_token},
    )
    assert status == 404


# ---------- one request per connection for writes ----------


def _post_variants(port, token):
    smuggled = b"GET /api/settings HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n\r\n" % port
    host = b"Host: 127.0.0.1:%d\r\n" % port
    tok = b"X-CSRF-Token: " + token.encode() + b"\r\n"
    ctype = b"Content-Type: application/json\r\n"
    length = b"Content-Length: %d\r\n" % len(smuggled)
    chunk_framed = b"%x\r\n" % len(smuggled) + smuggled + b"\r\n0\r\n\r\n"
    return {
        "no-token": host + ctype + length + b"\r\n" + smuggled,
        "foreign-host": b"Host: evil.example\r\n" + tok + ctype + length + b"\r\n" + smuggled,
        "too-large": host + tok + ctype + b"Content-Length: 1048577\r\n\r\n" + smuggled,
        "negative-length": host + tok + ctype + b"Content-Length: -5\r\n\r\n" + smuggled,
        "non-numeric-length": host + tok + ctype + b"Content-Length: abc\r\n\r\n" + smuggled,
        "chunked-framed": host + tok + ctype + b"Transfer-Encoding: chunked\r\n\r\n" + chunk_framed,
        "chunked-raw": host + tok + ctype + b"Transfer-Encoding: chunked\r\n\r\n" + smuggled,
    }


@pytest.mark.parametrize(
    "variant",
    [
        "no-token",
        "foreign-host",
        "too-large",
        "negative-length",
        "non-numeric-length",
        "chunked-framed",
        "chunked-raw",
    ],
)
def test_rejected_post_closes_connection(server, variant):
    from rawhttp import assert_closed_after, connect, read_response

    base, handler, _cfg = server
    port = int(base.rsplit(":", 1)[1])
    head_and_body = _post_variants(port, handler.csrf_token)[variant]
    with connect(port) as sock:
        sock.sendall(b"POST /api/roots HTTP/1.1\r\n" + head_and_body)
        status, headers, _body, leftover = read_response(sock)
        assert status in (400, 403)
        assert headers.get("connection") == ["close"]
        assert_closed_after(sock, leftover)


def test_successful_post_closes_connection(server):
    from rawhttp import assert_closed_after, connect, read_response

    base, handler, _cfg = server
    port = int(base.rsplit(":", 1)[1])
    request = (
        b"POST /api/prewarm/stop HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n" % port
        + b"X-CSRF-Token: "
        + handler.csrf_token.encode()
        + b"\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"
    )
    with connect(port) as sock:
        sock.sendall(request)
        status, headers, _body, leftover = read_response(sock)
        assert status == 200
        assert headers.get("connection") == ["close"]
        assert_closed_after(sock, leftover)


def test_empty_csrf_token_refuses_posts(server, tmp_path):
    base, handler, cfg = server
    cfg.save()
    handler.csrf_token = ""
    newdir = tmp_path / "sneaky"
    newdir.mkdir()

    status, body = _req(
        f"{base}/api/roots", "POST", {"path": str(newdir)}, {"Content-Type": "application/json"}
    )
    assert status == 403, body
    status, _ = _req(
        f"{base}/api/roots",
        "POST",
        {"path": str(newdir)},
        {"Content-Type": "application/json", "X-CSRF-Token": ""},
    )
    assert status == 403
    assert load_config(cfg.config_path).roots == cfg.roots


@pytest.mark.parametrize("sent", ["\xe9", "\xe9" * 43, "\x00", " "])
def test_odd_csrf_header_is_403_not_500(server, sent):
    base, _handler, _cfg = server
    status, body = _req(
        f"{base}/api/prewarm/stop",
        "POST",
        {},
        {"Content-Type": "application/json", "X-CSRF-Token": sent},
    )
    assert status == 403, body


# ---------- job requests: exactly {"name": <str>} ----------


@pytest.fixture
def echo_jobs(monkeypatch):
    """Job argv becomes a harmless `echo`, so a test that fails open spawns nothing real."""
    from file_index import jobs as jobs_mod

    monkeypatch.setattr(jobs_mod, "_cli_argv", lambda args: ["echo", *args])


def _post_job(base, handler, body):
    return _req(
        f"{base}/api/jobs",
        "POST",
        body,
        {"Content-Type": "application/json", "X-CSRF-Token": handler.csrf_token},
    )


def test_job_args_rejected(server, echo_jobs):
    base, handler, _cfg = server
    status, body = _post_job(base, handler, {"name": "scan", "args": ["--help"]})
    assert status == 400
    assert "arguments" in body["error"]
    assert handler.jobs.list() == []


@pytest.mark.parametrize(
    "body",
    [
        {"name": ["scan"]},
        {"name": {"scan": 1}},
        {"name": None},
        {"name": 1},
        {"name": "scan", "x": 1},
        {"name": "scan", "args": []},
        {"name": "scan", "args": None},
        {},
        {"name": ""},
        {"name": "scan\x00"},
        {"name": "SCAN"},
    ],
)
def test_job_body_schema(server, echo_jobs, body):
    base, handler, _cfg = server
    status, resp = _post_job(base, handler, body)
    assert status == 400, resp
    assert handler.jobs.list() == []


def test_job_name_only_starts(server, echo_jobs):
    base, handler, _cfg = server
    status, resp = _post_job(base, handler, {"name": "scan"})
    assert status == 201, resp
    assert [j["name"] for j in handler.jobs.list()] == ["scan"]


def test_failed_launch_leaves_no_phantom_job(monkeypatch):
    from file_index import jobs as jobs_mod

    calls = []

    def boom(*a, **k):
        calls.append(a)
        raise TypeError("expected str, bytes or os.PathLike object, not int")

    monkeypatch.setattr(jobs_mod.subprocess, "Popen", boom)
    runner = JobRunner()
    with pytest.raises(JobError, match="could not start scan"):
        runner.start("scan")
    assert runner.active() is None
    assert runner.list() == []
    with pytest.raises(JobError, match="could not start scan"):
        runner.start("scan")
    assert len(calls) == 2


def test_jobrunner_start_takes_no_extra(monkeypatch):
    from file_index import jobs as jobs_mod

    calls = []
    monkeypatch.setattr(jobs_mod.subprocess, "Popen", lambda *a, **k: calls.append(a))
    with pytest.raises(TypeError):
        JobRunner().start("scan", ["--force"])
    assert calls == []


@pytest.mark.parametrize("name", [["scan"], None, 1])
def test_jobrunner_start_refuses_non_string_name(name):
    with pytest.raises(JobError, match="unknown job"):
        JobRunner().start(name)


def test_concurrent_starts_launch_one_job(monkeypatch):
    """The busy check, the launch and the registration happen as one step, so
    two simultaneous requests cannot both pass the check while a slow launch
    is still in progress."""
    import time

    from file_index import jobs as jobs_mod

    launches = []

    class SlowProc:
        pid = 0
        stdout = iter(())

        def __init__(self, *a, **k):
            launches.append(a)
            time.sleep(0.3)

        def wait(self):
            time.sleep(2)
            return 0

    monkeypatch.setattr(jobs_mod.subprocess, "Popen", SlowProc)
    runner = JobRunner()
    results = []

    def go():
        try:
            results.append(runner.start("scan"))
        except JobError as e:
            results.append(e)

    threads = [threading.Thread(target=go) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert len(launches) == 1
    assert sum(isinstance(r, JobError) for r in results) == 1


# ---------- POST bodies the server cannot read are refused ----------

_LIMITS_BODY = json.dumps({"values": {"max_retries": 7}}).encode()


def _framings(body: bytes) -> dict[str, bytes]:
    n = len(body)
    digits = str(n)
    chunked = b"%x\r\n" % n + body + b"\r\n0\r\n\r\n"
    return {
        "chunked": b"Transfer-Encoding: chunked\r\n\r\n" + chunked,
        "chunked-with-length": b"Transfer-Encoding: chunked\r\nContent-Length: %d\r\n\r\n" % n
        + body,
        "zero-then-n": b"Content-Length: 0\r\nContent-Length: %d\r\n\r\n" % n + body,
        "n-twice": b"Content-Length: %d\r\nContent-Length: %d\r\n\r\n" % (n, n) + body,
        "negative": b"Content-Length: -5\r\n\r\n" + body,
        "plus-sign": b"Content-Length: +%d\r\n\r\n" % n + body,
        "underscore": f"Content-Length: {digits[0]}_{digits[1:]}\r\n\r\n".encode() + body,
        "trailing-space": b"Content-Length: %d \r\n\r\n" % n + body,
        "non-ascii-digits": "Content-Length: ３０\r\n\r\n".encode() + body,
    }


def _raw_post(port: int, token: str, path: str, rest: bytes) -> tuple[int, dict, dict]:
    from rawhttp import connect, read_response

    head = (
        b"POST " + path.encode() + b" HTTP/1.1\r\n"
        b"Host: 127.0.0.1:%d\r\n"
        % port
        + b"X-CSRF-Token: "
        + token.encode()
        + b"\r\nContent-Type: application/json\r\n"
    )
    with connect(port) as sock:
        sock.sendall(head + rest)
        status, headers, body, _leftover = read_response(sock)
    return status, headers, json.loads(body)


def test_well_framed_settings_post_applies(server):
    base, handler, cfg = server
    port = int(base.rsplit(":", 1)[1])
    rest = b"Content-Length: %d\r\n\r\n" % len(_LIMITS_BODY) + _LIMITS_BODY
    status, _headers, body = _raw_post(port, handler.csrf_token, "/api/settings/limits", rest)
    assert status == 200, body
    assert load_config(cfg.config_path).limits.max_retries == 7


@pytest.mark.parametrize("framing", sorted(_framings(b"").keys()))
def test_unreadable_post_body_is_400_and_changes_nothing(server, framing):
    base, handler, cfg = server
    cfg.save()
    before = cfg.config_path.read_bytes()
    port = int(base.rsplit(":", 1)[1])
    rest = _framings(_LIMITS_BODY)[framing]
    status, headers, body = _raw_post(port, handler.csrf_token, "/api/settings/limits", rest)
    assert status == 400, body
    assert headers.get("connection") == ["close"]
    assert cfg.config_path.read_bytes() == before


def test_chunked_job_stop_is_refused(server):
    base, handler, _cfg = server
    port = int(base.rsplit(":", 1)[1])
    calls = []

    class Stopped:
        def summary(self):
            return {"id": 1}

    class FakeRunner:
        def stop(self, job_id, force=False):
            calls.append((job_id, force))
            return Stopped()

    handler.jobs = FakeRunner()
    rest = _framings(b'{"force": true}')["chunked"]
    status, _headers, body = _raw_post(port, handler.csrf_token, "/api/jobs/1/stop", rest)
    assert status == 400, body
    assert calls == []


@pytest.mark.parametrize("order", ["allowed-first", "foreign-first", "allowed-twice"])
def test_duplicate_host_header_refuses_post(server, order):
    from rawhttp import connect, read_response

    base, handler, _cfg = server
    port = int(base.rsplit(":", 1)[1])
    allowed = b"Host: 127.0.0.1:%d\r\n" % port
    foreign = b"Host: evil.example\r\n"
    hosts = {
        "allowed-first": allowed + foreign,
        "foreign-first": foreign + allowed,
        "allowed-twice": allowed + allowed,
    }[order]
    request = (
        b"POST /api/prewarm/stop HTTP/1.1\r\n"
        + hosts
        + b"X-CSRF-Token: "
        + handler.csrf_token.encode()
        + b"\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"
    )
    with connect(port) as sock:
        sock.sendall(request)
        status, _headers, _body, _leftover = read_response(sock)
    assert status == 403
    assert not handler.prewarm_stop.is_set()


# ---------- job runner failure paths ----------


def test_pump_thread_failure_leaves_no_running_job(monkeypatch):
    import subprocess

    from file_index import jobs as jobs_mod

    real_popen = subprocess.Popen
    procs = []

    def popen(*a, **k):
        proc = real_popen(*a, **k)
        procs.append(proc)
        return proc

    pump_fails = {"on": True}
    real_thread_start = threading.Thread.start

    def thread_start(self):
        if pump_fails["on"] and self.name.startswith("job-"):
            raise RuntimeError("can't start new thread")
        return real_thread_start(self)

    monkeypatch.setattr(jobs_mod, "_cli_argv", lambda args: ["sleep", "30"])
    monkeypatch.setattr(jobs_mod.subprocess, "Popen", popen)
    monkeypatch.setattr(threading.Thread, "start", thread_start)
    runner = JobRunner()
    try:
        with pytest.raises(JobError, match="could not start scan"):
            runner.start("scan")
        assert runner.active() is None
        [job] = runner.list()
        assert job["running"] is False
        assert job["returncode"] == -1
        assert procs[0].wait(timeout=5) is not None

        pump_fails["on"] = False
        monkeypatch.setattr(jobs_mod, "_cli_argv", lambda args: ["echo", *args])
        assert runner.start("scan").name == "scan"
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def test_start_after_shutdown_is_refused(monkeypatch):
    from file_index import jobs as jobs_mod

    calls = []

    def popen(*a, **k):
        calls.append(a)
        raise OSError("must not launch")

    monkeypatch.setattr(jobs_mod.subprocess, "Popen", popen)
    runner = JobRunner()
    runner.shutdown()
    with pytest.raises(JobError, match="shutting down"):
        runner.start("scan")
    assert calls == []
    assert runner.list() == []


# ---------- browser-editable settings match what the loader accepts ----------

READONLY_MODELS = ["ollama_url", "whisper"]


@pytest.mark.parametrize("field", READONLY_MODELS)
def test_model_field_not_editable(cfg, field):
    before = cfg.config_path.read_bytes()
    with pytest.raises(SettingsError, match=f"models.{field} is not editable"):
        control.update_section(cfg, "models", {field: "http://192.0.2.1:11434"})
    assert cfg.config_path.read_bytes() == before


@pytest.mark.parametrize("field", READONLY_MODELS)
def test_model_field_not_editable_over_http(server, field):
    base, handler, cfg = server
    before = cfg.config_path.read_bytes()
    status, body = _req(
        f"{base}/api/settings/models",
        "POST",
        {"values": {field: "org/remote-model"}},
        {"Content-Type": "application/json", "X-CSRF-Token": handler.csrf_token},
    )
    assert status == 400
    assert "not editable" in body["error"]
    assert cfg.config_path.read_bytes() == before


def test_settings_payload_lists_readonly_models(cfg):
    payload = control.settings_payload(cfg)
    assert payload["editable"]["models"] == ["agent", "vision", "embed"]
    assert payload["readonly"] == {"models": READONLY_MODELS}
    assert payload["models"]["ollama_url"] == cfg.models.ollama_url
    assert payload["models"]["whisper"] == cfg.models.whisper


LOADER_GAPS = [
    ("deep", "newest_first", "garbage"),
    ("deep", "newest_first", 1),
    ("deep", "video_max_scenes", True),
    ("deep", "video_frames_per_scene", 1.9),
    ("limits", "chunk_tokens", 600.9),
    ("models", "agent", {"x": 1}),
    ("models", "agent", ""),
    ("models", "vision", "   "),
    ("models", "embed", "name\nwith-newline"),
    ("models", "agent", "nul\x00name"),
    ("models", "agent", 7),
]

LOADER_REFUSALS = [
    ("deep", "video_frames_per_scene", 5),
    ("deep", "video_frame_workers", 0),
    ("deep", "prefetch_files", 1000),
    ("deep", "video_fallback_interval_s", "nan"),
    ("deep", "video_fallback_interval_s", 0),
    ("deep", "whisper_device", "tpu"),
    ("limits", "chunk_overlap_tokens", 600),
    ("limits", "max_retries", 0),
    ("limits", "chunk_tokens", 2.9),
    ("deep", "prefetch_files", -1),
    ("deep", "video_max_scenes", "lots"),
    ("deep", "whisper_compute_type", ["float16"]),
]


def _assert_refused_and_unchanged(cfg, section, field, value):
    before_file = cfg.config_path.read_bytes()
    before_cfg = cfg.to_dict()
    with pytest.raises(SettingsError):
        control.update_section(cfg, section, {field: value})
    assert cfg.config_path.read_bytes() == before_file
    assert cfg.to_dict() == before_cfg


@pytest.mark.parametrize(("section", "field", "value"), LOADER_GAPS)
def test_update_section_rejects_what_loader_rejects(cfg, section, field, value):
    _assert_refused_and_unchanged(cfg, section, field, value)


@pytest.mark.parametrize(("section", "field", "value"), LOADER_REFUSALS)
def test_update_section_still_refuses_load_errors(cfg, section, field, value):
    _assert_refused_and_unchanged(cfg, section, field, value)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"newest_first": "garbage"}, "deep.newest_first must be true or false"),
        ({"video_frames_per_scene": "5"}, "deep.video_frames_per_scene must be an integer"),
    ],
)
def test_settings_loader_error_is_400(server, values, message):
    base, handler, cfg = server
    before = cfg.config_path.read_bytes()
    status, body = _req(
        f"{base}/api/settings/deep",
        "POST",
        {"values": values},
        {"Content-Type": "application/json", "X-CSRF-Token": handler.csrf_token},
    )
    assert status == 400
    assert message in body["error"]
    assert cfg.config_path.read_bytes() == before


UI_SHAPED = {
    "deep": {
        "newest_first": False,
        "video_frames_per_scene": "1",
        "video_fallback_interval_s": "2.5",
        "whisper_device": "cpu",
        "whisper_compute_type": "int8",
        "prefetch_files": "0",
        "video_frame_workers": "3",
        "video_max_scenes": "0",
        "video_dedup_frames": False,
        "video_dedup_distance": "12",
        "neighbor_context": "5",
        "defer_video_summaries": False,
    },
    "limits": {
        "text_size_cap": "2000",
        "chunk_tokens": "300",
        "chunk_overlap_tokens": "20",
        "max_retries": "5",
        "max_file_size": "12345",
    },
    "models": {"agent": "agent-x:1b", "vision": "vision-y:2b", "embed": "embed-z"},
}


@pytest.mark.parametrize("section", sorted(UI_SHAPED))
def test_update_section_round_trip(cfg, section):
    patch = UI_SHAPED[section]
    assert sorted(patch) == sorted(control.settings_payload(cfg)["editable"][section])
    control.update_section(cfg, section, patch)
    reloaded = getattr(load_config(cfg.config_path), section)
    for key, raw in patch.items():
        expected = raw if isinstance(raw, bool) else type(getattr(reloaded, key))(raw)
        assert getattr(reloaded, key) == expected, key
        assert getattr(getattr(cfg, section), key) == expected, key


@pytest.mark.parametrize(
    "name",
    [
        "agent\u202ename",
        "agent\u200bname",
        "agent\ufeff",
        "agent\ud800name",
        "agent\u2028name",
        "agent\u2029name",
        " agent",
        "agent ",
        "agent\u00a0",
    ],
)
def test_model_name_refuses_invisible_and_padded(cfg, name):
    _assert_refused_and_unchanged(cfg, "models", "agent", name)


@pytest.mark.parametrize("raw", ["/tmp\x00x", "~nosuchuserxyz-file-index-test"])
def test_list_directory_bad_path_is_settings_error(raw):
    with pytest.raises(SettingsError):
        control.list_directory(raw)
