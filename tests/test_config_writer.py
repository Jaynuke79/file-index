"""Every config write re-reads the file under a lock and replaces it atomically,
and roots/excludes load only as lists of non-empty strings (I3-1)."""

import fcntl
import json
import os
import re
import stat
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from file_index import cli, control, crawler
from file_index import config as config_mod
from file_index.config import ConfigError, load_config
from file_index.control import SettingsError
from file_index.web import make_server

PACKAGE = Path(cli.__file__).parent


def _update_config():
    return config_mod.update_config


@pytest.fixture
def saved(tmp_env):
    cfg, index, root = tmp_env
    cfg.save()
    return cfg, index, root


@pytest.fixture
def server(saved):
    cfg, index, _root = saved
    index.commit()
    srv = make_server(cfg, host="127.0.0.1", port=0, prewarm=False)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", srv.RequestHandlerClass, cfg, index
    srv.shutdown()
    srv.server_close()


def _post(base, handler, path, body):
    req = urllib.request.Request(
        f"{base}{path}",
        data=json.dumps(body).encode(),
        method="POST",
        headers={"Content-Type": "application/json", "X-CSRF-Token": handler.csrf_token},
    )
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def _cli_exclude(monkeypatch, cfg_path, index, pattern):
    monkeypatch.setattr(cli, "_load", lambda: (load_config(cfg_path), index))
    return CliRunner().invoke(cli.app, ["exclude", pattern, "--yes"])


def _write_raw(tmp_path, text):
    root = tmp_path / "r"
    root.mkdir(exist_ok=True)
    path = tmp_path / "config.yaml"
    path.write_text(
        f"roots: [{json.dumps(str(root))}]\ndata_dir: {json.dumps(str(tmp_path))}\n" + text
    )
    return path


def _dir_names(path):
    return sorted(p.name for p in path.parent.iterdir())


# ---------- (1) lost update ----------


def test_cli_exclude_survives_a_browser_settings_save(server, monkeypatch):
    base, handler, cfg, index = server

    result = _cli_exclude(monkeypatch, cfg.config_path, index, "*.log")
    assert result.exit_code == 0, result.output

    status, body = _post(base, handler, "/api/settings/limits", {"values": {"max_retries": 7}})
    assert status == 200, body

    on_disk = load_config(cfg.config_path)
    assert "*.log" in on_disk.excludes
    assert on_disk.limits.max_retries == 7
    assert handler.config.to_dict() == on_disk.to_dict()


def test_two_stale_writers_both_land(saved):
    cfg, _index, _root = saved
    first = load_config(cfg.config_path)
    second = load_config(cfg.config_path)

    control.add_exclude(first, "*.one")
    control.add_exclude(second, "*.two")

    excludes = load_config(cfg.config_path).excludes
    assert "*.one" in excludes and "*.two" in excludes
    assert second.excludes == excludes


def test_concurrent_writers_all_land(saved):
    cfg, _index, _root = saved
    errors = []

    def add(n):
        try:
            control.add_exclude(load_config(cfg.config_path), f"*.t{n}")
        except (ConfigError, SettingsError, OSError) as e:
            errors.append(e)

    threads = [threading.Thread(target=add, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    excludes = load_config(cfg.config_path).excludes
    assert all(f"*.t{n}" in excludes for n in range(8))


def test_browser_duplicate_check_uses_the_file_not_memory(server, monkeypatch):
    base, handler, cfg, index = server
    _cli_exclude(monkeypatch, cfg.config_path, index, "*.dup")

    status, body = _post(base, handler, "/api/excludes", {"pattern": "*.dup"})

    assert status == 400, body
    assert "already excluded" in body["error"]
    assert load_config(cfg.config_path).excludes.count("*.dup") == 1


# ---------- (2), (3) loose types ----------


BAD_LISTS = {
    "blank": "",
    "null": "null",
    "string": '"*.log"',
    "number": "5",
    "mapping": "{a: b}",
    "non_string_item": "[1]",
    "empty_item": '[""]',
    "whitespace_item": '["   "]',
    "nul_item": '["a\\0b"]',
    "null_item": "[null]",
}


@pytest.mark.parametrize("value", BAD_LISTS.values(), ids=BAD_LISTS.keys())
def test_bad_excludes_are_a_config_error(tmp_path, value):
    path = _write_raw(tmp_path, f"excludes: {value}\n")
    with pytest.raises(ConfigError, match="excludes"):
        load_config(path)


@pytest.mark.parametrize("value", BAD_LISTS.values(), ids=BAD_LISTS.keys())
def test_bad_roots_are_a_config_error(tmp_path, value):
    path = tmp_path / "config.yaml"
    path.write_text(f"roots: {value}\ndata_dir: {json.dumps(str(tmp_path))}\n")
    with pytest.raises(ConfigError, match="roots"):
        load_config(path)


def test_empty_excludes_list_is_allowed_and_missing_keeps_defaults(tmp_path):
    assert load_config(_write_raw(tmp_path, "excludes: []\n")).excludes == []
    assert load_config(_write_raw(tmp_path, "")).excludes == config_mod.DEFAULT_EXCLUDES


def test_unicode_and_control_characters_other_than_nul_are_kept(tmp_path):
    path = _write_raw(tmp_path, 'excludes: ["*/caf\\u00e9/*", "*/tab\\tname"]\n')
    assert load_config(path).excludes == ["*/café/*", "*/tab\tname"]


def test_top_level_must_be_a_mapping(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("- just\n- a list\n")
    with pytest.raises(ConfigError):
        load_config(path)


# ---------- (4) failures leave the old file ----------


def test_fn_raising_leaves_file_and_directory_untouched(saved):
    cfg, _index, _root = saved
    before, names = cfg.config_path.read_bytes(), _dir_names(cfg.config_path)

    def boom(fresh):
        fresh.excludes = [*fresh.excludes, "*.never"]
        raise RuntimeError("mid-change")

    with pytest.raises(RuntimeError):
        _update_config()(cfg.config_path, boom)

    assert cfg.config_path.read_bytes() == before
    assert _dir_names(cfg.config_path) == names


@pytest.mark.parametrize("step", ["fsync", "replace"])
def test_os_failure_mid_write_leaves_old_file_and_no_temp(saved, monkeypatch, step):
    cfg, _index, _root = saved
    before, names = cfg.config_path.read_bytes(), _dir_names(cfg.config_path)

    def fail(*args, **kwargs):
        raise OSError(f"{step} failed")

    with monkeypatch.context() as patched:
        patched.setattr(os, step, fail)
        with pytest.raises((OSError, SettingsError)):
            control.add_exclude(cfg, "*.never")

    assert cfg.config_path.read_bytes() == before
    assert _dir_names(cfg.config_path) == names
    assert "*.never" not in cfg.excludes


def test_invalid_result_is_refused_before_writing(saved):
    cfg, _index, _root = saved
    before = cfg.config_path.read_bytes()

    with pytest.raises(SettingsError, match="chunk_overlap_tokens"):
        control.update_section(cfg, "limits", {"chunk_overlap_tokens": 10_000})

    assert cfg.config_path.read_bytes() == before
    assert (
        cfg.limits.chunk_overlap_tokens == load_config(cfg.config_path).limits.chunk_overlap_tokens
    )


def test_invalid_browser_write_is_400_and_changes_nothing(server):
    base, handler, cfg, _index = server
    before = cfg.config_path.read_bytes()

    status, body = _post(
        base, handler, "/api/settings/limits", {"values": {"chunk_overlap_tokens": 10_000}}
    )

    assert status == 400, body
    assert cfg.config_path.read_bytes() == before


@pytest.mark.parametrize(
    "key,value",
    [
        ("excludes", "*.log"),
        ("excludes", None),
        ("excludes", [""]),
        ("roots", "/data"),
        ("roots", None),
        ("roots", [""]),
    ],
)
def test_update_refuses_invalid_lists_from_fn(saved, key, value):
    cfg, _index, _root = saved
    before = cfg.config_path.read_bytes()

    def set_bad(fresh):
        setattr(fresh, key, value)

    with pytest.raises(ConfigError, match=key):
        _update_config()(cfg.config_path, set_bad)
    assert cfg.config_path.read_bytes() == before


def test_scan_with_a_string_exclude_refuses_instead_of_excluding_everything(tmp_env, monkeypatch):
    cfg, index, root = tmp_env
    keep = root / "keep.txt"
    keep.write_text("made-up text")
    crawler.Crawler(cfg, index).crawl()
    index.commit()
    path = cfg.config_path
    path.write_text(
        yaml.safe_dump({"roots": [str(root)], "data_dir": str(cfg.data_dir), "excludes": "*.log"})
    )
    monkeypatch.setattr(config_mod, "DEFAULT_CONFIG_PATH", path)

    result = CliRunner().invoke(cli.app, ["scan"])

    assert result.exit_code == 1, result.output
    row = index.db.execute("SELECT deleted FROM files WHERE path=?", (str(keep),)).fetchone()
    assert row["deleted"] == 0


def test_cli_exclude_on_a_broken_config_changes_nothing(saved, monkeypatch):
    cfg, index, root = saved
    target = root / "keep.log"
    target.write_text("x")
    crawler.Crawler(cfg, index).crawl()
    stale = load_config(cfg.config_path)
    raw = yaml.safe_load(cfg.config_path.read_text())
    raw["excludes"] = "*.log"
    cfg.config_path.write_text(yaml.safe_dump(raw))
    broken = cfg.config_path.read_bytes()
    monkeypatch.setattr(cli, "_load", lambda: (stale, index))

    result = CliRunner().invoke(cli.app, ["exclude", "*.log", "--yes"])

    assert result.exit_code == 1, result.output
    assert cfg.config_path.read_bytes() == broken
    index.commit()
    row = index.db.execute("SELECT deleted FROM files WHERE path=?", (str(target),)).fetchone()
    assert row["deleted"] == 0


# ---------- (5) file mode ----------


def test_existing_mode_is_kept(saved):
    cfg, _index, _root = saved
    os.chmod(cfg.config_path, 0o640)

    control.add_exclude(cfg, "*.mode")

    assert stat.S_IMODE(os.stat(cfg.config_path).st_mode) == 0o640


def test_new_config_is_private_even_with_a_zero_umask(tmp_env):
    cfg, _index, _root = tmp_env
    old = os.umask(0)
    try:
        cfg.save()
    finally:
        os.umask(old)

    assert stat.S_IMODE(os.stat(cfg.config_path).st_mode) & 0o077 == 0


def test_symlinked_config_stays_a_symlink(saved, tmp_path):
    cfg, _index, _root = saved
    real_dir = tmp_path / "dotfiles"
    real_dir.mkdir()
    real = real_dir / "config.yaml"
    cfg.config_path.rename(real)
    cfg.config_path.symlink_to(real)

    control.add_exclude(cfg, "*.linked")

    assert cfg.config_path.is_symlink()
    assert "*.linked" in yaml.safe_load(real.read_text())["excludes"]
    assert _dir_names(real) == ["config.yaml"]


# ---------- atomic replace and the lock ----------


def test_write_goes_through_replace_and_old_bytes_stay_until_then(saved, monkeypatch):
    cfg, _index, _root = saved
    before = cfg.config_path.read_bytes()
    real_replace = os.replace
    seen = []

    def replace(src, dst):
        seen.append((os.path.dirname(src), os.fspath(dst), cfg.config_path.read_bytes()))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    control.add_exclude(cfg, "*.atomic")

    assert seen == [(str(cfg.config_path.parent), str(cfg.config_path), before)]


def test_save_replaces_atomically_under_the_lock(tmp_env, monkeypatch):
    cfg, _index, _root = tmp_env
    real_replace = os.replace
    seen = []

    def replace(src, dst):
        fd = os.open(cfg.config_path.parent, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            seen.append("unlocked")
        except BlockingIOError:
            seen.append("locked")
        finally:
            os.close(fd)
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    cfg.save()

    assert seen == ["locked"]
    assert load_config(cfg.config_path).roots == cfg.roots


def test_lock_is_held_while_fn_runs(saved):
    cfg, _index, _root = saved
    attempts = []

    def probe(fresh):
        fd = os.open(cfg.config_path.parent, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            attempts.append("acquired")
        except BlockingIOError:
            attempts.append("blocked")
        finally:
            os.close(fd)

    _update_config()(cfg.config_path, probe)

    assert attempts == ["blocked"]


@pytest.fixture
def held_lock(saved, monkeypatch):
    cfg, _index, _root = saved
    monkeypatch.setattr(config_mod, "LOCK_TIMEOUT_S", 0.2, raising=False)
    fd = os.open(cfg.config_path.parent, os.O_RDONLY)
    fcntl.flock(fd, fcntl.LOCK_EX)
    yield saved
    os.close(fd)


def test_browser_write_times_out_on_a_held_lock_and_changes_nothing(held_lock):
    cfg, _index, _root = held_lock
    before = cfg.config_path.read_bytes()

    with pytest.raises(SettingsError, match="Timed out"):
        control.add_exclude(cfg, "*.late")

    assert cfg.config_path.read_bytes() == before
    assert "*.late" not in cfg.excludes


def test_cli_exclude_times_out_on_a_held_lock_and_changes_nothing(held_lock, monkeypatch):
    cfg, index, root = held_lock
    (root / "a.late").write_text("x")
    crawler.Crawler(cfg, index).crawl()
    index.commit()
    before = cfg.config_path.read_bytes()

    result = _cli_exclude(monkeypatch, cfg.config_path, index, "*.late")

    assert result.exit_code == 1, result.output
    assert cfg.config_path.read_bytes() == before
    index.commit()
    assert index.db.execute("SELECT count(*) FROM files WHERE deleted=1").fetchone()[0] == 0


def test_remove_of_a_vanished_root_still_works(saved, tmp_path):
    cfg, _index, _root = saved
    gone = tmp_path / "gone"
    gone.mkdir()
    control.add_root(cfg, str(gone))
    gone.rmdir()

    control.remove_root(cfg, str(gone))

    assert str(gone) not in [str(r) for r in load_config(cfg.config_path).roots]


def test_missing_config_file_is_refused(tmp_env):
    cfg, _index, _root = tmp_env
    with pytest.raises(SettingsError, match="No config"):
        control.add_exclude(cfg, "*.x")
    assert not cfg.config_path.exists()


# ---------- (6) every writer uses update_config ----------


@pytest.fixture
def spy(monkeypatch):
    calls = []

    real = getattr(config_mod, "update_config", None)

    def install(module):
        def wrapper(path, fn, **kwargs):
            calls.append((module.__name__, Path(path)))
            return real(path, fn, **kwargs)

        monkeypatch.setattr(module, "update_config", wrapper, raising=False)

    install(control)
    install(crawler)
    monkeypatch.setattr(
        config_mod.Config, "save", lambda *a, **k: pytest.fail("writer bypassed update_config")
    )
    return calls


def test_every_control_writer_calls_update_config(saved, spy, tmp_path):
    cfg, _index, _root = saved
    extra = tmp_path / "extra"
    extra.mkdir()

    control.add_root(cfg, str(extra))
    control.remove_root(cfg, str(extra.resolve()))
    control.add_exclude(cfg, "*.spy")
    control.remove_exclude(cfg, "*.spy")
    control.update_section(cfg, "deep", {"prefetch_files": 1})
    control.update_section(cfg, "models", {"agent": "other"})
    control.update_section(cfg, "limits", {"max_retries": 5})

    assert spy == [("file_index.control", cfg.config_path)] * 7


def test_cli_exclude_calls_update_config(saved, spy, monkeypatch):
    cfg, index, _root = saved

    result = _cli_exclude(monkeypatch, cfg.config_path, index, "*.spy")

    assert result.exit_code == 0, result.output
    assert spy == [("file_index.crawler", cfg.config_path)]


def _production_lines():
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name == "config.py":
            continue
        for n, line in enumerate(path.read_text().splitlines(), 1):
            yield path.name, n, line


def test_no_production_module_writes_config_directly():
    saves = [(name, n) for name, n, line in _production_lines() if re.search(r"\.save\(", line)]
    saves = [(name, n) for name, n in saves if name not in ("web.py", "image.py", "pdf.py")]
    cli_lines = (PACKAGE / "cli.py").read_text().splitlines()
    init_start = next(n for n, line in enumerate(cli_lines, 1) if line.startswith("def init("))
    init_end = next(
        n for n, line in enumerate(cli_lines, 1) if n > init_start and line.startswith("@app.")
    )
    assert len(saves) == 1
    name, line = saves[0]
    assert name == "cli.py" and init_start < line < init_end


def test_only_config_py_serializes_yaml():
    offenders = [
        f"{name}:{n}"
        for name, n, line in _production_lines()
        if re.search(r"^\s*(import yaml|from yaml)|\byaml\.\w+\(", line)
    ]
    assert offenders == []


def test_config_path_is_only_read_or_passed_to_update_config():
    uses = [
        (name, line.strip())
        for name, _n, line in _production_lines()
        if re.search(r"config_path|CONFIG_PATH|CONFIG_DIR", line)
    ]
    assert uses == [
        ("control.py", '"config_path": str(cfg.config_path),'),
        ("control.py", "update_config(cfg.config_path, change, sync=cfg)"),
        ("crawler.py", "update_config(config.config_path, add, sync=config)"),
        (
            "ui.py",
            '"Only these directories are ever read. Changes are written to " + s.config_path +',
        ),
    ]


# ---------- review round 1 ----------


def _deleted_rows(index):
    index.commit()
    return index.db.execute("SELECT count(*) FROM files WHERE deleted=1").fetchone()[0]


BREAKS = ["broken_yaml", "invalid_utf8", "readonly_dir"]


@pytest.fixture
def breaker(saved):
    cfg, index, root = saved
    (root / "a.log").write_text("made-up log line")
    crawler.Crawler(cfg, index).crawl()
    index.commit()
    directory = cfg.config_path.parent

    def apply(case):
        if case == "broken_yaml":
            cfg.config_path.write_text("roots: [unclosed\n")
        elif case == "invalid_utf8":
            cfg.config_path.write_bytes(b"roots: [\xff\xfe]\n")
        else:
            if os.geteuid() == 0:
                pytest.skip("root ignores directory permissions")
            os.chmod(directory, 0o555)
        return cfg.config_path.read_bytes()

    yield apply
    os.chmod(directory, 0o755)


@pytest.mark.parametrize("case", BREAKS)
def test_browser_write_on_a_broken_config_is_400(server, breaker, case):
    base, handler, cfg, index = server
    before = breaker(case)
    names = _dir_names(cfg.config_path)

    status, body = _post(base, handler, "/api/excludes", {"pattern": "*.log"})

    assert status == 400, body
    assert "Traceback" not in body["error"]
    assert cfg.config_path.read_bytes() == before
    assert _deleted_rows(index) == 0
    assert _dir_names(cfg.config_path) == names


def _flat(output):
    """Rich wraps console lines at the terminal width, so match on text with
    every run of whitespace collapsed."""
    return " ".join(output.split())


def _assert_clean_exit_1(result):
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "Traceback" not in _flat(result.output)


@pytest.mark.parametrize("case", BREAKS)
def test_cli_exclude_on_a_config_broken_after_load_exits_cleanly(saved, breaker, monkeypatch, case):
    cfg, index, _root = saved
    stale = load_config(cfg.config_path)
    before = breaker(case)
    names = _dir_names(cfg.config_path)
    monkeypatch.setattr(cli, "_load", lambda: (stale, index))

    result = CliRunner().invoke(cli.app, ["exclude", "*.log", "--yes"])

    _assert_clean_exit_1(result)
    assert "nothing changed" in _flat(result.output)
    assert cfg.config_path.read_bytes() == before
    assert _dir_names(cfg.config_path) == names
    assert _deleted_rows(index) == 0


@pytest.mark.parametrize("case", BREAKS)
def test_cli_exclude_through_the_real_load_exits_cleanly(saved, breaker, monkeypatch, case):
    cfg, index, _root = saved
    before = breaker(case)
    monkeypatch.setattr(config_mod, "DEFAULT_CONFIG_PATH", cfg.config_path)

    result = CliRunner().invoke(cli.app, ["exclude", "*.log", "--yes"])

    _assert_clean_exit_1(result)
    assert cfg.config_path.read_bytes() == before
    assert _deleted_rows(index) == 0


@pytest.mark.parametrize(
    "content", [b"roots: [unclosed\n", b"roots: [\xff\xfe]\n"], ids=["yaml", "utf8"]
)
def test_load_turns_parse_and_decode_errors_into_config_error(tmp_path, content):
    path = tmp_path / "config.yaml"
    path.write_bytes(content)
    with pytest.raises(ConfigError, match=str(path)):
        load_config(path)


def test_save_into_a_readonly_directory_is_a_config_error(tmp_env):
    cfg, _index, _root = tmp_env
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    directory = cfg.config_path.parent
    os.chmod(directory, 0o555)
    try:
        with pytest.raises(ConfigError):
            cfg.save()
    finally:
        os.chmod(directory, 0o755)
    assert not cfg.config_path.exists()


def test_directory_is_fsynced_after_the_replace(saved, monkeypatch):
    cfg, _index, _root = saved
    real_fsync, real_replace = os.fsync, os.replace
    events = []

    def fsync(fd):
        events.append("fsync-dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "fsync-file")
        return real_fsync(fd)

    def replace(src, dst):
        events.append("replace")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    control.add_exclude(cfg, "*.durable")

    assert events == ["fsync-file", "replace", "fsync-dir"]


def test_browse_keeps_reporting_the_data_dir_it_serves(server, tmp_path):
    base, handler, cfg, _index = server
    bound = cfg.data_dir
    raw = yaml.safe_load(cfg.config_path.read_text())
    raw["data_dir"] = str(tmp_path / "elsewhere")
    cfg.config_path.write_text(yaml.safe_dump(raw))

    status, body = _post(base, handler, "/api/settings/limits", {"values": {"max_retries": 6}})
    assert status == 200, body

    with urllib.request.urlopen(f"{base}/api/settings") as r:
        settings = json.loads(r.read())
    assert settings["data_dir"] == str(bound)
    assert handler.config.data_dir == bound
    assert handler.config.limits.max_retries == 6
    assert yaml.safe_load(cfg.config_path.read_text())["data_dir"] == str(tmp_path / "elsewhere")


RACER = """
import sys, time
from pathlib import Path
from file_index import control
from file_index.config import load_config

config_path, ready, go, pattern = map(Path, sys.argv[1:5])
cfg = load_config(config_path)
ready.touch()
deadline = time.monotonic() + 20
while not go.exists():
    if time.monotonic() > deadline:
        sys.exit("never released")
    time.sleep(0.01)
control.add_exclude(cfg, str(pattern))
"""


def test_separate_processes_all_land(saved, tmp_path):
    import subprocess
    import sys

    cfg, _index, _root = saved
    gate = tmp_path / "gate"
    gate.mkdir()
    go = gate / "go"
    n = 4
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                RACER,
                str(cfg.config_path),
                str(gate / f"ready{i}"),
                str(go),
                f"*.p{i}",
            ],
            cwd=PACKAGE.parent,
            stderr=subprocess.PIPE,
            text=True,
        )
        for i in range(n)
    ]
    try:
        deadline = time.monotonic() + 30
        while not all((gate / f"ready{i}").exists() for i in range(n)):
            assert time.monotonic() < deadline, "children never loaded the config"
            assert all(p.poll() is None for p in procs), [p.stderr.read() for p in procs]
            time.sleep(0.01)
        go.touch()
        errors = [p.communicate(timeout=30)[1] for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()

    assert [p.returncode for p in procs] == [0] * n, errors
    excludes = load_config(cfg.config_path).excludes
    assert all(f"*.p{i}" in excludes for i in range(n))


class _NoOllama:
    def __init__(self, url):
        pass

    def ping(self):
        return False


@pytest.mark.parametrize("writable", [True, False], ids=["writes", "readonly_dir"])
def test_init_writes_atomically_or_exits_cleanly(tmp_path, monkeypatch, writable):
    if not writable and os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    root = tmp_path / "root"
    root.mkdir()
    conf_dir = tmp_path / "conf"
    conf_dir.mkdir()
    path = conf_dir / "config.yaml"
    monkeypatch.setattr(config_mod, "DEFAULT_CONFIG_PATH", path)
    monkeypatch.setattr(cli, "OllamaClient", _NoOllama)
    if not writable:
        os.chmod(conf_dir, 0o555)
    try:
        result = CliRunner().invoke(cli.app, ["init"], input=f"{root}\n\nn\n")
    finally:
        os.chmod(conf_dir, 0o755)

    if writable:
        assert result.exit_code == 0, result.output
        assert load_config(path).roots == [root.resolve()]
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    else:
        _assert_clean_exit_1(result)
        assert "config not written" in _flat(result.output)
        assert not path.exists()
    assert [p.name for p in conf_dir.iterdir()] == (["config.yaml"] if writable else [])
