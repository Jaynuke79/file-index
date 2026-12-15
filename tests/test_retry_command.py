"""`file-index retry` puts failed tier-2 items back where their stored
results allow and clears every counter."""

import time

import pytest
from typer.testing import CliRunner

from file_index import cli
from file_index.index import (
    FAILED,
    PENDING_DEEP,
    PENDING_SUMMARY,
    PENDING_TRANSCRIPT,
)


def _failed(
    index, root, name, kind, *, tier=2, status=FAILED, error="RuntimeError: boom", stages=()
):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    fid = index.upsert_file(str(path), f"h-{name}", 1, 100.0, f"{kind}/x", kind)
    index.enqueue(fid, tier, status, kind, 100.0)
    index.db.execute(
        "UPDATE queue SET status=?, error=?, retries=3, outage_count=4, not_before=? "
        "WHERE file_id=? AND tier=?",
        (status, error, time.time() + 999, fid, tier),
    )
    index.set_tier_status(fid, tier, "failed")
    for stage in stages:
        index.store_content(fid, stage, "v1", f"body of {stage}")
    index.commit()
    return fid


def _row(index, fid, tier=2):
    return index.db.execute(
        "SELECT q.*, f.tier2_status FROM queue q JOIN files f ON f.id=q.file_id "
        "WHERE q.file_id=? AND q.tier=?",
        (fid, tier),
    ).fetchone()


@pytest.fixture
def seeded(tmp_env):
    cfg, index, root = tmp_env
    ids = {
        "image": _failed(index, root, "a.jpg", "image"),
        "audio_bare": _failed(index, root, "a1.mp3", "audio"),
        "audio_done": _failed(index, root, "a2.mp3", "audio", stages=["whisper"]),
        "video_bare": _failed(index, root, "v1.mp4", "video"),
        "video_scenes": _failed(index, root, "v2.mp4", "video", stages=["video_scenes"]),
        "video_both": _failed(
            index, root, "v3.mp4", "video", stages=["video_scenes", "video_transcript"]
        ),
        "tier1": _failed(index, root, "t.txt", "text", tier=1),
        "done": _failed(index, root, "d.jpg", "image", status="done"),
        "deleted": _failed(index, root, "x.jpg", "image"),
    }
    index.mark_deleted(ids["deleted"])
    index.commit()
    return cfg, index, root, ids


def test_selection_is_limited_to_failed_tier2_items_of_live_files(seeded):
    _cfg, index, _root, ids = seeded
    picked = {r["file_id"] for r in index.select_failed()}
    assert picked == {
        ids[k]
        for k in ("image", "audio_bare", "audio_done", "video_bare", "video_scenes", "video_both")
    }


def test_each_item_resumes_at_the_stage_its_results_allow(seeded):
    _cfg, index, _root, ids = seeded
    counts = index.reset_for_retry(index.select_failed())
    expected = {
        "image": PENDING_DEEP,
        "audio_bare": PENDING_DEEP,
        "audio_done": PENDING_SUMMARY,
        "video_bare": PENDING_DEEP,
        "video_scenes": PENDING_TRANSCRIPT,
        "video_both": PENDING_SUMMARY,
    }
    for key, status in expected.items():
        assert _row(index, ids[key])["status"] == status, key
    assert counts == {PENDING_DEEP: 3, PENDING_SUMMARY: 2, PENDING_TRANSCRIPT: 1}


def test_every_counter_is_cleared(seeded):
    _cfg, index, _root, ids = seeded
    index.reset_for_retry(index.select_failed())
    row = _row(index, ids["image"])
    assert (row["retries"], row["outage_count"], row["not_before"], row["error"]) == (
        0,
        0,
        None,
        None,
    )
    assert row["tier2_status"] is None


def test_other_rows_are_untouched(seeded):
    _cfg, index, _root, ids = seeded
    index.reset_for_retry(index.select_failed())
    for key, tier in (("tier1", 1), ("done", 2), ("deleted", 2)):
        row = _row(index, ids[key], tier)
        assert (row["retries"], row["outage_count"]) == (3, 4), key
    assert _row(index, ids["tier1"], 1)["status"] == FAILED
    assert _row(index, ids["done"])["status"] == "done"


def test_path_prefix_escapes_like_characters(tmp_env):
    _cfg, index, root = tmp_env
    wild = _failed(index, root, "100%_done/a.jpg", "image")
    other = _failed(index, root, "100xxdone/b.jpg", "image")
    sibling = _failed(index, root, "100%_done-extra/c.jpg", "image")

    picked = {r["file_id"] for r in index.select_failed(path_prefix=str(root / "100%_done"))}

    assert picked == {wild}
    assert other not in picked and sibling not in picked


def test_error_and_kind_narrow_the_selection(seeded):
    _cfg, index, root, ids = seeded
    other = _failed(index, root, "z.jpg", "image", error="ValueError: bad json_100%")
    assert {r["file_id"] for r in index.select_failed(error="bad json_100%")} == {other}
    assert {r["file_id"] for r in index.select_failed(kind="audio")} == {
        ids["audio_bare"],
        ids["audio_done"],
    }


def test_release_waiting_clears_only_the_backoff(tmp_env):
    _cfg, index, root = tmp_env
    fid = _failed(index, root, "w.jpg", "image", status=PENDING_DEEP)
    failed_fid = _failed(index, root, "f.jpg", "image")

    assert index.release_waiting() == 1

    row = _row(index, fid)
    assert (row["not_before"], row["outage_count"], row["retries"]) == (None, 4, 3)
    assert _row(index, failed_fid)["not_before"] is not None
    assert _row(index, failed_fid)["status"] == FAILED


@pytest.fixture
def run_cli(seeded, monkeypatch):
    cfg, index, root, ids = seeded
    monkeypatch.setattr(cli, "_load", lambda: (cfg, index))

    def run(*args):
        return CliRunner().invoke(cli.app, ["retry", *args])

    return run, index, root, ids


def test_cli_confirms_before_changing_anything(run_cli):
    _run, index, _root, ids = run_cli
    result = CliRunner().invoke(cli.app, ["retry"], input="n\n")
    assert result.exit_code == 0
    assert "nothing changed" in result.output
    assert _row(index, ids["image"])["status"] == FAILED


def test_cli_yes_requeues_and_reports_where(run_cli):
    run, index, _root, ids = run_cli
    result = run("--yes")
    assert result.exit_code == 0, result.output
    assert "re-queued 6 item(s)" in result.output
    assert _row(index, ids["video_scenes"])["status"] == PENDING_TRANSCRIPT


def test_cli_dry_run_changes_nothing(run_cli):
    run, index, _root, ids = run_cli
    result = run("--dry-run")
    assert result.exit_code == 0
    assert "nothing was queued" in result.output
    assert _row(index, ids["image"])["status"] == FAILED


def test_cli_path_must_be_inside_a_root(run_cli, tmp_path):
    run, index, _root, ids = run_cli
    result = run("--path", str(tmp_path / "elsewhere"), "--yes")
    assert result.exit_code == 1
    assert "outside the whitelisted roots" in result.output
    assert _row(index, ids["image"])["status"] == FAILED


def test_cli_path_and_kind_filters(run_cli):
    run, index, root, ids = run_cli
    result = run("--path", str(root), "--kind", "audio", "--yes")
    assert result.exit_code == 0, result.output
    assert "re-queued 2 item(s)" in result.output
    assert _row(index, ids["image"])["status"] == FAILED


def test_cli_waiting_releases_without_requeueing_failures(run_cli):
    run, index, root, ids = run_cli
    waiting = _failed(index, root, "w.jpg", "image", status=PENDING_DEEP)
    result = run("--waiting")
    assert result.exit_code == 0
    assert "released 1 waiting" in result.output
    assert _row(index, waiting)["not_before"] is None
    assert _row(index, ids["image"])["status"] == FAILED


def test_cli_nothing_to_retry(tmp_env, monkeypatch):
    cfg, index, _root = tmp_env
    monkeypatch.setattr(cli, "_load", lambda: (cfg, index))
    result = CliRunner().invoke(cli.app, ["retry", "--yes"])
    assert result.exit_code == 0
    assert "no failed tier-2 items match" in result.output


@pytest.mark.parametrize("flag", ["--path", "--error", "--kind"])
def test_cli_rejects_empty_filters_instead_of_widening(run_cli, flag):
    run, index, _root, ids = run_cli
    result = run(flag, "  ", "--yes")
    assert result.exit_code == 1
    assert "must not be empty" in result.output
    assert _row(index, ids["image"])["status"] == FAILED


def test_cli_waiting_dry_run_counts_the_scoped_waiting_items(run_cli):
    run, index, root, _ids = run_cli
    _failed(index, root, "w.jpg", "image", status=PENDING_DEEP)
    _failed(index, root, "w.mp3", "audio", status=PENDING_DEEP)
    result = run("--waiting", "--dry-run", "--kind", "audio")
    assert result.exit_code == 0
    assert "would release 1 waiting" in result.output
    assert _row(index, index.select_failed()[0]["file_id"])["not_before"] is not None
