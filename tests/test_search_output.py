import io
import re

import pytest
from rich.console import Console
from typer.testing import CliRunner

from file_index import cli
from file_index.index import SearchHit


@pytest.fixture
def run_search(tmp_env, monkeypatch):
    cfg, index, root = tmp_env
    plain = Console(
        file=io.StringIO(), width=200, force_terminal=False, highlight=False
    )
    monkeypatch.setattr(cli, "_load", lambda: (cfg, index))
    monkeypatch.setattr(cli, "console", plain)
    monkeypatch.setattr("file_index.search.Embedder", _OfflineEmbedder)

    def run(query):
        plain.file = io.StringIO()
        result = CliRunner().invoke(cli.app, ["search", query])
        assert result.exception is None, result.exception
        return plain.file.getvalue()

    return index, root, run


class _OfflineEmbedder:
    def __init__(self, config):
        self.client = type("C", (), {"ping": lambda self: False})()


def _add(index, root, name, body, stage="text"):
    path = str(root / name)
    fid = index.upsert_file(path, "h" + name, len(body), 0.0, "text/plain", "text")
    index.store_content(fid, stage, "v1", body)
    index.commit()
    return path


def test_plain_hit_keeps_matched_term(run_search):
    index, root, run = run_search
    _add(index, root, "a.txt", "my tax return for the year")
    out = run("tax")
    assert "my tax return" in out


def test_markup_in_text_is_printed_literally(run_search):
    index, root, run = run_search
    _add(index, root, "b.txt", "[red]x[/red] tax [/] [bold] [/nope] \\[tail]")
    _add(index, root, "b2.txt", "tax [link=http://e.example]l[/link]")
    out = run("tax")
    for fragment in (
        "[red]x[/red] tax [/] [bold] [/nope] \\[tail]",
        "tax [link=http://e.example]l[/link]",
    ):
        assert fragment in out


def test_brackets_in_filename_printed_literally(run_search):
    index, root, run = run_search
    _add(index, root, "[bold]report[/] [2024].txt", "quarterly tax figures")
    out = run("tax")
    assert "[bold]report[/] [2024].txt" in out


def test_matched_term_is_highlighted(run_search, monkeypatch):
    index, root, _ = run_search
    _add(index, root, "c.txt", "my tax return")
    styled = Console(
        file=io.StringIO(),
        width=200,
        force_terminal=True,
        color_system="standard",
        highlight=False,
    )
    monkeypatch.setattr(cli, "console", styled)
    CliRunner().invoke(cli.app, ["search", "tax"])
    raw = styled.file.getvalue()
    assert re.search(r"\x1b\[[0-9;]+mtax\x1b\[0m", raw)
    assert "my tax return" in re.sub(r"\x1b\[[0-9;]*m", "", raw)


def test_control_characters_are_neutralised(run_search):
    index, root, run = run_search
    _add(index, root, "d.txt", "evil \x1b[31m tax \x07 bell \x00 nul\r end")
    out = run("tax")
    assert "\x1b" not in out
    assert "\x07" not in out
    assert "\x00" not in out
    assert "\r" not in out


def test_timestamped_hit_and_bracketed_stage(run_search, monkeypatch):
    _, root, run = run_search
    hit = SearchHit(
        file_id=1,
        path=str(root / "[red]clip[/red].mp4"),
        stage="[bold]transcript[/]",
        snippet="[/] spoken [green]words[/green]",
        score=1.0,
        ts_start=62.0,
        ts_end=75.0,
        source="vec",
    )
    monkeypatch.setattr("file_index.search.hybrid_search", lambda *a, **k: [hit])
    out = run("words")
    assert "[red]clip[/red].mp4" in out
    assert "@ 01:02" in out
    assert "[bold]transcript[/]" in out
    assert "[/] spoken [green]words[/green]" in out


def test_no_hits(run_search):
    _, _, run = run_search
    assert "no results" in run("nothing")


def test_empty_query_does_not_crash(run_search):
    _, _, run = run_search
    run("")
