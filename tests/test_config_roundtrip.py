import pytest
import yaml

from file_index.config import ConfigError, load_config

NON_DEFAULTS = {
    "models": {"agent_num_ctx": 16384},
    "deep": {"video_caption_workers": 3, "transcript_workers": 5, "summary_workers": 4},
}


def _write_config(tmp_path, root, **sections):
    path = tmp_path / "config.yaml"
    raw = {"roots": [str(root)], "data_dir": str(tmp_path / "state")}
    for name, values in sections.items():
        raw[name] = values
    path.write_text(yaml.safe_dump(raw))
    return path


def _assert_non_defaults(cfg):
    assert cfg.models.agent_num_ctx == 16384
    assert cfg.deep.video_caption_workers == 3
    assert cfg.deep.transcript_workers == 5
    assert cfg.deep.summary_workers == 4


def test_worker_counts_and_agent_num_ctx_round_trip(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    path = _write_config(tmp_path, root, **NON_DEFAULTS)

    cfg = load_config(path)
    _assert_non_defaults(cfg)

    cfg.save()
    saved = yaml.safe_load(path.read_text())
    assert saved["models"]["agent_num_ctx"] == 16384
    assert saved["deep"]["video_caption_workers"] == 3
    assert saved["deep"]["transcript_workers"] == 5
    assert saved["deep"]["summary_workers"] == 4

    _assert_non_defaults(load_config(path))


def test_missing_keys_keep_defaults(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    cfg = load_config(_write_config(tmp_path, root, models={}, deep={}))
    assert cfg.models.agent_num_ctx == 32768
    assert cfg.deep.video_caption_workers == 1
    assert cfg.deep.transcript_workers == 2
    assert cfg.deep.summary_workers == 1


@pytest.mark.parametrize(
    "section,key",
    [
        ("deep", "video_caption_workers"),
        ("deep", "transcript_workers"),
        ("deep", "summary_workers"),
    ],
)
@pytest.mark.parametrize("bad", ["many", "", None, [2], {"n": 2}, "1.5"])
def test_non_integer_values_are_rejected_like_neighbours(tmp_path, section, key, bad):
    root = tmp_path / "data"
    root.mkdir()
    path = _write_config(tmp_path, root, **{section: {key: bad}})
    with pytest.raises(ConfigError, match=f"{section}.{key}"):
        load_config(path)


def test_control_panel_does_not_gain_these_fields():
    from file_index import control

    assert "video_caption_workers" not in control.DEEP_FIELDS
    assert "transcript_workers" not in control.DEEP_FIELDS
    assert "summary_workers" not in control.DEEP_FIELDS
    assert "agent_num_ctx" not in control.MODEL_FIELDS


def test_control_panel_save_preserves_these_fields(tmp_path):
    from file_index import control

    root = tmp_path / "data"
    root.mkdir()
    path = _write_config(tmp_path, root, **NON_DEFAULTS)
    cfg = load_config(path)
    control.update_section(cfg, "deep", {"prefetch_files": 2})
    _assert_non_defaults(load_config(path))


def _load_with_num_ctx(tmp_path, value):
    root = tmp_path / "data"
    root.mkdir(exist_ok=True)
    path = _write_config(tmp_path, root, models={"agent_num_ctx": value})
    return load_config(path)


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        0,
        -1,
        511,
        1_048_577,
        10**12,
        4096.5,
        4096.0,
        "4096.5",
        "abc",
        "",
        "-5",
        "0x1000",
        None,
        [4096],
        {"a": 1},
    ],
)
def test_agent_num_ctx_rejects_invalid_values(tmp_path, value):
    with pytest.raises(ConfigError, match="models.agent_num_ctx.*512.*1048576"):
        _load_with_num_ctx(tmp_path, value)


@pytest.mark.parametrize(
    "value,expected", [(512, 512), (1_048_576, 1_048_576), ("8192", 8192), (65536, 65536)]
)
def test_agent_num_ctx_accepts_values_in_range(tmp_path, value, expected):
    assert _load_with_num_ctx(tmp_path, value).models.agent_num_ctx == expected


def test_custom_agent_num_ctx_round_trips_through_save(tmp_path):
    cfg = _load_with_num_ctx(tmp_path, 65536)
    cfg.save()
    assert load_config(cfg.config_path).models.agent_num_ctx == 65536
