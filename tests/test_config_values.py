import pytest
import yaml

from file_index.config import ConfigError, load_config


def _load(tmp_path, **sections):
    root = tmp_path / "data"
    root.mkdir(exist_ok=True)
    raw = {"roots": [str(root)], "data_dir": str(tmp_path / "state"), **sections}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_config(path)


def _load_text(tmp_path, body):
    root = tmp_path / "data"
    root.mkdir(exist_ok=True)
    path = tmp_path / "config.yaml"
    path.write_text(f"roots: [{root}]\ndata_dir: {tmp_path / 'state'}\n{body}")
    return load_config(path)


BOOL_KEYS = ["newest_first", "video_dedup_frames", "defer_video_summaries"]


@pytest.mark.parametrize("key", BOOL_KEYS)
@pytest.mark.parametrize("bad", ["false", "true", "no", "yes", "", "0", 0, 1, 0.0, None, [True]])
def test_deep_bool_flags_reject_non_booleans(tmp_path, key, bad):
    with pytest.raises(ConfigError, match=f"deep.{key}"):
        _load(tmp_path, deep={key: bad})


@pytest.mark.parametrize("key", BOOL_KEYS)
@pytest.mark.parametrize("good", [True, False])
def test_deep_bool_flags_accept_real_booleans(tmp_path, key, good):
    assert getattr(_load(tmp_path, deep={key: good}).deep, key) is good


@pytest.mark.parametrize("key", BOOL_KEYS)
def test_unquoted_yaml_booleans_are_accepted(tmp_path, key):
    cfg = _load_text(tmp_path, f"deep:\n  {key}: no\n")
    assert getattr(cfg.deep, key) is False


@pytest.mark.parametrize("key", BOOL_KEYS)
def test_quoted_yaml_boolean_is_rejected(tmp_path, key):
    with pytest.raises(ConfigError, match=f"deep.{key}.*'false'"):
        _load_text(tmp_path, f'deep:\n  {key}: "false"\n')


INT_BOUNDS = [
    ("limits", "text_size_cap", 1, None),
    ("limits", "chunk_overlap_tokens", 0, 499),
    ("limits", "max_retries", 1, None),
    ("limits", "max_file_size", 1, None),
    ("deep", "video_frames_per_scene", 1, 2),
    ("deep", "prefetch_files", 0, 64),
    ("deep", "video_frame_workers", 1, 64),
    ("deep", "video_max_scenes", 0, None),
    ("deep", "video_dedup_distance", 0, 64),
    ("deep", "neighbor_context", 0, 100),
    ("deep", "video_caption_workers", 1, 64),
    ("deep", "transcript_workers", 1, 64),
    ("deep", "summary_workers", 1, 64),
]
INT_IDS = [f"{s}.{k}" for s, k, _, _ in INT_BOUNDS]


@pytest.mark.parametrize("section,key,low,high", INT_BOUNDS, ids=INT_IDS)
def test_int_fields_accept_their_bounds(tmp_path, section, key, low, high):
    for value in (low, high if high is not None else low + 1):
        cfg = _load(tmp_path, **{section: {key: value}})
        assert getattr(getattr(cfg, section), key) == value


@pytest.mark.parametrize("section,key,low,high", INT_BOUNDS, ids=INT_IDS)
def test_int_fields_reject_out_of_range(tmp_path, section, key, low, high):
    bad_values = [low - 1, -(10**9)]
    if high is not None:
        bad_values.append(high + 1)
    for bad in bad_values:
        with pytest.raises(ConfigError, match=f"{section}.{key}"):
            _load(tmp_path, **{section: {key: bad}})


@pytest.mark.parametrize("section,key,low,high", INT_BOUNDS, ids=INT_IDS)
@pytest.mark.parametrize(
    "bad",
    [
        True,
        False,
        2.5,
        2.0,
        "2.5",
        "abc",
        "",
        "-2",
        "0x10",
        "٣",
        float("nan"),
        float("inf"),
        None,
        [2],
        {"a": 1},
    ],
)
def test_int_fields_reject_wrong_types(tmp_path, section, key, low, high, bad):
    with pytest.raises(ConfigError) as excinfo:
        _load(tmp_path, **{section: {key: bad}})
    assert f"{section}.{key} must be" in str(excinfo.value)
    assert repr(bad) in str(excinfo.value)


@pytest.mark.parametrize("section,key,low,high", INT_BOUNDS, ids=INT_IDS)
def test_int_fields_accept_numeric_strings_like_agent_num_ctx(tmp_path, section, key, low, high):
    value = high if high is not None else low + 1
    cfg = _load(tmp_path, **{section: {key: str(value)}})
    assert getattr(getattr(cfg, section), key) == value


def test_chunk_tokens_lower_bound(tmp_path):
    cfg = _load(tmp_path, limits={"chunk_tokens": 1, "chunk_overlap_tokens": 0})
    assert cfg.limits.chunk_tokens == 1
    for bad in (0, -1):
        with pytest.raises(ConfigError, match="limits.chunk_tokens"):
            _load(tmp_path, limits={"chunk_tokens": bad, "chunk_overlap_tokens": 0})


def test_overlap_must_be_less_than_chunk_tokens(tmp_path):
    for chunk, overlap in [(100, 100), (100, 101), (1, 1)]:
        with pytest.raises(ConfigError, match="chunk_overlap_tokens.*less than.*chunk_tokens"):
            _load(tmp_path, limits={"chunk_tokens": chunk, "chunk_overlap_tokens": overlap})
    cfg = _load(tmp_path, limits={"chunk_tokens": 100, "chunk_overlap_tokens": 99})
    assert (cfg.limits.chunk_tokens, cfg.limits.chunk_overlap_tokens) == (100, 99)


def test_overlap_default_is_checked_against_a_small_chunk_tokens(tmp_path):
    with pytest.raises(ConfigError, match="chunk_overlap_tokens"):
        _load(tmp_path, limits={"chunk_tokens": 50})


@pytest.mark.parametrize(
    "bad",
    [
        0,
        0.0,
        -1,
        -0.5,
        float("nan"),
        float("inf"),
        float("-inf"),
        86_401,
        True,
        False,
        "nan",
        "inf",
        "-inf",
        "abc",
        "",
        "1_0",
        None,
        [10],
    ],
)
def test_fallback_interval_rejects_non_finite_and_out_of_range(tmp_path, bad):
    with pytest.raises(ConfigError, match="deep.video_fallback_interval_s"):
        _load(tmp_path, deep={"video_fallback_interval_s": bad})


@pytest.mark.parametrize(
    "good,expected", [(10, 10.0), (0.5, 0.5), ("2.5", 2.5), (86_400, 86_400.0)]
)
def test_fallback_interval_accepts_positive_finite(tmp_path, good, expected):
    cfg = _load(tmp_path, deep={"video_fallback_interval_s": good})
    assert cfg.deep.video_fallback_interval_s == expected


@pytest.mark.parametrize(
    "section,key,bad",
    [
        ("limits", "hash_algo", "md5"),
        ("limits", "hash_algo", "SHA256"),
        ("limits", "hash_algo", ""),
        ("limits", "hash_algo", None),
        ("limits", "hash_algo", ["sha256"]),
        ("limits", "hash_algo", True),
        ("deep", "whisper_device", "gpu"),
        ("deep", "whisper_device", "CUDA"),
        ("deep", "whisper_device", ""),
        ("deep", "whisper_device", None),
        ("deep", "whisper_compute_type", "fp16"),
        ("deep", "whisper_compute_type", ""),
        ("deep", "whisper_compute_type", None),
        ("deep", "whisper_compute_type", 16),
    ],
)
def test_enum_fields_reject_unknown_values(tmp_path, section, key, bad):
    with pytest.raises(ConfigError, match=f"{section}.{key} must be one of"):
        _load(tmp_path, **{section: {key: bad}})


@pytest.mark.parametrize(
    "section,key,good",
    [
        ("limits", "hash_algo", "blake3"),
        ("limits", "hash_algo", "sha256"),
        ("deep", "whisper_device", "cuda"),
        ("deep", "whisper_device", "cpu"),
        ("deep", "whisper_device", "auto"),
        ("deep", "whisper_compute_type", "float16"),
        ("deep", "whisper_compute_type", "int8"),
        ("deep", "whisper_compute_type", "int8_float16"),
    ],
)
def test_enum_fields_accept_known_values(tmp_path, section, key, good):
    cfg = _load(tmp_path, **{section: {key: good}})
    assert getattr(getattr(cfg, section), key) == good


@pytest.mark.parametrize(
    "bad",
    [
        "image",
        None,
        {"image": 1},
        ["image", "image"],
        ["image", "text"],
        ["image", 3],
        ["image", None],
        ["IMAGE"],
        ["image'; DROP TABLE queue; --"],
    ],
)
def test_priority_rejects_non_kind_lists(tmp_path, bad):
    with pytest.raises(ConfigError, match="deep.priority"):
        _load(tmp_path, deep={"priority": bad})


@pytest.mark.parametrize(
    "good", [["video", "image", "audio"], ["audio"], [], ["pdf_scan", "image"]]
)
def test_priority_accepts_distinct_known_kinds(tmp_path, good):
    assert _load(tmp_path, deep={"priority": good}).deep.priority == good


@pytest.mark.parametrize("section", ["limits", "deep"])
@pytest.mark.parametrize("bad", ["x", 3, [1]])
def test_sections_must_be_mappings(tmp_path, section, bad):
    with pytest.raises(ConfigError, match=section):
        _load(tmp_path, **{section: bad})


def test_missing_keys_load_defaults_unchanged(tmp_path):
    cfg = _load(tmp_path)
    assert cfg.limits.text_size_cap == 1_000_000
    assert cfg.limits.chunk_tokens == 500
    assert cfg.limits.chunk_overlap_tokens == 50
    assert cfg.limits.max_retries == 3
    assert cfg.limits.hash_algo == "blake3"
    assert cfg.limits.max_file_size == 2_000_000_000
    assert cfg.deep.priority == ["image", "audio", "video"]
    assert cfg.deep.newest_first is True
    assert cfg.deep.video_frames_per_scene == 2
    assert cfg.deep.video_fallback_interval_s == 10.0
    assert (cfg.deep.whisper_device, cfg.deep.whisper_compute_type) == ("cuda", "float16")
    assert cfg.deep.prefetch_files == 4
    assert cfg.deep.video_frame_workers == 4
    assert cfg.deep.video_max_scenes == 40
    assert cfg.deep.video_dedup_frames is True
    assert cfg.deep.video_dedup_distance == 6
    assert cfg.deep.neighbor_context == 3
    assert cfg.deep.defer_video_summaries is True
    assert cfg.deep.video_caption_workers == 1
    assert cfg.deep.transcript_workers == 2
    assert cfg.deep.summary_workers == 1


def test_empty_sections_load_defaults(tmp_path):
    cfg = _load_text(tmp_path, "limits:\ndeep:\n")
    assert cfg.limits.chunk_tokens == 500
    assert cfg.deep.transcript_workers == 2


def test_default_config_round_trips_through_save(tmp_path):
    cfg = _load(tmp_path)
    cfg.save()
    reloaded = load_config(cfg.config_path)
    assert reloaded.limits == cfg.limits
    assert reloaded.deep == cfg.deep


def test_non_default_values_round_trip_through_save(tmp_path):
    cfg = _load(
        tmp_path,
        limits={
            "text_size_cap": 5000,
            "chunk_tokens": 200,
            "chunk_overlap_tokens": 20,
            "max_retries": 5,
            "hash_algo": "sha256",
            "max_file_size": 123456,
        },
        deep={
            "priority": ["video", "audio"],
            "newest_first": False,
            "video_frames_per_scene": 1,
            "video_fallback_interval_s": 2.5,
            "whisper_device": "cpu",
            "whisper_compute_type": "int8",
            "prefetch_files": 0,
            "video_frame_workers": 2,
            "video_max_scenes": 0,
            "video_dedup_frames": False,
            "video_dedup_distance": 0,
            "neighbor_context": 0,
            "defer_video_summaries": False,
            "video_caption_workers": 3,
            "transcript_workers": 5,
            "summary_workers": 4,
        },
    )
    cfg.save()
    reloaded = load_config(cfg.config_path)
    assert reloaded.limits == cfg.limits
    assert reloaded.deep == cfg.deep
