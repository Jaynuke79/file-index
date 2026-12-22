"""Settings edits and filesystem browsing for the web control panel.

Every mutation goes through `update_config` — the same writer CLI `exclude`
uses — so each edit applies to the file as it is now (a CLI edit made while
the browser was open is kept), and browse's in-memory config is refreshed to
match what was written.
"""

from __future__ import annotations

import os
import unicodedata
from collections.abc import Callable
from pathlib import Path

from .config import Config, ConfigError, parse_deep, parse_limits, update_config

# Fields the UI may set. Anything absent here is not editable from the
# browser, so a stray key cannot reach the config. Values are validated by the
# loader's own parsers, so the browser can never save what load_config refuses.
DEEP_FIELDS = (
    "newest_first",
    "video_frames_per_scene",
    "video_fallback_interval_s",
    "whisper_device",
    "whisper_compute_type",
    "prefetch_files",
    "video_frame_workers",
    "video_max_scenes",
    "video_dedup_frames",
    "video_dedup_distance",
    "neighbor_context",
    "defer_video_summaries",
)
MODEL_FIELDS = ("agent", "vision", "embed")
LIMIT_FIELDS = (
    "text_size_cap",
    "chunk_tokens",
    "chunk_overlap_tokens",
    "max_retries",
    "max_file_size",
)
EDITABLE = {"models": MODEL_FIELDS, "limits": LIMIT_FIELDS, "deep": DEEP_FIELDS}
# Shown but set in config.yaml only: the Ollama URL decides where indexed
# content is sent, and a Whisper name can be a remote repo id to download.
READONLY = {"models": ("ollama_url", "whisper")}
SECTION_PARSERS: dict[str, Callable[[dict], object]] = {
    "limits": parse_limits,
    "deep": parse_deep,
}


class SettingsError(ValueError):
    """A rejected edit, with a message meant for the user."""


def settings_payload(cfg: Config) -> dict:
    """Everything the settings view renders."""
    d = cfg.to_dict()
    return {
        "config_path": str(cfg.config_path),
        "data_dir": str(cfg.data_dir),
        "roots": d["roots"],
        "excludes": d["excludes"],
        "models": d["models"],
        "limits": d["limits"],
        "deep": d["deep"],
        "editable": {
            "deep": sorted(DEEP_FIELDS),
            "models": list(MODEL_FIELDS),
            "limits": sorted(LIMIT_FIELDS),
        },
        "readonly": {section: list(keys) for section, keys in READONLY.items()},
    }


_INVISIBLE_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})


def _model_name(key: str, value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or any(unicodedata.category(c) in _INVISIBLE_CATEGORIES for c in value)
    ):
        raise SettingsError(
            f"{key} must be a non-empty name without surrounding spaces or invisible "
            "or control characters"
        )
    return value


def _edit(cfg: Config, change: Callable[[Config], None]) -> None:
    try:
        update_config(cfg.config_path, change, sync=cfg)
    except ConfigError as e:
        raise SettingsError(str(e)) from e


def add_root(cfg: Config, raw: str) -> str:
    """Whitelist another directory. Returns the resolved path."""
    if not raw or not raw.strip():
        raise SettingsError("no directory given")
    p = Path(raw).expanduser()
    try:
        p = p.resolve()
    except OSError as e:
        raise SettingsError(f"{raw}: {e}") from e
    if not p.is_dir():
        raise SettingsError(f"{p} is not a directory")
    if not os.access(p, os.R_OK | os.X_OK):
        raise SettingsError(f"{p} is not readable")

    def add(fresh: Config) -> None:
        existing = [Path(r).expanduser().resolve() for r in map(str, fresh.roots)]
        if p in existing:
            raise SettingsError(f"{p} is already indexed")
        # Adding a parent of an existing root would double-index the child.
        for e in existing:
            if p == e or p in e.parents:
                raise SettingsError(f"{p} already contains indexed root {e}")
            if e in p.parents:
                raise SettingsError(f"{p} is already covered by indexed root {e}")
        fresh.roots = [*fresh.roots, p]

    _edit(cfg, add)
    return str(p)


def remove_root(cfg: Config, raw: str) -> str:
    """Stop indexing a directory. Already-indexed files are left in the index —
    `exclude` or `purge` remove those, and this stays reversible."""
    target = Path(raw).expanduser()
    removed: list[str] = []

    def remove(fresh: Config) -> None:
        kept = []
        for r in fresh.roots:
            rp = Path(str(r)).expanduser()
            if rp == target or str(rp) == str(target):
                removed.append(str(rp))
            else:
                kept.append(r)
        if not removed:
            raise SettingsError(f"{raw} is not an indexed root")
        if not kept:
            raise SettingsError(
                "at least one root is required — add another before removing this one"
            )
        fresh.roots = kept

    _edit(cfg, remove)
    return removed[0]


def add_exclude(cfg: Config, pattern: str) -> str:
    from .crawler import exclude_pattern

    if not pattern or not pattern.strip():
        raise SettingsError("no pattern given")
    norm = exclude_pattern(pattern.strip())

    def add(fresh: Config) -> None:
        if norm in fresh.excludes:
            raise SettingsError(f"{norm} is already excluded")
        fresh.excludes = [*fresh.excludes, norm]

    _edit(cfg, add)
    return norm


def remove_exclude(cfg: Config, pattern: str) -> str:
    def remove(fresh: Config) -> None:
        if pattern not in fresh.excludes:
            raise SettingsError(f"{pattern} is not in the exclude list")
        fresh.excludes = [p for p in fresh.excludes if p != pattern]

    _edit(cfg, remove)
    return pattern


def update_section(cfg: Config, section: str, patch: dict) -> dict:
    """Apply a validated patch to models/limits/deep. Returns what changed."""
    if not isinstance(patch, dict):
        raise SettingsError("expected an object of field -> value")
    if section not in EDITABLE:
        raise SettingsError(f"unknown settings section {section!r}")
    for key in patch:
        if key not in EDITABLE[section]:
            raise SettingsError(f"{section}.{key} is not editable")

    changes: dict = {}

    def apply(fresh: Config) -> None:
        target = getattr(fresh, section)
        if section == "models":
            values = {k: _model_name(f"models.{k}", v) for k, v in patch.items()}
        else:
            parsed = SECTION_PARSERS[section]({**fresh.to_dict()[section], **patch})
            values = {k: getattr(parsed, k) for k in patch}
        for key, val in values.items():
            if getattr(target, key) != val:
                changes[key] = val
                setattr(target, key, val)

    _edit(cfg, apply)
    return changes


def list_directory(raw: str | None) -> dict:
    """Directory listing for the root picker: subdirectories only, never file
    contents. Used to choose a folder to index, so it is deliberately not
    limited to the existing roots — but it returns names, not data."""
    try:
        p = (Path(raw).expanduser() if raw else Path.home()).resolve()
        is_dir = p.is_dir()
    except (OSError, RuntimeError, ValueError) as e:
        raise SettingsError(f"{raw!r} is not a usable directory path: {e}") from e
    if not is_dir:
        raise SettingsError(f"{p} is not a directory")
    entries = []
    try:
        with os.scandir(p) as it:
            for e in it:
                if e.name.startswith("."):
                    continue
                try:
                    if e.is_dir(follow_symlinks=False):
                        entries.append(e.name)
                except OSError:
                    continue
    except PermissionError as e:
        raise SettingsError(f"{p} is not readable") from e
    entries.sort(key=str.lower)
    return {
        "path": str(p),
        "parent": str(p.parent) if p.parent != p else None,
        "dirs": entries[:1000],
        "truncated": len(entries) > 1000,
    }
