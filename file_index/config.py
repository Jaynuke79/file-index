"""Configuration loading and validation.

All tunables — model names, roots, excludes, caps — live in config.yaml so they
can be swapped without code changes.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import fcntl
import logging
import math
import os
import re
import stat
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

DEFAULT_CONFIG_DIR = Path(
    os.environ.get("FILE_INDEX_CONFIG_DIR", "~/.config/file-index")
).expanduser()
DEFAULT_CONFIG_PATH = DEFAULT_CONFIG_DIR / "config.yaml"
DEFAULT_DATA_DIR = Path(
    os.environ.get("FILE_INDEX_DATA_DIR", "~/.local/share/file-index")
).expanduser()

DEFAULT_EXCLUDES = [
    "**/node_modules/**",
    "**/.git/**",
    "**/venv/**",
    "**/.venv/**",
    "**/__pycache__/**",
    "**/.cache/**",
    "**/cache/**",
    "**/.tox/**",
    "**/.mypy_cache/**",
    "**/.pytest_cache/**",
    "**/dist/**",
    "**/build/**",
    "**/*.pyc",
]


@dataclass
class ModelsConfig:
    agent: str = "qwen3:30b-a3b"
    vision: str = "qwen2.5vl:32b"
    embed: str = "nomic-embed-text"
    whisper: str = "large-v3"  # faster-whisper model name, not Ollama
    ollama_url: str = "http://localhost:11434"
    # Context window requested for agent calls (ask/organize). Their prompts
    # carry directory listings, content hints, and tool results, which
    # overflow a caption-sized server default (OLLAMA_CONTEXT_LENGTH) — an
    # overflowed prompt makes the model return an empty response.
    agent_num_ctx: int = 32768


@dataclass
class LimitsConfig:
    text_size_cap: int = 1_000_000  # bytes of extracted text stored per file
    chunk_tokens: int = 500
    chunk_overlap_tokens: int = 50
    max_retries: int = 3
    hash_algo: str = "blake3"  # or "sha256"
    max_file_size: int = 2_000_000_000  # skip hashing files above this (2 GB)


@dataclass
class DeepConfig:
    # Priority order for tier-2 work; earlier = processed first.
    priority: list[str] = field(default_factory=lambda: ["image", "audio", "video"])
    newest_first: bool = True
    video_frames_per_scene: int = 2
    video_fallback_interval_s: float = 10.0
    whisper_device: str = "cuda"
    whisper_compute_type: str = "float16"
    # CPU work (image transcode/downscale, video scene detection) for upcoming
    # queue items runs in background threads while the GPU processes the
    # current file. 0 disables prefetching.
    prefetch_files: int = 4
    # Parallel ffmpeg frame/audio extractions per video while the VLM captions.
    video_frame_workers: int = 4
    # Videos with more detected scenes than this are sampled down to this many,
    # evenly spread across the timeline. 0 = caption every scene.
    video_max_scenes: int = 40
    # Skip VLM captioning of frames that are near-duplicates (perceptual hash)
    # of frames already captioned in the same video — common in gameplay and
    # screen recordings.
    video_dedup_frames: bool = True
    # Hamming distance between frame perceptual hashes below which a frame is
    # considered a near-duplicate of one already captioned. Higher = more
    # aggressive skipping (cheaper, coarser); 0 skips only identical frames.
    video_dedup_distance: int = 6
    # When deep-processing a video, feed the captioner/summarizer the summaries
    # of up to this many already-indexed videos from the same folder, so a
    # folder of similar clips (same game, same people) is understood as such.
    # 0 disables.
    neighbor_context: int = 3
    # Defer summaries to an end-of-run sweep: all captioning runs with the
    # vision model resident, then all summaries run with the agent model
    # loaded once — instead of a ~15 s vision<->agent VRAM swap per file.
    # Also keeps Whisper on the background CPU thread. Applies to audio as
    # well as video (the name predates audio joining the same pipeline);
    # disabling it restores fully inline per-file processing.
    defer_video_summaries: bool = True
    # Concurrent VLM caption requests per video. Values > 1 only pay off when
    # the Ollama server allows parallel requests (OLLAMA_NUM_PARALLEL >= this);
    # otherwise the extra requests just queue server-side, which is harmless.
    video_caption_workers: int = 1
    # Background Whisper transcriptions running at once. Each active job uses
    # a few CPU cores; the model weights are shared between them.
    transcript_workers: int = 2
    # Concurrent agent-model summary generations in the end-of-run sweep.
    # Same OLLAMA_NUM_PARALLEL caveat as video_caption_workers.
    summary_workers: int = 1


@dataclass
class Config:
    roots: list[Path] = field(default_factory=list)
    excludes: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDES))
    models: ModelsConfig = field(default_factory=ModelsConfig)
    limits: LimitsConfig = field(default_factory=LimitsConfig)
    deep: DeepConfig = field(default_factory=DeepConfig)
    data_dir: Path = field(default_factory=lambda: DEFAULT_DATA_DIR)
    # Where save() writes. load_config() sets it to the file it read, so a
    # Config constructed in tests can never clobber the user's real config.
    config_path: Path = field(default_factory=lambda: DEFAULT_CONFIG_PATH)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "index.db"

    @property
    def audit_log_path(self) -> Path:
        return self.data_dir / "audit.log"

    @property
    def log_path(self) -> Path:
        return self.data_dir / "file-index.log"

    def is_within_roots(self, path: Path) -> bool:
        """Hard safety check: is `path` inside a whitelisted root?"""
        try:
            resolved = path.resolve()
        except OSError:
            return False
        for root in self.roots:
            try:
                resolved.relative_to(root.resolve())
                return True
            except ValueError:
                continue
        return False

    def to_dict(self) -> dict:
        return {
            "roots": [str(r) for r in self.roots],
            "excludes": self.excludes,
            "data_dir": str(self.data_dir),
            "models": {
                "agent": self.models.agent,
                "vision": self.models.vision,
                "embed": self.models.embed,
                "whisper": self.models.whisper,
                "ollama_url": self.models.ollama_url,
                "agent_num_ctx": self.models.agent_num_ctx,
            },
            "limits": {
                "text_size_cap": self.limits.text_size_cap,
                "chunk_tokens": self.limits.chunk_tokens,
                "chunk_overlap_tokens": self.limits.chunk_overlap_tokens,
                "max_retries": self.limits.max_retries,
                "hash_algo": self.limits.hash_algo,
                "max_file_size": self.limits.max_file_size,
            },
            "deep": {
                "priority": self.deep.priority,
                "newest_first": self.deep.newest_first,
                "video_frames_per_scene": self.deep.video_frames_per_scene,
                "video_fallback_interval_s": self.deep.video_fallback_interval_s,
                "whisper_device": self.deep.whisper_device,
                "whisper_compute_type": self.deep.whisper_compute_type,
                "prefetch_files": self.deep.prefetch_files,
                "video_frame_workers": self.deep.video_frame_workers,
                "video_max_scenes": self.deep.video_max_scenes,
                "video_dedup_frames": self.deep.video_dedup_frames,
                "video_dedup_distance": self.deep.video_dedup_distance,
                "neighbor_context": self.deep.neighbor_context,
                "defer_video_summaries": self.deep.defer_video_summaries,
                "video_caption_workers": self.deep.video_caption_workers,
                "transcript_workers": self.deep.transcript_workers,
                "summary_workers": self.deep.summary_workers,
            },
        }

    def save(self, path: Path | None = None) -> Path:
        """Replace the whole file with this config, without reading what is
        there. Only for creating a config (`init`, tests): every edit of an
        existing config goes through `update_config`, which re-reads first."""
        path = path or self.config_path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise ConfigError(f"Cannot create config directory {path.parent}: {e}") from e
        _check_lists(self)
        text = _dump(self)
        _parse(yaml.safe_load(text), path, check_dirs=False)
        target = os.path.realpath(path)
        with _config_lock(os.path.dirname(target)) as dir_fd:
            _replace_file(target, text, _mode_of(target, NEW_CONFIG_MODE), dir_fd)
        return path


class ConfigError(Exception):
    pass


AGENT_NUM_CTX_MIN = 512
AGENT_NUM_CTX_MAX = 1_048_576


def _parse_agent_num_ctx(value: object) -> int:
    allowed = f"an integer between {AGENT_NUM_CTX_MIN} and {AGENT_NUM_CTX_MAX}"
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ConfigError(f"models.agent_num_ctx must be {allowed}, got {value!r}")
    if isinstance(value, str):
        text = value.strip()
        if not (text.isascii() and text.isdigit()):
            raise ConfigError(f"models.agent_num_ctx must be {allowed}, got {value!r}")
        value = int(text)
    if not AGENT_NUM_CTX_MIN <= value <= AGENT_NUM_CTX_MAX:
        raise ConfigError(f"models.agent_num_ctx must be {allowed}, got {value!r}")
    return value


WORKERS_MAX = 64
HASH_ALGOS = ("blake3", "sha256")
WHISPER_DEVICES = ("cuda", "cpu", "auto")
WHISPER_COMPUTE_TYPES = (
    "default",
    "auto",
    "int8",
    "int8_float16",
    "int8_float32",
    "int8_bfloat16",
    "int16",
    "float16",
    "bfloat16",
    "float32",
)
PRIORITY_KINDS = ("image", "audio", "video", "pdf_scan")
DEDUP_DISTANCE_MAX = 64
NEIGHBOR_CONTEXT_MAX = 100
FALLBACK_INTERVAL_MAX_S = 86_400.0

_DECIMAL = re.compile(r"[0-9]+(\.[0-9]+)?")


def _bounded_int(key: str, value: object, low: int, high: int | None = None) -> int:
    allowed = f"an integer >= {low}" if high is None else f"an integer between {low} and {high}"
    error = ConfigError(f"{key} must be {allowed}, got {value!r}")
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise error
    if isinstance(value, str):
        text = value.strip()
        if not (text.isascii() and text.isdigit()):
            raise error
        value = int(text)
    if value < low or (high is not None and value > high):
        raise error
    return value


def _bounded_float(key: str, value: object, low_exclusive: float, high: float) -> float:
    allowed = f"a number greater than {low_exclusive:g} and at most {high:g}"
    error = ConfigError(f"{key} must be {allowed}, got {value!r}")
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise error
    if isinstance(value, str):
        text = value.strip()
        if not _DECIMAL.fullmatch(text):
            raise error
        value = text
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise error from None
    if not math.isfinite(number) or not low_exclusive < number <= high:
        raise error
    return number


def _strict_bool(key: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{key} must be true or false (an unquoted YAML boolean), got {value!r}")
    return value


def _choice(key: str, value: object, options: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in options:
        raise ConfigError(f"{key} must be one of {', '.join(options)}, got {value!r}")
    return value


def _parse_priority(value: object) -> list[str]:
    allowed = f"a list of distinct kinds from {', '.join(PRIORITY_KINDS)}"
    if not isinstance(value, list):
        raise ConfigError(f"deep.priority must be {allowed}, got {value!r}")
    for kind in value:
        if not isinstance(kind, str) or kind not in PRIORITY_KINDS:
            raise ConfigError(f"deep.priority must be {allowed}, got {value!r}")
    if len(set(value)) != len(value):
        raise ConfigError(f"deep.priority must be {allowed}, got {value!r}")
    return list(value)


def _section(raw: dict, name: str) -> dict:
    section = raw.get(name)
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise ConfigError(f"{name} must be a mapping, got {section!r}")
    return section


def _string_list(key: str, value: object) -> list[str]:
    error = ConfigError(f"{key} must be a list of non-empty strings, got {value!r}")
    if not isinstance(value, list):
        raise error
    for item in value:
        if not isinstance(item, str) or not item.strip() or "\x00" in item:
            raise error
    return list(value)


def _read_raw(path: Path) -> dict:
    try:
        with open(path) as f:
            raw = yaml.safe_load(f)
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = f" at line {mark.line + 1}" if mark is not None else ""
        problem = getattr(e, "problem", None) or "parse error"
        raise ConfigError(f"Config at {path} is not valid YAML{where}: {problem}") from e
    except UnicodeDecodeError as e:
        raise ConfigError(f"Config at {path} is not valid UTF-8 text") from e
    except OSError as e:
        raise ConfigError(f"Cannot read config at {path}: {e.strerror or e}") from e
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Config at {path} must be a mapping, got {type(raw).__name__}")
    return raw


def load_config(path: Path | None = None) -> Config:
    path = path or DEFAULT_CONFIG_PATH
    if not path.exists():
        raise ConfigError(f"No config found at {path}. Run `file-index init` first.")
    cfg = _parse(_read_raw(path), path)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    return cfg


def _parse(raw: dict, path: Path, check_dirs: bool = True) -> Config:
    cfg = Config()
    cfg.config_path = path
    cfg.roots = [Path(r).expanduser() for r in _string_list("roots", raw.get("roots", []))]
    if not cfg.roots:
        raise ConfigError(f"Config at {path} has no whitelisted roots.")
    if check_dirs:
        for r in cfg.roots:
            if not r.is_dir():
                raise ConfigError(f"Whitelisted root does not exist or is not a directory: {r}")
    cfg.excludes = _string_list("excludes", raw.get("excludes", list(DEFAULT_EXCLUDES)))
    cfg.data_dir = Path(raw.get("data_dir", str(DEFAULT_DATA_DIR))).expanduser()

    m = raw.get("models", {})
    cfg.models = ModelsConfig(
        agent=m.get("agent", cfg.models.agent),
        vision=m.get("vision", cfg.models.vision),
        embed=m.get("embed", cfg.models.embed),
        whisper=m.get("whisper", cfg.models.whisper),
        ollama_url=m.get("ollama_url", cfg.models.ollama_url),
        agent_num_ctx=_parse_agent_num_ctx(m.get("agent_num_ctx", cfg.models.agent_num_ctx)),
    )
    cfg.limits = parse_limits(_section(raw, "limits"))
    cfg.deep = parse_deep(_section(raw, "deep"))
    return cfg


def parse_limits(li: dict) -> LimitsConfig:
    limits = LimitsConfig()
    chunk_tokens = _bounded_int(
        "limits.chunk_tokens", li.get("chunk_tokens", limits.chunk_tokens), 1
    )
    overlap = _bounded_int(
        "limits.chunk_overlap_tokens",
        li.get("chunk_overlap_tokens", limits.chunk_overlap_tokens),
        0,
    )
    if overlap >= chunk_tokens:
        raise ConfigError(
            f"limits.chunk_overlap_tokens must be less than limits.chunk_tokens "
            f"({chunk_tokens}), got {li.get('chunk_overlap_tokens', limits.chunk_overlap_tokens)!r}"
        )
    return LimitsConfig(
        text_size_cap=_bounded_int(
            "limits.text_size_cap", li.get("text_size_cap", limits.text_size_cap), 1
        ),
        chunk_tokens=chunk_tokens,
        chunk_overlap_tokens=overlap,
        max_retries=_bounded_int(
            "limits.max_retries", li.get("max_retries", limits.max_retries), 1
        ),
        hash_algo=_choice("limits.hash_algo", li.get("hash_algo", limits.hash_algo), HASH_ALGOS),
        max_file_size=_bounded_int(
            "limits.max_file_size", li.get("max_file_size", limits.max_file_size), 1
        ),
    )


def parse_deep(d: dict) -> DeepConfig:
    deep = DeepConfig()

    def deep_int(key: str, low: int, high: int | None = None) -> int:
        return _bounded_int(f"deep.{key}", d.get(key, getattr(deep, key)), low, high)

    def deep_bool(key: str) -> bool:
        return _strict_bool(f"deep.{key}", d.get(key, getattr(deep, key)))

    return DeepConfig(
        priority=_parse_priority(d.get("priority", deep.priority)),
        newest_first=deep_bool("newest_first"),
        video_frames_per_scene=deep_int("video_frames_per_scene", 1, 2),
        video_fallback_interval_s=_bounded_float(
            "deep.video_fallback_interval_s",
            d.get("video_fallback_interval_s", deep.video_fallback_interval_s),
            0.0,
            FALLBACK_INTERVAL_MAX_S,
        ),
        whisper_device=_choice(
            "deep.whisper_device",
            d.get("whisper_device", deep.whisper_device),
            WHISPER_DEVICES,
        ),
        whisper_compute_type=_choice(
            "deep.whisper_compute_type",
            d.get("whisper_compute_type", deep.whisper_compute_type),
            WHISPER_COMPUTE_TYPES,
        ),
        prefetch_files=deep_int("prefetch_files", 0, WORKERS_MAX),
        video_frame_workers=deep_int("video_frame_workers", 1, WORKERS_MAX),
        video_max_scenes=deep_int("video_max_scenes", 0),
        video_dedup_frames=deep_bool("video_dedup_frames"),
        video_dedup_distance=deep_int("video_dedup_distance", 0, DEDUP_DISTANCE_MAX),
        neighbor_context=deep_int("neighbor_context", 0, NEIGHBOR_CONTEXT_MAX),
        defer_video_summaries=deep_bool("defer_video_summaries"),
        video_caption_workers=deep_int("video_caption_workers", 1, WORKERS_MAX),
        transcript_workers=deep_int("transcript_workers", 1, WORKERS_MAX),
        summary_workers=deep_int("summary_workers", 1, WORKERS_MAX),
    )


NEW_CONFIG_MODE = 0o600
LOCK_TIMEOUT_S = 10.0
BOUND_AT_START = frozenset({"data_dir"})


def _check_lists(cfg: Config) -> None:
    """to_dict() would turn a roots string into a valid-looking list of
    characters, so the types are checked before dumping, not after."""
    roots = cfg.roots
    if not isinstance(roots, list) or not all(isinstance(r, (str, Path)) for r in roots):
        raise ConfigError(f"roots must be a list of non-empty strings, got {roots!r}")
    _string_list("excludes", cfg.excludes)


def _dump(cfg: Config) -> str:
    return yaml.safe_dump(cfg.to_dict(), sort_keys=False)


def _mode_of(target: str, default: int) -> int:
    try:
        return stat.S_IMODE(os.stat(target).st_mode)
    except FileNotFoundError:
        return default
    except OSError as e:
        raise ConfigError(f"Cannot stat config at {target}: {e.strerror or e}") from e


@contextlib.contextmanager
def _config_lock(directory: str) -> Iterator[int]:
    """Exclusive flock on the config's directory. Locking the directory, not
    the file, survives os.replace swapping the file's inode and leaves no lock
    file behind. Separate open()s conflict, so this serializes threads of one
    process (browse) as well as separate processes (CLI)."""
    timeout = LOCK_TIMEOUT_S
    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except OSError as e:
        raise ConfigError(f"Cannot open config directory {directory}: {e.strerror or e}") from e
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise ConfigError(
                        f"Timed out after {timeout:g}s waiting for another config write in "
                        f"{directory}"
                    ) from None
                time.sleep(0.05)
            except OSError as e:
                raise ConfigError(f"Cannot lock config directory {directory}: {e}") from e
        yield fd
    finally:
        os.close(fd)


def _replace_file(target: str, text: str, mode: int, dir_fd: int) -> None:
    """Atomic replace. Needs a writable directory; owner, group, hard links
    and extended attributes of the old file are not carried over."""
    directory, name = os.path.split(target)
    try:
        fd, tmp = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=directory)
    except OSError as e:
        raise ConfigError(f"Cannot write config in {directory}: {e.strerror or e}") from e
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fchmod(f.fileno(), mode)
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except BaseException as e:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        if isinstance(e, OSError):
            raise ConfigError(f"Cannot write config at {target}: {e.strerror or e}") from e
        raise
    # The new file is already in place here, so a failed directory fsync is
    # logged rather than reported as a failed write.
    try:
        os.fsync(dir_fd)
    except OSError as e:
        if e.errno not in (errno.EINVAL, errno.EBADF):
            log.warning("config written but directory fsync failed: %s", e)


def update_config(
    path: Path, fn: Callable[[Config], None], *, sync: Config | None = None
) -> Config:
    """Apply one change to the config file and return what is now on disk.

    Under the directory lock: re-read the file, let `fn` change the fresh
    copy, validate the result exactly as it will be written, then write a
    temporary file beside it, fsync it and os.replace it over the old one,
    keeping the file mode. Any exception from `fn` (passed through as is),
    validation or the read, lock or write (as ConfigError) leaves the old file
    byte-identical. Roots are not required to exist here, so a root that
    vanished from disk can still be removed. `sync`, if given, is updated in
    place to the result while the lock is still held, except `data_dir`: the
    caller's index and caches stay bound to the one it started with."""
    target = os.path.realpath(path)
    with _config_lock(os.path.dirname(target)) as dir_fd:
        if not os.path.exists(target):
            raise ConfigError(f"No config found at {path}. Run `file-index init` first.")
        fresh = _parse(_read_raw(Path(target)), path, check_dirs=False)
        before = _dump(fresh)
        fn(fresh)
        _check_lists(fresh)
        text = _dump(fresh)
        result = _parse(yaml.safe_load(text), path, check_dirs=False)
        if text != before:
            _replace_file(target, text, _mode_of(target, NEW_CONFIG_MODE), dir_fd)
        if sync is not None:
            for f in dataclasses.fields(Config):
                if f.name not in BOUND_AT_START:
                    setattr(sync, f.name, getattr(result, f.name))
    return result
