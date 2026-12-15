"""Audio transcription with faster-whisper (CUDA), tier 2.

Whisper models are loaded lazily and cached at module level, one instance per
(name, device, compute_type), so repeated files in one `deep` run reuse them.
The cache is lock-guarded: the deep worker transcribes on a background CPU
thread while the main thread may transcribe inline on the configured device,
and the two must never race the cache or share a swapped-out instance.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from ..failures import RunStop
from ..util import format_ts

log = logging.getLogger("file_index.extractors.audio")

VERSION = "whisper-large-v3-1.0"


FASTER_WHISPER_MISSING = (
    "faster-whisper is not installed in this environment "
    "(`pip install faster-whisper`); transcription cannot run."
)
FFMPEG_MISSING = "ffmpeg is not installed (`sudo apt install ffmpeg`); audio cannot be extracted."


class TranscriberUnavailable(RunStop):
    """Transcription cannot run at all (faster-whisper or ffmpeg missing, the
    Whisper model cannot load), so every audio and video file would fail."""


_models: dict[tuple, object] = {}
_models_lock = threading.Lock()


def _get_model(name: str, device: str, compute_type: str, num_workers: int = 1):
    key = (name, device, compute_type, num_workers)
    with _models_lock:
        model = _models.get(key)
        if model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as e:
                raise TranscriberUnavailable(FASTER_WHISPER_MISSING) from e

            log.info("loading faster-whisper %s on %s (%s)", name, device, compute_type)
            try:
                try:
                    model = WhisperModel(
                        name, device=device, compute_type=compute_type, num_workers=num_workers
                    )
                except Exception as e:  # fall back to CPU if CUDA is broken
                    if device == "cpu":
                        raise
                    log.warning("whisper on %s failed (%s); falling back to cpu int8", device, e)
                    model = WhisperModel(
                        name, device="cpu", compute_type="int8", num_workers=num_workers
                    )
            except Exception as e:
                raise TranscriberUnavailable(f"could not load whisper model '{name}': {e}") from e
            # A fallback is cached under the requested key on purpose: repeated
            # requests for the broken device reuse it instead of retrying CUDA.
            _models[key] = model
        return model


def transcribe(
    path: Path,
    model_name: str = "large-v3",
    device: str = "cuda",
    compute_type: str = "float16",
    num_workers: int = 1,
) -> dict:
    """Returns {language, duration, segments: [{start, end, text}], text}.

    `num_workers` > 1 lets concurrent transcribe() calls from different
    threads actually run in parallel (ctranslate2 workers share the model
    weights); with 1 they serialize on the single worker."""
    model = _get_model(model_name, device, compute_type, num_workers)
    segments_iter, info = model.transcribe(str(path), vad_filter=True)
    segments = [
        {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
        for s in segments_iter
    ]
    return {
        "language": info.language,
        "duration": round(info.duration, 2),
        "segments": segments,
        "text": " ".join(s["text"] for s in segments),
    }


def format_transcript(segments: list[dict]) -> str:
    """Human-readable timestamped transcript for storage/FTS."""
    lines = []
    for s in segments:
        lines.append(f"[{format_ts(s['start'])} - {format_ts(s['end'])}] {s['text']}")
    return "\n".join(lines)
