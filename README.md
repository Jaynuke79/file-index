# file-index

Fully local filesystem content indexer: crawls whitelisted directories, extracts
semantic content from text, code, PDFs, office docs, images, audio, and video,
builds a hybrid keyword (FTS5) + vector (sqlite-vec) index, and exposes an agent
CLI for natural-language search and organization proposals.

**No data leaves the machine.** All models run locally via Ollama and
faster-whisper (CUDA).

## Requirements

- Linux, Python 3.11+, NVIDIA GPU recommended (Whisper + big models)
- [Ollama](https://ollama.com) running locally (`ollama serve`)
- `ffmpeg` (`sudo apt install ffmpeg`) for audio/video. `deep` stops before touching
  any file while audio/video is queued and ffmpeg or faster-whisper is missing.
- Models (pulled on demand by `init`): `qwen3:30b-a3b` (agent),
  `qwen2.5vl:32b` (vision), `nomic-embed-text` (embeddings).
  Whisper `large-v3` weights are downloaded by faster-whisper on first use.

## Install

```bash
cd file-index
python3 -m venv .venv
.venv/bin/pip install -e ".[deep,dev]"
```

First run, end to end:

```bash
file-index init                 # pick roots, pull models
file-index scan                 # minutes: text + metadata, search works after this
file-index search "tax 2024"
file-index deep                 # hours: images, audio, video (ctrl-c safe, resumable)
file-index browse               # look at what it found
```

To keep the index current, run `file-index watch` or install the user unit in
[`systemd/file-index-watch.service`](systemd/file-index-watch.service); `deep`
stays manual so it never competes for the GPU unattended.

## Usage

```bash
file-index init              # interactive: choose roots/excludes, verify Ollama+models
file-index scan              # tier 1: crawl + text extraction + keyword/vector index
file-index search "tax 2024" # hybrid search (works right after scan)
file-index deep              # tier 2: VLM images, scanned PDFs, Whisper, video pipeline
file-index ask "where are my insurance documents?"
file-index organize ~/Downloads            # prints a plan, changes nothing
file-index organize ~/Downloads --apply    # applies moves/renames after confirmation
file-index browse            # local web UI: gallery + captions, search, control panel
file-index exclude PATTERN   # dir, file, or glob: out of index + future scans (disk untouched)
file-index reindex           # re-extract stages whose extractor or model changed
file-index purge             # erase indexed data of removed/excluded files for good
file-index retry             # re-queue tier-2 items that ended failed (--path/--error/--kind)
file-index status            # queue stats, per-type counts, failures
file-index watch             # incremental watcher (or install the systemd unit)
```

`deep` is safe to interrupt (ctrl-c or `kill`): it finishes the current file,
checkpoints, and unloads all Ollama models so the GPU is immediately free for
other work (send the signal twice to skip the current file). It resumes
exactly where it left off. Once the queue drains, `deep` ends by pre-building
browser video previews (the same cache `browse` warms in the background — see
[Configuration](#configuration)), CPU-only work that is likewise ctrl-c safe
and resumable. Re-running `scan` with no changes is
near-instant (size+mtime short-circuit, content-hash verification on change).

If Ollama is unreachable, `deep` does not burn a file's retries: the file is
parked with a growing delay (30 s doubling up to an hour) and the run stops
after three outages in a row, exiting 1 with the reason. A missing Whisper
install stops the run before any file is touched. Nothing is marked `failed`
by an outage; `file-index retry --waiting` releases parked files now, and
`file-index retry` re-queues files that did end `failed`, resuming each at the
stage its stored results allow.

`deep` overlaps CPU and GPU work: while the GPU runs the current file's models,
background threads prepare the next files (image transcode/downscale, video
scene detection — `deep.prefetch_files`, default 4), and within a video, ffmpeg
frame/audio extraction runs on `deep.video_frame_workers` threads (default 4)
while the VLM captions. Note that a stop may additionally wait for an in-flight
prefetch (at most one scene detection) to finish.

Whisper transcription runs on a background thread: after a video's captions
are stored it moves to a `pending_transcript` queue state, the GPU immediately
starts the next video's captions, and the transcript is stored as it finishes.
Audio files use the same path — they do no work on the critical path at all,
so a folder of podcasts never interrupts the vision-resident phase of a run.
Background transcription always uses CPU (int8) regardless of
`deep.whisper_device` — it is off the critical path, and Whisper grabbing VRAM
first pushes the vision model into partial CPU offload, slowing every caption
~30x. Ollama models are pinned in VRAM for the whole run (`keep_alive`) and
unloaded at the end.

Video and audio summaries are deferred to an end-of-run sweep
(`deep.defer_video_summaries`, default true): every video's scene captions and
transcript are stored (and searchable) immediately, then all summaries run with
the agent model loaded once — avoiding a ~15 s vision↔agent VRAM swap per
file. Interrupting mid-run is still safe: pending transcripts and summaries
persist in the queue and the next `deep` run picks them up; a failed summary
retries without redoing captions.

VLM work per video is bounded: scene-heavy videos are sampled down to
`deep.video_max_scenes` scenes (default 40, evenly spread; 0 = no cap), and
frames that are near-duplicates of already-captioned ones (perceptual hash —
common in gameplay/screen recordings) are skipped
(`deep.video_dedup_frames`). Every frame is downscaled to the vision model's
input limit during extraction; beyond it the encoder OOMs on a 32 GB GPU.

### Tuning captioning throughput

Captioning dominates `deep` — roughly `scenes x frames_per_scene x ~9 s` per
video — so these knobs trade visual detail for wall-clock. Measured over 3532
already-captioned videos (32747 captions, 9.3/video):

| Setting | Effect |
|---|---|
| `deep.video_frames_per_scene: 1` | 6.2 captions/video — **33% less VLM work**. Not 50%, because dedup already drops many second frames and scenes under 2 s take one frame anyway. |
| `deep.video_dedup_distance` (default 6) | Perceptual-hash distance under which a frame counts as a near-duplicate. 8–10 skips noticeably more on screen recordings and gameplay; 0 skips only identical frames. |
| `deep.video_max_scenes` (default 40) | Caps the tail. One video in the sample detected 754 scenes. |

Lowering detail is safe to revisit later: bump the stage version or change the
model and `file-index reindex` re-captions only the affected files.

Beyond trimming work, the pipeline can overlap it. A single VLM request leaves
the GPU idle during each image's CPU-side preprocessing, and single-stream
decode never saturates a large GPU; `deep.video_caption_workers` (default 1)
runs that many caption requests concurrently, and `deep.summary_workers`
(default 1) does the same for the end-of-run summary sweep. Both only pay off
when the Ollama server accepts parallel requests — set `OLLAMA_NUM_PARALLEL`
to at least the larger of the two (for systemd: `sudo systemctl edit ollama`,
add `Environment=` lines under `[Service]`, then restart). **Always pair it
with `OLLAMA_CONTEXT_LENGTH`**: recent Ollama gives every parallel slot a 32k
context by default, so `OLLAMA_NUM_PARALLEL=4` alone asks for 128k tokens of
KV cache — tens of GB for a 32B vision model — silently spilling the model to
CPU where every caption is ~30x slower and requests can 500. Captions need
well under 8k tokens; `OLLAMA_NUM_PARALLEL=3` with `OLLAMA_CONTEXT_LENGTH=8192`
(~6 GB of KV for qwen2.5vl:32b) is a sane pairing for a 32 GB GPU. `deep.transcript_workers` (default 2)
background Whisper transcriptions run at once on CPU, sharing one set of model
weights.

When a video sits in a folder with already-summarized siblings, the captioner
and summarizer get those summaries as background (`deep.neighbor_context`,
default 3 siblings, 0 to disable) — so the 40th replay in your Smite folder is
described knowing the other 39 were Smite matches, and recurring
people/activities carry across clips.

## Configuration

`~/.config/file-index/config.yaml` — created by `init`. Everything is swappable
without code changes: model names, Ollama URL, roots, exclude globs, chunk
sizes, tier-2 priority order (default: images, then audio, then video; newest
first), Whisper device/precision. After changing a model name, run
[`file-index reindex`](#architecture) so existing files are re-extracted with
it. `roots` and `excludes` must be lists of non-empty strings: a blank value or
a single string (`excludes: "*.log"`) is refused at load rather than guessed at.

Every write — `exclude`, and each edit in the browse settings tab — takes a
lock on the directory that holds the real `config.yaml` (the target's
directory if `config.yaml` is a symlink), re-reads the file, applies its one
change and atomically replaces it (temporary file, fsync, rename; the file
mode is kept). A CLI edit made while the browser is open is therefore never
overwritten by a later browser save, and a reader never sees a half-written
file. `init` writes a whole new config the same atomic way; a config it
creates gets mode `0600`, and rewriting an existing one keeps that file's mode.

The replace needs that directory to be writable: in a read-only directory every
write is refused (CLI exit 1, browser 400) and the file is left as it was. A
replaced file is a new file, so it does not keep the old one's owner or group,
hard links or extended attributes — a write run under `sudo` leaves a
root-owned `config.yaml` (mode kept), which your own user then cannot edit
until you `chown` it back. A `data_dir` changed by hand takes effect when
`browse` restarts; until then the settings tab shows the directory it serves.

Data lives in `~/.local/share/file-index/` (`index.db`, logs, audit log,
`thumbs/` and `previews/` caches for the browse UI). To remove every trace of
the index itself, delete that directory and `~/.config/file-index/` — indexed
files on disk are never touched.

`browse` serves a gallery at `http://127.0.0.1:8765/` (loopback only):
thumbnails for images/videos/PDFs, the VLM caption or
video/audio summary on each card, full-text search over everything indexed,
kind filters, and a detail view with the original media, OCR text, EXIF,
transcripts, and scene lists. It opens the DB read-only, so it is safe to keep
running while `scan`/`deep` work. Flags: `--host`/`--port` change the bind
(default `127.0.0.1:8765`; `--host` accepts only `localhost`, `127.0.0.0/8` or
`::1`), `--no-open` skips launching the browser, and
`--no-prewarm` skips the preview pre-warmer.

Formats browsers can't render natively (HEIC photos, HEVC `.mov` video) are
transcoded to JPEG / H.264 MP4 server-side and cached in `previews/`; the
detail view shows a "preparing video preview" state while a first-time
transcode runs. A background pre-warmer builds missing video previews at
startup (newest first, resumable, `--no-prewarm` to opt out) and can be
stopped from the settings tab; `deep` builds the same cache as its last step.

The UI is also a control panel: the settings tab edits roots, excludes,
models, deep tuning, and limits in `config.yaml`, and the jobs tab launches
and stops `scan`, `deep`, `reindex`, and `purge` (one at a time — they share
the index and GPU). Writes are gated on a per-start CSRF token, and every
write closes its connection after the response. Each edit is checked by the
same rules `load_config` applies, so the browser cannot save a config that the
next `scan`, `deep` or `browse` would refuse. `models.ollama_url` and
`models.whisper` are shown read-only and can be changed only in `config.yaml`:
the first decides where indexed content is sent, and the second can name a
model to download.

`/media` serves images, audio and video inline from a fixed list of file
types; any other indexed file is sent as a download, never rendered as a page.
Every response with HTTP headers carries `X-Content-Type-Options: nosniff`, a
same-origin `Cross-Origin-Resource-Policy`, and a `Content-Security-Policy`
that sandboxes it and forbids framing (the app page itself is not sandboxed,
but cannot be framed either). The exception is the bare, header-less HTTP/0.9
style error that Python's `http.server` sends for a request line it cannot
parse at all. A server error answers with a short reference and logs the
detail under it.

The server accepts only loopback `Host` headers and answers 403 otherwise, so a
website you visit cannot DNS-rebind to `127.0.0.1:8765` and read your index.
Nothing `browse` serves is authenticated, so `--host` refuses any address
beyond loopback (exit code 2) until the UI has token authentication. To reach
it from another machine, tunnel over SSH with the same port on both ends, since
the `Host` check includes the port:
`ssh -L 8765:127.0.0.1:8765 <host>`, then open `http://127.0.0.1:8765/`.

## Safety model

- Only whitelisted roots are ever read; every agent/organize path is checked.
  `browse` re-checks the roots on every `/media`, `/thumb` and `/api/preview`
  request and refuses a file whose indexed path now resolves anywhere else,
  such as through a symlink swapped in after indexing.
- Loopback is not authentication. Any process or user on the same machine can
  load the UI, read the per-start token from the page, and use every endpoint,
  including adding roots and starting jobs. Run `browse` only on a machine
  whose other local accounts you trust, and stop it when not in use.
- v1 performs **no destructive operations**. `organize` is read-only by default;
  `--apply` performs moves/renames only, after an interactive confirmation.
  Deletion is not implemented anywhere (proposals may only *flag* candidates).
- Removal from the index is soft by default (`exclude` and vanished files keep
  their extractions, so re-adding is free). `purge` makes it permanent —
  erasing bodies, captions, transcripts, embeddings and cached
  thumbnails/previews of removed files — for when the point of excluding was
  privacy, not tidiness.
  Use `--older-than-days N` to keep a grace period. Files on disk are never
  touched by either.
- Every applied write is recorded in the audit log (DB + `audit.log`) with
  before/after paths.
- Permission errors, broken symlinks, and files disappearing mid-processing are
  marked failed (max 3 retries) and never abort a run.
- Partial results are labelled rather than passed off as complete. If the vision
  model is unreachable the file is retried; if its video stream cannot be decoded
  at all, extraction stops early and the stored scenes are marked `degraded`
  (visible in `browse`) while the audio transcript and summary still land.

## Architecture

```
crawler → work queue (SQLite) → extractors (type-routed) → index (SQLite: FTS5 + sqlite-vec)
                                                              ↑
watchdog daemon ──────────────────────────────────────────────┘
agent CLI ← search/organize tools ← index
```

- **Tier 1** (fast): text/code/PDF/office extraction, EXIF, stats → keyword
  search available within the first pass.
- **Tier 2** (deep, resumable queue): VLM image analysis (strict-JSON with
  validation + one retry), scanned-PDF page OCR via VLM, Whisper transcripts
  with timestamps, and the video pipeline (PySceneDetect scenes → frame
  captions → transcript → agent-model summary). Video/audio chunks carry
  timestamp ranges so search hits resolve to a moment.
- Extractions are versioned per stage (`content.extractor_version`), and the
  version records the model for stages that depend on one
  (`image-1.2+qwen2.5vl:32b`). `file-index reindex` compares those against
  what the current code and config would produce and re-queues only the files
  that differ — so pointing `models.vision` at a better VLM re-captions your
  images without touching transcripts, text, or anything else. Use
  `--dry-run` to preview, `--stage` to narrow, `--force` to redo regardless.
  Rows written before versions carried model names are judged on the
  extractor version alone, so upgrading doesn't re-run everything once.

## Tests

```bash
.venv/bin/pytest
```

974 tests, no GPU or network required — models and Whisper are mocked, and the
7 tests that need real ffmpeg generate their own clips and skip when it is
absent (967 pass and 7 skip without it).

- **Indexing**: crawler incremental logic (unchanged/modified/moved/deleted,
  excludes, symlinks), chunking, queue kill/resume, tier-2 priority ordering,
  duplicate reuse, and sqlite-vec cleanup on re-extraction.
- **Deep pass**: VLM JSON validation and degradation, caption-failure retry,
  frame downscaling to the VLM input limit, undecodable-stream handling, scene
  sampling and tunable frame dedup, CPU/GPU overlap, background transcription,
  deferred summaries for video and audio, Whisper cache thread-safety, model
  unloading.
- **Safety**: the root whitelist across every agent tool (including `..`
  traversal and symlinks leaving a root), `organize` plan filtering and
  `--apply` guards, audit-log integrity, and `purge`.
- **Interfaces**: the browse Store/HTTP endpoints (search, ranges, thumbnails,
  HEIC/MOV previews, pre-warm status/stop, Host validation, media types and
  security headers, the per-request root re-check against symlink and
  directory swaps), the control panel (settings writes checked by the loader's
  rules, read-only model fields, the job runner, CSRF gating), `reindex` version comparison
  and routing, and the watcher.
- **Config writes**: CLI and browser edits never overwrite each other, failed
  writes leave the old file and no temporary file, the lock, file mode and
  symlinks are kept, and malformed `roots`/`excludes` are refused.
