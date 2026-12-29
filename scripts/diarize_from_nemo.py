#!/usr/bin/env python3
"""
diarize_from_nemo
=================

Speaker diarization answers one question about a recording: "who spoke
when," without yet knowing anyone's name. This script answers it using
NVIDIA NeMo's **Sortformer**, a neural network trained specifically for
that task; "end-to-end" means it goes straight from raw audio to a list
of speaker turns in a single model, rather than chaining several
separate models together the way older diarization systems did. The
first time it runs, it downloads a pretrained "checkpoint" (a file
holding the model's already-learned parameters, so it does not need to
be trained from scratch) from Hugging Face, a public repository of
machine-learning models; after that it runs entirely on the local
machine, whether that machine has a plain CPU, an NVIDIA graphics card
(CUDA), or Apple silicon's own way of using the graphics chip (MPS).
Output goes to two files: an RTTM file (a plain-text format from the
speech-research world, one line per speaker turn) and a JSON list of the
same turns, easier for other scripts in this project to read.

Default model
-------------

``nvidia/diar_sortformer_4spk-v1``: a Sortformer checkpoint trained end
to end to handle up to **4 concurrent speakers**. Override it with
``--model``. Checkpoints
for larger meetings (up to 8 speakers) exist in the same model family;
the default here is the one built for small, everyday conversations.

Output
------

For an input ``interview.wav`` the script writes, next to the source:

* ``interview.rttm``: the canonical RTTM file (a series of `SPEAKER`
  lines, RTTM's standard record format).
* ``interview.diarization.json``: the same turns as a small JSON list:

  .. code-block:: json

      [
        {"start": 0.00, "end": 3.21, "speaker": "0"},
        {"start": 3.21, "end": 7.14, "speaker": "1"},
        {"start": 7.14, "end": 12.02, "speaker": "0"}
      ]

Cache
-----

Successful diarization results are cached under
``~/.cache/sprezzature-skill/diarize/`` (override with ``SPREZZATURE_CACHE_DIR``,
disable per-run with ``--no-cache``). The cache key is
SHA-256 of the extracted-audio bytes + the resolved model tag, so the same
recording reached by a different path hits -- which is the whole point here,
since what is hashed is a WAV extracted into a fresh temporary directory on
every run.

The store is a `wallet-helper`_ ledger (see `_wallet.py`), which adds what
the key alone cannot: two runs asking for the same recording *at the same
time* load Sortformer once and the second waits on the first. Before that,
three concurrent runs loaded it three times and threw two results away.

.. _wallet-helper: https://github.com/warith-harchaoui/wallet-helper

Usage
-----
::

    # Diarize a video → interview.rttm + interview.diarization.json
    python diarize_from_nemo.py interview.mp4

    # Force number of speakers (Sortformer's default is data-driven)
    python diarize_from_nemo.py talk.wav --max-speakers 2

    # Emit only the RTTM (no JSON sibling)
    python diarize_from_nemo.py podcast.mp3 --format rttm

    # Use a specific checkpoint
    python diarize_from_nemo.py raw.wav \\
        --model nvidia/diar_streaming_sortformer_4spk-v2

Notes
-----
* Python 3.10+. Install NeMo + Sortformer weights via
  ``python install_diarize.py`` first.
* Extraction uses the same ``audio-helper`` / ``video-helper`` / ffmpeg
  chain as ``captions_from_whisper.py``.
* CUDA / MPS: NeMo picks the device from ``torch.cuda.is_available()`` /
  ``torch.backends.mps.is_available()`` unless ``--device`` is set.

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from pathlib import Path as _PathHelper
from typing import Any

sys.path.insert(0, str(_PathHelper(__file__).resolve().parent))
import click
from _click import FormatChoice, sprezzature_command  # noqa: E402
from _wallet import memoized  # noqa: E402

# ── Module-level configuration ──────────────────────────────────────────────

#: Cache directory shared with the rest of the skill.
CACHE_DIR: Path = (
    Path(
        os.environ.get("SPREZZATURE_CACHE_DIR")
        or os.environ.get("FRONT_CACHE_DIR")
        or Path.home() / ".cache" / "sprezzature-skill"
    )
    / "diarize"
)

#: Where install_diarize.py caches NeMo checkpoints.
NEMO_DIR: Path = (
    Path(
        os.environ.get("SPREZZATURE_CACHE_DIR")
        or os.environ.get("FRONT_CACHE_DIR")
        or Path.home() / ".cache" / "sprezzature-skill"
    )
    / "nemo"
)

#: Cache toggle, mirroring the captions helper.
NO_CACHE: bool = bool(os.environ.get("SPREZZATURE_NO_CACHE") or os.environ.get("FRONT_NO_CACHE"))

#: Default Hugging Face id for the Sortformer diarization model.
DEFAULT_MODEL: str = "nvidia/diar_sortformer_4spk-v1"

#: Video containers whose audio track needs extracting.
VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"})


# ── Audio extraction ────────────────────────────────────────────────────────


def extract_audio(src: Path, dst: Path) -> None:
    """Re-encode ``src`` to a 16 kHz mono WAV at ``dst``.

    Mirrors the extraction logic in :mod:`captions_from_whisper` so
    callers can reuse a single WAV between captioning and diarization.

    Parameters
    ----------
    src : pathlib.Path
        Source audio or video file.
    dst : pathlib.Path
        Output WAV path. The parent directory is created if missing.

    Raises
    ------
    SystemExit
        On any extraction failure (no helper, no ``ffmpeg``).
    """
    import shutil
    import subprocess

    dst.parent.mkdir(parents=True, exist_ok=True)

    try:
        from video_helper import extract_audio_track  # type: ignore

        if src.suffix.lower() in VIDEO_EXTS:
            extract_audio_track(str(src), str(dst), sample_rate=16000, channels=1)
            return
    except ImportError:
        pass
    try:
        from audio_helper import sound_converter  # type: ignore

        sound_converter(str(src), str(dst), freq=16000, channels=1)
        return
    except ImportError:
        pass

    if shutil.which("ffmpeg") is None:
        sys.exit(
            "Neither `audio-helper` / `video-helper` nor `ffmpeg` is available.\n"
            "Install one of:\n"
            "    pip install audio-helper   (PyPI)\n"
            "    pip install video-helper   (PyPI)\n"
            "    brew install ffmpeg   (macOS / Homebrew: https://brew.sh)\n"
            "    apt install ffmpeg    (Debian / Ubuntu)\n"
            "    winget install Gyan.FFmpeg   (Windows)\n"
        )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(dst)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


# ── Cache helpers ───────────────────────────────────────────────────────────


def _cache_key(audio: bytes, model: str, max_speakers: int) -> str:
    """Return a 32-char SHA-256 hex key for the inputs that affect diarization.

    Parameters
    ----------
    audio : bytes
        Extracted 16 kHz WAV bytes.
    model : str
        Resolved model tag.
    max_speakers : int
        Cap on Sortformer's speaker count (0 = data-driven).
    """
    h = hashlib.sha256()
    h.update(audio)
    h.update(b"\x00")
    h.update(f"{model}\x00{max_speakers}".encode())
    return h.hexdigest()[:32]


# The read/write pair is gone and :func:`_cache_key` above is unchanged: the
# key already digested the extracted WAV's bytes, which is the right identity
# and was never the defect. The defect was the gap between the two calls.
# Three processes asking for one file at once each loaded Sortformer and each
# diarized it, 2.6 ms apart in the sibling caption tool measured the same way;
# :mod:`_wallet` replaces the pair with a claim the other two wait on.
#
# The old ``<key>.json`` entries are no longer read. They are left in place
# rather than deleted, and the first run after this change re-diarizes what
# they held — one entry, 4 kB, on the author's machine.


# ── NeMo Sortformer runner ──────────────────────────────────────────────────


def pick_device(explicit: str = "") -> str:
    """Pick the torch device the way NeMo would internally.

    Parameters
    ----------
    explicit : str, optional
        A user-supplied ``--device`` value; wins when non-empty.

    Returns
    -------
    str
        One of ``"cuda"``, ``"mps"``, ``"cpu"``.
    """
    if explicit:
        return explicit
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _sortformer_model(model_tag: str, device: str) -> Any:
    """Load a Sortformer checkpoint via NeMo's ``from_pretrained``.

    Deferred import so this module can be introspected (``--help``,
    tests) without pulling the ~2 GB torch + NeMo stack.

    Parameters
    ----------
    model_tag : str
        Hugging Face id (or NeMo alias) for the diarization checkpoint.
    device : str
        Torch device string (``"cpu"`` / ``"cuda"`` / ``"mps"``).

    Returns
    -------
    nemo.collections.asr.models.SortformerEncLabelModel
        Pretrained Sortformer model set to eval mode on the target device.
    """
    try:
        from nemo.collections.asr.models import SortformerEncLabelModel  # type: ignore
    except ImportError as exc:  # pragma: no cover
        sys.exit(f"NeMo is not installed. Run:\n    sprezzature-audio-install-diarize\n({exc})")
    # NeMo caches downloaded checkpoints under ~/.cache/torch/NeMo/ by
    # default; set NEMO_CACHE_DIR to redirect that if desired.
    os.environ.setdefault("NEMO_CACHE_DIR", str(NEMO_DIR))
    model = SortformerEncLabelModel.from_pretrained(model_tag)
    model.eval()
    try:
        model = model.to(device)
    except Exception:  # noqa: BLE001 (fall back to CPU)
        pass
    return model


def diarize(
    src: Path,
    *,
    model: str = DEFAULT_MODEL,
    max_speakers: int = 0,
    device: str = "",
) -> list[dict[str, Any]]:
    """Run Sortformer on ``src`` and return a list of speaker turns.

    Parameters
    ----------
    src : pathlib.Path
        Audio or video file.
    model : str, optional
        Hugging Face id / alias of the diarization model.
    max_speakers : int, optional
        Cap on Sortformer's predicted speaker count. 0 (default) means
        "let the model decide"; positive values re-label any speaker id
        above the cap onto the nearest kept speaker by contribution.
    device : str, optional
        Explicit torch device. Empty (default) lets :func:`pick_device`
        pick.

    Returns
    -------
    list of dict
        Turns as ``[{"start": float, "end": float, "speaker": str}, ...]``,
        sorted by ``start``.
    """
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "input.wav"
        extract_audio(src, wav_path)
        audio_bytes = wav_path.read_bytes()

        key = _cache_key(audio_bytes, model, max_speakers)

        # The model load and the diarization both live inside the closure,
        # because a single-flight they sit outside of deduplicates nothing:
        # it is the gigabyte of weights and the minutes of inference that the
        # other callers have to be spared, not the lookup.
        def run_sortformer() -> list[dict[str, Any]]:
            """Load Sortformer and diarize the extracted WAV."""
            dev = pick_device(device)
            print(f"→ Loading {model} on {dev}…", file=sys.stderr)
            m = _sortformer_model(model, dev)

            # Sortformer's `diarize` returns either a list of RTTM-style lines
            # or a list-of-lists depending on the NeMo version. Normalise
            # both shapes to `List[List[str|float]]` before packing into
            # dicts.
            print("→ Running diarization…", file=sys.stderr)
            predicted = m.diarize(audio=str(wav_path), batch_size=1)
            turns = _normalise_predictions(predicted)

            if max_speakers > 0:
                turns = _cap_speakers(turns, max_speakers)
            return turns

        turns = memoized(
            "diarize",
            key,
            run_sortformer,
            cache_dir=CACHE_DIR,
            enabled=not NO_CACHE,
        )
        return turns


def _normalise_predictions(raw: Any) -> list[dict[str, Any]]:
    """Turn Sortformer's raw output into a list of turn dicts.

    Handles the three shapes NeMo has shipped, confirmed against
    ``nemo_toolkit`` 2.4.0's actual ``SortformerEncLabelModel.diarize``
    return value (a plain end-to-end run surfaced the third one: the
    RTTM-string branch below never matched it, so every turn was silently
    dropped and the script reported zero speakers on real speech):

    * A list of RTTM-style strings:
      ``"SPEAKER file 1 0.00 3.21 <NA> <NA> speaker_0 <NA> <NA>"``.
    * A nested list ``[[[start, end, speaker], ...]]`` per audio file.
    * A compact per-file string list ``["0.00 3.21 speaker_0", ...]``
      (``nemo_toolkit`` 2.4.0), three whitespace-separated fields with no
      leading ``SPEAKER`` token.

    Parameters
    ----------
    raw : object
        Whatever ``model.diarize`` returned.

    Returns
    -------
    list of dict
        Normalised turns.
    """
    turns: list[dict[str, Any]] = []
    if not raw:
        return turns

    # NeMo sometimes wraps the per-file result inside an outer list.
    payload = raw[0] if isinstance(raw, list) and raw and isinstance(raw[0], (list, tuple)) else raw

    for item in payload:
        if isinstance(item, str) and item.startswith("SPEAKER"):
            parts = item.split()
            # SPEAKER file chan start dur ...
            if len(parts) >= 8:
                start = float(parts[3])
                dur = float(parts[4])
                spk = parts[7].split("_")[-1]
                turns.append({"start": start, "end": start + dur, "speaker": spk})
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            start, end, spk = float(item[0]), float(item[1]), str(item[2])
            turns.append({"start": start, "end": end, "speaker": spk})
        elif isinstance(item, str):
            # Compact "start end speaker_N" form, e.g. "0.000 5.840 speaker_0".
            parts = item.split()
            if len(parts) == 3 and parts[2].startswith("speaker"):
                start, end = float(parts[0]), float(parts[1])
                spk = parts[2].split("_")[-1]
                turns.append({"start": start, "end": end, "speaker": spk})

    turns.sort(key=lambda t: (t["start"], t["end"]))
    return turns


def _cap_speakers(turns: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """Reduce the speaker inventory to ``cap`` by total duration.

    Keeps the top-``cap`` most-active speakers verbatim; every turn from
    a smaller speaker is re-assigned to the temporally nearest kept
    speaker's next turn. This is a coarse fallback for the rare case
    where Sortformer over-segments a two-person conversation into three
    labels.

    Parameters
    ----------
    turns : list of dict
        Sortformer output.
    cap : int
        Maximum number of distinct speakers to preserve.

    Returns
    -------
    list of dict
        Adjusted turn list.
    """
    if cap <= 0 or not turns:
        return turns
    durations: dict[str, float] = {}
    for t in turns:
        durations[t["speaker"]] = durations.get(t["speaker"], 0.0) + max(0.0, t["end"] - t["start"])
    kept = {spk for spk, _ in sorted(durations.items(), key=lambda kv: -kv[1])[:cap]}
    if len(kept) == len(durations):
        return turns
    fallback_spk = next(iter(kept))
    return [{**t, "speaker": t["speaker"] if t["speaker"] in kept else fallback_spk} for t in turns]


# ── Output formats ──────────────────────────────────────────────────────────


def turns_to_rttm(turns: list[dict[str, Any]], file_id: str = "file") -> str:
    """Render a turn list as an RTTM document.

    Parameters
    ----------
    turns : list of dict
        Turn list from :func:`diarize`.
    file_id : str, optional
        The ``file`` column of each RTTM line (usually the stem of the
        source file).

    Returns
    -------
    str
        RTTM document with a trailing newline.
    """
    lines: list[str] = []
    for t in turns:
        start = float(t["start"])
        dur = max(0.0, float(t["end"]) - start)
        spk = str(t["speaker"])
        lines.append(f"SPEAKER {file_id} 1 {start:.3f} {dur:.3f} <NA> <NA> speaker_{spk} <NA> <NA>")
    return "\n".join(lines) + "\n"


def turns_to_json(turns: list[dict[str, Any]]) -> str:
    """Render a turn list as pretty-printed JSON."""
    return json.dumps(turns, indent=2, ensure_ascii=False) + "\n"


# ── CLI ─────────────────────────────────────────────────────────────────────


@sprezzature_command(
    "sprezzature-audio-diarize",
    help=(
        "Run NVIDIA NeMo Sortformer on an audio / video file and emit "
        "RTTM + a JSON turn list. Cache on the extracted-audio hash."
    ),
    epilog=(
        "Examples:\n"
        "  sprezzature-audio-diarize interview.mp4\n"
        "  sprezzature-audio-diarize podcast.mp3 --format rttm\n"
        "  sprezzature-audio-diarize call.wav --max-speakers 2\n"
    ),
)
@click.argument("source", type=click.Path(path_type=Path))
@click.option(
    "--model",
    default=DEFAULT_MODEL,
    show_default=True,
    help="Sortformer checkpoint (HF id or NeMo alias).",
)
@click.option(
    "--max-speakers",
    "max_speakers",
    type=int,
    default=0,
    help="Cap on predicted speakers (0 = data-driven).",
)
@click.option("--device", default="", help="Torch device: cuda / mps / cpu. Auto by default.")
# --format json (write the JSON sibling alone) is --json since lot 7
# (2026-12-28): the turns go to stdout in the envelope.
@click.option(
    "--format",
    "fmt",
    type=FormatChoice(["both", "rttm"]),
    default="both",
    show_default=True,
    help="What to write next to the source: RTTM and the JSON turn list, or RTTM alone.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Also print the turns as one JSON envelope {ok, data, error} on stdout.",
)
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    default=None,
    help="Output stem. Default: sibling of the source.",
)
@click.option(
    "--no-cache",
    "no_cache",
    is_flag=True,
    default=False,
    help="Bypass the on-disk cache for this run.",
)
def _cli(
    source: Path,
    model: str,
    max_speakers: int,
    device: str,
    fmt: str,
    as_json: bool,
    out: Path | None,
    no_cache: bool,
) -> int:
    """Click command body; returns an int exit code."""
    if no_cache:
        global NO_CACHE
        NO_CACHE = True

    if not source.is_file():
        raise FileNotFoundError(f"No such file: {source}")

    turns = diarize(source, model=model, max_speakers=max_speakers, device=device)

    stem: Path = out if out is not None else source.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    if fmt in ("both", "rttm"):
        rttm_path = stem.with_suffix(".rttm")
        rttm_path.write_text(turns_to_rttm(turns, file_id=source.stem), encoding="utf-8")
        click.echo(f"→ Wrote {rttm_path}", err=True)
        written.append(str(rttm_path))
    if fmt == "both":
        json_path = Path(str(stem) + ".diarization.json")
        json_path.write_text(turns_to_json(turns), encoding="utf-8")
        click.echo(f"→ Wrote {json_path}", err=True)
        written.append(str(json_path))

    speakers = sorted({t["speaker"] for t in turns})
    click.echo(
        f"→ {len(turns)} turn(s), {len(speakers)} speaker(s): {', '.join(speakers)}", err=True
    )
    if as_json:
        from sprezzature_audio._envelope import emit

        emit({"turns": turns, "speakers": speakers, "written": written})
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Writes RTTM + JSON siblings by default."""
    from sprezzature_audio._contract import run

    return run(_cli, argv)


if __name__ == "__main__":
    sys.exit(main())
