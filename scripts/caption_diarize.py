#!/usr/bin/env python3
"""
caption_diarize
===============

Whisper's output knows *what* was said, cut into short time-stamped
segments called cues; Sortformer's output knows *who* was speaking at
each moment, cut into speaker turns. Neither file alone answers "who said
this line." This script lines the two up: for every caption cue, it finds
the speaker turn that overlaps it the most, and writes out a single
**speaker-labelled** transcript, as WebVTT, SRT, or plain text.

Inputs
------

* ``captions.vtt`` (or ``.srt``) from :mod:`captions_from_whisper`.
* ``diarization.json`` (turn list) from :mod:`diarize_from_nemo`.
* Optional ``speakers.json`` (id → name) from :mod:`identify_from_titanet`.

Output
------

* WebVTT with ``<v Speaker Name>`` voice cues per line.
* SRT with ``Speaker Name: text`` prefixes.
* Plain text with paragraph breaks on speaker change or long pause.

Merge rule
----------

For each caption cue ``[c_start, c_end]``, pick the diarization turn
whose overlap with the cue is greatest. On ties, prefer the turn whose
center is closer to the cue center. Cues with zero overlap (the
diarizer missed a stretch) fall back to the previous speaker's label.

Usage
-----
::

    # Speaker-labelled VTT from a captions file + a diarization JSON
    python caption_diarize.py \\
        --captions interview.vtt \\
        --diarization interview.diarization.json \\
        --out interview.speakers.vtt

    # Named speakers via a mapping file
    python caption_diarize.py \\
        --captions podcast.srt \\
        --diarization podcast.diarization.json \\
        --speakers podcast.speakers.json \\
        --format srt \\
        --out podcast.speakers.srt

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from pathlib import Path as _PathHelper
from typing import Any

sys.path.insert(0, str(_PathHelper(__file__).resolve().parent))
import _vtt  # noqa: E402
import click
from _click import sprezzature_command  # noqa: E402
from _provenance import vtt_note  # noqa: E402

#: Format of the ``<v ...>`` cue in WebVTT. WebVTT parsers strip the
#: markup when the reader lacks the voice-cue extension, so the readable
#: fallback is ``Speaker Name text``.
VTT_VOICE_CUE: str = "<v {name}>{text}"

#: Prefix used in the SRT output (no voice-cue extension in SRT).
SRT_SPEAKER_PREFIX: str = "{name}: {text}"

#: Duration threshold (seconds) beyond which the plain-text output inserts
#: a blank line between cues even for the same speaker.
LONG_PAUSE_SECONDS: float = 1.5


# ── VTT / SRT parsers (stdlib only) ────────────────────────────────────────

_TIMESTAMP_VTT = re.compile(
    r"^(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2})[.,](?P<ms>\d{3})\s*-->\s*"
    r"(?P<h2>\d{2}):(?P<m2>\d{2}):(?P<s2>\d{2})[.,](?P<ms2>\d{3})"
)


def _parse_timestamp(h: str, m: str, s: str, ms: str) -> float:
    """Return seconds from an ``HH:MM:SS.mmm`` field group."""
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _format_timestamp(t: float, srt: bool = False) -> str:
    """Format seconds as ``HH:MM:SS.mmm`` (VTT) / ``HH:MM:SS,mmm`` (SRT)."""
    return _vtt.format_timestamp(t, srt=srt)


def parse_caption_cues(text: str) -> list[dict[str, Any]]:
    """Parse a WebVTT or SRT document into a flat list of caption cues.

    Parameters
    ----------
    text : str
        Contents of a ``.vtt`` or ``.srt`` file.

    Returns
    -------
    list of dict
        ``[{"start": float, "end": float, "text": str}, ...]`` sorted
        by ``start``.

    Notes
    -----
    The shared reader lifts a ``<v Name>`` tag into the cue's ``speaker``
    field rather than leaving it in the text, which is what keeps the merger
    from double-tagging; the dict carries it as ``"speaker"`` when there is
    one, so a conversion keeps the names. It also preserves the newlines inside a cue; this
    function joins them, because a merger compares spans of speech and a
    line break is a rendering decision, not part of what was said.
    """
    cues: list[dict[str, Any]] = []
    for cue in _vtt.parse(text):
        row: dict[str, Any] = {
            "start": cue.start, "end": cue.end, "text": " ".join(cue.text.split()),
        }
        # Kept when the reader found one. Dropping it here made converting a
        # speaker-labelled WebVTT to SubRip or text lose every name.
        if cue.speaker:
            row["speaker"] = cue.speaker
        cues.append(row)
    return cues


# ── Merger ─────────────────────────────────────────────────────────────────


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    """Return the overlap length in seconds of ``[a0, a1]`` and ``[b0, b1]``."""
    return max(0.0, min(a1, b1) - max(a0, b0))


def attribute_speakers(
    cues: list[dict[str, Any]],
    turns: list[dict[str, Any]],
    speaker_names: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Attach a speaker label to every caption cue.

    Parameters
    ----------
    cues : list of dict
        Caption cues from :func:`parse_caption_cues`.
    turns : list of dict
        Diarization turns from :mod:`diarize_from_nemo`.
    speaker_names : dict of str to str, optional
        Optional mapping from anonymous speaker id to display name
        (from :mod:`identify_from_titanet`).

    Returns
    -------
    list of dict
        Cues augmented with a ``speaker`` key.
    """
    names = speaker_names or {}
    last_spk: str | None = None
    out: list[dict[str, Any]] = []
    for cue in cues:
        best_overlap = 0.0
        best_center = float("inf")
        best_spk: str | None = None
        c_center = 0.5 * (cue["start"] + cue["end"])
        for t in turns:
            ov = _overlap(cue["start"], cue["end"], float(t["start"]), float(t["end"]))
            if ov <= 0.0:
                continue
            t_center = 0.5 * (float(t["start"]) + float(t["end"]))
            center_gap = abs(c_center - t_center)
            if ov > best_overlap or (ov == best_overlap and center_gap < best_center):
                best_overlap = ov
                best_center = center_gap
                best_spk = str(t["speaker"])
        if best_spk is None:
            best_spk = last_spk if last_spk is not None else "0"
        last_spk = best_spk
        # `isdecimal`, not `isdigit`: "²" is a digit that `int` refuses, and a
        # label like that used to turn a merge into a crash.
        display = names.get(
            best_spk, f"Speaker {int(best_spk) + 1}" if best_spk.isdecimal() else best_spk
        )
        out.append({**cue, "speaker_id": best_spk, "speaker": display})
    return out


# ── Renderers ──────────────────────────────────────────────────────────────


def _as_cues(cues: list[dict[str, Any]]) -> list[_vtt.Cue]:
    """Adapt this module's dicts to the suite's cue type.

    ``speaker`` is read with ``.get``: a cue that has not been through
    ``attribute_speakers`` carries none, and there is nothing wrong with
    that — converting plain captions between formats is a legitimate use.
    Indexing here once raised KeyError and turned a valid request into a 500.
    """
    return [
        _vtt.Cue(
            start=float(cue["start"]),
            end=float(cue["end"]),
            text=str(cue.get("text", "")),
            speaker=cue.get("speaker"),
        )
        for cue in cues
    ]


def render_vtt(cues: list[dict[str, Any]]) -> str:
    """Render speaker-attributed cues as a WebVTT document."""
    return _vtt.write_vtt(_as_cues(cues))


def render_srt(cues: list[dict[str, Any]]) -> str:
    """Render speaker-attributed cues as a SubRip (SRT) document."""
    return _vtt.write_srt(_as_cues(cues))


def render_text(cues: list[dict[str, Any]]) -> str:
    """Render speaker-attributed cues as plain text with paragraph breaks."""
    out: list[str] = []
    prev_spk: str | None = None
    prev_end: float | None = None
    current: list[str] = []
    for cue in cues:
        # Plain text is what a reader sees, so WebVTT markup and character
        # references are resolved here rather than printed.
        text = " ".join(_vtt.plain(str(cue.get("text", ""))).split())
        if not text:
            continue
        speaker = cue.get("speaker")
        new_speaker = speaker != prev_spk
        long_pause = prev_end is not None and cue["start"] - prev_end > LONG_PAUSE_SECONDS
        if new_speaker or long_pause:
            if current:
                out.append(" ".join(current))
                out.append("")
            # A cue without a speaker after one with a speaker is a new
            # paragraph with no label, not a KeyError.
            current = [f"{speaker}: {text}"] if new_speaker and speaker else [text]
        else:
            current.append(text)
        prev_spk = cue.get("speaker")
        prev_end = cue["end"]
    if current:
        out.append(" ".join(current))
    return "\n".join(out) + "\n"


# ── Reading the side files ─────────────────────────────────────────────────


def _read_turns(path: Path) -> list[dict[str, Any]]:
    """The diarizer's turn list, checked before the merge trusts it.

    A malformed file used to surface as a traceback from deep inside the
    merger (``KeyError: 'speaker'``). It now names the file and the row.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path}: not a JSON turn list ({exc})") from exc
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON list of turns")
    turns: list[dict[str, Any]] = []
    for row, turn in enumerate(data):
        try:
            start, end = float(turn["start"]), float(turn["end"])
            speaker = str(turn["speaker"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"{path}: turn {row} needs a speaker and numeric start and end"
            ) from exc
        turns.append({**turn, "speaker": speaker, "start": start, "end": end})
    return turns


def _read_names(path: Path) -> dict[str, str]:
    """The identifier's ``{label: name}`` map."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path}: not a JSON speaker map ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object of label to name")
    return {str(key): str(value) for key, value in data.items()}


# ── CLI ────────────────────────────────────────────────────────────────────


@sprezzature_command(
    "sprezzature-audio-pipeline",
    help=(
        "Merge Whisper caption segments with Sortformer speaker turns; "
        "emit a speaker-labelled WebVTT / SRT / plain-text transcript."
    ),
    epilog=(
        "Examples:\n"
        "  sprezzature-audio-pipeline --captions t.vtt --diarization t.diarization.json --out t.speakers.vtt\n"
        "  sprezzature-audio-pipeline --captions t.srt --diarization t.diarization.json \\\n"
        "      --speakers t.speakers.json --format srt --out t.speakers.srt\n"
    ),
)
@click.option(
    "--captions",
    "captions_path",
    type=click.Path(path_type=Path),
    required=True,
    help="Path to a .vtt or .srt file from captions_from_whisper.",
)
@click.option(
    "--diarization",
    "diarization_path",
    type=click.Path(path_type=Path),
    required=True,
    help="Path to a .diarization.json from diarize_from_nemo.",
)
@click.option(
    "--speakers",
    "speakers_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional .speakers.json from identify_from_titanet.",
)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["vtt", "srt", "text"]),
    default="vtt",
    show_default=True,
    help="Output format.",
)
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    default=None,
    help="Output path. Default: sibling '<captions-stem>.speakers.<ext>'.",
)
def _cli(
    captions_path: Path,
    diarization_path: Path,
    speakers_path: Path | None,
    fmt: str,
    out: Path | None,
) -> int:
    """Click command body; returns an int exit code."""
    if not captions_path.is_file():
        click.echo(f"No such file: {captions_path}", err=True)
        return 1
    if not diarization_path.is_file():
        click.echo(f"No such file: {diarization_path}", err=True)
        return 1

    # --speakers named and absent used to be skipped in silence, and the
    # output carried "Speaker 1" where the caller had asked for names.
    if speakers_path is not None and not speakers_path.is_file():
        click.echo(f"No such file: {speakers_path}", err=True)
        return 1

    cues = parse_caption_cues(captions_path.read_text(encoding="utf-8", errors="replace"))
    if not cues:
        click.echo(f"No caption cues found in {captions_path}", err=True)
        return 1
    try:
        turns = _read_turns(diarization_path)
        speaker_names: dict[str, str] = (
            _read_names(speakers_path) if speakers_path is not None else {}
        )
    except ValueError as exc:
        click.echo(str(exc), err=True)
        return 1

    attributed = attribute_speakers(cues, turns, speaker_names=speaker_names)

    renderers = {"vtt": render_vtt, "srt": render_srt, "text": render_text}
    payload = renderers[fmt](attributed)

    ext = "txt" if fmt == "text" else fmt
    out_path = out or Path(str(captions_path.with_suffix("")) + f".speakers.{ext}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # SubRip and text have no header to carry the mention; only WebVTT does.
    out_path.write_text(vtt_note(payload) if fmt == "vtt" else payload, encoding="utf-8")
    click.echo(f"→ Wrote {out_path}", err=True)
    speakers = sorted({c["speaker"] for c in attributed})
    click.echo(f"→ {len(attributed)} cue(s), {len(speakers)} speaker(s): {', '.join(speakers)}", err=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Writes ``<stem>.speakers.<ext>`` by default."""
    from sprezzature_audio._contract import run as run_contract

    return run_contract(_cli, argv)


if __name__ == "__main__":
    sys.exit(main())
