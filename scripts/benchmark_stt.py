"""
benchmark_stt — measure transcription quality and speed, and say so in numbers.

Why this exists
---------------
"The transcription got better" is an opinion until something measures it.
This script turns the two questions that actually matter into numbers you
can put side by side across models, backends and settings:

**How good is it?**
    *Word Error Rate* (WER) against a reference transcript — the share of
    reference words that had to be substituted, deleted or inserted to reach
    the hypothesis. 0.0 is perfect; 0.15 means roughly one word in seven is
    wrong. Reported with its substitution / deletion / insertion split,
    because the three fail differently: deletions usually mean the decoder
    gave up on a passage, insertions usually mean it hallucinated through
    silence, and substitutions are ordinary mishearing.

**How good is *who spoke when*?**
    *Diarization Error Rate* (DER) against a reference RTTM — missed speech,
    false alarm and speaker confusion, over total reference speech. Computed
    on 10 ms frames with the standard 250 ms collar around every reference
    boundary (annotators do not agree to the millisecond, and scoring a
    boundary to the millisecond measures the annotator, not the system), and
    with the optimal speaker permutation, since a system that gets every turn
    right but names the speakers differently has made no error.

**How fast is it?**
    *Real-Time Factor* (RTF) — processing seconds per audio second. 0.25 means
    a one-hour recording is done in fifteen minutes. Below 1.0 is faster than
    real time.

On the algorithms
-----------------
WER is Levenshtein distance with the edit counts carried through the dynamic
program; DER is the NIST definition with a collar. Both are standard, decades
old, and implemented here directly so a benchmark run needs no extra
dependency: a measurement tool that is hard to install does not get used, and
one nobody runs is worse than none, because it lets "it feels faster" stand
unchallenged.

The caption parser is the one in :mod:`caption_diarize`, not a second copy —
a benchmark that parsed its input differently from the pipeline would measure
the parser.

Usage
-----
::

    # Quality of a transcript against a reference
    python benchmark_stt.py --reference truth.vtt --hypothesis whisper.vtt

    # Quality of speaker attribution
    python benchmark_stt.py --reference-rttm truth.rttm --hypothesis-rttm out.rttm

    # Speed: time a command over the audio it processes, duration measured
    python benchmark_stt.py --audio meeting.mp4 --time-command \\
        "python captions_from_whisper.py meeting.mp4"

    # Same, with the duration stated by hand (no audio-helper installed)
    python benchmark_stt.py --audio-seconds 3600 --time-command \\
        "python captions_from_whisper.py meeting.mp4"

    # Everything, as JSON for a spreadsheet or a CI job
    python benchmark_stt.py --reference truth.vtt --hypothesis out.vtt --json

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import math
import re
import sys
import time
import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import os_helper as osh

sys.path.insert(0, str(Path(__file__).resolve().parent))

import click  # noqa: E402
from _click import sprezzature_command  # noqa: E402
from _device import describe as describe_device  # noqa: E402
from _device import report as device_report  # noqa: E402
from _vtt import plain  # noqa: E402
from caption_diarize import parse_caption_cues  # noqa: E402

#: Frame length for DER scoring, in seconds. 10 ms is the NIST convention.
FRAME: float = 0.010

#: Forgiveness collar around each reference boundary, in seconds. Also the
#: NIST convention: human annotators do not agree to the millisecond, so
#: scoring a boundary that finely measures the annotator, not the system.
COLLAR: float = 0.250

#: Longest stretch DER will score, in seconds: a day of audio, 8.64 million
#: frames. A segment ending at 1e308 used to ask for that many frames and take
#: the process down; past this the function says so instead.
MAX_SCORED_SECONDS: float = 24 * 3600.0


# ── Text normalisation ────────────────────────────────────────────────────


def normalise_words(text: str) -> list[str]:
    """
    Split `text` into the tokens WER should compare.

    Case, punctuation and Unicode form are removed because a system is not
    wrong for writing "Bonjour," where the reference has "bonjour". The
    apostrophe is kept as a *separator* so a French clitic stays its own
    token on both sides ("l'éthyle" → ``["l'", "éthyle"]``): applied to
    reference and hypothesis alike, the convention cancels out, and it stops
    a single elision from counting as a whole wrong word.

    Parameters
    ----------
    text : str
        Raw transcript text.

    Returns
    -------
    list of str
        Lower-case tokens, punctuation stripped.
    """
    text = unicodedata.normalize("NFC", text).lower()
    text = text.replace("’", "'")
    text = re.sub(r"'", "' ", text)
    text = re.sub(r"[^\w' -]", " ", text, flags=re.UNICODE)
    return [w for w in text.split() if w.strip("'-")]


# ── Word Error Rate ───────────────────────────────────────────────────────


def word_error_rate(reference: Sequence[str], hypothesis: Sequence[str]) -> dict[str, Any]:
    """
    WER between two token sequences, with its edit breakdown.

    Levenshtein distance, carrying the substitution / deletion / insertion
    counts through the dynamic program so the result says *how* it went wrong
    and not only how much. The three are not interchangeable: a run of
    deletions is a decoder that stopped, a run of insertions is one that
    invented, and either is a different bug from ordinary mishearing.

    Parameters
    ----------
    reference : sequence of str
        Ground-truth tokens, from :func:`normalise_words`.
    hypothesis : sequence of str
        System output tokens, normalised the same way.

    Returns
    -------
    dict
        ``wer`` (0.0 = perfect), ``sub``, ``del``, ``ins``, ``hits``,
        ``n_ref``, ``n_hyp``.

    Examples
    --------
    >>> word_error_rate(["a", "b", "c"], ["a", "x", "c"])["sub"]
    1
    >>> word_error_rate(["a", "b"], ["a", "b"])["wer"]
    0.0

    Raises
    ------
    ValueError
        If the reference is empty: a word error rate needs words to err on.
    """
    n, m = len(reference), len(hypothesis)
    if n == 0:
        # A rate over an empty denominator. ``max(n, 1)`` used to turn it into
        # a number: two invented words against nothing read "WER 2.0".
        raise ValueError(
            "the reference holds no words, so there is nothing to measure against"
        )
    # Each cell is (cost, substitutions, deletions, insertions); comparing
    # tuples orders by cost first, so ``min`` picks the cheapest path and
    # breaks ties consistently.
    previous: list[tuple[int, int, int, int]] = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        current: list[Any] = [(i, 0, i, 0)] + [None] * m
        for j in range(1, m + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                current[j] = previous[j - 1]
            else:
                sub = (
                    previous[j - 1][0] + 1,
                    previous[j - 1][1] + 1,
                    previous[j - 1][2],
                    previous[j - 1][3],
                )
                dele = (previous[j][0] + 1, previous[j][1], previous[j][2] + 1, previous[j][3])
                ins = (
                    current[j - 1][0] + 1,
                    current[j - 1][1],
                    current[j - 1][2],
                    current[j - 1][3] + 1,
                )
                current[j] = min(sub, dele, ins)
        previous = current

    cost, substitutions, deletions, insertions = previous[m]
    return {
        "wer": cost / n,
        "sub": substitutions,
        "del": deletions,
        "ins": insertions,
        "hits": n - substitutions - deletions,
        "n_ref": n,
        "n_hyp": m,
    }


# ── Reading the standard formats ──────────────────────────────────────────


def read_transcript(path: Path) -> list[str]:
    """
    Tokens from a ``.vtt``, ``.srt`` or plain-text transcript.

    Captions go through :func:`caption_diarize.parse_caption_cues`, the same
    parser the pipeline uses, so the benchmark cannot disagree with the tool
    it is benchmarking about what the file says.

    Parameters
    ----------
    path : pathlib.Path
        Transcript file.

    Returns
    -------
    list of str
        Normalised tokens in reading order.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: not UTF-8 text ({exc.reason})") from exc
    if path.suffix.lower() in (".vtt", ".srt"):
        return transcript_words(text)
    return normalise_words(text)


def transcript_words(text: str) -> list[str]:
    """Tokens of a caption document, or of plain text when it holds no cues.

    Markup is not speech: ``<i>Hi</i>`` scored as the words "i hi i", so a
    styled transcript lost points for formatting. Each cue goes through
    :func:`_vtt.plain` first, as the caption audit does.
    """
    cues = parse_caption_cues(text)
    if not cues:
        return normalise_words(text)
    return [w for cue in cues for w in normalise_words(plain(str(cue["text"])))]


def read_rttm(path: Path) -> list[tuple[str, float, float]]:
    """
    Speaker segments from an RTTM file.

    RTTM is the NIST rich-transcription format the diarizer already writes:
    whitespace-separated fields, one ``SPEAKER`` line per turn, with onset
    and duration in fields 4 and 5 and the speaker label in field 8.

    Parameters
    ----------
    path : pathlib.Path
        ``.rttm`` file.

    Returns
    -------
    list of tuple
        ``(label, start_seconds, end_seconds)``, in file order.

    Raises
    ------
    ValueError
        If the file holds no usable ``SPEAKER`` line, which almost always
        means the wrong file was passed rather than that diarization failed.
    """
    segments: list[tuple[str, float, float]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: not UTF-8 text ({exc.reason})") from exc
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 8 or fields[0].upper() != "SPEAKER":
            continue
        try:
            onset, duration = float(fields[3]), float(fields[4])
        except ValueError:
            continue
        segments.append((fields[7], onset, onset + duration))
    if not segments:
        raise ValueError(f"{path}: no SPEAKER lines — is this an RTTM file?")
    return segments


# ── Diarization Error Rate ────────────────────────────────────────────────


def _frame_count(total: float) -> int:
    """Number of scoring frames covering `total` seconds."""
    return max(1, int(round(total / FRAME)))


def _to_frames(
    segments: Iterable[tuple[str, float, float]],
    total: float,
    labels: Sequence[str],
) -> list[int]:
    """Per-frame bitmask of active speaker indices; overlap sets several bits.

    An int per frame rather than a set: a set costs about 200 bytes, and an
    hour is 360 000 frames on each side.
    """
    count = _frame_count(total)
    out = [0] * count
    index = {label: i for i, label in enumerate(labels)}
    for label, start, end in segments:
        bit = 1 << index[label]
        for frame in range(max(0, int(start / FRAME)), min(count, int(end / FRAME) + 1)):
            out[frame] |= bit
    return out


def _collar_mask(segments: Iterable[tuple[str, float, float]], total: float) -> list[bool]:
    """Frames within COLLAR of any reference boundary, which scoring skips."""
    count = _frame_count(total)
    mask = [False] * count
    for _, start, end in segments:
        for boundary in (start, end):
            lo = max(0, int((boundary - COLLAR) / FRAME))
            hi = min(count, int((boundary + COLLAR) / FRAME) + 1)
            for frame in range(lo, hi):
                mask[frame] = True
    return mask


def _check_segments(name: str, segments: Sequence[tuple[str, float, float]]) -> None:
    """Refuse segments no recording can have, before any frame is allocated."""
    for row, (_label, start, end) in enumerate(segments):
        if not (math.isfinite(start) and math.isfinite(end)):
            raise ValueError(f"{name} segment {row}: start and end must be finite")
        if start < 0 or end <= start:
            raise ValueError(
                f"{name} segment {row}: needs 0 <= start < end, got {start} to {end}"
            )
        if end > MAX_SCORED_SECONDS:
            raise ValueError(
                f"{name} segment {row} ends at {end:g} s, past the "
                f"{MAX_SCORED_SECONDS:.0f} s this scorer covers"
            )


def _best_assignment(gain: list[list[int]]) -> list[int]:
    """Column for each row maximising the summed gain, -1 when none helps.

    The Hungarian method on a square padding of `gain`, O(n³). It replaces a
    brute force over permutations that enumerated ``(R + H)! / R!`` mappings,
    half a billion for eight speakers on each side, and rescored every frame
    for each one.
    """
    rows = len(gain)
    cols = len(gain[0]) if rows else 0
    size = max(rows, cols)
    if size == 0:
        return []
    top = max((max(row) for row in gain if row), default=0)
    # Minimise cost = top - gain; padded cells cost `top`, a zero gain.
    cost = [
        [top - (gain[i][j] if i < rows and j < cols else 0) for j in range(size)]
        for i in range(size)
    ]
    inf = float("inf")
    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    match = [0] * (size + 1)  # match[column] = row, 1-based
    way = [0] * (size + 1)
    for i in range(1, size + 1):
        match[0] = i
        j0 = 0
        least = [inf] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = match[j0], inf, 0
            for j in range(1, size + 1):
                if not used[j]:
                    reduced = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if reduced < least[j]:
                        least[j], way[j] = reduced, j0
                    if least[j] < delta:
                        delta, j1 = least[j], j
            for j in range(size + 1):
                if used[j]:
                    u[match[j]] += delta
                    v[j] -= delta
                else:
                    least[j] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while True:
            j1 = way[j0]
            match[j0] = match[j1]
            j0 = j1
            if j0 == 0:
                break
    assignment = [-1] * rows
    for j in range(1, size + 1):
        i = match[j] - 1
        if i < rows and j - 1 < cols and gain[i][j - 1] > 0:
            assignment[i] = j - 1
    return assignment


def diarization_error_rate(
    reference: Sequence[tuple[str, float, float]],
    hypothesis: Sequence[tuple[str, float, float]],
    total: float | None = None,
    *,
    collar: bool = True,
) -> dict[str, Any]:
    """
    DER between two sets of speaker segments.

    Missed speech, false alarm and speaker confusion, summed over frames and
    divided by total reference speech. The hypothesis labels are mapped onto
    the reference labels by whichever one-to-one mapping scores best, because
    a system that segments perfectly and calls the speakers ``spk0``/``spk1``
    where the reference says ``Alice``/``Bob`` has made no error at all.

    Missed speech and false alarm depend on how many speakers are active in a
    frame, not on who they are, so only confusion depends on the mapping, and
    minimising it is maximising the frames where a mapped pair agrees: an
    assignment problem, solved exactly by :func:`_best_assignment`.

    Parameters
    ----------
    reference, hypothesis : sequence of tuple
        ``(label, start, end)`` triples, as :func:`read_rttm` returns.
    total : float, optional
        Scored duration in seconds. Defaults to the last end time seen.
    collar : bool, optional
        Apply the 250 ms forgiveness collar. Pass ``False`` for the stricter
        no-collar number; report both when comparing against a paper, since
        which one was used moves the figure a great deal.

    Returns
    -------
    dict
        ``der``, the three error durations in seconds, ``speech_s``, and the
        winning ``mapping`` from hypothesis label to reference label (``None``
        for a hypothesis speaker who matches nobody).

    Raises
    ------
    ValueError
        If a segment is reversed, negative, not finite or past
        :data:`MAX_SCORED_SECONDS`, or if the reference holds no scored
        speech: a rate over an empty denominator is not a number.
    """
    _check_segments("reference", reference)
    _check_segments("hypothesis", hypothesis)
    reference_labels = sorted({s[0] for s in reference})
    hypothesis_labels = sorted({s[0] for s in hypothesis})

    if total is None:
        total = max([s[2] for s in reference] + [s[2] for s in hypothesis] or [0.0])
    if not math.isfinite(total) or total > MAX_SCORED_SECONDS:
        raise ValueError(
            f"total {total:g} s is past the {MAX_SCORED_SECONDS:.0f} s this scorer covers"
        )

    reference_frames = _to_frames(reference, total, reference_labels)
    hypothesis_frames = _to_frames(hypothesis, total, hypothesis_labels)
    excluded = _collar_mask(reference, total) if collar else [False] * len(reference_frames)

    # One pass over the frames, grouped by (reference mask, hypothesis mask):
    # a recording has few distinct pairs, and each is expanded once.
    pairs: dict[tuple[int, int], int] = {}
    for frame, ref_mask in enumerate(reference_frames):
        if not excluded[frame]:
            key = (ref_mask, hypothesis_frames[frame])
            pairs[key] = pairs.get(key, 0) + 1

    missed = false_alarm = matched_max = speech = 0
    gain = [[0] * len(reference_labels) for _ in hypothesis_labels]
    for (ref_mask, hyp_mask), frames in pairs.items():
        n_ref, n_hyp = bin(ref_mask).count("1"), bin(hyp_mask).count("1")
        speech += n_ref * frames
        missed += max(0, n_ref - n_hyp) * frames
        false_alarm += max(0, n_hyp - n_ref) * frames
        matched_max += min(n_ref, n_hyp) * frames
        if ref_mask and hyp_mask:
            for h in range(len(hypothesis_labels)):
                if hyp_mask >> h & 1:
                    for r in range(len(reference_labels)):
                        if ref_mask >> r & 1:
                            gain[h][r] += frames
    if speech == 0:
        raise ValueError(
            "the reference holds no scored speech, so there is nothing to measure against"
        )

    assignment = _best_assignment(gain)
    correct = sum(gain[h][r] for h, r in enumerate(assignment) if r >= 0)
    confusion = matched_max - correct
    return {
        "der": (missed + false_alarm + confusion) / speech,
        "missed_s": missed * FRAME,
        "false_alarm_s": false_alarm * FRAME,
        "confusion_s": confusion * FRAME,
        "speech_s": speech * FRAME,
        "mapping": {
            hypothesis_labels[h]: (reference_labels[r] if r >= 0 else None)
            for h, r in enumerate(assignment)
        },
        "n_ref_speakers": len(reference_labels),
        "n_hyp_speakers": len(hypothesis_labels),
    }


# ── Speed ─────────────────────────────────────────────────────────────────


def measure_audio_seconds(path: Path) -> float:
    """
    Duration of ``path`` in seconds, read off the file.

    The real-time factor is ``elapsed / audio_seconds``, so the duration is
    half of every speed number this tool prints — and until now the only way
    to supply it was ``--audio-seconds``, typed by hand. A duration typed as
    360 instead of 3600 does not look wrong anywhere: the report says RTF
    0.84 as confidently as it would have said 0.084, and nothing in the run
    disagrees. Asking the file is the only reading that cannot be mistyped.

    Through ``audio_helper.get_audio_duration``, which probes with ffprobe
    and so answers for the containers this benchmark actually times — mp4,
    mkv, m4a, mp3 — none of which the standard library can open.

    Raises
    ------
    SystemExit
        When ``audio-helper`` is not installed, naming the extra that carries
        it and the flag that does not need it.
    """
    try:
        from audio_helper import get_audio_duration
    except ImportError:
        sys.exit(
            "Measuring a duration needs audio-helper:\n"
            "    pip install sprezzature-audio\n"
            "Or state it yourself with --audio-seconds."
        )
    return float(get_audio_duration(str(path)))


def time_command(command: str, audio_seconds: float) -> dict[str, Any]:
    """
    Run `command` and report how long it took per second of audio.

    Wall-clock, not CPU time: a GPU run that spends its time waiting on the
    device is genuinely that fast for the person waiting, and CPU time would
    flatter it.

    Parameters
    ----------
    command : str
        Shell-style command, split by :func:`os_helper.split_command`
        (POSIX rules on Unix, the C runtime's on Windows); no shell runs.
    audio_seconds : float
        Duration of the audio the command processes.

    Returns
    -------
    dict
        ``elapsed_s``, ``audio_s``, ``rtf`` (processing per audio second),
        ``speedup`` (its reciprocal) and the command's ``returncode``.
    """
    started = time.perf_counter()
    completed = osh.system(command, check_exitcode=False)
    elapsed = time.perf_counter() - started
    return {
        "elapsed_s": round(elapsed, 3),
        "audio_s": audio_seconds,
        "rtf": round(elapsed / max(audio_seconds, 1e-9), 4),
        "speedup": round(max(audio_seconds, 1e-9) / max(elapsed, 1e-9), 2),
        "returncode": completed["code"],
        "stderr_tail": completed["err"].strip().splitlines()[-3:] if completed["err"] else [],
    }


# ── Reporting ─────────────────────────────────────────────────────────────


def format_report(results: dict[str, Any]) -> str:
    """Render `results` as the console block, numbers aligned for comparison."""
    lines: list[str] = []
    if "device" in results:
        lines.append("Hardware")
        lines.append("  " + describe_device().replace("\n", "\n  "))
        lines.append("")
    if "wer" in results:
        w = results["wer"]
        lines.append("Transcription quality")
        lines.append(f"  WER            {w['wer'] * 100:6.2f} %   (lower is better)")
        lines.append(f"  substitutions  {w['sub']:6d}")
        lines.append(f"  deletions      {w['del']:6d}     decoder gave up on a passage")
        lines.append(f"  insertions     {w['ins']:6d}     decoder invented through silence")
        lines.append(f"  reference      {w['n_ref']:6d} words")
        lines.append("")
    if "der" in results:
        d = results["der"]
        lines.append("Speaker attribution")
        lines.append(f"  DER            {d['der'] * 100:6.2f} %   (250 ms collar, optimal mapping)")
        lines.append(f"  missed         {d['missed_s']:6.1f} s")
        lines.append(f"  false alarm    {d['false_alarm_s']:6.1f} s")
        lines.append(f"  confusion      {d['confusion_s']:6.1f} s")
        lines.append(f"  speakers       {d['n_hyp_speakers']} found / {d['n_ref_speakers']} real")
        if d["n_hyp_speakers"] != d["n_ref_speakers"]:
            lines.append("                 ^ wrong count: over- or under-segmentation,")
            lines.append("                   not merely fuzzy boundaries")
        lines.append("")
    if "speed" in results:
        s = results["speed"]
        lines.append("Speed")
        # The console block and the JSON say the same thing about where the
        # audio duration came from, because half the RTF is that number and a
        # reader comparing two reports needs to know which one was typed.
        origin = {"measured": " (measured)", "stated": " (stated)"}.get(
            s.get("audio_s_source", ""), ""
        )
        lines.append(
            f"  elapsed        {s['elapsed_s']:6.1f} s for {s['audio_s']:.0f} s of audio{origin}"
        )
        lines.append(f"  RTF            {s['rtf']:6.3f}     processing seconds per audio second")
        lines.append(f"  speed-up       {s['speedup']:6.2f} x  faster than real time")
        if s["returncode"] != 0:
            lines.append(f"  ⚠ command exited {s['returncode']} — the timing is of a failure")
        lines.append("")
    measured = any(k in results for k in ("wer", "der", "speed"))
    if not measured:
        lines.append("Nothing measured: pass --reference/--hypothesis or --time-command.")
    return "\n".join(lines)


@sprezzature_command(
    "sprezzature-audio-benchmark",
    help="Measure transcription quality (WER), speaker attribution (DER) and speed (RTF).",
    epilog=(
        "\b\n"
        "Examples:\n"
        "  sprezzature-audio-benchmark --reference truth.vtt --hypothesis whisper.vtt\n"
        "  sprezzature-audio-benchmark --reference-rttm truth.rttm --hypothesis-rttm out.rttm\n"
        "  sprezzature-audio-benchmark --audio a.mp4 \\\n"
        "      --time-command 'sprezzature-audio-captions a.mp4'\n"
    ),
)
@click.option(
    "--reference",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Reference transcript (.vtt, .srt or .txt).",
)
@click.option(
    "--hypothesis",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="System transcript to score.",
)
@click.option(
    "--reference-rttm",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Reference diarization (.rttm).",
)
@click.option(
    "--hypothesis-rttm",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="System diarization to score.",
)
@click.option("--no-collar", is_flag=True, help="Score DER without the 250 ms collar.")
@click.option("--time-command", "timed", help="Command to run and time.")
@click.option(
    "--audio",
    type=click.Path(path_type=Path),
    help="The audio or video the timed command processes; its duration is measured.",
)
@click.option("--audio-seconds", type=float, help="Audio duration, stated by hand.")
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print one JSON envelope {ok, data, error} instead of the console report.",
)
def _cli(
    reference: Path | None,
    hypothesis: Path | None,
    reference_rttm: Path | None,
    hypothesis_rttm: Path | None,
    no_collar: bool,
    timed: str | None,
    audio: Path | None,
    audio_seconds: float | None,
    as_json: bool,
) -> int:
    """Click command body: score and time what the flags name, print the report."""
    # Validated before any work, as the argparse parser did: a usage error
    # exits 2 with the usage line, whatever was asked besides.
    if bool(reference) != bool(hypothesis):
        raise click.UsageError("--reference and --hypothesis go together.")
    if bool(reference_rttm) != bool(hypothesis_rttm):
        raise click.UsageError("--reference-rttm and --hypothesis-rttm go together.")
    if timed and not (audio or audio_seconds):
        raise click.UsageError(
            "--time-command needs --audio (duration measured) or --audio-seconds "
            "(duration stated) to compute a real-time factor."
        )

    results: dict[str, Any] = {}
    # Recorded on every run, not only timed ones: a WER is reproducible only
    # if the model and the hardware that produced it are written down beside
    # it, and a silent CPU fallback is invisible in the number itself.
    results["device"] = device_report()

    # The pairs were checked above; these narrow the types to match. A file
    # that is not what its flag says (no SPEAKER line, not UTF-8, an empty
    # reference) is the caller's input, so it is one line on stderr and exit
    # 2, not a traceback.
    try:
        if reference and hypothesis:
            results["wer"] = word_error_rate(
                read_transcript(reference), read_transcript(hypothesis)
            )
        if reference_rttm and hypothesis_rttm:
            results["der"] = diarization_error_rate(
                read_rttm(reference_rttm),
                read_rttm(hypothesis_rttm),
                collar=not no_collar,
            )
    except ValueError as exc:
        # An input the scorer cannot read: one line, exit 2, as before lot 7,
        # with a failed envelope under --json.
        raise _BadInput(str(exc)) from exc
    if timed:
        # --audio wins when both are given: a measured duration beats a
        # remembered one, and saying which of the two produced the number is
        # part of the report rather than a detail of the run.
        if audio is not None:
            measured, seconds = True, measure_audio_seconds(audio)
        else:
            measured, seconds = False, float(audio_seconds or 0.0)
        results["speed"] = time_command(timed, seconds)
        results["speed"]["audio_s_source"] = "measured" if measured else "stated"

    if as_json:
        from os_helper.envelope import emit

        emit(results)
    else:
        print(format_report(results))
    return 0



class _BadInput(click.ClickException):
    """A reference or hypothesis the scorer cannot read: exit 2, as before lot 7."""

    exit_code = 2


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    from sprezzature_audio._contract import run

    return run(_cli, argv)


if __name__ == "__main__":
    raise SystemExit(main())
