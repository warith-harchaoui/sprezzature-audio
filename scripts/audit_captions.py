#!/usr/bin/env python3
"""
audit_captions — are these captions readable at the speed they go by?

This package drafts captions, diarizes speakers and translates tracks. What it
never asked is whether the result can be *read*. That question is not the same
as whether the transcription is accurate: a perfectly accurate caption that
holds 90 characters on screen for half a second is unreadable, and a
perfectly accurate track whose cues overlap renders as two lines fighting for
the same space.

Whether a ``<track>`` element exists at all is the HTML linter's question, and
``sprezzature-accessibility`` answers it. Whether what is inside that track is
usable is this package's, and nothing asked it until now.

The rules are static — they need the caption file and nothing else — and they
come from the published style guides rather than from taste:

================  =========================================================
``cue-overlap``   A cue starts before the previous one ends. Renderers
                  either stack them or drop one; neither is what was meant.
``cue-reversed``  End before start, or a cue that starts before the one
                  written above it.
``cue-empty``     A timed cue with no text: a blank box, on screen, timed.
``cue-too-fast``  Above the reading-speed ceiling (Netflix TTSG: 17
                  characters per second for adult content).
``cue-too-brief`` Under the minimum duration (Netflix TTSG: 5/6 second).
                  Below that the eye registers a flash, not a sentence.
``cue-too-long``  Over the maximum duration (Netflix TTSG: 7 seconds). A cue
                  that lingers has usually swallowed a sentence boundary.
``line-too-wide`` Over the per-line character budget (Netflix TTSG: 42).
                  Wider lines wrap unpredictably across players.
``too-many-lines``More than two lines in one cue (BBC and Netflix agree).
================  =========================================================

Every threshold is a flag, because the numbers are conventions rather than
laws and a children's programme or a dense technical talk justifies different
ones. The defaults are named so nobody has to guess where they came from.

Usage
-----
::

    sprezzature-audio-audit talk.vtt
    sprezzature-audio-audit talk.srt --cps 20 --json

Exits 1 when any finding is reported, so it gates a build the way the lint
half of every sibling brick does.

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import click  # noqa: E402
from _click import FormatChoice, sprezzature_command  # noqa: E402
from _vtt import Cue, parse, plain  # noqa: E402

#: Netflix Timed Text Style Guide, adult content. Named rather than inlined
#: so the next reader knows these are conventions with a source, not numbers
#: somebody liked.
DEFAULT_CPS: float = 17.0
DEFAULT_MIN_SECONDS: float = 5 / 6
DEFAULT_MAX_SECONDS: float = 7.0
DEFAULT_LINE_CHARS: int = 42
DEFAULT_MAX_LINES: int = 2


@dataclass(frozen=True)
class Finding:
    """One caption that cannot be read as timed."""

    rule: str
    cue: int
    start: float
    message: str

    def __str__(self) -> str:
        return f"cue {self.cue} @ {self.start:7.3f}s  {self.rule}: {self.message}"


def _characters(cue: Cue) -> int:
    """Visible characters, which is what a reader actually processes.

    Markup is not on screen: ``<i>`` and ``<c.yellow>`` used to count as
    characters, so a styled cue read as faster and wider than it was.
    """
    return len(re.sub(r"\s+", " ", plain(cue.text)).strip())


def _visible_lines(cue: Cue) -> list[str]:
    """The cue's lines as a viewer sees them, markup removed."""
    return [line for line in (plain(raw).strip() for raw in cue.lines) if line]


def audit(
    cues: list[Cue],
    *,
    cps: float = DEFAULT_CPS,
    min_seconds: float = DEFAULT_MIN_SECONDS,
    max_seconds: float = DEFAULT_MAX_SECONDS,
    line_chars: int = DEFAULT_LINE_CHARS,
    max_lines: int = DEFAULT_MAX_LINES,
) -> list[Finding]:
    """Report every cue that cannot be read as timed."""
    findings: list[Finding] = []
    previous: Cue | None = None
    previous_index = 0

    # The shared reader returns cues in time order without numbering them —
    # a cue's identity is its position in the track, which is what a reader
    # scrubbing a timeline actually counts.
    for index, cue in enumerate(cues, start=1):
        if cue.end <= cue.start:
            findings.append(
                Finding(
                    "cue-reversed",
                    index,
                    cue.start,
                    f"ends at {cue.end:.3f}s, which is not after it starts",
                )
            )
        if previous is not None and cue.start < previous.start:
            # A track whose cues are out of order. The shared reader sorts
            # by default, which is why this rule never fired until the audit
            # asked for the file's own order.
            findings.append(
                Finding(
                    "cue-reversed",
                    index,
                    cue.start,
                    f"starts before cue {previous_index}, which comes earlier in "
                    f"the file; WebVTT wants cues in start order, a strict parser "
                    f"rejects the track and a lenient one re-sorts it",
                )
            )
        elif previous is not None and cue.start < previous.end:
            findings.append(
                Finding(
                    "cue-overlap",
                    index,
                    cue.start,
                    f"starts {previous.end - cue.start:.3f}s before cue "
                    f"{previous_index} ends; players either stack the two or drop "
                    f"one, and neither is what was meant",
                )
            )
        if not plain(cue.text).strip():
            findings.append(
                Finding(
                    "cue-empty",
                    index,
                    cue.start,
                    "a timed cue with no text: a blank caption box, on screen, "
                    "for its full duration",
                )
            )
            previous, previous_index = cue, index
            continue

        duration = max(cue.duration, 0.0)
        if 0 < duration < min_seconds:
            findings.append(
                Finding(
                    "cue-too-brief",
                    index,
                    cue.start,
                    f"{duration:.3f}s on screen, under the {min_seconds:.3f}s "
                    f"floor; the eye registers a flash, not a sentence",
                )
            )
        if duration > max_seconds:
            findings.append(
                Finding(
                    "cue-too-long",
                    index,
                    cue.start,
                    f"{duration:.1f}s on screen, over the {max_seconds:.0f}s "
                    f"ceiling; a cue that lingers has usually swallowed a "
                    f"sentence boundary",
                )
            )
        if duration > 0:
            speed = _characters(cue) / duration
            if speed > cps:
                findings.append(
                    Finding(
                        "cue-too-fast",
                        index,
                        cue.start,
                        f"{speed:.1f} characters per second, over the {cps:.0f} "
                        f"ceiling: accurate and still unreadable at the speed it "
                        f"goes by",
                    )
                )
        lines = _visible_lines(cue)
        for line in lines:
            if len(line) > line_chars:
                findings.append(
                    Finding(
                        "line-too-wide",
                        index,
                        cue.start,
                        f"a line of {len(line)} characters, over the "
                        f"{line_chars}-character budget; wider lines wrap "
                        f"differently in every player",
                    )
                )
                break
        if len(lines) > max_lines:
            findings.append(
                Finding(
                    "too-many-lines",
                    index,
                    cue.start,
                    f"{len(lines)} lines in one cue, over {max_lines}; the "
                    f"extra lines cover the picture they are describing",
                )
            )
        previous, previous_index = cue, index

    return findings


@sprezzature_command(
    "sprezzature-audio-audit",
    help=(
        "Check that a caption track can be read at the speed it goes by: "
        "no overlapping or reversed cues, nothing too fast, too brief, "
        "too long, too wide or too tall. Reads WebVTT or SubRip."
    ),
    epilog=(
        "\b\n"
        "Examples:\n"
        "  sprezzature-audio-audit talk.vtt\n"
        "  sprezzature-audio-audit talk.srt --cps 20\n"
        "  sprezzature-audio-audit talk.vtt --json\n"
        "\n"
        "Defaults follow the Netflix Timed Text Style Guide for adult "
        "content (17 cps, 5/6 s minimum, 7 s maximum, 42 characters per "
        "line) and the two-line convention BBC and Netflix share. They "
        "are conventions, not laws: a children's programme or a dense "
        "technical talk justifies different numbers, which is why each "
        "one is a flag.\n"
    ),
)
@click.argument("track", type=click.Path(path_type=Path))
@click.option(
    "--cps",
    type=click.FloatRange(min=0, min_open=True),
    default=DEFAULT_CPS,
    metavar="N",
    help=f"Reading-speed ceiling, characters per second (default: {DEFAULT_CPS:.0f}).",
)
@click.option(
    "--min-seconds",
    type=click.FloatRange(min=0),
    default=DEFAULT_MIN_SECONDS,
    metavar="S",
    help="Shortest a cue may stay on screen (default: 5/6 s).",
)
@click.option(
    "--max-seconds",
    type=click.FloatRange(min=0, min_open=True),
    default=DEFAULT_MAX_SECONDS,
    metavar="S",
    help=f"Longest a cue may stay on screen (default: {DEFAULT_MAX_SECONDS:.0f} s).",
)
@click.option(
    "--line-chars",
    type=click.IntRange(min=1),
    default=DEFAULT_LINE_CHARS,
    metavar="N",
    help=f"Characters per line (default: {DEFAULT_LINE_CHARS}).",
)
@click.option(
    "--max-lines",
    type=click.IntRange(min=1),
    default=DEFAULT_MAX_LINES,
    metavar="N",
    help=f"Lines per cue (default: {DEFAULT_MAX_LINES}).",
)
# JSON is --json since lot 7 (2026-12-28); --format names it when asked.
@click.option(
    "--format",
    "fmt",
    type=FormatChoice(["text"]),
    default="text",
    help="Output shape of the report (default: text). JSON is --json.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print one JSON envelope {ok, data, error} instead of the text report.",
)
def _cli(
    track: Path,
    cps: float,
    min_seconds: float,
    max_seconds: float,
    line_chars: int,
    max_lines: int,
    fmt: str,
    as_json: bool,
) -> int:
    """Click command body: audit one track and return the exit code."""
    # Raised, not printed: the contract turns them into one error line, a
    # failed envelope under --json, and exit 2, the code of a check that
    # could not run.
    if not track.is_file():
        raise FileNotFoundError(f"{track}: no such file")

    # The file's own order, not a sorted copy: out-of-order cues are a
    # defect this audit reports, and sorting first would hide it.
    cues = parse(track.read_text(encoding="utf-8", errors="replace"), ordered=False)
    if not cues:
        raise ValueError(f"{track}: no cues found — is this a WebVTT or SubRip file?")

    findings = audit(
        cues,
        cps=cps,
        min_seconds=min_seconds,
        max_seconds=max_seconds,
        line_chars=line_chars,
        max_lines=max_lines,
    )

    if as_json:
        from sprezzature_audio._envelope import emit

        emit(
            {
                "cues": len(cues),
                "findings_total": len(findings),
                "findings": [
                    {
                        "rule": f.rule,
                        "cue": f.cue,
                        "start": round(f.start, 3),
                        "message": f.message,
                    }
                    for f in findings
                ],
            }
        )
    else:
        for finding in findings:
            print(finding)
        print(
            f"{len(cues)} cue(s), {len(findings)} finding(s)."
            if findings
            else f"{len(cues)} cue(s), all readable."
        )
    return 1 if findings else 0


def main(argv: list[str] | None = None) -> int:
    """Audit one caption file: 0 readable, 1 faults found, 2 could not run."""
    from sprezzature_audio._contract import run

    return run(_cli, argv, exit_code_on_failure=2)


if __name__ == "__main__":
    sys.exit(main())
