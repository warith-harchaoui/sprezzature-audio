"""
The caption audit judges the track a viewer gets, not a tidied copy of it.

Two ways the audit used to look at something other than the screen, both
found on 2026-12-10 by feeding it hostile files.

* **It read a sorted copy.** The shared reader sorts cues by time, which is
  what every merger and renderer wants. The audit took the same sorted list,
  so a track whose second cue starts before its first passed as "all
  readable", although its own docstring listed "cues out of order" under
  ``cue-reversed``.
* **It counted markup as text.** ``<i>Hi</i> <c.yellow>there</c> friend``
  is fifteen visible characters over two seconds; the audit counted the tags
  and reported 18 characters per second, over the ceiling. Line width had
  the same fault.

The class is "a defect measured on a representation the viewer never
sees", so the tests feed the raw file and compare against visible text.

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import audit_captions  # noqa: E402
from _vtt import parse  # noqa: E402

OUT_OF_ORDER = (
    "WEBVTT\n\n"
    "00:00:02.000 --> 00:00:03.000\nsecond\n\n"
    "00:00:00.000 --> 00:00:01.000\nfirst\n"
)

STYLED = (
    "WEBVTT\n\n"
    "00:00:00.000 --> 00:00:02.000\n"
    "<i>Hi</i> <c.yellow>there</c> friend\n"
)


def test_cues_out_of_order_are_reported_from_the_file(tmp_path: Path) -> None:
    """The command line reads the file's own order and flags the reversal."""
    track = tmp_path / "order.vtt"
    track.write_text(OUT_OF_ORDER, encoding="utf-8")
    assert audit_captions.main([str(track)]) == 1


def test_the_library_audit_sees_the_order_it_is_given() -> None:
    """Handed the file's order, ``audit`` reports the cue that goes backwards."""
    findings = audit_captions.audit(parse(OUT_OF_ORDER, ordered=False))
    assert [f.rule for f in findings] == ["cue-reversed"]


def test_markup_is_not_counted_as_reading() -> None:
    """Fifteen visible characters over two seconds is 7.5 cps, not 18."""
    assert audit_captions.audit(parse(STYLED)) == []


def test_markup_does_not_widen_a_line() -> None:
    """A 40-character line wrapped in a class span is still 40 characters."""
    line = "x" * 40
    doc = f"WEBVTT\n\n00:00:00.000 --> 00:00:06.000\n<c.loud.yellow>{line}</c>\n"
    assert "line-too-wide" not in {f.rule for f in audit_captions.audit(parse(doc))}


def test_a_cue_of_markup_alone_is_empty() -> None:
    """``<i></i>`` puts a blank box on screen, as an empty cue does."""
    doc = "WEBVTT\n\n00:00:00.000 --> 00:00:02.000\n<i></i>\n"
    assert "cue-empty" in {f.rule for f in audit_captions.audit(parse(doc))}


def test_a_threshold_of_zero_is_refused(tmp_path: Path) -> None:
    """``--cps 0`` would flag every cue; the parser says so instead."""
    track = tmp_path / "ok.vtt"
    track.write_text(STYLED, encoding="utf-8")
    try:
        audit_captions.main([str(track), "--cps", "0"])
    except SystemExit as exc:
        assert exc.code == 2
    else:  # pragma: no cover - the assertion is the point
        raise AssertionError("--cps 0 was accepted")
