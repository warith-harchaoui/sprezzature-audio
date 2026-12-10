"""
A quality metric either measures or says why it cannot; it never invents.

Four ways WER and DER (word and diarization error rates) answered a number
they had no grounds for, found on 2026-12-10:

* **A rate over an empty denominator.** ``max(n, 1)`` turned "no reference
  words" into WER 2.0 for two hypothesis words, and "no reference speech"
  into DER 75.0. A metric needs a reference; with none there is no number.
* **Segments no recording has.** A reference segment from 5 s to 1 s was
  scored as silence; ``"end": 1e308`` asked for that many 10 ms frames and
  took the HTTP worker down.
* **A search that never ends.** The label mapping was a brute force over
  ``(R + H)! / R!`` permutations, rescoring every frame each time: half a
  billion mappings for eight speakers on each side. It is an assignment
  problem, solved exactly in polynomial time.
* **Markup scored as speech.** ``<i>Hi</i>`` read as the words "i hi i".

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import itertools
import random
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import benchmark_stt as b  # noqa: E402


def test_wer_without_reference_words_is_refused() -> None:
    with pytest.raises(ValueError, match="no words"):
        b.word_error_rate([], ["a", "b"])


def test_der_without_reference_speech_is_refused() -> None:
    with pytest.raises(ValueError, match="no scored speech"):
        b.diarization_error_rate([("a", 0.0, 0.1)], [("a", 0.0, 1.0)])


@pytest.mark.parametrize(
    "segment",
    [("a", 5.0, 1.0), ("a", -1.0, 1.0), ("a", 0.0, float("inf")), ("a", 0.0, 1e308),
     ("a", float("nan"), 1.0)],
)
def test_an_impossible_segment_is_refused_before_any_frame(segment) -> None:
    with pytest.raises(ValueError):
        b.diarization_error_rate([segment], [("h", 0.0, 1.0)])
    with pytest.raises(ValueError):
        b.diarization_error_rate([("r", 0.0, 1.0)], [segment])


def test_the_mapping_is_the_best_one() -> None:
    """The assignment matches a brute force on every small random case."""
    rng = random.Random(7)
    for _ in range(150):
        rows, cols = rng.randint(1, 4), rng.randint(1, 4)
        gain = [[rng.choice([0, rng.randint(0, 40)]) for _ in range(cols)] for _ in range(rows)]
        chosen = b._best_assignment(gain)
        used = [c for c in chosen if c >= 0]
        assert len(used) == len(set(used))
        got = sum(gain[r][c] for r, c in enumerate(chosen) if c >= 0)
        best = max(
            sum(gain[r][c] for r, c in enumerate(perm) if c >= 0)
            for perm in itertools.permutations(list(range(cols)) + [-1] * rows, rows)
        )
        assert got == best


def test_eight_speakers_an_hour_long_score_in_seconds() -> None:
    """Eight on each side, an hour: the old search would not have returned."""
    reference = [(f"r{i % 8}", i * 10.0, i * 10 + 9.0) for i in range(360)]
    hypothesis = [(f"h{(i + 3) % 8}", i * 10.0, i * 10 + 9.0) for i in range(360)]
    began = time.perf_counter()
    result = b.diarization_error_rate(reference, hypothesis)
    assert time.perf_counter() - began < 30
    assert result["der"] == 0.0
    assert result["mapping"]["h3"] == "r0"


def test_two_unmatched_hypothesis_speakers_are_two_false_alarms() -> None:
    """Two extra speakers talking at once are two errors, not one."""
    result = b.diarization_error_rate(
        [("a", 0.0, 10.0)],
        [("x", 0.0, 10.0), ("y", 0.0, 10.0), ("z", 0.0, 10.0)],
        collar=False,
    )
    assert result["false_alarm_s"] == pytest.approx(2 * result["speech_s"], rel=0.01)


def test_markup_is_not_speech() -> None:
    assert b.transcript_words("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n<i>Hi</i> there\n") == [
        "hi", "there",
    ]


@pytest.fixture
def quiet_device_report(monkeypatch):
    """``main`` probes the accelerator, which can pull a Whisper model; not here."""
    monkeypatch.setattr(b, "device_report", lambda: {"platform": "test", "threads": 1})


@pytest.mark.parametrize(
    ("name", "content"),
    [("bad.rttm", "garbage\n"), ("bin.rttm", b"\xff\xfe\x00g")],
)
def test_a_wrong_file_is_one_line_not_a_traceback(
    tmp_path: Path, name, content, capsys, quiet_device_report
) -> None:
    good = tmp_path / "good.rttm"
    good.write_text("SPEAKER f 1 0 1 <NA> <NA> a <NA> <NA>\n", encoding="utf-8")
    bad = tmp_path / name
    bad.write_bytes(content if isinstance(content, bytes) else content.encode())
    code = b.main(["--reference-rttm", str(good), "--hypothesis-rttm", str(bad), "--json"])
    assert code == 2
    assert name in capsys.readouterr().err


def test_an_empty_reference_transcript_exits_two(
    tmp_path: Path, capsys, quiet_device_report
) -> None:
    empty, hyp = tmp_path / "ref.txt", tmp_path / "hyp.txt"
    empty.write_text("", encoding="utf-8")
    hyp.write_text("a b", encoding="utf-8")
    assert b.main(["--reference", str(empty), "--hypothesis", str(hyp)]) == 2
