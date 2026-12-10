"""
A speaker the reader found survives every adapter that comes after it.

The shared WebVTT reader lifts ``<v Ada>`` into ``Cue.speaker``. Until
2026-12-10, ``parse_caption_cues`` then built its dicts from start, end and
text only, so the name was dropped one step later:

* ``POST /v1/captions/convert`` turned a speaker-labelled WebVTT into a
  SubRip file and a text transcript with no names at all;
* ``sprezzature-audio-name`` recovered names by zipping every voice tag in
  the file against the cue list, so one untagged cue moved each later name
  onto its neighbour.

Around the same seam, three inputs crashed the merge: a speaker label such
as "²" (``str.isdigit`` says yes, ``int`` says no), a turn missing a key,
and a ``--speakers`` file that did not exist, which was skipped in silence.

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import caption_diarize as cd  # noqa: E402
import name_from_transcript as nft  # noqa: E402

VOICED = (
    "WEBVTT\n\n"
    "00:00:00.000 --> 00:00:01.000\n<v Ada>Hello\n\n"
    "00:00:01.000 --> 00:00:02.000\nuntagged\n\n"
    "00:00:02.000 --> 00:00:03.000\n<v Bob>Hi\n"
)


@pytest.mark.parametrize(
    ("render", "expected"),
    [
        (cd.render_srt, ["Ada: Hello", "Bob: Hi"]),
        (cd.render_vtt, ["<v Ada>Hello", "<v Bob>Hi"]),
        (cd.render_text, ["Ada: Hello", "Bob: Hi"]),
    ],
)
def test_conversion_keeps_the_names(render, expected) -> None:
    """Each renderer writes back the speakers the reader found."""
    out = render(cd.parse_caption_cues(VOICED))
    for fragment in expected:
        assert fragment in out


def test_name_recovery_pairs_each_cue_with_its_own_tag() -> None:
    """An untagged cue inherits the name before it; later names do not shift."""
    cues = nft._repopulate_speaker_ids(cd.parse_caption_cues(VOICED), VOICED)
    assert [c["speaker"] for c in cues] == ["Ada", "Ada", "Bob"]


def test_a_label_that_is_a_digit_but_not_a_number_does_not_crash() -> None:
    """"²" passes ``isdigit`` and fails ``int``; it is kept as written."""
    out = cd.attribute_speakers(
        [{"start": 0.0, "end": 1.0, "text": "x"}],
        [{"speaker": "²", "start": 0.0, "end": 1.0}],
    )
    assert out[0]["speaker"] == "²"


def test_plain_text_resolves_markup() -> None:
    """A text transcript prints what the screen shows, not the tags."""
    cues = [{"start": 0.0, "end": 1.0, "text": "<i>R&amp;D</i>"}]
    assert cd.render_text(cues) == "R&D\n"


def _files(tmp_path: Path, turns: object) -> tuple[Path, Path]:
    captions = tmp_path / "t.vtt"
    captions.write_text(VOICED, encoding="utf-8")
    diarization = tmp_path / "t.diarization.json"
    diarization.write_text(json.dumps(turns), encoding="utf-8")
    return captions, diarization


@pytest.mark.parametrize(
    "turns",
    [{"not": "a list"}, [{"start": 0, "end": 1}], [{"speaker": "a", "start": "x", "end": 1}]],
)
def test_a_malformed_turn_file_is_named_not_raised(tmp_path: Path, turns, capsys) -> None:
    """A bad diarization file exits 1 with its path, never a traceback."""
    captions, diarization = _files(tmp_path, turns)
    assert cd.main(["--captions", str(captions), "--diarization", str(diarization)]) == 1
    assert str(diarization) in capsys.readouterr().err


def test_a_missing_speakers_file_is_an_error(tmp_path: Path, capsys) -> None:
    """``--speakers`` that names nothing used to be ignored in silence."""
    captions, diarization = _files(tmp_path, [{"speaker": "0", "start": 0, "end": 3}])
    code = cd.main([
        "--captions", str(captions), "--diarization", str(diarization),
        "--speakers", str(tmp_path / "absent.json"),
    ])
    assert code == 1
    assert "absent.json" in capsys.readouterr().err
