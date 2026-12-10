"""
A wrong input file is refused by name, before any work, with no traceback.

Two cases found on 2026-12-10 that the caption and metric fixes did not
cover. ``--batch-size 0`` reached ``range(0, n, 0)`` inside the translator
and a negative size wrote an empty track; a narration ``--segments`` file
that was not JSON answered "Expecting value: line 1 column 1" without
saying which file.

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import narrate_kokoro  # noqa: E402
import translate_captions  # noqa: E402


@pytest.mark.parametrize("size", ["0", "-1"])
def test_a_batch_size_below_one_is_a_usage_error(tmp_path: Path, size: str) -> None:
    track = tmp_path / "t.vtt"
    track.write_text("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nhi\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        translate_captions.main([str(track), "--lang", "fr", "--batch-size", size])
    assert exc.value.code == 2


def test_segments_that_are_not_json_name_the_file(tmp_path: Path, capsys) -> None:
    segments = tmp_path / "blocks.json"
    segments.write_text("not json", encoding="utf-8")
    code = narrate_kokoro.main(["--segments", str(segments), "--out-dir", str(tmp_path / "out")])
    assert code == 1
    assert "blocks.json" in capsys.readouterr().err
