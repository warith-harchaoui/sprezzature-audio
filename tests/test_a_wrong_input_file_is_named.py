"""
A wrong input file is refused by name, before any work, with no traceback.

Two cases found on 2026-12-10 that the caption and metric fixes did not
cover, then four in the speaker identifier on 2026-12-30. ``--batch-size 0`` reached ``range(0, n, 0)`` inside the translator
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

import identify_from_titanet as identify  # noqa: E402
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


# ── identify_from_titanet ──────────────────────────────────────────────────


def _silence(path: Path, seconds: float = 0.5, rate: int = 16000) -> Path:
    import wave

    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\x00\x00" * int(seconds * rate))
    return path


def test_a_slice_past_the_end_is_empty_not_an_error(tmp_path: Path) -> None:
    # A turn that starts after the audio ends (a diarization computed on a
    # longer file) used to raise wave.Error from setpos().
    src = _silence(tmp_path / "in.wav")
    assert identify.slice_wav(src, tmp_path / "clip.wav", 2.0, 3.0) == 0


def test_an_empty_clip_is_never_embedded(tmp_path: Path) -> None:
    src = _silence(tmp_path / "in.wav")

    class Model:
        def get_embedding(self, path: str) -> object:
            raise AssertionError(f"an empty clip was embedded: {path}")

    turns = [{"start": 5.0, "end": 8.0, "speaker": "speaker_0"}]
    assert identify.build_speaker_centroids(Model(), src, turns) == {}


def _no_model(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    loaded: list[str] = []
    monkeypatch.setattr(identify, "_titanet_model", lambda tag, dev: loaded.append(tag))
    return loaded


def test_a_turn_without_a_speaker_names_the_file_and_the_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    turns = tmp_path / "talk.diarization.json"
    turns.write_text('[{"start": 0, "end": 1}]', encoding="utf-8")
    loaded = _no_model(monkeypatch)
    code = identify.main([str(turns), "--audio", str(_silence(tmp_path / "talk.wav"))])
    err = capsys.readouterr().err
    assert code == 1
    assert "talk.diarization.json" in err and "turn 0" in err
    assert loaded == [], "the model was loaded before the turns were read"


def test_an_unreadable_recording_is_refused_before_the_model_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    turns = tmp_path / "talk.diarization.json"
    turns.write_text('[{"start": 0, "end": 1, "speaker": "speaker_0"}]', encoding="utf-8")
    loaded = _no_model(monkeypatch)

    def unreadable(src: Path, dst: Path) -> None:
        raise ValueError(f"cannot read the audio of {src}")

    monkeypatch.setattr(identify, "extract_audio", unreadable)
    code = identify.main([str(turns), "--audio", str(_silence(tmp_path / "talk.wav"))])
    assert code == 1
    assert loaded == []


def test_a_misspelt_refs_folder_is_a_usage_error(tmp_path: Path, monkeypatch) -> None:
    # A typo in --refs used to give an empty reference set: every speaker
    # kept its anonymous id and the run reported success.
    turns = tmp_path / "talk.diarization.json"
    turns.write_text('[{"start": 0, "end": 1, "speaker": "speaker_0"}]', encoding="utf-8")
    _no_model(monkeypatch)
    audio = _silence(tmp_path / "talk.wav")
    with pytest.raises(SystemExit) as exc:
        identify.main([str(turns), "--audio", str(audio), "--refs", str(tmp_path / "voicse")])
    assert exc.value.code == 2
