"""
A recording the extractor cannot read is refused by name, with no traceback.

The captions and diarization commands each carried a copy of
``extract_audio``. Neither caught what extraction raises on a corrupt or
truncated file: ``audio-helper`` asserts, ``ffmpeg-python`` raises its own
``Error``, the bare ``ffmpeg`` fallback raises ``CalledProcessError`` with
its stderr thrown away, and only one copy had a timeout. Each one reached
the user as a traceback. One function now serves both, and every failure
leaves it as ``ValueError`` (unreadable input) or ``RuntimeError`` (a wedged
ffmpeg), which the command-line contract prints as one ``Error:`` line.

No real ffmpeg runs here: the helpers and the subprocess are stubbed.

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import _extract  # noqa: E402
import captions_from_whisper  # noqa: E402
import diarize_from_nemo  # noqa: E402

FFMPEG_STDERR = (
    b"[mp3 @ 0x1] Header missing\nbroken.mp3: Invalid data found when processing input\n"
)


@pytest.fixture
def no_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make both helper libraries unimportable, so the ffmpeg fallback runs."""
    monkeypatch.setitem(sys.modules, "audio_helper", None)
    monkeypatch.setitem(sys.modules, "video_helper", None)
    monkeypatch.setattr(_extract.osh, "which", lambda name: "/usr/bin/ffmpeg")


def _broken(tmp_path: Path) -> Path:
    src = tmp_path / "broken.mp3"
    src.write_bytes(b"not audio")
    return src


def test_both_commands_share_one_extractor() -> None:
    assert captions_from_whisper.extract_audio is diarize_from_nemo.extract_audio


def test_an_ffmpeg_failure_names_the_file_and_keeps_its_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_helpers: None
) -> None:
    def fail(cmd: list[str], **kwargs: object) -> dict[str, object]:
        assert kwargs.get("timeout"), "the ffmpeg fallback must carry a timeout"
        return {"code": 1, "out": "", "err": FFMPEG_STDERR.decode()}

    monkeypatch.setattr(_extract.osh, "system", fail)
    with pytest.raises(ValueError, match="broken.mp3") as exc:
        _extract.extract_audio(_broken(tmp_path), tmp_path / "out.wav")
    assert "Invalid data found when processing input" in str(exc.value)


def test_a_wedged_ffmpeg_is_a_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_helpers: None
) -> None:
    def hang(cmd: list[str], **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd, float(kwargs["timeout"]))  # type: ignore[arg-type]

    monkeypatch.setattr(_extract.osh, "system", hang)
    with pytest.raises(RuntimeError, match="broken.mp3"):
        _extract.extract_audio(_broken(tmp_path), tmp_path / "out.wav")


def test_an_audio_helper_assertion_is_a_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = ModuleType("audio_helper")

    def refuse(*args: object, **kwargs: object) -> str:
        raise AssertionError("Invalid input audio file: broken.mp3")

    fake.sound_converter = refuse  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_helper", fake)
    monkeypatch.setitem(sys.modules, "video_helper", None)
    with pytest.raises(ValueError, match="Invalid input audio file"):
        _extract.extract_audio(_broken(tmp_path), tmp_path / "out.wav")


@pytest.mark.parametrize("module", [captions_from_whisper, diarize_from_nemo])
def test_the_command_answers_one_error_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    no_helpers: None,
    module: ModuleType,
) -> None:
    def fail(cmd: list[str], **kwargs: object) -> dict[str, object]:
        return {"code": 1, "out": "", "err": FFMPEG_STDERR.decode()}

    monkeypatch.setattr(_extract.osh, "system", fail)
    code = module.main([str(_broken(tmp_path))])
    err = capsys.readouterr().err
    assert code == 1
    assert "Error: ValueError" in err and "broken.mp3" in err
    assert "Traceback" not in err
