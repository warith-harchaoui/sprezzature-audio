"""
The command-line contract of lot 7 (2026-12-28), held by every command here.

stdout carries the result alone; JSON is one envelope ``{ok, data, error}``
asked for with ``--json``; a failure from outside the code is one line on
stderr; Ctrl-C exits 130; a bug keeps its traceback. The caption audit is a
yes/no check that gates CI, so it answers as grep does: 0 readable, 1 faults
found, 2 when it could not run.

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import click
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import audit_captions  # noqa: E402
import diarize_from_nemo  # noqa: E402
import pick_voice  # noqa: E402
from os_helper import envelope as _envelope  # noqa: E402

from sprezzature_audio.cli import main as front_door  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
READABLE = "WEBVTT\n\n00:00:00.000 --> 00:00:03.000\nHello there.\n"
TOO_FAST = (
    "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n"
    "This cue holds far too many words to be read in a single second.\n"
)


def _track(tmp_path: Path, text: str) -> Path:
    track = tmp_path / "t.vtt"
    track.write_text(text, encoding="utf-8")
    return track


def test_a_readable_track_prints_a_successful_envelope(tmp_path, capsys) -> None:
    assert audit_captions.main([str(_track(tmp_path, READABLE)), "--json"]) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["ok"] is True and envelope["error"] is None
    assert envelope["data"]["cues"] == 1 and envelope["data"]["findings_total"] == 0


def test_faults_found_stay_ok_and_exit_one(tmp_path, capsys) -> None:
    assert audit_captions.main([str(_track(tmp_path, TOO_FAST)), "--json"]) == 1
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["ok"] is True and envelope["data"]["findings_total"] >= 1


def test_a_missing_track_is_a_failed_envelope_and_one_line(tmp_path, capsys) -> None:
    missing = tmp_path / "nope.vtt"
    assert audit_captions.main([str(missing), "--json"]) == 2
    out, err = capsys.readouterr()
    envelope = json.loads(out)
    assert envelope["ok"] is False and envelope["data"] is None
    assert envelope["error"]["type"] == "FileNotFoundError"
    assert err.strip().splitlines() == [f"Error: FileNotFoundError: {missing}: no such file"]


def test_a_missing_source_is_one_line_and_exit_one(tmp_path, capsys) -> None:
    missing = tmp_path / "nope.wav"
    assert diarize_from_nemo.main([str(missing)]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.strip().splitlines() == [f"Error: FileNotFoundError: No such file: {missing}"]


def test_the_voice_list_keeps_its_hint_off_stdout(capsys, monkeypatch) -> None:
    monkeypatch.setattr(pick_voice, "engine_is_available", lambda name: False)
    assert pick_voice.main(["--engine", "kokoro"]) == 0
    out, err = capsys.readouterr()
    assert "[kokoro]" in out
    assert "Use one of the voices above" in err and "Use one of" not in out


def test_ctrl_c_exits_130(tmp_path, capsys, monkeypatch) -> None:
    def interrupted(*_a: object, **_kw: object) -> list:
        raise KeyboardInterrupt

    monkeypatch.setattr(audit_captions, "audit", interrupted)
    code = audit_captions.main([str(_track(tmp_path, READABLE)), "--json"])
    assert code == _envelope.INTERRUPTED
    assert json.loads(capsys.readouterr().out)["error"]["type"] == "KeyboardInterrupt"


def test_a_bug_keeps_its_traceback(tmp_path, monkeypatch) -> None:
    def buggy(*_a: object, **_kw: object) -> list:
        raise ZeroDivisionError("a bug")

    monkeypatch.setattr(audit_captions, "audit", buggy)
    with pytest.raises(ZeroDivisionError):
        audit_captions.main([str(_track(tmp_path, READABLE))])


@pytest.mark.parametrize("module", [audit_captions, diarize_from_nemo])
def test_format_json_is_refused_with_the_flag_that_replaced_it(module, tmp_path, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        module.main([str(_track(tmp_path, READABLE)), "--format", "json"])
    assert exc.value.code == 2
    assert "--json" in capsys.readouterr().err


def test_the_front_door_uses_the_envelope_group() -> None:
    assert isinstance(front_door, _envelope.Group)


def test_no_command_offers_json_as_a_format_choice() -> None:
    """In the source of the package and of every script."""
    pattern = re.compile(r"Choice\(\s*\[[^\]]*[\"']json[\"']", re.S)
    sources = [*REPO.glob("sprezzature_audio/**/*.py"), *REPO.glob("scripts/*.py")]
    offending = [str(p) for p in sources if pattern.search(p.read_text(encoding="utf-8"))]
    for command in (audit_captions._cli, diarize_from_nemo._cli):
        for param in command.params:
            if param.name == "fmt" and isinstance(param.type, click.Choice):
                assert "json" not in param.type.choices
    assert offending == []


def test_the_envelope_comes_from_os_helper_and_stays_light() -> None:
    """No copy of the envelope is left, and the CLI imports pull neither requests nor yaml."""
    assert not (REPO / "sprezzature_audio" / "_envelope.py").exists()
    probe = (
        "import sys\n"
        "import sprezzature_audio.cli, sprezzature_audio._contract\n"
        "heavy = sorted(m for m in sys.modules if m.split('.')[0] in ('requests', 'yaml'))\n"
        "print('os_helper.envelope' in sys.modules, heavy)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe], cwd=REPO, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "True []"
