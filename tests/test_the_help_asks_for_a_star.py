"""Every command line ends its ``--help`` on the same invitation to star the repository.

One blank line, then ``⭐️ on GitHub: <url>``, as the last line of the help of
each console script the package installs (the MCP and skill servers are not
command lines).
"""

import importlib
import sys

import pytest

STAR = "⭐️ on GitHub: https://github.com/warith-harchaoui/sprezzature-audio"

# Hand-listed rather than read from pyproject.toml: tomllib does not exist on
# Python 3.10, the floor, and an installed wheel has no pyproject.toml anyway.
ENTRY_POINTS = [
    ("make-audio", "sprezzature_audio.cli:main"),
    ("sprezzature-audio", "sprezzature_audio.cli:main"),
    ("sprezzature-audio-audit", "sprezzature_audio_scripts.audit_captions:main"),
    ("sprezzature-audio-narrate-kokoro", "sprezzature_audio_scripts.narrate_kokoro:main"),
    ("sprezzature-audio-narrate-openvoice", "sprezzature_audio_scripts.narrate_openvoice:main"),
    ("sprezzature-audio-narrate-chatterbox", "sprezzature_audio_scripts.narrate_chatterbox:main"),
    ("sprezzature-audio-voice", "sprezzature_audio_scripts.pick_voice:main"),
    ("sprezzature-audio-install-voice", "sprezzature_audio_scripts.install_narrate:main"),
    ("sprezzature-audio-captions", "sprezzature_audio_scripts.captions_from_whisper:main"),
    ("sprezzature-audio-diarize", "sprezzature_audio_scripts.diarize_from_nemo:main"),
    ("sprezzature-audio-identify", "sprezzature_audio_scripts.identify_from_titanet:main"),
    ("sprezzature-audio-pipeline", "sprezzature_audio_scripts.caption_diarize:main"),
    ("sprezzature-audio-name", "sprezzature_audio_scripts.name_from_transcript:main"),
    ("sprezzature-audio-translate", "sprezzature_audio_scripts.translate_captions:main"),
    ("sprezzature-audio-install", "sprezzature_audio_scripts.install_captions:main"),
    ("sprezzature-audio-install-diarize", "sprezzature_audio_scripts.install_diarize:main"),
    ("sprezzature-audio-benchmark", "sprezzature_audio_scripts.benchmark_stt:main"),
]


@pytest.mark.parametrize(("name", "target"), ENTRY_POINTS, ids=[n for n, _ in ENTRY_POINTS])
def test_the_help_ends_with_the_star_line(name, target, monkeypatch, capsys):
    module, attr = target.split(":")
    main = getattr(importlib.import_module(module), attr)
    monkeypatch.setattr(sys, "argv", [name, "--help"])
    try:
        main()
    except SystemExit as exc:
        assert exc.code in (0, None)
    lines = capsys.readouterr().out.rstrip().splitlines()
    assert lines[-1].strip() == STAR
    assert lines[-2].strip() == ""
