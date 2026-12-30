"""
The vocabulary prompt never reads the file the captions tool is about to write.

``interview.vtt`` beside ``interview.mp3`` is the captions tool's own default
output. Read raw, it fed ``WEBVTT``, timings and the previous run's mistakes
into the next run's prompt, which changed the cache key on every run. These
tests pin the three guards: ``auto_project`` comes first, the output path is
never a source, a caption sibling contributes its cue text only.

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import _vocab as vocab  # noqa: E402

PREVIOUS_RUN = (
    "WEBVTT\n\n"
    "NOTE Transcribed by Whisper\n\n"
    "1\n"
    "00:00:00.000 --> 00:00:02.000\n"
    "<v Ada>Grace Hopper wrote `FLOW-MATIC`.\n"
)


def _media(tmp_path: Path) -> Path:
    media = tmp_path / "interview.mp3"
    media.touch()
    return media


def test_auto_project_wins_over_a_caption_sibling(tmp_path: Path) -> None:
    """An explicit ``--auto-project`` is honoured even beside an old track."""
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    (tmp_path / "README.md").write_text("Use `Tailwind` here.", encoding="utf-8")
    media = _media(tmp_path)
    (tmp_path / "interview.vtt").write_text(PREVIOUS_RUN, encoding="utf-8")
    terms = vocab.resolve_vocab_terms(media, auto_project=True)
    assert "Tailwind" in terms


def test_the_output_path_is_never_a_source(tmp_path: Path) -> None:
    """The sibling the run will overwrite contributes nothing."""
    media = _media(tmp_path)
    track = tmp_path / "interview.vtt"
    track.write_text(PREVIOUS_RUN, encoding="utf-8")
    assert vocab.resolve_vocab_terms(media, output=track) == []


def test_a_caption_sibling_gives_its_cue_text_only(tmp_path: Path) -> None:
    """``WEBVTT``, ``NOTE`` and the voice tag never reach the prompt."""
    media = _media(tmp_path)
    (tmp_path / "interview.vtt").write_text(PREVIOUS_RUN, encoding="utf-8")
    terms = vocab.resolve_vocab_terms(media)
    assert "FLOW-MATIC" in terms
    assert "Hopper" in terms
    assert not {"WEBVTT", "NOTE", "Transcribed", "Whisper", "Ada"} & set(terms)


def test_the_captions_tool_does_not_read_its_previous_track(tmp_path: Path, monkeypatch) -> None:
    """A second run over the same file gets the same prompt as the first."""
    import captions_from_whisper as cfw

    media = _media(tmp_path)
    (tmp_path / "interview.vtt").write_text(PREVIOUS_RUN, encoding="utf-8")
    prompts: list[str] = []

    def fake_transcribe(source: Path, **kwargs: object) -> str:
        prompts.append(str(kwargs["initial_prompt"]))
        return "WEBVTT\n\n"

    monkeypatch.setattr(cfw, "transcribe", fake_transcribe)
    assert cfw.main([str(media), "--format", "vtt", "--lang", "en"]) == 0
    assert prompts == [""]
