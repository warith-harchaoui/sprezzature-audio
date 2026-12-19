"""
Where nobody named a model, the scripts ask for the suite's, not the package's.

best-engine-ai-helper's built-in text model (``qwen3:8b`` on Ollama) is chosen
for any user of that package. ``translate_captions`` and
``name_from_transcript`` fell back on it, so on a machine with nothing set and
a server holding several models they asked for one this suite does not use.
Both now resolve through ``scripts/_llm.py``.

Author
------
Warith HARCHAOUI <warithmetics@deraison.ai>
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import _llm  # noqa: E402

pytest.importorskip("best_engine_ai_helper.server")

_KEYS = ("OLLAMA_MODEL", "BEST_LLM_TEXT", "SPREZZATURE_LLM_TEXT")


@pytest.fixture
def blank(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """No variable set, no saved selection."""
    for key in _KEYS:
        monkeypatch.delenv(key, raising=False)
    from best_engine_ai_helper import config

    monkeypatch.setattr(config, "load_config", lambda: {})
    return monkeypatch


def test_a_blank_machine_asks_for_the_suite_model(blank: pytest.MonkeyPatch) -> None:
    assert _llm.named_model() == "mistral-5-nano"
    assert _llm.resolve_model(["qwen3:8b", "mistral-5-nano"]) == "mistral-5-nano"


def test_a_named_model_wins(blank: pytest.MonkeyPatch) -> None:
    from best_engine_ai_helper import config

    blank.setattr(config, "load_config", lambda: {"BEST_LLM_TEXT": "saved-llm"})
    assert _llm.named_model() == "saved-llm"
    blank.setenv("BEST_LLM_TEXT", "env-llm")
    assert _llm.named_model() == "env-llm"


def test_a_server_with_one_model_answers_with_it(blank: pytest.MonkeyPatch) -> None:
    assert _llm.resolve_model(["only.gguf"]) == "only.gguf"


@pytest.mark.parametrize("script", ["translate_captions", "name_from_transcript"])
def test_both_scripts_resolve_through_the_shared_module(script: str) -> None:
    module = __import__(script)
    assert module._resolve_model is _llm.resolve_model
    assert module._served is _llm.served
