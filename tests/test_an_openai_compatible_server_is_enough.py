"""
An OpenAI-compatible server is all ``translate`` and ``name`` need.

Both used to probe Ollama's own ``/api/tags`` and send the call through its
``/api/generate``, so llama.cpp, vLLM or LM Studio could not serve them even
though each answers ``/v1/chat/completions``. These tests stand up a fake
server that knows only the OpenAI routes and run both commands against it:
any request to another path fails the test.

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

URL = "http://127.0.0.1:8080"

VTT = """WEBVTT

00:00:00.000 --> 00:00:02.000
<v Alice>Hello, I'm Alice.

00:00:02.000 --> 00:00:04.000
<v Bob>Thank you, Alice.
"""


def _reply(body: dict[str, Any]) -> MagicMock:
    r = MagicMock()
    r.status_code = 200
    r.text = json.dumps(body)
    r.json.return_value = body
    r.raise_for_status.return_value = None
    return r


@pytest.fixture
def openai_only(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """A server that answers /v1/models and /v1/chat/completions, nothing else."""
    for var in ("OLLAMA_MODEL", "OLLAMA_URL", "BEST_LLM_TEXT", "BEST_LLM_BACKEND"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("BEST_LLM_BASE_URL", URL)
    sent: list[dict[str, Any]] = []

    def get(url: str, headers: Any = None, timeout: Any = None) -> MagicMock:
        assert url == f"{URL}/v1/models", f"not an OpenAI route: {url}"
        return _reply({"object": "list", "data": [{"id": "mistral-5-nano"}]})

    def post(url: str, json: Any = None, headers: Any = None, timeout: Any = None) -> MagicMock:
        assert url == f"{URL}/v1/chat/completions", f"not an OpenAI route: {url}"
        sent.append(json)
        lines = __import__("json").loads(json["messages"][-1]["content"])
        if "speakers" in lines:
            answer = {spk: spk for spk in lines["speakers"]}
        else:
            answer = {k: f"[fr] {v}" for k, v in lines.items()}
        return _reply({"choices": [{"message": {"content": __import__("json").dumps(answer)}}]})

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", post)
    return sent


def test_translate_runs_against_an_openai_only_server(
    openai_only: list[dict[str, Any]], tmp_path: Path
) -> None:
    import translate_captions

    src = tmp_path / "talk.vtt"
    src.write_text(VTT, encoding="utf-8")
    code = translate_captions.main([str(src), "--lang", "fr"])
    assert code == 0
    out = (tmp_path / "talk.fr.vtt").read_text(encoding="utf-8")
    assert "[fr] Hello, I'm Alice." in out
    # The server holds one model: that model is the one called.
    assert openai_only and openai_only[0]["model"] == "mistral-5-nano"


@pytest.mark.parametrize("flag", ["--llm", "--ollama"])
def test_name_runs_against_an_openai_only_server(
    openai_only: list[dict[str, Any]], tmp_path: Path, flag: str
) -> None:
    import name_from_transcript

    src = tmp_path / "talk.speakers.vtt"
    src.write_text(VTT, encoding="utf-8")
    assert name_from_transcript.main([str(src), flag]) == 0
    assert len(openai_only) == 1, "the LLM pass reached the server once"


def test_no_server_is_named_as_an_openai_compatible_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import translate_captions

    def down(url: str, headers: Any = None, timeout: Any = None) -> MagicMock:
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "get", down)
    src = tmp_path / "talk.vtt"
    src.write_text(VTT, encoding="utf-8")
    assert translate_captions.main([str(src), "--lang", "fr", "--url", URL]) == 1
    err = capsys.readouterr().err
    assert f"OpenAI-compatible server at {URL}" in err
    assert "ollama pull" not in err
