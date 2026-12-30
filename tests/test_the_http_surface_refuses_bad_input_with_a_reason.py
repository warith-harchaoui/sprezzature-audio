"""
The HTTP surface answers bad input with a 4xx that names the fault, never a 500.

Found on 2026-12-10 by posting hostile bodies to the running app: a merge
turn without a speaker, with ``"start": "x"`` or labelled "²" came back as
500 Internal Server Error; a DER segment ending at 1e308 took the worker
down; a reversed segment was scored; an empty WER reference scored 2.0. The
class is "the schema accepts what the engine cannot take", so each case
asserts a status below 500 and, where the input is wrong, a 4xx.

The same pass added ``audit_captions``, the one model-free tool the library
and the command line had and the HTTP and MCP surfaces did not.

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from sprezzature_audio.api import app  # noqa: E402

client = TestClient(app, raise_server_exceptions=False)

VTT = "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n<v Ada>Hello\n"


@pytest.mark.parametrize(
    "turns",
    [
        [{"start": 0, "end": 2}],
        [{"speaker": "a", "start": "x", "end": 2}],
        [{"speaker": "a", "start": -1, "end": 2}],
    ],
)
def test_a_malformed_turn_is_a_422(turns) -> None:
    response = client.post("/v1/captions/merge", json={"captions": VTT, "turns": turns})
    assert response.status_code == 422


def test_an_odd_label_merges() -> None:
    body = {"captions": VTT, "turns": [{"speaker": "²", "start": 0, "end": 2}]}
    response = client.post("/v1/captions/merge", json=body)
    assert response.status_code == 200
    assert "<v ²>Hello" in response.text


@pytest.mark.parametrize(
    "segment",
    [{"speaker": "a", "start": 5, "end": 1}, {"speaker": "a", "start": 0, "end": 1e308}],
)
def test_an_impossible_segment_is_a_422(segment) -> None:
    body = {"reference": [segment], "hypothesis": [{"speaker": "a", "start": 0, "end": 1}]}
    assert client.post("/v1/metrics/der", json=body).status_code == 422


def test_der_without_reference_speech_is_a_400() -> None:
    body = {
        "reference": [{"speaker": "a", "start": 0, "end": 0.1}],
        "hypothesis": [{"speaker": "a", "start": 0, "end": 1}],
    }
    assert client.post("/v1/metrics/der", json=body).status_code == 400


def test_too_many_der_segments_is_a_422() -> None:
    # Unbounded, a list of millions of segments was parsed and then scored
    # frame by frame before any answer came back.
    from sprezzature_audio.api import MAX_DER_SEGMENTS

    one = {"speaker": "a", "start": 0, "end": 1}
    body = {"reference": [one] * (MAX_DER_SEGMENTS + 1), "hypothesis": [one]}
    assert client.post("/v1/metrics/der", json=body).status_code == 422


def test_too_many_der_speakers_is_a_422() -> None:
    # The label mapping is cubic in the number of speakers, and each frame
    # holds one bit per speaker.
    from sprezzature_audio.api import MAX_DER_SPEAKERS

    crowd = [{"speaker": f"s{i}", "start": i, "end": i + 1} for i in range(MAX_DER_SPEAKERS + 1)]
    body = {"reference": [{"speaker": "a", "start": 0, "end": 1}], "hypothesis": crowd}
    response = client.post("/v1/metrics/der", json=body)
    assert response.status_code == 422
    assert "speakers" in response.text


def test_wer_without_reference_words_is_a_400() -> None:
    body = {"reference": "", "hypothesis": "a b"}
    assert client.post("/v1/metrics/wer", json=body).status_code == 400


def test_a_conversion_keeps_the_speaker() -> None:
    body = {"captions": VTT, "to": "srt"}
    assert "Ada: Hello" in client.post("/v1/captions/convert", json=body).text


def test_the_audit_is_served_with_the_cli_defaults_and_shape() -> None:
    track = (
        "WEBVTT\n\n00:00:02.000 --> 00:00:03.000\nsecond\n\n"
        "00:00:00.000 --> 00:00:01.000\nfirst\n"
    )
    result = client.post("/v1/captions/audit", json={"captions": track}).json()
    assert result["cues"] == 2
    assert [f["rule"] for f in result["findings"]] == ["cue-reversed"]
    relaxed = {"captions": VTT, "cps": 1}
    assert client.post("/v1/captions/audit", json=relaxed).json()["findings_total"] == 1
    assert client.post("/v1/captions/audit", json={"captions": VTT, "cps": 0}).status_code == 422
    assert client.post("/v1/captions/audit", json={"captions": "nope"}).status_code == 400


def test_the_audit_is_an_mcp_tool() -> None:
    pytest.importorskip("fastapi_mcp")
    from sprezzature_audio.mcp import mcp

    assert "audit_captions" in {tool.name for tool in mcp.tools}


def test_a_quadratic_wer_past_its_ceiling_is_a_413(monkeypatch) -> None:
    """The edit distance is quadratic; one request does not get an unbounded table."""
    import sprezzature_audio.api as api

    monkeypatch.setattr(api, "MAX_WER_CELLS", 10)
    body = {"reference": "a b c d", "hypothesis": "a b c d"}
    assert client.post("/v1/metrics/wer", json=body).status_code == 413
