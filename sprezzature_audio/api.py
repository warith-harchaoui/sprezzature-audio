"""
sprezzature-audio: the FastAPI HTTP surface.

Module summary
--------------
Exposes the parts of the speech pipeline that are *fast and pure*: caption
format conversion, speaker attribution, and the quality metrics. Every
route calls the same functions the command lines call, so an HTTP answer
and a terminal answer cannot disagree.

What is deliberately not here: transcription
---------------------------------------------
``captions_from_whisper`` loads a multi-gigabyte model and runs for minutes
on a long recording. Behind a synchronous HTTP route that is a timeout with
extra steps, and behind an unauthenticated one it is a way to make somebody
else's GPU do your work. Transcription belongs behind a job queue with a
result endpoint, which is a different piece of software; until that exists,
the command line is the honest interface for it.

What ships here
---------------
- ``GET  /health``: a liveness probe.
- ``GET  /v1/device``: which accelerator this host will actually use.
- ``POST /v1/captions/convert``: VTT ↔ SRT ↔ plain text.
- ``POST /v1/captions/merge``: captions + speaker turns → attributed captions.
- ``POST /v1/captions/audit``: can these captions be read at the speed they go by.
- ``POST /v1/metrics/wer``: word error rate between two transcripts.
- ``POST /v1/metrics/der``: diarization error rate between two RTTMs.

Why ``/v1/device`` earns its place
-----------------------------------
A GPU fallback is silent: a run that quietly drops to the CPU looks exactly
like one that did not, only slower. Every speed number this project reports
carries the device that produced it, and this route is how a remote caller
gets that same answer before trusting a benchmark.

FastAPI, uvicorn and pydantic are base dependencies since 2026-11-01, so
there is no extra to ask for::

    pip install sprezzature-audio

Then run the app with any ASGI server::

    uvicorn sprezzature_audio.api:app --host 0.0.0.0 --port 8000

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Literal

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import PlainTextResponse, RedirectResponse
except ImportError as exc:  # pragma: no cover - dependency guard
    raise ImportError(
        "The FastAPI HTTP surface could not import fastapi, which is a "
        "base dependency of this package since 2026-11-01 -- so this is a "
        "broken install rather than a missing extra. Reinstall with: "
        "pip install sprezzature-audio"
    ) from exc

from pydantic import BaseModel, Field, model_validator

# The pipeline lives in the scripts package, which is where the command
# lines reach it too; importing rather than re-implementing is the point.
# Two layouts, one import. In this checkout the modules sit in scripts/;
# installed from a wheel they ship as the sprezzature_audio_scripts package.
# Either way what goes on the path is the directory holding them, because
# they import each other by bare name — that is the same property that lets
# each one run on its own out of a downloaded zip.
_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if not _SCRIPTS.is_dir():  # pragma: no cover - installed layout
    import sprezzature_audio_scripts

    _SCRIPTS = Path(sprezzature_audio_scripts.__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS))
from _device import describe as describe_device  # noqa: E402
from _device import report as device_report  # noqa: E402
from _vtt import parse as parse_track  # noqa: E402
from audit_captions import (  # noqa: E402
    DEFAULT_CPS,
    DEFAULT_LINE_CHARS,
    DEFAULT_MAX_LINES,
    DEFAULT_MAX_SECONDS,
    DEFAULT_MIN_SECONDS,
)
from audit_captions import audit as audit_cues  # noqa: E402
from benchmark_stt import (  # noqa: E402
    MAX_SCORED_SECONDS,
    diarization_error_rate,
    transcript_words,
    word_error_rate,
)
from caption_diarize import (  # noqa: E402
    attribute_speakers,
    parse_caption_cues,
    render_srt,
    render_text,
    render_vtt,
)

from . import __version__ as _VERSION  # noqa: E402

app = FastAPI(
    title="sprezzature Audio API",
    description=(
        "HTTP surface for sprezzature-audio: caption conversion, speaker "
        "attribution, the caption readability audit, and the WER/DER quality metrics. Transcription itself "
        "stays on the command line — it is a minutes-long job, not a request."
    ),
    version=_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

_RENDERERS = {"vtt": render_vtt, "srt": render_srt, "text": render_text}

#: Largest document a route reads, in characters. Ten hours of captions is
#: about one million; ten times that is a body nobody sends by accident.
MAX_DOCUMENT_CHARS: int = 10_000_000

#: Largest WER table, reference words times hypothesis words. The edit
#: distance is quadratic: 100 million cells is an hour of speech on each
#: side, about half a minute of one worker. Past it the route answers 413
#: and the command line, which has no such ceiling, is the place to go.
MAX_WER_CELLS: int = 100_000_000

#: Most segments one side of a DER request holds. A day of one-second turns
#: is 86 400; past this the body is not a recording, and the scorer walks
#: every segment frame by frame before it answers.
MAX_DER_SEGMENTS: int = 100_000

#: Most distinct speaker labels one side of a DER request holds. The label
#: mapping is cubic in this number and each frame carries one bit per
#: speaker; a hundred covers a parliament sitting.
MAX_DER_SPEAKERS: int = 100


class ConvertRequest(BaseModel):
    """Body for ``POST /v1/captions/convert``."""

    captions: str = Field(
        max_length=MAX_DOCUMENT_CHARS,
        description="A WebVTT or SRT document. The format is detected.",
    )
    to: Literal["vtt", "srt", "text"] = Field(default="srt", description="Output format.")


class Turn(BaseModel):
    """One diarization turn: who spoke, from when to when."""

    speaker: str = Field(description='Speaker label, e.g. "spk0" or "0".')
    start: float = Field(ge=0, description="Onset in seconds.")
    end: float = Field(ge=0, description="End in seconds.")


class MergeRequest(BaseModel):
    """Body for ``POST /v1/captions/merge``."""

    captions: str = Field(
        max_length=MAX_DOCUMENT_CHARS, description="A WebVTT or SRT document."
    )
    # Typed since 2026-12-10. As ``list[dict[str, Any]]`` a turn without a
    # speaker, or with ``"start": "x"``, reached the merger and came back as
    # a 500; the schema answers 422 and names the field.
    turns: list[Turn] = Field(
        description='Speaker turns: [{"speaker": "spk0", "start": 0.0, "end": 12.4}, ...].'
    )
    speaker_names: dict[str, str] | None = Field(
        default=None, description='Optional label → real name map, e.g. {"spk0": "Alice"}.'
    )
    to: Literal["vtt", "srt", "text"] = Field(default="vtt", description="Output format.")


class WerRequest(BaseModel):
    """Body for ``POST /v1/metrics/wer``."""

    reference: str = Field(
        max_length=MAX_DOCUMENT_CHARS,
        description="Ground-truth transcript: VTT, SRT, or plain text.",
    )
    hypothesis: str = Field(
        max_length=MAX_DOCUMENT_CHARS, description="System transcript, same accepted formats."
    )


class Segment(BaseModel):
    """One speaker segment for DER scoring."""

    speaker: str = Field(description="Speaker label. Names need not match across the two sets.")
    start: float = Field(ge=0, description="Onset in seconds.")
    # Bounded because the scorer allocates one frame per 10 ms up to the last
    # end: ``"end": 1e308`` used to take the worker down.
    end: float = Field(
        gt=0, le=MAX_SCORED_SECONDS, description="End in seconds, after start; a day at most."
    )

    @model_validator(mode="after")
    def _ends_after_it_starts(self) -> Segment:
        if self.end <= self.start:
            raise ValueError("end must come after start")
        return self


class AuditRequest(BaseModel):
    """Body for ``POST /v1/captions/audit``; the thresholds are the CLI's flags."""

    captions: str = Field(
        max_length=MAX_DOCUMENT_CHARS,
        description="A WebVTT or SRT document, read in its own cue order.",
    )
    cps: float = Field(
        default=DEFAULT_CPS, gt=0, description="Reading-speed ceiling, characters per second."
    )
    min_seconds: float = Field(
        default=DEFAULT_MIN_SECONDS, ge=0, description="Shortest a cue may stay on screen."
    )
    max_seconds: float = Field(
        default=DEFAULT_MAX_SECONDS, gt=0, description="Longest a cue may stay on screen."
    )
    line_chars: int = Field(default=DEFAULT_LINE_CHARS, ge=1, description="Characters per line.")
    max_lines: int = Field(default=DEFAULT_MAX_LINES, ge=1, description="Lines per cue.")


class DerRequest(BaseModel):
    """Body for ``POST /v1/metrics/der``."""

    reference: list[Segment] = Field(
        max_length=MAX_DER_SEGMENTS, description="Ground-truth speaker segments."
    )
    hypothesis: list[Segment] = Field(
        max_length=MAX_DER_SEGMENTS, description="System speaker segments."
    )
    collar: bool = Field(
        default=True,
        description="Apply the standard 250 ms forgiveness collar around reference boundaries.",
    )

    @model_validator(mode="after")
    def _few_enough_speakers(self) -> DerRequest:
        for side in ("reference", "hypothesis"):
            labels = {segment.speaker for segment in getattr(self, side)}
            if len(labels) > MAX_DER_SPEAKERS:
                raise ValueError(
                    f"{side} names {len(labels)} speakers, past the {MAX_DER_SPEAKERS} "
                    "this scorer maps"
                )
        return self


def _cues_or_400(text: str) -> list[dict[str, Any]]:
    """
    Parse captions, or explain why they could not be parsed.

    Returning an empty list for unparseable input would let a caller think
    their file had no captions rather than the wrong shape — the failure
    mode this whole project keeps running into.

    Parameters
    ----------
    text : str
        A VTT or SRT document.

    Returns
    -------
    list of dict
        The parsed cues.

    Raises
    ------
    fastapi.HTTPException
        400 when nothing parsed.
    """
    cues = parse_caption_cues(text)
    if not cues:
        raise HTTPException(
            status_code=400,
            detail="no cues parsed — is this a WebVTT or SRT document?",
        )
    return cues


@app.get(
    "/health",
    tags=["meta"],
    operation_id="health",
    summary="Check that this audio server is up",
)
def health() -> dict:
    """
    Liveness probe — no dependency check, just proves the app is up.

    Call this only to diagnose a connection problem.

    Returns
    -------
    dict
        ``{"status": "ok"}``.
    """
    return {"status": "ok"}


@app.get(
    "/v1/device",
    tags=["meta"],
    operation_id="get_device",
    summary="Report which accelerator this machine will use",
)
def device() -> dict:
    """
    Which accelerator this host will actually use, probed rather than assumed.

    Call this before promising anyone a transcription time, and when someone
    asks "will this run on my machine", "is the GPU being used", « est-ce que
    ça tourne sur le GPU ». It probes rather than reading a config, so the
    answer is what the next run will really do -- CPU-only hosts are where
    "a few minutes" turns into an hour.

    Returns
    -------
    dict
        The machine-readable report plus a one-line human summary.
    """
    return {"device": device_report(), "summary": describe_device()}


@app.post(
    "/v1/captions/convert",
    tags=["captions"],
    operation_id="convert_captions",
    summary="Convert subtitles between VTT, SRT and plain text",
    response_class=PlainTextResponse,
)
def convert(request: ConvertRequest) -> PlainTextResponse:
    """
    Convert captions between WebVTT, SRT and plain text.

    This is the tool for "turn these subtitles into SRT", "give me the plain
    text of this VTT", "convertis ces sous-titres". Format conversion only --
    it does not transcribe audio and has no model behind it, so if there is
    no caption file yet, this is the wrong tool.

    Parameters
    ----------
    request : ConvertRequest
        The document and the format wanted.

    Returns
    -------
    fastapi.responses.PlainTextResponse
        The converted document.
    """
    return PlainTextResponse(_RENDERERS[request.to](_cues_or_400(request.captions)))


@app.post(
    "/v1/captions/merge",
    tags=["captions"],
    operation_id="merge_speakers",
    summary="Label each caption line with who was speaking",
    response_class=PlainTextResponse,
)
def merge(request: MergeRequest) -> PlainTextResponse:
    """
    Attach speaker labels to captions, from a set of diarization turns.

    Call this when you hold captions and speaker turns separately and want
    one readable transcript: "who said what", "label the speakers", « qui
    parle quand ». It joins on time; it does not work out who spoke, so the
    turns have to come from a diarizer first.

    Parameters
    ----------
    request : MergeRequest
        Captions, turns, and an optional label → name map.

    Returns
    -------
    fastapi.responses.PlainTextResponse
        The attributed captions in the requested format.
    """
    attributed = attribute_speakers(
        _cues_or_400(request.captions),
        [turn.model_dump() for turn in request.turns],
        request.speaker_names,
    )
    return PlainTextResponse(_RENDERERS[request.to](attributed))


@app.post(
    "/v1/metrics/wer",
    tags=["metrics"],
    operation_id="measure_wer",
    summary="Score a transcript against a reference (WER)",
)
def wer(request: WerRequest) -> dict:
    """
    Word error rate between a reference and a hypothesis transcript.

    Call this to answer "how good is this transcript", "compare these two
    STT engines", « quel est le taux d'erreur ». It needs a REFERENCE --
    a transcript known to be right. Without one there is nothing to measure
    against, and a confident-sounding number would be invented.

    Reports the substitution / deletion / insertion split, because the three
    fail differently: deletions mean the decoder gave up on a passage,
    insertions mean it invented through silence, and substitutions are
    ordinary mishearing.

    Parameters
    ----------
    request : WerRequest
        The two transcripts.

    Returns
    -------
    dict
        ``wer`` (0.0 is perfect), the edit counts, and the device the
        measurement ran on.
    """
    reference = transcript_words(request.reference)
    hypothesis = transcript_words(request.hypothesis)
    if len(reference) * len(hypothesis) > MAX_WER_CELLS:
        raise HTTPException(
            status_code=413,
            detail=(
                f"{len(reference)} x {len(hypothesis)} words is past what one request "
                f"scores; run sprezzature-audio-benchmark on the files instead"
            ),
        )
    try:
        result = word_error_rate(reference, hypothesis)
    except ValueError as exc:
        # An empty reference used to come back as "wer": 2.0.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"wer": result, "device": device_report()}


@app.post(
    "/v1/metrics/der",
    tags=["metrics"],
    operation_id="measure_der",
    summary="Score speaker labelling against a reference (DER)",
)
def der(request: DerRequest) -> dict:
    """
    Diarization error rate between two sets of speaker segments.

    The speaker-labelling twin of `measure_wer`: it scores WHO SPOKE WHEN,
    not what was said. Call it for "how good is the diarization", "did it get
    the speakers right", « est-ce que les locuteurs sont bien séparés ». Also
    needs a reference.

    Speaker labels need not match between the two sets: the best one-to-one
    mapping is found and reported, because a system that segments perfectly and names
    the speakers differently has made no error at all.

    Parameters
    ----------
    request : DerRequest
        Reference and hypothesis segments, and whether to apply the collar.

    Returns
    -------
    dict
        ``der`` plus the three error durations, and the winning label mapping.

    Raises
    ------
    fastapi.HTTPException
        400 when either set is empty or the reference holds no scored speech;
        422 when a segment ends before it starts or past a day.
    """
    if not request.reference or not request.hypothesis:
        raise HTTPException(status_code=400, detail="both segment sets must be non-empty")
    to_tuples = lambda rows: [(s.speaker, s.start, s.end) for s in rows]  # noqa: E731
    try:
        result = diarization_error_rate(
            to_tuples(request.reference), to_tuples(request.hypothesis),
            collar=request.collar,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"der": result, "device": device_report()}


@app.post(
    "/v1/captions/audit",
    tags=["captions"],
    operation_id="audit_captions",
    summary="Check that captions can be read at the speed they go by",
)
def audit(request: AuditRequest) -> dict:
    """
    Every cue that cannot be read as timed, by the rules of the command line.

    Call this on a caption track before it ships, and after `convert_captions`,
    `merge_speakers` or a translation: "can these subtitles be read", "are the
    captions too fast", « les sous-titres sont-ils lisibles ». It reports
    reversed, overlapping or empty cues, reading speed, duration, line width
    and line count, with the Netflix Timed Text Style Guide as defaults. It
    judges timing and layout, not whether the words are right: that is
    `measure_wer`, against a reference.

    Parameters
    ----------
    request : AuditRequest
        The track and the five thresholds, each defaulting as the CLI does.

    Returns
    -------
    dict
        ``cues``, ``findings_total`` and ``findings``: the same JSON shape as
        ``sprezzature-audio-audit --format json``.
    """
    # The file's own order: out-of-order cues are a finding, and the sorted
    # reader would hide them.
    cues = parse_track(request.captions, ordered=False)
    if not cues:
        raise HTTPException(
            status_code=400,
            detail="no cues parsed — is this a WebVTT or SRT document?",
        )
    findings = audit_cues(
        cues,
        cps=request.cps,
        min_seconds=request.min_seconds,
        max_seconds=request.max_seconds,
        line_chars=request.line_chars,
        max_lines=request.max_lines,
    )
    return {
        "cues": len(cues),
        "findings_total": len(findings),
        "findings": [
            {"rule": f.rule, "cue": f.cue, "start": round(f.start, 3), "message": f.message}
            for f in findings
        ],
    }


@app.get("/docs-redirect", include_in_schema=False)
def docs_redirect() -> RedirectResponse:
    """Convenience redirect to the interactive API docs."""
    return RedirectResponse(url="/docs")
