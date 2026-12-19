#!/usr/bin/env python3
"""
translate_captions
==================

Takes an existing caption file (``.vtt`` or ``.srt``) and translates it
into a second language, then emits a ready-to-embed **two-track**
``<video>``/``<audio>`` HTML snippet holding both: the original,
same-language transcription, and a translated subtitle track alongside
it.

The design mirrors the alt-text language logic in a sibling repository's
:mod:`alt_from_ollama` script: the *native* captions stay in whatever
language the audio itself is in (what :mod:`captions_from_whisper`
already produced), while the *translation*'s target language is decided
by the surrounding text, meaning the prose around the media on the page
that will embed it, detected the same way, then translated by a text
model on any OpenAI-compatible server.
The two tracks are labelled the way the W3C, the organization that sets
web standards, specifies for a `<track>` element:

* ``kind="captions"``: a same-language transcription, which may also
  note non-speech sound cues (``[applause]``, for instance);
* ``kind="subtitles"``: a translation of the dialogue into another
  language, with no sound cues.

The translation step only ever reads the already-produced ``.vtt``/
``.srt`` file; it never touches audio, which keeps it decoupled from
whichever engine produced the captions in the first place
(``vocal-helper``, in this project's case). Cues are sent to the model
in **batched windows**, several consecutive cues in a single model call,
so the model can see the sentences around each one and keep a sentence
that spans two cues coherent, rather than translating each cue in total
isolation. Each translated line is then matched back one-to-one to its
original cue's timestamps, so the subtitle timing itself never shifts.

As with alt-text, treat the translated track as a **draft**: an LLM
translation can misread context or idiom, so a person should read it over
before it ships to a real audience.

Usage
-----
::

    # Target language detected from the page that embeds the media
    python translate_captions.py interview.vtt --in article.html

    # Explicit target language, free-form context text
    python translate_captions.py talk.vtt --lang fr --context "Une conférence sur…"

    # Print the two-track HTML snippet for a named media file
    python translate_captions.py interview.vtt --lang es --media interview.mp4

Notes
-----
* Python 3.10+. Needs one OpenAI-compatible server (llama.cpp's
  ``llama-server``, vLLM, LM Studio, Ollama, a cloud provider), found at
  ``BEST_LLM_BASE_URL`` (default ``http://localhost:11434``) or ``--url``.
  The text model is ``BEST_LLM_TEXT``; a server holding one model uses it.
  ``langdetect`` (a base dependency) sharpens
  language detection, but the script still works, a little less
  precisely, without it.
* No audio dependency at all: this script only parses and re-emits
  caption files.

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _vtt  # noqa: E402
import click  # noqa: E402
from _click import run_command, sprezzature_command  # noqa: E402
from _lang import detect_text_language, extract_body_text, language_name  # noqa: E402
from _provenance import vtt_note  # noqa: E402
from caption_diarize import parse_caption_cues  # noqa: E402

# Every LLM/VLM call across sprezzature-* routes through this one function,
# no script imports an Ollama/OpenAI/LangChain client directly. The call
# speaks the OpenAI wire format to the server ``--url`` names, the only thing
# this script requires; best-engine-ai-helper's ``server`` module builds it.
#
# ``best-engine-ai-helper`` is a base dependency since 2026-11-01, but the
# import is still deferred to inside the translator closure built by
# ``make_llm_translator``, the same policy CODING.md sets for NeMo /
# vocal-helper / numpy, so that importing this module (and its pure
# cue-handling functions) does not pay for the LLM client.

# ── Module-level configuration ────────────────────────────────────────────────

#: Shown as ``--url``'s default; the value itself is read when the command
#: runs, from best-engine-ai-helper's ``config.base_url()``.
URL_DEFAULT_HELP: str = "BEST_LLM_BASE_URL, else http://localhost:11434"

#: How many cues to send per model call. Big enough to give the model
#: cross-cue context (so a sentence split across cues translates as one),
#: small enough to keep the strict-JSON reply reliable on an 8B model.
DEFAULT_BATCH_SIZE: int = 8


class TranslationError(RuntimeError):
    """Raised when the model reply cannot be aligned back to the cues.

    Carrying this as its own type lets the batch driver distinguish a
    recoverable count-mismatch (retry per-cue) from a hard failure that
    must abort loudly rather than risk misaligned subtitles.
    """


# ── Language resolution ───────────────────────────────────────────────────────


def detect_source_language(cues: list[dict[str, object]], fallback: str = "en") -> str:
    """
    Detect the caption's own (audio) language from its cue text.

    Parameters
    ----------
    cues : list of dict
        Parsed cues, each with a ``"text"`` key.
    fallback : str, optional
        Two-letter code returned when detection has no signal, by
        default ``"en"``.

    Returns
    -------
    str
        Lower-case two-letter language code.
    """
    # Concatenate a generous slice of cue text: langdetect wants ≥20
    # non-whitespace characters to commit, and a few cues rarely suffice.
    joined: str = " ".join(str(c.get("text", "")) for c in cues)
    return detect_text_language(joined, fallback=fallback)


def resolve_target_language(
    explicit: str | None,
    context_text: str,
    fallback: str = "en",
) -> str:
    """
    Resolve the translation's target language.

    Resolution order: an explicit ``--lang`` wins; otherwise the language
    of the surrounding text (``--context`` / ``--in`` document body) is
    detected; failing any signal, ``fallback``.

    Parameters
    ----------
    explicit : str or None
        Value of ``--lang``, or ``None`` when the user did not pass one.
    context_text : str
        Surrounding-text signal (context hint and/or embedding-document
        body) from which to detect the language.
    fallback : str, optional
        Code used when nothing else resolves, by default ``"en"``.

    Returns
    -------
    str
        Lower-case two-letter target language code.
    """
    if explicit:
        return explicit.strip().lower()[:2]
    if context_text.strip():
        return detect_text_language(context_text, fallback=fallback)
    return fallback


# ── VTT emission ──────────────────────────────────────────────────────────────


def _format_timestamp(seconds: float) -> str:
    """Format a time in seconds as a WebVTT ``HH:MM:SS.mmm`` timestamp."""
    return _vtt.format_timestamp(seconds)


def render_vtt(cues: list[dict[str, object]]) -> str:
    """
    Render translated cues as a plain WebVTT document.

    The subtitle track is dialogue-only: ``voices=False`` is passed
    deliberately, and is the reason the shared writer takes the flag at all.
    W3C reserves ``<v Name>`` tags for the same-language ``captions`` track,
    so a translated track must not carry them — and since the shared reader
    now lifts a speaker into the cue rather than dropping it, the writer
    would otherwise put the tags back.
    """
    return _vtt.write_vtt(
        [
            _vtt.Cue(
                start=float(cue["start"]),  # type: ignore[arg-type]
                end=float(cue["end"]),  # type: ignore[arg-type]
                text=str(cue.get("text", "")).strip(),
            )
            for cue in cues
        ],
        voices=False,
    )


# ── Translation core (pure; the model injected as a seam) ─────────────────────


def translate_cues(
    cues: list[dict[str, object]],
    *,
    translate_batch: Callable[[list[str]], list[str]],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[dict[str, object]]:
    """
    Translate cue text in batched windows, preserving timestamps 1:1.

    Each window of ``batch_size`` cues is handed to ``translate_batch`` in
    one call so the model sees cross-cue context. When a window comes back
    with the wrong number of segments (the small model merged or split
    lines), the window is retried **one cue at a time**, which cannot
    misalign. If even a single-cue call fails to return exactly one
    segment, the function raises rather than emit misaligned subtitles.

    Parameters
    ----------
    cues : list of dict
        Parsed cues (``"start"`` / ``"end"`` / ``"text"``).
    translate_batch : callable
        ``list[str] -> list[str]`` translating a window of cue texts,
        preserving order and count. Injected so tests need no daemon.
    batch_size : int, optional
        Cues per window, by default :data:`DEFAULT_BATCH_SIZE`.

    Returns
    -------
    list of dict
        New cue dicts with the same timestamps and translated ``"text"``.

    Raises
    ------
    TranslationError
        When a per-cue retry still cannot yield a 1:1 alignment.
    """
    texts: list[str] = [str(c.get("text", "")) for c in cues]
    out_texts: list[str] = []

    for i in range(0, len(texts), batch_size):
        window: list[str] = texts[i : i + batch_size]

        # Fast path: translate the whole window in one call for context.
        try:
            translated: list[str] = translate_batch(window)
            if len(translated) != len(window):
                # Count mismatch: the model merged/split lines. Fall
                # through to the per-cue path, which cannot misalign.
                raise TranslationError("window count mismatch")
        except TranslationError:
            translated = []
            for one_text in window:
                single: list[str] = translate_batch([one_text])
                if len(single) != 1:
                    # A single cue must map to exactly one segment. If not,
                    # abort loudly; never silently drop or shift cues.
                    raise TranslationError(
                        "single-cue translation did not return exactly one "
                        "segment; aborting to avoid misaligned subtitles"
                    )
                translated.append(single[0])

        out_texts.extend(translated)

    # Re-attach translations to their original timestamps in order.
    return [{**cue, "text": new_text} for cue, new_text in zip(cues, out_texts)]


# ── Model plumbing: any OpenAI-compatible server ─────────────────────────────


def _default_url() -> str:
    """Return the configured server address (``BEST_LLM_BASE_URL``, ...)."""
    from best_engine_ai_helper import config

    return config.base_url()


def _served(url: str) -> list[str] | None:
    """
    Return the model ids the server lists on ``GET /v1/models``.

    Parameters
    ----------
    url : str
        Server base URL, with or without ``/v1``.

    Returns
    -------
    list of str or None
        ``None`` when no OpenAI-compatible server answers there.
    """
    from best_engine_ai_helper import server

    return server.served_models(url)


def _resolve_model(served: list[str] | None) -> str:
    """
    Return the model id to send.

    ``OLLAMA_MODEL`` stays a test seam and wins when set. Otherwise the text
    model configured in best-engine-ai-helper (``BEST_LLM_TEXT``), replaced
    by the server's own model when it holds exactly one.

    Parameters
    ----------
    served : list of str or None
        What the server lists, from :func:`_served`.

    Returns
    -------
    str
        Model id.
    """
    if seam := os.environ.get("OLLAMA_MODEL", "").strip():
        return seam
    from best_engine_ai_helper import config, server

    return server.pick_model(config.text_model(), served)


def make_llm_translator(
    *,
    url: str,
    model: str,
    source_lang: str,
    target_lang: str,
) -> Callable[[list[str]], list[str]]:
    """
    Build a ``list[str] -> list[str]`` translator backed by an OpenAI-compatible server.

    The returned callable sends a window of cue texts as a numbered JSON
    object and expects the same keys back, each value translated. Order
    and count are reconstructed from the keys, so the reply is robust to
    key reordering.

    Parameters
    ----------
    url : str
        Server base URL. The model call goes here, the same server the
        command line probes.
    model : str
        Model id.
    source_lang : str
        Two-letter source language code (a hint for the model).
    target_lang : str
        Two-letter target language code.

    Returns
    -------
    callable
        The batch translator injected into :func:`translate_cues`.
    """
    target_name: str = language_name(target_lang, default=target_lang)
    source_name: str = language_name(source_lang, default=source_lang)

    system: str = (
        f"You are a professional subtitle translator. Translate each "
        f"numbered caption line from {source_name} into {target_name}. "
        f"Keep the meaning and register; keep each line concise enough to "
        f"read on screen. Return STRICT JSON only, no prose, no markdown: "
        f"an object whose keys are exactly the input keys and whose values "
        f"are the translations. Do not merge, split, add, or drop keys."
    )

    # The server the CLI probed is the server the call goes to. Without an
    # engine descriptor `chat` falls back to best-engine-ai-helper's own
    # endpoint setting, so `--url` used to gate the call without ever
    # reaching it: in a container the probe passed against one service and
    # the translation went to localhost.
    def translate(window: list[str]) -> list[str]:
        """Translate one window of cue texts, preserving order."""
        from best_engine_ai_helper import server
        from best_engine_ai_helper.llm import chat as _llm_chat

        engine = server.engine(text=model, vision=model, base_url=url)

        # Number the lines 1..K so we can map the reply back positionally.
        payload: dict[str, str] = {str(n + 1): text for n, text in enumerate(window)}
        try:
            raw: str = str(
                _llm_chat(
                    json.dumps(payload, ensure_ascii=False),
                    system=system,
                    model=model,
                    engine=engine,
                )
            ).strip()
        except Exception as exc:  # noqa: BLE001
            raise TranslationError(f"model call failed: {exc}") from exc
        try:
            mapping = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TranslationError(f"model did not return JSON: {raw[:80]!r}") from exc
        if not isinstance(mapping, dict):
            raise TranslationError("model reply was not a JSON object")

        # Rebuild the list positionally; a missing key means a length
        # mismatch, which the caller turns into a per-cue retry.
        out: list[str] = []
        for n in range(1, len(window) + 1):
            value = mapping.get(str(n))
            if not isinstance(value, str):
                raise TranslationError(f"missing / non-string translation for line {n}")
            out.append(value.strip())
        return out

    return translate


#: Former name, from when the translator could only reach Ollama.
make_ollama_translator = make_llm_translator


# ── Two-track snippet ──────────────────────────────────────────────────────────


def two_track_snippet(
    *,
    media: str,
    native_vtt: str,
    translated_vtt: str,
    audio_lang: str,
    target_lang: str,
) -> str:
    """
    Build the two-``<track>`` HTML snippet (native captions + translation).

    Parameters
    ----------
    media : str
        Media file name/URL for the ``<source>``.
    native_vtt : str
        File name of the native-language ``captions`` track.
    translated_vtt : str
        File name of the translated ``subtitles`` track.
    audio_lang : str
        Two-letter code of the audio (native captions) language.
    target_lang : str
        Two-letter code of the translation language.

    Returns
    -------
    str
        A ready-to-paste ``<video>`` element with both tracks.
    """
    native_label: str = language_name(audio_lang, default=audio_lang)
    target_label: str = language_name(target_lang, default=target_lang)
    return (
        "<video controls>\n"
        f'  <source src="{media}" />\n'
        f'  <track kind="captions" srclang="{audio_lang}" '
        f'label="{native_label}" src="{native_vtt}" default />\n'
        f'  <track kind="subtitles" srclang="{target_lang}" '
        f'label="{target_label}" src="{translated_vtt}" />\n'
        "</video>"
    )


# ── CLI ────────────────────────────────────────────────────────────────────────


@sprezzature_command(
    "sprezzature-audio-translate",
    help=(
        "Translate an existing .vtt/.srt into the surrounding-text language "
        "via a model on any OpenAI-compatible server and emit a two-track <video> snippet "
        "(native captions + translated subtitles). Runs on captions only, "
        "no audio, decoupled from the caption backend."
    ),
    epilog=(
        "Examples:\n"
        "  sprezzature-audio-translate interview.vtt --in article.html\n"
        "  sprezzature-audio-translate talk.vtt --lang fr --media talk.mp4\n"
    ),
)
@click.argument("captions", type=click.Path(path_type=Path))
@click.option(
    "--lang",
    "-l",
    "target_lang",
    default=None,
    help="Target language code (e.g. fr, es). Default: detect from "
    "the surrounding text (--in / --context).",
)
@click.option(
    "--in",
    "in_doc",
    type=click.Path(path_type=Path),
    default=None,
    help="Document embedding the media; its body text is the "
    "surrounding-text signal for language detection.",
)
@click.option(
    "--context",
    "-c",
    default="",
    help="Free-form surrounding text used to detect the target language when --lang is omitted.",
)
@click.option(
    "--media",
    default=None,
    help="Media file name for the emitted <source>. Default: derived from the captions file name.",
)
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    default=None,
    help="Output translated .vtt. Default: sibling '<stem>.<lang>.vtt'.",
)
@click.option(
    "--url",
    "server_url",
    default=None,
    show_default=URL_DEFAULT_HELP,
    help="Base URL of the OpenAI-compatible server.",
)
@click.option(
    "--batch-size",
    # At least one: `range(0, n, 0)` raised ValueError from inside the loop,
    # and a negative size translated nothing and wrote an empty track.
    type=click.IntRange(min=1),
    default=DEFAULT_BATCH_SIZE,
    show_default=True,
    help="Cues translated per model call.",
)
def _cli(
    captions: Path,
    target_lang: str | None,
    in_doc: Path | None,
    context: str,
    media: str | None,
    out: Path | None,
    server_url: str | None,
    batch_size: int,
) -> int:
    """Click command body; returns an int exit code."""
    if not captions.is_file():
        click.echo(f"No such file: {captions}", err=True)
        return 1

    cues = parse_caption_cues(captions.read_text(encoding="utf-8", errors="replace"))
    if not cues:
        click.echo(f"No caption cues found in {captions}", err=True)
        return 1

    # Assemble the surrounding-text signal for language detection: the
    # explicit --context plus the embedding document's body text.
    context_text: str = context
    if in_doc is not None:
        if not in_doc.is_file():
            click.echo(f"No such file: {in_doc}", err=True)
            return 1
        doc_body: str = extract_body_text(in_doc.read_text(encoding="utf-8"))
        context_text = (context + "\n" + doc_body).strip() if context else doc_body

    source_lang: str = detect_source_language(cues)
    resolved_target: str = resolve_target_language(target_lang, context_text)

    # Nothing to translate when the surrounding text is already the audio's
    # language: emit a note and stop (the native captions stand alone).
    if resolved_target == source_lang:
        click.echo(
            f"Source and target language match ({source_lang}); no translation track needed.",
            err=True,
        )
        return 0

    # Translation requires the model; fail loud if the server is absent,
    # unlike the optional LLM refinement in name_from_transcript.
    from best_engine_ai_helper import server

    url: str = server_url or _default_url()
    served = _served(url)
    if served is None:
        click.echo(
            f"Cannot reach {server.describe(url)}. Start any server that "
            "answers /v1/chat/completions (llama-server, vLLM, LM Studio, "
            "Ollama...) or pass --url.",
            err=True,
        )
        return 1

    resolved_model: str = _resolve_model(served)
    click.echo(
        f"→ Translating {len(cues)} cues {source_lang}→{resolved_target} "
        f"via {resolved_model} @ {url}…",
        err=True,
    )
    translator = make_llm_translator(
        url=url,
        model=resolved_model,
        source_lang=source_lang,
        target_lang=resolved_target,
    )
    try:
        translated_cues = translate_cues(cues, translate_batch=translator, batch_size=batch_size)
    except TranslationError as exc:
        click.echo(f"Translation failed: {exc}", err=True)
        return 1

    out_path: Path = out or Path(str(captions.with_suffix("")) + f".{resolved_target}.vtt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(vtt_note(render_vtt(translated_cues)) + "\n", encoding="utf-8")
    click.echo(f"→ Wrote {out_path}")

    # Print the two-track snippet so the user can paste both tracks at once.
    media_name: str = media or (captions.stem + ".mp4")
    click.echo(
        "\n"
        + two_track_snippet(
            media=media_name,
            native_vtt=captions.name,
            translated_vtt=out_path.name,
            audio_lang=source_lang,
            target_lang=resolved_target,
        )
    )
    click.echo(
        "\n(Draft translation: verify before shipping.)",
        err=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Writes ``<stem>.<lang>.vtt`` next to the input."""
    return run_command(_cli, argv)


if __name__ == "__main__":
    sys.exit(main())
