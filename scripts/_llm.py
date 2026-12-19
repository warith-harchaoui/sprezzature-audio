"""
_llm: the model server and the model id, for every script that asks one.

``name_from_transcript`` and ``translate_captions`` each carried their own
copy of these three functions, and both copies fell back on
best-engine-ai-helper's built-in text model. That default is the package's,
chosen for any user (``qwen3:8b`` on Ollama), while this suite runs on
``mistral-5-nano``: on a machine where nobody named a model, a server holding
several models was asked for one the suite does not use.

The resolution is the one ``sprezzature-accessibility`` uses for its drafter:
the bare ``OLLAMA_MODEL`` test seam, then the text model the user named
(``BEST_LLM_TEXT``, legacy ``SPREZZATURE_LLM_TEXT``, or the selection
``best-engine-ai-helper pull`` saved), then :data:`DEFAULT_MODEL`. A server
holding exactly one model answers with that one.

Author
------
Warith HARCHAOUI <warithmetics@deraison.ai>
"""

from __future__ import annotations

import os

#: The suite's local model, used when nothing names another.
DEFAULT_MODEL: str = "mistral-5-nano"

_TEXT_KEYS: tuple[str, ...] = ("BEST_LLM_TEXT", "SPREZZATURE_LLM_TEXT")


def default_url() -> str:
    """Return the configured server address (``BEST_LLM_BASE_URL``, ...).

    Returns
    -------
    str
        The address best-engine-ai-helper resolves, without a trailing slash.
    """
    from best_engine_ai_helper import config

    return config.base_url()


def served(url: str) -> list[str] | None:
    """Return the ids listed on ``GET /v1/models`` at ``url``.

    Parameters
    ----------
    url : str
        Server address.

    Returns
    -------
    list of str or None
        ``None`` when no OpenAI-compatible server answers there.
    """
    from best_engine_ai_helper import server

    return server.served_models(url)


def named_model() -> str:
    """Return the text model to ask for, before the server's listing.

    Returns
    -------
    str
        ``OLLAMA_MODEL``, else a named ``BEST_LLM_TEXT`` (environment, then
        saved selection), else :data:`DEFAULT_MODEL`.

    Examples
    --------
    >>> import os
    >>> os.environ["OLLAMA_MODEL"] = "seam"
    >>> named_model()
    'seam'
    >>> del os.environ["OLLAMA_MODEL"]
    """
    if seam := os.environ.get("OLLAMA_MODEL", "").strip():
        return seam
    for key in _TEXT_KEYS:
        if value := os.environ.get(key, "").strip():
            return value
    try:
        from best_engine_ai_helper.config import load_config
    except ImportError:
        return DEFAULT_MODEL
    saved = load_config()
    for key in _TEXT_KEYS:
        value = saved.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return DEFAULT_MODEL


def resolve_model(listed: list[str] | None) -> str:
    """Return the model id to send, given what the server lists.

    Parameters
    ----------
    listed : list of str or None
        What the server lists, from :func:`served`.

    Returns
    -------
    str
        :func:`named_model`, replaced by the server's own model when it holds
        exactly one. The ``OLLAMA_MODEL`` seam is never replaced.
    """
    if seam := os.environ.get("OLLAMA_MODEL", "").strip():
        return seam
    from best_engine_ai_helper import server

    return str(server.pick_model(named_model(), listed))
