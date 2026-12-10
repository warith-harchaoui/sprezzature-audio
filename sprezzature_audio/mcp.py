"""
sprezzature-audio — Model Context Protocol (MCP) surface.

Adapter that republishes the FastAPI app in :mod:`sprezzature_audio.api`
as MCP tools, so any MCP-aware host — an agent runtime, an IDE integration,
a custom shell — can call ``convert_captions`` / ``merge_speakers`` /
``audit_captions`` /
``measure_wer`` / ``measure_der`` as first-class tools instead of guessing
at a shell command. Uses :mod:`fastapi_mcp` (https://github.com/tadata-org/fastapi_mcp):
one wrapper over the whole existing HTTP surface, so the routes serve both
plain HTTP callers and MCP hosts without being written twice.

Why a wrapper rather than a hand-written server
-----------------------------------------------
A hand-written MCP server would be a second description of the same
surface, free to drift from the routes it claims to mirror — a tool whose
argument names quietly disagree with the API is worse than no tool, because
the disagreement only shows up at call time. Deriving the tools from the
FastAPI signatures means the two cannot disagree: the ``operation_id`` on
each route *is* the tool name, and the Pydantic model *is* the schema.

Why these tools are worth giving an agent
-----------------------------------------
They work on text the pipeline already produced, so they answer in
milliseconds and need no model. The two metrics are questions with
defensible answers rather than opinions: a word error rate or a diarization
error rate against a reference is a number the assistant computed, and it
is wrong, when it is wrong, in a way that is checkable.

``fastapi-mcp`` is a base dependency since 2026-11-01, so there is no extra
to ask for::

    pip install sprezzature-audio

Then run the MCP server::

    sprezzature-audio-mcp          # entry point (see pyproject)
    # or, equivalently:
    python -m sprezzature_audio.mcp

Usage Example
-------------
>>> # Register the MCP endpoint in your client. It publishes:
>>> #   health / get_device / convert_captions / merge_speakers
>>> #   audit_captions / measure_wer / measure_der
>>> # ...with the same argument names as the FastAPI routes.

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import sys

try:
    from fastapi_mcp import FastApiMCP
except ImportError:  # pragma: no cover - dependency guard

    def main(argv: list[str] | None = None) -> None:
        """
        Entry point when ``fastapi-mcp`` cannot be imported.

        Takes the same ``argv`` as the real entry point and ignores it:
        the two variants are reached through the same console script, so
        a caller that passes arguments must not get a ``TypeError`` from
        the branch that happens to be missing a dependency.

        Says the install is broken and stops. ``fastapi-mcp`` is a base
        dependency, so the fix is a reinstall, and it deserves one line
        rather than a stack trace.
        """
        print(
            "sprezzature-audio MCP surface could not import fastapi-mcp, "
            "which is a base dependency since 2026-11-01 -- a broken install "
            "rather than a missing extra. Reinstall with: "
            "pip install sprezzature-audio",
            file=sys.stderr,
        )
        sys.exit(1)

else:
    # Reuse the exact same FastAPI app -- MCP is a thin wrapper on top.
    from sprezzature_audio import __version__
    from sprezzature_audio.api import app

    # FastApiMCP mounts an MCP endpoint on the existing FastAPI app; the wrapped
    # instance is kept at module scope so downstream code (tests, ASGI runners)
    # can reach both the FastAPI app and the MCP handler.
    mcp = FastApiMCP(
        app,
        name="sprezzature-audio",
        description=(
            "sprezzature Audio MCP tools: convert, merge and audit captions, and "
            "measure transcription quality (WER) and speaker attribution (DER)."
        ),
        include_tags=["meta", "captions", "metrics"],
    )
    # fastapi-mcp 0.4 calls `Server(self.name, self.description)`, and the
    # second positional parameter of `Server` is the version: every host was
    # told this server's version is a sentence. Put each value back in its slot.
    mcp.server.version = __version__
    mcp.server.instructions = mcp.description
    # Newer fastapi-mcp releases split mount() into transport-specific
    # mount_http() (recommended) and mount_sse(); fall back to the legacy
    # mount() on older versions so a range of fastapi-mcp versions still work.
    if hasattr(mcp, "mount_http"):
        mcp.mount_http()
    else:  # pragma: no cover - legacy fastapi-mcp
        mcp.mount()

    def main(argv: list[str] | None = None) -> None:
        """
        Entry point for the ``sprezzature-audio-mcp`` console script.

        Serves the FastAPI app — which carries both the HTTP routes and the
        MCP endpoint — with ``uvicorn``, in single-worker mode. Meant for
        local or container use; behind a real load balancer, run ``uvicorn``
        or ``gunicorn`` directly.

        Arguments are parsed before anything is bound, so ``--help`` answers
        instead of starting a server and hanging.

        Parameters
        ----------
        argv : list of str or None, optional
            Arguments to parse. ``None`` reads ``sys.argv``.
        """
        import os

        import click
        from sprezzature_audio_scripts._click import (
            CONTEXT_SETTINGS,
            SprezzatureCommand,
            run_command,
        )

        # Read here, at call time, as the argparse parser did: a test or a
        # container that sets the variables before calling main() is heard.
        host_default = os.environ.get("SPREZZATURE_AUDIO_HOST", "127.0.0.1")
        port_default = int(os.environ.get("SPREZZATURE_AUDIO_PORT", "8000"))

        @click.command(
            name="sprezzature-audio-mcp",
            cls=SprezzatureCommand,
            context_settings=CONTEXT_SETTINGS,
            help=(
                "Serve the sprezzature-audio MCP tools over HTTP. Every tool is a "
                "route on the same FastAPI app, with the MCP endpoint "
                "mounted beside them."
            ),
            epilog=(
                "Defaults come from SPREZZATURE_AUDIO_HOST and "
                "SPREZZATURE_AUDIO_PORT when those are set.\n\n"
                "The host defaults to 127.0.0.1: pass --host 0.0.0.0 to "
                "accept connections from outside this machine."
            ),
        )
        @click.version_option(
            None,
            "-V",
            "--version",
            package_name="sprezzature-audio",
            prog_name="sprezzature-audio-mcp",
        )
        @click.option(
            "--host",
            default=host_default,
            help=f"Interface to bind (default: {host_default}).",
        )
        @click.option(
            "--port",
            type=int,
            default=port_default,
            help=f"Port to bind (default: {port_default}).",
        )
        def _serve(host: str, port: int) -> None:
            import uvicorn

            uvicorn.run(app, host=host, port=port, workers=1)

        _serve._sprezzature_prog_name = "sprezzature-audio-mcp"  # type: ignore[attr-defined]
        run_command(_serve, argv)


if __name__ == "__main__":  # pragma: no cover
    main()
