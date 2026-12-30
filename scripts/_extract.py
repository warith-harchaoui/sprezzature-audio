"""
_extract: the audio track of a recording, as the 16 kHz mono WAV the models read.

``captions_from_whisper`` and ``diarize_from_nemo`` each carried a copy of
this function, so a pipeline could reuse one WAV between captioning and
diarization. The copies had drifted (one had a timeout, the other none) and
neither caught what extraction raises on a corrupt or truncated file, so the
user read a traceback. One function now serves both.

Every failure leaves this module as one of two exceptions, both of which the
command-line contract prints as a single ``Error:`` line:

* :class:`ValueError` when the recording cannot be read: ``audio-helper``
  asserting on an invalid file, ``ffmpeg-python``'s ``Error``, the bare
  ``ffmpeg`` exiting non-zero. The message names the file and keeps the
  tail of ffmpeg's stderr, which is where the reason is.
* :class:`RuntimeError` when ``ffmpeg`` outlives :data:`EXTRACT_TIMEOUT_S`.

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

#: Video containers whose audio track needs extracting.
VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"})

#: Guard against a wedged ffmpeg on a corrupt or streaming input. Audio
#: extraction is fast; 30 min is generous even for a feature-length file.
EXTRACT_TIMEOUT_S: float = 1800.0

#: How many trailing lines of ffmpeg's stderr a failure message keeps. The
#: reason is at the end; the banner and the stream listing before it are not.
STDERR_TAIL_LINES: int = 5

#: What the user is told when no extractor is installed at all.
NO_EXTRACTOR = (
    "Neither `audio-helper` / `video-helper` nor `ffmpeg` is available.\n"
    "Install one of:\n"
    "    pip install audio-helper   (PyPI)\n"
    "    pip install video-helper   (PyPI)\n"
    "    brew install ffmpeg   (macOS / Homebrew: https://brew.sh)\n"
    "    apt install ffmpeg    (Debian / Ubuntu)\n"
    "    winget install Gyan.FFmpeg   (Windows)\n"
)


def _tail(stderr: bytes | str | None) -> str:
    """Return the last :data:`STDERR_TAIL_LINES` non-blank lines of `stderr`."""
    if not stderr:
        return ""
    text = stderr.decode("utf-8", errors="replace") if isinstance(stderr, bytes) else stderr
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines[-STDERR_TAIL_LINES:])


def _unreadable(src: Path, reason: str) -> ValueError:
    detail = f": {reason}" if reason else ""
    return ValueError(f"cannot read the audio of {src}{detail}")


def _with_helpers(src: Path, dst: Path) -> bool:
    """
    Extract with `video-helper` / `audio-helper`; False when neither is installed.

    Raises
    ------
    ValueError
        When a helper refuses or fails on `src`.
    """
    try:
        from video_helper import extract_audio_track  # type: ignore
    except ImportError:
        extract_audio_track = None
    try:
        from audio_helper import sound_converter  # type: ignore
    except ImportError:
        sound_converter = None
    # The helpers drive ffmpeg-python, whose Error carries ffmpeg's stderr.
    try:
        from ffmpeg import Error as ffmpeg_error  # type: ignore
    except ImportError:
        ffmpeg_error = ()

    try:
        if extract_audio_track is not None and src.suffix.lower() in VIDEO_EXTS:
            extract_audio_track(str(src), str(dst), sample_rate=16000, channels=1)
            return True
        if sound_converter is not None:
            sound_converter(str(src), str(dst), freq=16000, channels=1)
            return True
    # The helpers assert on an invalid input and let ffmpeg-python's Error
    # through on a failed decode.
    except AssertionError as exc:
        raise _unreadable(src, str(exc)) from exc
    except ffmpeg_error as exc:
        raise _unreadable(src, _tail(getattr(exc, "stderr", None))) from exc
    return False


def extract_audio(src: Path, dst: Path, *, timeout: float = EXTRACT_TIMEOUT_S) -> None:
    """
    Re-encode the audio track of ``src`` to a 16 kHz mono WAV at ``dst``.

    The helper libraries `audio-helper` / `video-helper` are tried first;
    when neither is installed, a ``ffmpeg`` subprocess does the work.

    Parameters
    ----------
    src : Path
        Source audio or video file.
    dst : Path
        Output WAV path. The parent directory is created if missing.
    timeout : float, optional
        Seconds the ``ffmpeg`` fallback may run.

    Raises
    ------
    ValueError
        When the recording cannot be read; the message names ``src`` and
        keeps the end of ffmpeg's stderr.
    RuntimeError
        When ``ffmpeg`` runs past ``timeout``.
    SystemExit
        When no extractor is installed at all.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if _with_helpers(src, dst):
        return
    if shutil.which("ffmpeg") is None:
        sys.exit(NO_EXTRACTOR)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(dst)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except subprocess.CalledProcessError as exc:
        raise _unreadable(src, _tail(exc.stderr)) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffmpeg ran past {timeout:g} s extracting the audio of {src}") from exc
