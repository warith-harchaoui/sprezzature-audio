#!/usr/bin/env python3
"""
pick_voice
==========

Help the designer pick a narration voice — either from an engine's
built-in library, or by recording a 6–30 s sample of their own voice
for zero-shot cloning.

For each engine the orchestrator supports (``kokoro``, ``openvoice``,
``chatterbox``), the script:

1. Probes whether the engine is installed.
2. Lists its built-in voices.
3. Optionally generates a one-line demo clip per voice into
   ``out/voice-samples/<engine>/<voice>.wav`` so the designer can
   listen and choose.

The script never auto-downloads model checkpoints — that's
``sprezzature-audio-install-voice``'s job. Without checkpoints, sampling skips
gracefully with a one-line install hint.

Usage
-----
::

    # List voices for every engine
    sprezzature-audio-voice

    # Generate a 1-sentence sample per voice for the chosen engine
    sprezzature-audio-voice \\
        --engine openvoice --sample

    # Custom sample text (the default is a neutral one-line greeting)
    sprezzature-audio-voice \\
        --engine chatterbox --sample \\
        --text "This is how my narrator sounds reading a typical sentence."

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import click  # noqa: E402
from _click import sprezzature_command  # noqa: E402

# ── Module-level configuration ──────────────────────────────────────────────

#: Engines the script knows about, in display order.
ENGINES: tuple[str, ...] = ("kokoro", "openvoice", "chatterbox")

#: Default sample line. Designed to exercise a range of phonemes plus
#: one comma + one period so prosody is audible.
DEFAULT_SAMPLE_TEXT: str = "Hello, this is how my narrator sounds reading a normal sentence."

#: Built-in voices per engine. Kept in code (not auto-discovered from
#: the checkpoint) so the picker works even when the engine isn't yet
#: installed — the user sees what they would get.
BUILTIN_VOICES: dict[str, tuple[str, ...]] = {
    # All 54, grouped by the language the first letter encodes: a = American
    # English, b = British, e = Spanish, f = French, h = Hindi, i = Italian,
    # j = Japanese, p = Portuguese, z = Mandarin. The second letter is the
    # speaker's gender. Listing them in full rather than sampling is the
    # point of this table — someone choosing a narrator wants to see the
    # choice, and nothing can list them from the weights before those are
    # downloaded.
    "kokoro": (
        "af_alloy",
        "af_aoede",
        "af_bella",
        "af_heart",
        "af_jessica",
        "af_kore",
        "af_nicole",
        "af_nova",
        "af_river",
        "af_sarah",
        "af_sky",
        "am_adam",
        "am_echo",
        "am_eric",
        "am_fenrir",
        "am_liam",
        "am_michael",
        "am_onyx",
        "am_puck",
        "am_santa",
        "bf_alice",
        "bf_emma",
        "bf_isabella",
        "bf_lily",
        "bm_daniel",
        "bm_fable",
        "bm_george",
        "bm_lewis",
        "ef_dora",
        "em_alex",
        "em_santa",
        "ff_siwis",
        "hf_alpha",
        "hf_beta",
        "hm_omega",
        "hm_psi",
        "if_sara",
        "im_nicola",
        "jf_alpha",
        "jf_gongitsune",
        "jf_nezumi",
        "jf_tebukuro",
        "jm_kumo",
        "pf_dora",
        "pm_alex",
        "pm_santa",
        "zf_xiaobei",
        "zf_xiaoni",
        "zf_xiaoxiao",
        "zf_xiaoyi",
        "zm_yunjian",
        "zm_yunxi",
        "zm_yunxia",
        "zm_yunyang",
    ),
    "openvoice": (
        "base-en-default",
        "base-en-friendly",
        "base-en-cheerful",
        "base-en-sad",
        "base-en-whispering",
        "base-es-default",
        "base-fr-default",
    ),
    "chatterbox": (
        "default",  # the bundled speaker; clones go through --voice-sample
    ),
}


# ── Engine probe ───────────────────────────────────────────────────────────


def engine_is_available(engine: str) -> bool:
    """
    Subprocess-probe the engine wrapper's ``--check`` mode.

    Runs the same ``--check`` that ``sprezzature-publish`` asks of the
    wrapper, so the two callers agree without sharing state.
    """
    script: Path = Path(__file__).resolve().parent / f"narrate_{engine}.py"
    if not script.is_file():
        return False
    try:
        proc = subprocess.run(
            [sys.executable, str(script), "--check"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return proc.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


# ── Sampling ───────────────────────────────────────────────────────────────


def sample_one_voice(
    engine: str,
    voice: str,
    text: str,
    out_dir: Path,
) -> Path | None:
    """
    Generate one demo clip via the engine wrapper.

    Builds a one-segment JSON, calls the wrapper, and returns the
    resulting WAV path on success or ``None`` on any failure.

    Parameters
    ----------
    engine : str
        One of :data:`ENGINES`.
    voice : str
        Built-in voice name to demonstrate.
    text : str
        Single sentence to narrate.
    out_dir : Path
        Per-engine subdirectory under ``out/voice-samples/``.

    Returns
    -------
    Path or None
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    target: Path = out_dir / f"{voice}.wav"
    # The wrapper concatenates per-segment WAVs into one file named
    # ``narration.wav``; we move it to the voice-named target.
    script: Path = Path(__file__).resolve().parent / f"narrate_{engine}.py"
    segments_payload: list[dict[str, object]] = [
        {
            "text": text,
            "kind": "paragraph",
            "heading_level": 0,
            "pause_before_ms": 0,
            "pause_after_ms": 0,
            "emotion": "neutral",
            "intensity": 0.5,
            "pace": "normal",
            "emphasis_word": "",
        }
    ]
    work: Path = out_dir / ".segments.json"
    work.write_text(json.dumps(segments_payload, ensure_ascii=False), encoding="utf-8")
    try:
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--segments",
                str(work),
                "--out-dir",
                str(out_dir),
                "--voice",
                voice,
            ],
            capture_output=True,
            text=True,
        )
    finally:
        try:
            work.unlink()
        except OSError:
            pass
    if proc.returncode != 0:
        return None
    last_line: str = next(
        (line for line in reversed(proc.stdout.splitlines()) if line.strip()),
        "",
    )
    try:
        result = json.loads(last_line)
    except json.JSONDecodeError:
        return None
    produced: Path = Path(result["audio"])
    if produced != target and produced.is_file():
        produced.replace(target)
    return target if target.is_file() else None


# ── Measuring a voice ──────────────────────────────────────────────────────

#: Plausible speaking range for a human voice, in hertz. Outside it an
#: autocorrelation tracker is almost certainly locking onto a harmonic
#: rather than the fundamental.
F0_MIN_HZ: float = 70.0
F0_MAX_HZ: float = 330.0


def pitch_span_semitones(path: Path) -> float | None:
    """How far a voice moves, in semitones, or ``None`` if it cannot be told.

    This is the number that separates "reads with intonation" from "reads
    flatly", and it is worth having because listening to fifty-four voices
    is not a thing anyone does. It does not replace listening: a wide voice
    can be wide and unpleasant, and this ranks movement, not timbre. It
    turns fifty-four candidates into a shortlist.

    Semitones rather than hertz, because pitch is heard as a ratio. A
    hundred and twenty hertz of movement is enormous on a voice centred at
    a hundred hertz and unremarkable on one centred at two hundred and
    twenty, and in hertz those two look identical.

    The estimator is autocorrelation per frame — crude next to a research
    pitch tracker, and that is acceptable here: the job is to compare
    renderings of the same sentence, and consistency matters more than
    absolute accuracy. Frames that are too quiet, or too aperiodic to be
    voiced, are dropped rather than guessed at.
    """
    try:
        import numpy as np
    except ImportError:
        return None

    with wave.open(str(path)) as handle:
        if handle.getsampwidth() != 2:
            return None
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    if handle.getnchannels() > 1:
        samples = samples.reshape(-1, handle.getnchannels()).mean(axis=1)
    samples /= 32768.0

    window = int(0.04 * rate)
    hop = int(0.01 * rate)
    low, high = int(rate / F0_MAX_HZ), int(rate / F0_MIN_HZ)
    pitches: list[float] = []
    for start in range(0, max(0, len(samples) - window), hop):
        frame = samples[start : start + window]
        if np.sqrt(np.mean(frame * frame)) < 0.02:
            continue
        frame = frame - frame.mean()
        correlation = np.correlate(frame, frame, mode="full")[window - 1 :]
        if correlation[0] <= 0:
            continue
        band = correlation[low:high]
        if band.size == 0:
            continue
        lag = low + int(np.argmax(band))
        # Below this the frame is noise or a consonant, and the "pitch"
        # would be whichever lag happened to win.
        if correlation[lag] / correlation[0] < 0.3:
            continue
        pitches.append(rate / lag)

    if len(pitches) < 10:
        return None
    quiet, loud = np.percentile(pitches, [5, 95])
    return float(12.0 * np.log2(loud / quiet))


# ── CLI ────────────────────────────────────────────────────────────────────

#: The module docstring is the epilog, as it was under argparse's raw
#: formatter. Each paragraph is marked ``\\b`` so click prints it as written
#: instead of reflowing the usage examples into one line.
_EPILOG: str = "\n\n".join(
    "\b\n" + paragraph for paragraph in (__doc__ or "").strip().split("\n\n")
)


@sprezzature_command(
    "sprezzature-audio-voice",
    help="List narration engine voices and optionally sample them.",
    epilog=_EPILOG,
)
@click.option(
    "--engine",
    type=click.Choice([*ENGINES, "all"]),
    default="all",
    help="Engine to list / sample (default: all).",
)
@click.option(
    "--sample",
    is_flag=True,
    help="Generate a demo clip for each listed voice.",
)
@click.option(
    "--text",
    default=DEFAULT_SAMPLE_TEXT,
    help=f"Sample text (default: {DEFAULT_SAMPLE_TEXT!r}).",
)
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    default=Path("out/voice-samples"),
    help="Where to write the demo clips (default: out/voice-samples/).",
)
@click.option(
    "--measure",
    is_flag=True,
    help="With --sample, rank the voices by how far their pitch moves. "
    "Turns a long list into a shortlist worth listening to.",
)
def _cli(engine: str, sample: bool, text: str, out_dir: Path, measure: bool) -> int:
    """Click command body: list the voices, sample and rank them on request."""
    engines: tuple[str, ...] = ENGINES if engine == "all" else (engine,)

    for name in engines:
        installed: bool = engine_is_available(name)
        marker: str = "✓" if installed else "✗ (not installed)"
        print(f"\n[{name}] {marker}")
        for voice in BUILTIN_VOICES[name]:
            print(f"  • {voice}")
        if not sample:
            continue
        if not installed:
            print(
                f"  → samples skipped: sprezzature-audio-install-voice --engine {name}",
                file=sys.stderr,
            )
            continue
        measured: list[tuple[float, str, Path]] = []
        for voice in BUILTIN_VOICES[name]:
            out: Path | None = sample_one_voice(
                name,
                voice,
                text,
                out_dir / name,
            )
            print(f"    → {voice}: {out if out else 'FAILED'}")
            if measure and out is not None:
                span = pitch_span_semitones(out)
                if span is not None:
                    measured.append((span, voice, out))

        if measured:
            # Widest first, because that is the end of the list anybody
            # reading this is looking for. A flat narrator is the complaint;
            # nobody opens this table hoping to find the flattest voice.
            measured.sort(reverse=True)
            print(f"\n  pitch movement, widest first ({len(measured)} voices)")
            print(f"    {'voice':16} {'semitones':>9}")
            for span, voice, _ in measured:
                print(f"    {voice:16} {span:9.1f}")
            print(
                "    Movement, not quality: a wide voice can be wide and "
                "unpleasant.\n"
                "    This shortlists; your ears choose."
            )

    print(
        "\nUse one of the voices above with:\n"
        "  sprezzature-audio-narrate-<engine> "
        "--voice <voice> --segments segments.json --out-dir out\n"
        "Or clone your own voice with:\n"
        "  sprezzature-audio-narrate-<engine> "
        "--voice-sample your-voice.wav --segments segments.json --out-dir out",
        file=sys.stderr,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    from sprezzature_audio._contract import run as run_contract

    return run_contract(_cli, argv)


if __name__ == "__main__":
    sys.exit(main())
