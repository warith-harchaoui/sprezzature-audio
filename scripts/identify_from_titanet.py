#!/usr/bin/env python3
"""
identify_from_titanet
=====================

`diarize_from_nemo.py` can tell you that "speaker 0" and "speaker 1" took
turns talking, but not who they actually are. This script fills that
gap, attaching a real **name** to each anonymous label, using NVIDIA
NeMo's TitaNet model.

TitaNet turns a short clip of someone's voice into a list of 192 numbers,
called an embedding: think of it as a fingerprint, positioned in a
192-dimensional space, where two clips from the same person land close
together and two clips from different people land far apart. Comparing
two voices then becomes comparing two lists of numbers, which is exactly
what a computer is good at.

Pipeline
--------

1. Load a Sortformer turn list (the ``*.diarization.json`` file written
   by :mod:`diarize_from_nemo`).
2. For each anonymous speaker id, run TitaNet on a few of that speaker's
   own turns and average the resulting embeddings into one "centroid," a
   single 192-number fingerprint standing in for that speaker as a whole.
   Averaging several turns rather than trusting just one makes the
   fingerprint more stable: any one turn might be noisy or too short.
3. Do the same for a directory of reference clips, one WAV file per known
   speaker, where the file's name (without the ``.wav`` extension) is
   that speaker's name: one centroid per reference.
4. Compare every anonymous centroid to every reference centroid using
   cosine similarity, a standard way to measure how closely two lists of
   numbers point in the same direction, on a scale from -1 (opposite) to
   1 (identical direction). Assign the anonymous speaker to the closest
   reference, but only if that similarity clears ``--threshold`` (0.55 by
   default); a weaker match leaves the speaker under their anonymous id
   rather than risk a wrong name.
5. Write a small ``speakers.json`` file mapping each id to a name, for
   example ``{"0": "Alice", "1": "Bob", "2": "2"}`` (speaker "2" here was
   never matched, so it keeps its anonymous id). ``caption_diarize.py``
   reads this file to label its own output.

Default model
-------------

``nvidia/speakerverification_en_titanet_large``: the large TitaNet
checkpoint, trained for speaker verification (telling voices apart, as
opposed to transcribing what they say). It was trained primarily on
English but works reasonably well on other languages too, for short,
everyday conversational clips. Override it with ``--model``.

Reference-clip layout
---------------------

Pass ``--refs <DIR>`` where ``<DIR>`` contains one WAV per known
speaker::

    refs/
      Alice.wav      # ~5–15 s of clean speech
      Bob.wav
      Charlie.wav

The stem of each file becomes the label written to ``speakers.json``.

Usage
-----
::

    # Label an existing diarization JSON with known reference clips
    python identify_from_titanet.py interview.diarization.json \\
        --audio interview.wav \\
        --refs ./voices/ \\
        --out interview.speakers.json

    # No refs: still writes speakers.json with self-embeddings so a
    # downstream renaming step can be applied later
    python identify_from_titanet.py interview.diarization.json \\
        --audio interview.wav \\
        --out interview.speakers.json

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from pathlib import Path as _PathHelper
from typing import TYPE_CHECKING, Any

# numpy is imported lazily inside the functions below (heavy; only needed on the
# identify path). Declare it for type-checkers/ruff only, via TYPE_CHECKING
# (False at runtime), so the "numpy.ndarray" string annotations resolve without
# paying the import cost at module load.
if TYPE_CHECKING:
    import numpy

sys.path.insert(0, str(_PathHelper(__file__).resolve().parent))
import click
from _click import sprezzature_command  # noqa: E402
from caption_diarize import _read_turns  # noqa: E402
from diarize_from_nemo import extract_audio, pick_device  # noqa: E402

#: Where install_diarize.py caches NeMo checkpoints.
NEMO_DIR: Path = (
    Path(
        os.environ.get("SPREZZATURE_CACHE_DIR")
        or os.environ.get("FRONT_CACHE_DIR")
        or Path.home() / ".cache" / "sprezzature-skill"
    )
    / "nemo"
)

#: Default TitaNet checkpoint.
DEFAULT_MODEL: str = "nvidia/speakerverification_en_titanet_large"

#: Cosine threshold above which a reference match is accepted. Empirical
#: TitaNet paper thresholds are ~0.5–0.7 for the same-speaker decision;
#: 0.55 is a conservative middle ground.
DEFAULT_THRESHOLD: float = 0.55


# ── NeMo TitaNet runner ────────────────────────────────────────────────────


def _titanet_model(model_tag: str, device: str) -> Any:
    """Load a TitaNet checkpoint via NeMo.

    Deferred import so ``--help`` works without pulling torch + NeMo.

    Parameters
    ----------
    model_tag : str
        Hugging Face id (or NeMo alias) for the speaker-embedding model.
    device : str
        Torch device string.

    Returns
    -------
    nemo.collections.asr.models.EncDecSpeakerLabelModel
        Pretrained TitaNet model set to eval mode on the target device.
    """
    try:
        from nemo.collections.asr.models import EncDecSpeakerLabelModel  # type: ignore
    except ImportError as exc:  # pragma: no cover
        sys.exit(f"NeMo is not installed. Run:\n    sprezzature-audio-install-diarize\n({exc})")
    os.environ.setdefault("NEMO_CACHE_DIR", str(NEMO_DIR))
    model = EncDecSpeakerLabelModel.from_pretrained(model_tag)
    model.eval()
    try:
        model = model.to(device)
    except Exception:  # noqa: BLE001
        pass
    return model


# ── Embedding helpers ──────────────────────────────────────────────────────


def embed_clip(model: Any, wav_path: Path) -> numpy.ndarray:
    """Return the TitaNet embedding of a WAV clip.

    Parameters
    ----------
    model : NeMo speaker model
        Loaded via :func:`_titanet_model`.
    wav_path : pathlib.Path
        Path to a 16 kHz mono WAV file.

    Returns
    -------
    numpy.ndarray
        L2-normalised 192-D speaker embedding.
    """
    import numpy as np

    emb = model.get_embedding(str(wav_path))
    if hasattr(emb, "cpu"):
        emb = emb.cpu().numpy()
    emb = np.asarray(emb).squeeze()
    norm = float((emb**2).sum() ** 0.5) or 1.0
    return emb / norm


def slice_wav(src_wav: Path, dst_wav: Path, start: float, end: float) -> int:
    """Cut ``[start, end]`` (seconds) from ``src_wav`` into ``dst_wav``.

    Uses stdlib ``wave``, so no ffmpeg is needed at this point (the caller
    already produced 16 kHz mono PCM via :func:`extract_audio`).

    Parameters
    ----------
    src_wav : pathlib.Path
        Source 16 kHz mono WAV.
    dst_wav : pathlib.Path
        Output WAV path (created).
    start : float
        Slice start in seconds.
    end : float
        Slice end in seconds (clipped to file length).

    Returns
    -------
    int
        Frames written. ``0`` when the slice lies past the end of the file,
        which happens when the turns were computed on a longer recording.
    """
    import wave

    with wave.open(str(src_wav), "rb") as fin:
        fr = fin.getframerate()
        nch = fin.getnchannels()
        sw = fin.getsampwidth()
        n_frames = fin.getnframes()
        # Clamped on both sides: setpos() past the last frame is wave.Error.
        s = min(n_frames, max(0, int(start * fr)))
        e = min(n_frames, int(end * fr))
        fin.setpos(s)
        frames = fin.readframes(max(0, e - s))
    with wave.open(str(dst_wav), "wb") as fout:
        fout.setnchannels(nch)
        fout.setsampwidth(sw)
        fout.setframerate(fr)
        fout.writeframes(frames)
    return len(frames) // max(1, nch * sw)


def build_speaker_centroids(
    model: Any,
    wav_path: Path,
    turns: list[dict[str, Any]],
    *,
    max_clips_per_speaker: int = 5,
    min_clip_seconds: float = 1.5,
) -> dict[str, numpy.ndarray]:
    """Compute one TitaNet centroid per anonymous speaker id.

    Parameters
    ----------
    model : NeMo speaker model
    wav_path : pathlib.Path
        Full extracted 16 kHz mono WAV.
    turns : list of dict
        Sortformer turns.
    max_clips_per_speaker : int, optional
        Cap on turns sampled per speaker (defaults to the 5 longest).
    min_clip_seconds : float, optional
        Skip turns shorter than this (too short for stable embedding).

    Returns
    -------
    dict of str to numpy.ndarray
        ``{speaker_id: centroid}``.
    """
    import numpy as np

    by_speaker: dict[str, list[tuple[float, float]]] = {}
    for t in turns:
        dur = float(t["end"]) - float(t["start"])
        if dur < min_clip_seconds:
            continue
        by_speaker.setdefault(str(t["speaker"]), []).append((float(t["start"]), float(t["end"])))

    centroids: dict[str, numpy.ndarray] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for spk, intervals in by_speaker.items():
            # Sort by duration (longest first) and cap.
            intervals.sort(key=lambda ab: -(ab[1] - ab[0]))
            selected = intervals[:max_clips_per_speaker]
            embs: list[np.ndarray] = []
            for i, (s, e) in enumerate(selected):
                clip = tmp_dir / f"spk{spk}_clip{i}.wav"
                if slice_wav(wav_path, clip, s, e) == 0:
                    continue
                embs.append(embed_clip(model, clip))
            if embs:
                stacked = np.stack(embs, axis=0)
                mean = stacked.mean(axis=0)
                norm = float((mean**2).sum() ** 0.5) or 1.0
                centroids[spk] = mean / norm
    return centroids


def build_reference_centroids(model: Any, refs_dir: Path) -> dict[str, numpy.ndarray]:
    """Load reference clips and return one centroid per stem.

    Parameters
    ----------
    model : NeMo speaker model
    refs_dir : pathlib.Path
        Directory of one WAV per known speaker; the file stem is used
        as the label.

    Returns
    -------
    dict of str to numpy.ndarray
        ``{name: centroid}``.
    """
    out: dict[str, numpy.ndarray] = {}
    if not refs_dir.is_dir():
        return out
    for wav in sorted(refs_dir.glob("*.wav")):
        try:
            out[wav.stem] = embed_clip(model, wav)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] failed to embed {wav}: {exc}", file=sys.stderr)
    return out


def match_speakers(
    centroids: dict[str, numpy.ndarray],
    refs: dict[str, numpy.ndarray],
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, str]:
    """Assign each anonymous speaker to the nearest reference name.

    Speakers whose best match falls below ``threshold`` keep their
    anonymous id verbatim.

    Parameters
    ----------
    centroids : dict of str to numpy.ndarray
        Anonymous-speaker centroids from :func:`build_speaker_centroids`.
    refs : dict of str to numpy.ndarray
        Reference-speaker centroids from :func:`build_reference_centroids`.
    threshold : float, optional
        Cosine threshold. Default 0.55.

    Returns
    -------
    dict of str to str
        Mapping ``{anon_id: name}``. Names include a trailing
        ``" (0.87)"`` confidence score in verbose mode; here we keep
        the raw name for downstream renderers.
    """
    import numpy as np

    labels: dict[str, str] = {}
    for spk, c in centroids.items():
        if not refs:
            labels[spk] = spk
            continue
        best_name = spk
        best_sim = -1.0
        for name, ref in refs.items():
            sim = float(np.dot(c, ref))
            if sim > best_sim:
                best_sim = sim
                best_name = name
        labels[spk] = best_name if best_sim >= threshold else spk
    return labels


# ── CLI ────────────────────────────────────────────────────────────────────


@sprezzature_command(
    "sprezzature-audio-identify",
    help=(
        "Attach names to Sortformer speakers using TitaNet embeddings and "
        "a folder of reference clips (one WAV per known speaker)."
    ),
    epilog=(
        "Examples:\n"
        "  sprezzature-audio-identify interview.diarization.json --audio interview.wav --refs ./voices/\n"
        "  sprezzature-audio-identify podcast.diarization.json --audio podcast.wav --threshold 0.6\n"
    ),
)
@click.argument("diarization_json", type=click.Path(path_type=Path))
@click.option(
    "--audio",
    "audio_path",
    type=click.Path(path_type=Path),
    required=True,
    help="Source audio / video the diarization was computed on.",
)
@click.option(
    "--refs",
    "refs_dir",
    # A misspelt folder is refused here: read as "no references", it let
    # every speaker keep its anonymous id and the run report success.
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Directory of reference WAVs (filename stem = speaker name).",
)
@click.option("--model", default=DEFAULT_MODEL, show_default=True, help="TitaNet checkpoint.")
@click.option(
    "--threshold",
    type=float,
    default=DEFAULT_THRESHOLD,
    show_default=True,
    help="Cosine threshold for accepting a reference match.",
)
@click.option("--device", default="", help="Torch device: cuda / mps / cpu. Auto by default.")
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    default=None,
    help="Output JSON. Default: sibling '<stem>.speakers.json'.",
)
def _cli(
    diarization_json: Path,
    audio_path: Path,
    refs_dir: Path | None,
    model: str,
    threshold: float,
    device: str,
    out: Path | None,
) -> int:
    """Click command body; returns an int exit code."""
    if not diarization_json.is_file():
        click.echo(f"No such file: {diarization_json}", err=True)
        return 1
    if not audio_path.is_file():
        click.echo(f"No such file: {audio_path}", err=True)
        return 1

    # Both inputs are checked before the model loads: a malformed turn file
    # or an unreadable recording is refused in a second, not after the
    # minutes a TitaNet checkpoint takes to load.
    turns: list[dict[str, Any]] = _read_turns(diarization_json)

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "input.wav"
        extract_audio(audio_path, wav_path)

        dev = pick_device(device)
        print(f"→ Loading {model} on {dev}…", file=sys.stderr)
        m = _titanet_model(model, dev)

        print("→ Building speaker centroids…", file=sys.stderr)
        speaker_centroids = build_speaker_centroids(m, wav_path, turns)

        refs: dict[str, Any] = {}
        if refs_dir is not None:
            print(f"→ Loading reference clips from {refs_dir}…", file=sys.stderr)
            refs = build_reference_centroids(m, refs_dir)

        labels = match_speakers(speaker_centroids, refs, threshold=threshold)

    out_path = out or (
        diarization_json.with_name(
            diarization_json.stem.replace(".diarization", "") + ".speakers.json"
        )
    )
    out_path.write_text(json.dumps(labels, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    click.echo(f"→ Wrote {out_path}", err=True)
    for spk, name in labels.items():
        marker = "✓" if name != spk else "•"
        click.echo(f"  {marker} {spk} → {name}", err=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Writes ``<stem>.speakers.json`` next to the input."""
    from sprezzature_audio._contract import run as run_contract

    return run_contract(_cli, argv)


if __name__ == "__main__":
    sys.exit(main())
