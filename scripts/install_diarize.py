#!/usr/bin/env python3
"""
install_diarize
===============

Cross-platform installer for the speaker-diarization / speaker-ID tier.

Installs (or verifies) the ``nemo_toolkit[asr]`` package from PyPI and
downloads ahead of time the two NVIDIA NeMo checkpoints this project
uses:

* ``nvidia/diar_sortformer_4spk-v1``: Sortformer, described in
  `diarize_from_nemo.py`'s own docstring, for speaker diarization up to
  4 concurrent speakers.
* ``nvidia/speakerverification_en_titanet_large``: TitaNet-Large,
  described in `identify_from_titanet.py`'s own docstring, which turns a
  voice sample into a 192-number fingerprint for speaker verification.

PyTorch, the machine-learning library NeMo itself is built on, is
deliberately left unpinned by this installer. The right build to install
depends on the machine (plain CPU, an NVIDIA graphics card through CUDA,
Apple silicon's own MPS), and installing NeMo alone already pulls in a
sensible default for a typical machine. If a specific build is needed
instead (a particular CUDA version, or AMD's equivalent to CUDA, ROCm),
install PyTorch by hand *before* running this script, and this installer
will leave that choice untouched.

Usage
-----
::

    # Full install (nemo + both checkpoints)
    python install_diarize.py

    # Skip the model prefetch; download at first use instead
    python install_diarize.py --no-download

    # Only download the checkpoints (nemo already installed)
    python install_diarize.py --no-install

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from pathlib import Path as _PathHelper

sys.path.insert(0, str(_PathHelper(__file__).resolve().parent))
import click  # noqa: E402
from _click import sprezzature_command  # noqa: E402

#: Where NeMo caches downloaded checkpoints; the diarize scripts export
#: the same env var so the two agree on the location.
NEMO_DIR: Path = (
    Path(
        os.environ.get("SPREZZATURE_CACHE_DIR")
        or os.environ.get("FRONT_CACHE_DIR")
        or Path.home() / ".cache" / "sprezzature-skill"
    )
    / "nemo"
)


#: Hugging Face id for the diarization model.
SORTFORMER_MODEL: str = "nvidia/diar_sortformer_4spk-v1"


#: Hugging Face id for the speaker-embedding model.
TITANET_MODEL: str = "nvidia/speakerverification_en_titanet_large"


def _is_installed(pkg: str) -> bool:
    """Return True when ``pkg`` is importable in the active interpreter.

    Uses :func:`importlib.util.find_spec`, which has no side effects.

    Parameters
    ----------
    pkg : str
        Top-level package name to probe.
    """
    return importlib.util.find_spec(pkg) is not None


def ensure_nemo() -> None:
    """Install ``nemo_toolkit[asr]`` if it isn't already importable.

    NeMo has heavy transitive dependencies (torch, torchaudio,
    pytorch-lightning, hydra-core, sentencepiece, tqdm, …). Installation
    can take several minutes on a fresh venv; the script prints progress
    so the caller does not think it hung.

    Raises
    ------
    SystemExit
        On any pip failure or if the post-install probe cannot find NeMo.
    """
    if _is_installed("nemo"):
        print("→ nemo_toolkit already installed.", file=sys.stderr)
        return

    print(
        "→ Installing nemo_toolkit[asr] via pip (this can take several minutes)…", file=sys.stderr
    )
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--upgrade", "nemo_toolkit[asr]"],
        stdout=2,  # pip's progress is progress: stderr (lot 7)
    )
    if proc.returncode != 0:
        sys.exit(
            f"pip install nemo_toolkit[asr] failed (exit {proc.returncode}).\n"
            "Common causes:\n"
            "  * python < 3.10: NeMo dropped 3.9 in a recent release; upgrade Python.\n"
            "  * torch already pinned to a non-matching CUDA build; install torch first.\n"
            "  * A very old pip; run `python -m pip install --upgrade pip` and retry."
        )
    if not _is_installed("nemo"):
        sys.exit(
            "nemo_toolkit installed by pip but cannot be located in the active "
            "interpreter's import path. Check virtualenv / PYTHONPATH."
        )


def prefetch_models(models: list[str]) -> None:
    """Pre-download NeMo checkpoints into :data:`NEMO_DIR`.

    Uses ``EncDecSpeakerLabelModel.from_pretrained`` for TitaNet and
    ``SortformerEncLabelModel.from_pretrained`` for Sortformer. NeMo
    handles the Hugging Face mirror + resume-on-interruption itself.

    Parameters
    ----------
    models : list of str
        Hugging Face ids to prefetch.

    Raises
    ------
    SystemExit
        On any download failure.
    """
    NEMO_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NEMO_CACHE_DIR", str(NEMO_DIR))

    for tag in models:
        print(f"→ Pre-downloading {tag} into {NEMO_DIR}…", file=sys.stderr)
        try:
            if tag == SORTFORMER_MODEL:
                from nemo.collections.asr.models import SortformerEncLabelModel  # type: ignore

                SortformerEncLabelModel.from_pretrained(tag)
            elif tag == TITANET_MODEL:
                from nemo.collections.asr.models import EncDecSpeakerLabelModel  # type: ignore

                EncDecSpeakerLabelModel.from_pretrained(tag)
            else:
                print(f"[warn] unknown model tag '{tag}': skipping.", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001
            sys.exit(f"Download failed for {tag}: {exc}")

    print(f"→ Cache populated at {NEMO_DIR}.", file=sys.stderr)


@sprezzature_command(
    "sprezzature-audio-install-diarize",
    help=(
        "Install nemo_toolkit[asr] and pre-download the Sortformer + "
        "TitaNet checkpoints so `sprezzature-audio-diarize` / "
        "`sprezzature-audio-identify` run offline."
    ),
)
@click.option("--no-install", is_flag=True, help="Skip the pip install step.")
@click.option("--no-download", is_flag=True, help="Skip the model prefetch step.")
@click.option(
    "--only",
    type=click.Choice(["sortformer", "titanet"]),
    default=None,
    help="Prefetch just one of the two checkpoints.",
)
def _cli(no_install: bool, no_download: bool, only: str | None) -> int:
    """Click command body: install NeMo, then prefetch the checkpoints."""
    if not no_install:
        ensure_nemo()

    if not no_download:
        models: list[str] = []
        if only in (None, "sortformer"):
            models.append(SORTFORMER_MODEL)
        if only in (None, "titanet"):
            models.append(TITANET_MODEL)
        prefetch_models(models)

    print(file=sys.stderr)
    print("→ Ready. Try:", file=sys.stderr)
    print("    sprezzature-audio-diarize path/to/interview.mp4", file=sys.stderr)
    print(
        "    sprezzature-audio-identify <diar.json> --audio <audio> --refs ./voices/",
        file=sys.stderr,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run pip-install + checkpoint-prefetch. Returns 0 on success."""
    from sprezzature_audio._contract import run as run_contract

    return run_contract(_cli, argv)


if __name__ == "__main__":
    sys.exit(main())
