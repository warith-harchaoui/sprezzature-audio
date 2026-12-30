"""
A model that cannot move to the asked device says so, and says where it runs.

Both NeMo loaders wrapped ``model.to(device)`` in ``except Exception: pass``.
A run asked for ``--device cuda`` then ran on the CPU, ten times slower, with
the ``Loading … on cuda`` line still on screen. The fallback stays (a slow
run beats no run); it now prints one line with the error and the device the
model actually landed on.

No NeMo is loaded: fake ``nemo.collections.asr.models`` modules stand in.

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import diarize_from_nemo  # noqa: E402
import identify_from_titanet  # noqa: E402


class _StuckModel:
    """A model whose weights cannot leave the CPU."""

    device = "cpu"

    @classmethod
    def from_pretrained(cls, tag: str) -> _StuckModel:
        return cls()

    def eval(self) -> None:
        return None

    def to(self, device: str) -> _StuckModel:
        raise RuntimeError(f"Torch not compiled with {device.upper()} enabled")


@pytest.fixture
def fake_nemo(monkeypatch: pytest.MonkeyPatch) -> None:
    models = ModuleType("nemo.collections.asr.models")
    models.SortformerEncLabelModel = _StuckModel  # type: ignore[attr-defined]
    models.EncDecSpeakerLabelModel = _StuckModel  # type: ignore[attr-defined]
    for name in ("nemo", "nemo.collections", "nemo.collections.asr"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "nemo.collections.asr.models", models)


@pytest.mark.parametrize(
    "load",
    [diarize_from_nemo._sortformer_model, identify_from_titanet._titanet_model],
)
def test_a_failed_move_is_one_line_naming_the_device_used(
    load, fake_nemo: None, capsys: pytest.CaptureFixture[str]
) -> None:
    model = load("some/checkpoint", "cuda")
    assert isinstance(model, _StuckModel)
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1
    assert "cuda" in err[0] and "not compiled" in err[0] and "cpu" in err[0]
