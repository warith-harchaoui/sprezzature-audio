"""
Under Rosetta an Apple silicon Mac still has two kinds of core.

``_device.performance_cores`` asked ``platform.machine() == "arm64"``. A
Python built for x86_64 and run through Rosetta answers ``"x86_64"`` there,
so the count fell back to every logical CPU, efficiency cores included: the
very count the module exists to avoid handing whisper.cpp. ``osh.apple_silicon``
reads the hardware, not the interpreter's build, so the ``sysctl`` probe runs.

Author
------
`Warith HARCHAOUI, Ph.D. <https://www.linkedin.com/in/warith-harchaoui/>`_
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import _device  # noqa: E402
import os_helper as osh  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_cache() -> None:
    _device.performance_cores.cache_clear()
    yield
    _device.performance_cores.cache_clear()


def test_rosetta_still_reads_the_performance_cluster(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(osh, "apple_silicon", lambda: True)
    monkeypatch.setattr(_device.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(_device.platform, "machine", lambda: "x86_64")
    asked: list[list[str]] = []

    def sysctl(cmd: list[str], **kwargs: object) -> SimpleNamespace:
        asked.append(cmd)
        return SimpleNamespace(stdout="6\n", stderr="", returncode=0)

    monkeypatch.setattr(_device.subprocess, "run", sysctl)
    monkeypatch.setattr(osh, "cpu_count_logical", lambda: 10)
    assert _device.performance_cores() == 6
    assert asked == [["sysctl", "-n", "hw.perflevel0.logicalcpu"]]


def test_an_intel_mac_counts_every_core(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(osh, "apple_silicon", lambda: False)
    monkeypatch.setattr(osh, "cpu_count_logical", lambda: 8)

    def no_sysctl(cmd: list[str], **kwargs: object) -> None:
        raise AssertionError(f"no sysctl probe off Apple silicon: {cmd}")

    monkeypatch.setattr(_device.subprocess, "run", no_sysctl)
    assert _device.performance_cores() == 8
