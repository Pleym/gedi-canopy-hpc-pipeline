"""Self-tests of every pipeline step on synthetic data: no download, no Earthdata account, no HPC.

Each step keeps its own `selftest()` next to the code it checks (CRS-free geometry, row accounting,
pixel orientation, pass detection); this file runs them all. Run with: pytest tests
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))

STEPS = [  # module, third-party packages it needs
    ("02_download_gedi", ["h5py", "pyarrow"]),
    ("03_visual_check", ["matplotlib", "pyarrow"]),
    ("04_static_map", ["matplotlib", "pyarrow", "PIL"]),
    ("05_animation", ["matplotlib", "pyarrow", "imageio_ffmpeg"]),
    ("06_export_web", ["matplotlib", "pyarrow", "imageio_ffmpeg"]),
]


@pytest.mark.parametrize("module, needs", STEPS, ids=[m for m, _ in STEPS])
def test_step_selftest_passes(module: str, needs: list[str]) -> None:
    for package in needs:
        pytest.importorskip(package)
    importlib.import_module(module).selftest()


def test_leaf_on_months_are_may_to_september() -> None:
    granules = importlib.import_module("01_list_granules")
    assert granules.is_leaf_on("2021-05-01T00:00:00Z") and granules.is_leaf_on("2021-09-30T23:59:59Z")
    assert not granules.is_leaf_on("2021-04-30T23:59:59Z") and not granules.is_leaf_on("2021-10-01T00:00:00Z")


def test_volume_sum_is_in_gigabytes() -> None:
    granules = importlib.import_module("01_list_granules")
    assert granules.count_and_gb([{"size_mb": 512.0}, {"size_mb": 512.0}]) == (2, 1.0)
