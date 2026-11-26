"""Checks of the viewer builder: template markers, ground mask orientation, versioned data, full build.

Needs only NumPy and Pillow, like site/build_site.py. Run with: pytest tests
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "site"))
import build_site  # noqa: E402

HAS_DATA = (build_site.DATA_DIR / "gedi_points.npz").exists()


def test_template_has_each_marker_once() -> None:
    html = build_site.TEMPLATE.read_text()
    assert all(html.count(marker) == 1 for marker in build_site.PLACEHOLDERS)


def test_land_mask_puts_north_in_row_zero_and_france_above_neighbours(monkeypatch: pytest.MonkeyPatch) -> None:
    # France = northern half of a 2°×2° box, a neighbour = the southern half; no margin around the box.
    monkeypatch.setattr(build_site, "OUTLINE_PAD_DEG", 0.0)
    outlines = {"france": [[[0, 1], [2, 1], [2, 2], [0, 2], [0, 1]]],
                "neighbours": [[[0, 0], [2, 0], [2, 1], [0, 1], [0, 0]]]}
    mask, extent = build_site.land_mask(outlines, [0.0, 0.0, 2.0, 2.0])
    assert extent == [0.0, 0.0, 2.0, 2.0]
    quarter = mask.shape[0] // 4
    assert (mask[:quarter] == build_site.LAND_FRANCE).all()
    assert (mask[-quarter:] == build_site.LAND_NEIGHBOUR).all()


@pytest.mark.skipif(not HAS_DATA, reason="site/data not exported yet (pipeline/06_export_web.py)")
def test_versioned_data_is_consistent() -> None:
    with np.load(build_site.DATA_DIR / "gedi_points.npz") as npz:
        points = {k: npz[k] for k in npz.files}
    stats = json.loads((build_site.DATA_DIR / "stats.json").read_text())
    build_site.check(points, stats)
    assert stats["france"] <= stats["conserves"] <= stats["sens_ok"] <= stats["total"]  # filters only remove rows
    assert stats["points"] == pytest.approx(stats["france"] / stats["subsample"], rel=0.05)


@pytest.mark.skipif(not HAS_DATA, reason="site/data not exported yet (pipeline/06_export_web.py)")
def test_build_writes_a_self_contained_page(tmp_path: Path) -> None:
    out = tmp_path / "index.html"
    build_site.main(out)
    html = out.read_text()
    assert not any(marker in html for marker in build_site.PLACEHOLDERS)
    assert "<script src=" not in html and 'rel="stylesheet"' not in html  # no external code or styles
