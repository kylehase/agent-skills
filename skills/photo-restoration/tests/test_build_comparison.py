"""Unit tests for scripts/build_comparison.py (synthetic images, 100% offline)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import build_comparison  # noqa: E402


def _make_img(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> Path:
    arr = np.full((size[1], size[0], 3), color, dtype=np.uint8)
    Image.fromarray(arr).save(path)
    return path


class TestBuildComparison(unittest.TestCase):
    def test_side_by_side_and_zoom_crop_creation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            before = _make_img(Path(td) / "before.png", (400, 300), (180, 120, 130))
            after = _make_img(Path(td) / "after.png", (360, 270), (190, 190, 188))
            out_cmp = Path(td) / "cmp.jpg"
            out_zoom = Path(td) / "zoom.png"

            res = build_comparison.build_side_by_side(
                before_path=before,
                after_path=after,
                out_path=out_cmp,
                max_height=240,
                crop_rect=[0.05, 0.05, 0.95, 0.95],
                zoom_out=out_zoom,
                zoom_rect=[0.2, 0.2, 0.8, 0.8],
                quality=90,
            )

            self.assertTrue(out_cmp.is_file())
            self.assertTrue(out_zoom.is_file())
            self.assertEqual(res["comparison_size"][1], 240 + 34)  # height + label bar
            with Image.open(out_cmp) as cim:
                self.assertEqual(list(cim.size), res["comparison_size"])
            with Image.open(out_zoom) as zim:
                self.assertEqual(list(zim.size), res["zoom_size"])

    def test_fit_height_preserves_aspect(self) -> None:
        img = Image.new("RGB", (400, 200))
        resized = build_comparison._fit_height(img, 100)
        self.assertEqual(resized.size, (200, 100))
        same = build_comparison._fit_height(img, 200)
        self.assertEqual(same.size, (400, 200))

    def test_crop_norm_clamps_bounds(self) -> None:
        img = Image.new("RGB", (200, 100))
        cropped = build_comparison._crop_norm(img, [-0.5, 0.0, 1.5, 0.5])
        self.assertEqual(cropped.size, (200, 50))


if __name__ == "__main__":
    unittest.main()
