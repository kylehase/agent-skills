"""Unit tests for scripts/analyze_image.py (synthetic images, 100% offline)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_image  # noqa: E402


def _save_arr(arr: np.ndarray, path: Path) -> Path:
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path)
    return path


class TestAnalyzeImage(unittest.TestCase):
    def test_diagnose_skin_rgb_archetypes(self) -> None:
        self.assertIn("healthy_warm", analyze_image._diagnose_skin_rgb([212, 178, 155]))
        self.assertIn("magenta_lavender_cast", analyze_image._diagnose_skin_rgb([180, 120, 132]))
        self.assertIn("greenish_cast", analyze_image._diagnose_skin_rgb([140, 160, 120]))
        self.assertIn("yellow_amber_cast", analyze_image._diagnose_skin_rgb([240, 186, 104]))
        self.assertIn("highlight_clipped", analyze_image._diagnose_skin_rgb([252, 220, 190]))
        self.assertIn("underexposed", analyze_image._diagnose_skin_rgb([70, 50, 40]))

    def test_parse_sample_spec(self) -> None:
        self.assertEqual(analyze_image.parse_sample_spec("wall:0.5:0.2"), ("wall", 0.5, 0.2, 15))
        self.assertEqual(analyze_image.parse_sample_spec("cheek:0.4:0.3:8"), ("cheek", 0.4, 0.3, 8))
        with self.assertRaises(ValueError):
            analyze_image.parse_sample_spec("bad_spec")

    def test_detect_print_border_on_synthetic_frame(self) -> None:
        h, w = 400, 500
        arr = np.full((h, w, 3), 235, dtype=np.float32)  # bright white border
        # Inner darker photo content with clear sharp edges
        arr[28 : h - 32, 24 : w - 28] = [95, 80, 75]
        border = analyze_image.detect_print_border(arr)
        self.assertTrue(border["has_border"])
        x0, y0, x1, y1 = border["suggested_rect"]
        self.assertGreater(x0, 0.04)
        self.assertGreater(y0, 0.05)
        self.assertLess(x1, 0.96)
        self.assertLess(y1, 0.95)

    def test_detect_no_border_on_textured_full_bleed(self) -> None:
        rng = np.random.default_rng(42)
        arr = rng.integers(40, 220, size=(300, 300, 3), dtype=np.uint8).astype(np.float32)
        border = analyze_image.detect_print_border(arr)
        self.assertFalse(border["has_border"])

    def test_classifies_yellow_amber_blue_fade(self) -> None:
        h, w = 320, 320
        grad = np.linspace(40, 240, w, dtype=np.float32)
        arr = np.zeros((h, w, 3), dtype=np.float32)
        arr[:, :, 0] = grad[None, :]
        arr[:, :, 1] = grad[None, :] * 0.80
        arr[:, :, 2] = grad[None, :] * 0.42  # collapsed Blue channel
        with tempfile.TemporaryDirectory() as td:
            p = _save_arr(arr, Path(td) / "yellow.png")
            rep = analyze_image.analyze_file(p, disable_cv=True)
            self.assertIn("yellow_amber_blue_fade", rep["diagnosis"]["archetypes"])
            self.assertEqual(rep["diagnosis"]["recommended_start"]["detail"]["sharpenAmount"], 0)
            self.assertGreaterEqual(rep["diagnosis"]["recommended_start"]["detail"]["nrColor"], 60)

    def test_classifies_magenta_shadow_fade_and_protects_red_toe(self) -> None:
        h, w = 320, 320
        grad = np.linspace(12, 185, w, dtype=np.float32)
        arr = np.zeros((h, w, 3), dtype=np.float32)
        arr[:, :, 0] = grad[None, :] + 18.0
        arr[:, :, 1] = grad[None, :]
        arr[:, :, 2] = grad[None, :] + 10.0
        with tempfile.TemporaryDirectory() as td:
            p = _save_arr(arr, Path(td) / "magenta.png")
            rep = analyze_image.analyze_file(p, disable_cv=True)
            self.assertTrue(
                any(a.startswith("magenta_") for a in rep["diagnosis"]["archetypes"]),
                f"Expected magenta fade, got {rep['diagnosis']['archetypes']}",
            )
            red_toe_x = rep["diagnosis"]["recommended_start"]["curves"]["red"][0][0]
            self.assertLessEqual(red_toe_x, 0.05)

    def test_neutral_candidates_exclude_face_boxes(self) -> None:
        arr = np.full((300, 300, 3), 200, dtype=np.float32)
        # Put a bright smooth area everywhere, then exclude center box
        excluded = [[0.25, 0.25, 0.75, 0.75]]
        cands = analyze_image.find_neutral_candidates(arr, [0.0, 0.0, 1.0, 1.0], excluded, max_candidates=5)
        self.assertGreater(len(cands), 0)
        for c in cands:
            cx, cy = c["norm_xy"]
            inside = (0.25 <= cx <= 0.75) and (0.25 <= cy <= 0.75)
            self.assertFalse(inside, f"Candidate {c['norm_xy']} fell inside excluded box")

    def test_spatial_falloff_excludes_dark_hair_in_top_center(self) -> None:
        inner = np.full((300, 300, 3), 180, dtype=np.float32)
        # Wide dark hair/face block covering top-center band
        inner[0:90, 120:180] = 20.0
        without_mask = analyze_image.analyze_spatial_falloff(inner, [0.0, 0.0, 1.0, 1.0], [])
        with_mask_full = analyze_image.analyze_spatial_falloff(inner, [0.0, 0.0, 1.0, 1.0], [[0.40, 0.05, 0.60, 0.30]])
        self.assertGreater(abs(without_mask["top_left_vs_center_luma_delta"]), 20.0)
        self.assertTrue(with_mask_full["faces_excluded"])
        self.assertIsNone(with_mask_full["top_left_vs_center_luma_delta"])

        # Narrower dark block leaves visible neutral wall inside top-center band
        inner2 = np.full((300, 300, 3), 180, dtype=np.float32)
        inner2[10:60, 144:156] = 20.0
        with_mask_partial = analyze_image.analyze_spatial_falloff(inner2, [0.0, 0.0, 1.0, 1.0], [[0.48, 0.05, 0.52, 0.20]])
        self.assertTrue(with_mask_partial["faces_excluded"])
        self.assertIsNotNone(with_mask_partial["top_left_vs_center_luma_delta"])
        self.assertLess(abs(with_mask_partial["top_left_vs_center_luma_delta"]), 2.0)

    def test_custom_sample_and_compare_cli_output(self) -> None:
        arr1 = np.full((200, 200, 3), [180, 140, 140], dtype=np.float32)
        arr2 = np.full((200, 200, 3), [190, 188, 186], dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            p1 = _save_arr(arr1, Path(td) / "a.png")
            p2 = _save_arr(arr2, Path(td) / "b.png")
            out_json = Path(td) / "report.json"
            rep = analyze_image.analyze_file(p1, samples=["wall:0.5:0.5:10"], disable_cv=True)
            self.assertEqual(rep["custom_samples"]["wall"]["mean_rgb"], [180.0, 140.0, 140.0])

            old_argv = sys.argv
            try:
                sys.argv = [
                    "analyze_image.py",
                    str(p1),
                    "--compare",
                    str(p2),
                    "--no-cv",
                    "-o",
                    str(out_json),
                ]
                analyze_image.main()
            finally:
                sys.argv = old_argv

            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("before", saved)
            self.assertIn("after", saved)

    def test_noise_estimate_distinguishes_noisy_vs_clean(self) -> None:
        rng = np.random.default_rng(7)
        clean = np.full((256, 256, 3), 140, dtype=np.float32)
        noisy = np.clip(clean + rng.normal(0, 12, size=clean.shape), 0, 255).astype(np.float32)
        n_clean = analyze_image.estimate_noise_and_sharpness(clean)
        n_noisy = analyze_image.estimate_noise_and_sharpness(noisy)
        self.assertLess(n_clean["luma_noise_std_flat"], n_noisy["luma_noise_std_flat"])
        self.assertLess(n_clean["chroma_noise_std_flat"], n_noisy["chroma_noise_std_flat"])


if __name__ == "__main__":
    unittest.main()
