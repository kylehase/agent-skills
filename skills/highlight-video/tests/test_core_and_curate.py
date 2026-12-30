"""Unit tests for media_utils.py, framing.py, and curate_cli.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import curate_cli as cc
import framing
import media_utils as mu


class TestMediaUtils(unittest.TestCase):
    def test_parse_tz_offset(self) -> None:
        self.assertEqual(mu.parse_tz_offset("+09:00"), timezone(timedelta(hours=9)))
        self.assertEqual(mu.parse_tz_offset("UTC-10"), timezone(timedelta(hours=-10)))
        self.assertEqual(mu.parse_tz_offset("Z"), timezone.utc)
        with self.assertRaises(ValueError):
            mu.parse_tz_offset("Mars/Phobos")

    def test_parse_filename_datetime_and_timestamp_sanity(self) -> None:
        jst = timezone(timedelta(hours=9))
        dt_pxl = mu.parse_filename_datetime("PXL_20260405_153045123.MP.jpg", jst)
        self.assertEqual(dt_pxl, datetime(2026, 4, 6, 0, 30, 45, tzinfo=jst))
        # Reset EXIF year (1970) falls back to plausible filename date
        bad_exif = datetime(1970, 1, 1, 0, 0, 0, tzinfo=jst)
        resolved, src = mu.resolve_timestamp("PXL_20260405_153045123.jpg", bad_exif, None, 0.0, jst)
        self.assertEqual(src, "filename")
        self.assertEqual(resolved.year, 2026)

    def test_dms_to_deg_and_screenshot_detection(self) -> None:
        self.assertAlmostEqual(mu.dms_to_deg((31, 57, 0), "S"), -31.95, places=4)
        self.assertAlmostEqual(mu.dms_to_deg((157, 51, 0), "W"), -157.85, places=4)
        self.assertIsNone(mu.dms_to_deg(("bad",), "N"))
        self.assertTrue(mu.is_screenshot("Screenshot_20261201.png", 1080, 2400, False))
        self.assertTrue(mu.is_screenshot("plain.png", 1080, 2400, False))
        self.assertFalse(mu.is_screenshot("IMG_1234.jpg", 1080, 2400, True))

    def test_pair_raw_jpg_handles_pixel_and_dslr(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            paths = [
                d / "PXL_20260501_010203456.RAW-01.jpg",
                d / "PXL_20260501_010203456.RAW-02.ORIGINAL.dng",
                d / "PXL_20260502_010203456.RAW-02.ORIGINAL.dng",
                d / "DSC0010.jpg",
                d / "DSC0010.ARW",
                d / "DSC0011.CR2",
            ]
            primary, skipped, standalone = mu.pair_raw_jpg(paths)
            self.assertEqual({p.name for p in primary}, {"PXL_20260501_010203456.RAW-01.jpg", "DSC0010.jpg"})
            self.assertEqual({p.name for p in skipped}, {"PXL_20260501_010203456.RAW-02.ORIGINAL.dng", "DSC0010.ARW"})
            self.assertEqual({p.name for p in standalone}, {"PXL_20260502_010203456.RAW-02.ORIGINAL.dng", "DSC0011.CR2"})

    def test_atomic_write_json_and_cache_key(self) -> None:
        k1 = mu.compute_cache_key({"a": 1, "b": 2})
        k2 = mu.compute_cache_key({"b": 2, "a": 1})
        k3 = mu.compute_cache_key({"a": 1, "b": 3})
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "out.json"
            mu.atomic_write_json(p, {"hello": "world", "num": 3.5})
            self.assertEqual(json.loads(p.read_text(encoding="utf-8"))["hello"], "world")


class TestFraming(unittest.TestCase):
    def test_compute_safe_crop_box_encloses_all_faces_or_returns_none(self) -> None:
        # Two faces comfortably inside 16:9 slice of a 2000x1000 image
        faces_ok = [{"x": 700, "y": 300, "w": 120, "h": 140}, {"x": 950, "y": 310, "w": 120, "h": 140}]
        box = framing.compute_safe_crop_box(2000, 1000, faces_ok, 1920, 1080)
        self.assertIsNotNone(box)
        x0, y0, x1, y1 = box  # type: ignore[misc]
        self.assertLessEqual(x0, 700)
        self.assertGreaterEqual(x1, 1070)
        self.assertLessEqual(y0, 300)
        self.assertGreaterEqual(y1, 450)

        # Two faces too far apart vertically for 16:9 crop of 1000x2000 -> must return None (framed fallback)
        faces_wide = [{"x": 100, "y": 100, "w": 150, "h": 150}, {"x": 700, "y": 1600, "w": 150, "h": 150}]
        self.assertIsNone(framing.compute_safe_crop_box(1000, 2000, faces_wide, 1920, 1080))

    def test_smart_frame_16x9_cover_and_framed_fallback(self) -> None:
        land = Image.new("RGB", (1200, 800), (60, 120, 180))
        out_c, mode_c = framing.smart_frame_16x9(land, [], 640, 360)
        self.assertEqual((out_c.size, mode_c), ((640, 360), "cover"))

        port = Image.new("RGB", (600, 1200), (180, 110, 90))
        out_f, mode_f = framing.smart_frame_16x9(port, [], 640, 360)
        self.assertEqual((out_f.size, mode_f), ((640, 360), "framed"))

    def test_saliency_center_tracks_detail_region(self) -> None:
        img = Image.new("RGB", (200, 200), (100, 100, 100))
        d = ImageDraw.Draw(img)
        d.rectangle([140, 140, 190, 190], fill=(255, 255, 255), outline=(0, 0, 0), width=4)
        cx, cy = framing.saliency_center(img)
        self.assertGreater(cx, 0.55)
        self.assertGreater(cy, 0.55)

    def test_estimate_noise_sigma_and_gentle_denoise(self) -> None:
        flat = Image.new("RGB", (160, 160), (120, 120, 120))
        self.assertEqual(framing.estimate_noise_sigma(flat), 0.0)
        denoised = framing.gentle_denoise_photo(flat)
        self.assertEqual(denoised.size, (160, 160))


class TestCurateCli(unittest.TestCase):
    def test_dedup_never_drops_must_and_clusters_events(self) -> None:
        items = [
            {"cid": "P1", "path": "/a", "dt": "2026-05-01T10:00:00+09:00", "dhash": "0000000000000000", "score": 10.0, "must": True, "group": "2026-05"},
            {"cid": "P2", "path": "/b", "dt": "2026-05-01T10:00:04+09:00", "dhash": "0000000000000000", "score": 90.0, "must": False, "group": "2026-05"},
            {"cid": "P3", "path": "/c", "dt": "2026-05-01T14:00:00+09:00", "dhash": "ffffffffffffffff", "score": 80.0, "must": False, "group": "2026-05"},
        ]
        out = cc.dedup_and_cluster(items)
        self.assertIn("/a", {x["path"] for x in out})
        self.assertNotIn("/b", {x["path"] for x in out})
        self.assertIn("/c", {x["path"] for x in out})
        self.assertNotEqual(out[0]["event_id"], out[1]["event_id"])

    def test_select_balanced_keeps_musts_and_excludes_screenshots(self) -> None:
        items = [
            {"cid": "P1", "path": "/1", "dt": "2026-01-01T10:00:00+09:00", "group": "2026-01", "event_id": 1, "score": 5.0, "must": True, "is_screenshot": False},
            {"cid": "P2", "path": "/2", "dt": "2026-01-02T10:00:00+09:00", "group": "2026-01", "event_id": 2, "score": 99.0, "must": False, "is_screenshot": True},
            {"cid": "P3", "path": "/3", "dt": "2026-01-03T10:00:00+09:00", "group": "2026-01", "event_id": 3, "score": 60.0, "must": False, "is_screenshot": False},
            {"cid": "P4", "path": "/4", "dt": "2026-02-01T10:00:00+09:00", "group": "2026-02", "event_id": 4, "score": 65.0, "must": False, "is_screenshot": False},
        ]
        sel = cc.select_balanced(items, target=2)
        self.assertEqual(len(sel), 2)
        self.assertIn("/1", {x["path"] for x in sel})
        self.assertNotIn("/2", {x["path"] for x in sel})

    def test_assign_group_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            item = {"path": str(root / "trip_day1" / "a.jpg"), "dt": "2026-05-19T12:00:00+09:00"}
            self.assertEqual(cc.assign_group(item, "subfolder", root), "trip_day1")
            self.assertEqual(cc.assign_group(item, "chronological", root), "2026-05")
            self.assertEqual(cc.assign_group(item, "milestone", root, start_date="2026-03-19"), "m02")

    def test_render_contact_sheets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tp = d / "t.jpg"
            Image.new("RGB", (100, 80), (90, 140, 200)).save(tp)
            items = [{"cid": "P001", "type": "image", "group": "2026-05", "score": 77.0, "must": True, "thumb": str(tp)}]
            sheets = cc.render_contact_sheets(items, d / "sheets", "images_sheet", "Images")
            self.assertEqual(len(sheets), 1)
            self.assertTrue(sheets[0].exists())


if __name__ == "__main__":
    unittest.main()
