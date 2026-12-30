"""Unit tests for media_pipeline.py and filmcraft_client.py."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import filmcraft_client as fc
import framing
import media_pipeline as mp


class TestMediaPipeline(unittest.TestCase):
    def test_merge_trims_precedence(self) -> None:
        rev = {"video_overrides": {"V1": {"start_s": 1.0, "end_s": 5.0, "muted": True}, "V2": {"muted": False}}}
        existing = {"V1": {"start_s": 2.0, "end_s": 6.0}, "V3": {"start_s": 0.0, "end_s": 4.0}}
        merged = mp.merge_trims(rev, existing)
        # existing wins per field while retaining non-overridden fields from review_decisions
        self.assertEqual(merged["V1"], {"start_s": 2.0, "end_s": 6.0, "muted": True})
        self.assertEqual(merged["V2"], {"muted": False})
        self.assertEqual(merged["V3"], {"start_s": 0.0, "end_s": 4.0})

    def test_build_lightcraft_cmd_never_uses_ml_denoise(self) -> None:
        cmd = mp.build_lightcraft_cmd("lightcraft-cli", "/a.jpg", "/b.jpg", nr_luminance=16, nr_color=20, vignette=-6.0, straighten=True)
        joined = " ".join(cmd)
        self.assertIn("detail.nrLuminance", joined)
        self.assertIn("detail.nrColor", joined)
        self.assertIn("crop.autoStraighten", joined)
        self.assertIn("shortEdge=1080", joined)
        self.assertIn("dontEnlarge=true", joined)
        self.assertNotIn("enhance.denoise", joined)
        self.assertNotIn("denoise.models", joined)
        self.assertNotIn("denoise.queue", joined)

    def test_build_video_clip_cmd_ss_before_i_denoise_and_muted(self) -> None:
        cmd_a = mp.build_video_clip_cmd("/v.mp4", "/o.mp4", 5.0, 12.0, 30.0, denoise=True, highpass=True, audio_denoise=True)
        self.assertLess(cmd_a.index("-ss"), cmd_a.index("-i"))
        joined_a = " ".join(cmd_a)
        self.assertIn("hqdn3d=1.5:1.5:6:6", joined_a)
        self.assertIn("highpass=f=80", joined_a)
        self.assertIn("afftdn=nr=8:nf=-35:tn=1", joined_a)
        self.assertLess(joined_a.index("afftdn"), joined_a.index("loudnorm"))

        cmd_m = mp.build_video_clip_cmd("/v.mp4", "/o.mp4", 1.0, 4.0, 10.0, muted=True)
        self.assertIn("anullsrc", " ".join(cmd_m))
        self.assertNotIn("loudnorm", " ".join(cmd_m))

        with self.assertRaises(ValueError):
            mp.build_video_clip_cmd("/v.mp4", "/o.mp4", 5.0, 15.0, 10.0)

    def test_apply_music_dips_db_raised_cosine(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_wav = Path(td) / "in.wav"
            dst_wav = Path(td) / "out.wav"
            sr = 8000
            dur = 10.0
            n = int(sr * dur)
            tone = (10000.0 * np.ones(n, dtype=np.float32)).astype(np.int16)
            with wave.open(str(src_wav), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(tone.tobytes())

            min_db = mp.apply_music_dips_db(src_wav, dst_wav, [(4.0, 6.0, -3.5)], lead_s=1.0, settle_s=0.5)
            self.assertAlmostEqual(min_db, -3.5, places=2)
            with wave.open(str(dst_wav), "rb") as w:
                out = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
            # Midpoint of dip (5.0s) should be attenuated by ~-3.5 dB
            ratio_mid = out[int(5.0 * sr)] / 10000.0
            self.assertAlmostEqual(20.0 * math.log10(ratio_mid), -3.5, places=1)
            # Far outside dip (1.0s) should remain untouched
            self.assertAlmostEqual(out[int(1.0 * sr)], 10000.0, delta=2.0)

    def test_validate_plan_raises_value_error_listing_all_issues(self) -> None:
        items = [
            {"id": "P1", "kind": "still", "path": "/excl.jpg", "label": "ForbiddenWord", "date": "2026-12-01", "date_range": ("2026-11-01", "2026-11-30")},
            {"id": "C1", "kind": "collage", "path": "/c1.png", "member_dates": ["2026-05-10", "2026-05-02"]},
            {"id": "V1", "kind": "video", "path": "/v1.mp4", "start_s": 5.0, "end_s": 20.0, "source_duration": 10.0},
        ]
        with self.assertRaises(ValueError) as ctx:
            mp.validate_plan(items, excluded_paths={"/excl.jpg"}, must_ids={"MUST1"}, forbidden_terms=("forbiddenword",))
        msg = str(ctx.exception)
        for token in ("EXCLUDED PATH", "FORBIDDEN LABEL", "DATE OUT OF RANGE", "COLLAGE ORDER", "TRIM PAST END", "MISSING MUST IDS"):
            self.assertIn(token, msg)

    def test_build_still_asset_caches_by_hash_and_skips_lr(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            src = d / "DSC0001-LR.jpg"
            Image.new("RGB", (800, 600), (100, 130, 160)).save(src)
            out_png = d / "out.png"
            idx_path = d / "cache.json"
            det = framing.FaceDetector(None)

            r1 = mp.build_still_asset({"path": str(src), "iso": 100}, out_png, idx_path, det)
            self.assertEqual(r1["status"], "built")
            self.assertTrue(out_png.exists())
            r2 = mp.build_still_asset({"path": str(src), "iso": 100}, out_png, idx_path, det)
            self.assertEqual(r2["status"], "cached")
            # Changing denoise flag invalidates cache key cleanly
            r3 = mp.build_still_asset({"path": str(src), "iso": 100, "denoise": True}, out_png, idx_path, det)
            self.assertEqual(r3["status"], "built")


class TestFilmcraftClient(unittest.TestCase):
    def test_assemble_sequence_respects_muted_and_audio_schema(self) -> None:
        calls: list[tuple[str, str, dict]] = []

        class FakeSession:
            def cmd(self, cid, params=None, allow_fail=False):
                calls.append(("cmd", cid, params or {}))
                if cid == "file.newBin":
                    return {"bin": len(calls)}
                if cid == "timeline.place":
                    return {"videoClip": len(calls)}
                return {}

            def tool(self, name, args):
                calls.append(("tool", name, args))
                if name == "media_import":
                    return {"items": list(range(len(args["paths"])))}
                if name == "sequence_inspect":
                    return {
                        "audio": [
                            {"items": [{"clip": 50, "name": "v_live.mp4"}]},
                            {"items": [{"clip": 60, "name": "music.wav"}]},
                        ]
                    }
                return {}

        plan = {
            "width": 1920,
            "height": 1080,
            "fps": 30,
            "soundtrack": "/music.wav",
            "soundtrack_duration": 12.0,
            "items": [
                {"kind": "title", "path": "/intro.mp4", "duration": 2.0, "transition_in": "none"},
                {"kind": "video", "chapter": "c1", "path": "/v_muted.mp4", "duration": 4.0, "has_audio": True, "muted": True, "transition_in": "film_dissolve"},
                {"kind": "video", "chapter": "c1", "path": "/v_live.mp4", "duration": 5.0, "has_audio": True, "muted": False, "audio_gain_db": -6.0, "transition_in": "film_dissolve"},
                {"kind": "still", "chapter": "c1", "path": "/s1.png", "duration": 3.0, "transition_in": "cross_dissolve", "kb_dir": "in"},
            ],
        }
        summary = fc.assemble_sequence(plan, "/out.fcproj", FakeSession())
        self.assertEqual(summary["a1_expected"], 1)
        self.assertEqual(summary["a1_leveled"], 1)
        # v_muted MUST have audio=False even though has_audio=True (anullsrc-safe!)
        placed_v1 = [p for _, cid, p in calls if cid == "timeline.place" and p.get("track") == "V1"]
        self.assertFalse(placed_v1[1]["audio"])
        self.assertNotIn("audioTrack", placed_v1[1])
        self.assertTrue(placed_v1[2]["audio"])
        self.assertEqual(placed_v1[2]["audioTrack"], "A1")
        gain_calls = [p for _, cid, p in calls if cid == "clip.audioGain"]
        self.assertEqual(gain_calls[0]["db"], -6.0)


if __name__ == "__main__":
    unittest.main()
