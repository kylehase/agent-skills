"""Integration & security unit tests for review_server.py (loopback, Range 206, CSRF, XSS, atomic save)."""

from __future__ import annotations

import http.client
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import review_server as rs


class TestReviewServerHelpers(unittest.TestCase):
    def test_parse_byte_range(self) -> None:
        self.assertEqual(rs.parse_byte_range("bytes=0-9", 100), (0, 9))
        self.assertEqual(rs.parse_byte_range("bytes=50-", 100), (50, 99))
        self.assertEqual(rs.parse_byte_range("bytes=-10", 100), (90, 99))
        self.assertIsNone(rs.parse_byte_range("bytes=100-120", 100))
        self.assertIsNone(rs.parse_byte_range("bytes=20-10", 100))
        self.assertIsNone(rs.parse_byte_range("items=0-5", 100))

    def test_validate_decisions_payload(self) -> None:
        known = {"P001", "P002", "V001"}
        id_to_path = {"P001": "/m/p1.jpg", "P002": "/m/p2.jpg", "V001": "/m/v1.mp4"}
        out = rs.validate_decisions_payload(
            {
                "must": ["P001", "P001"],
                "exclude": ["P002"],
                "excluded_paths": ["/m/old.jpg"],
                "video_overrides": {"V001": {"start_s": 2, "end_s": 6, "muted": True}},
            },
            known,
            id_to_path,
        )
        self.assertEqual(out["must"], ["P001"])
        self.assertEqual(out["excluded_paths"], ["/m/old.jpg", "/m/p2.jpg"])
        self.assertEqual(out["video_overrides"]["V001"]["start_s"], 2.0)

        with self.assertRaises(ValueError):
            rs.validate_decisions_payload({"must": ["P001"], "exclude": ["P001"]}, known, id_to_path)
        with self.assertRaises(ValueError):
            rs.validate_decisions_payload({"exclude": ["NOPE"]}, known, id_to_path)
        with self.assertRaises(ValueError):
            rs.validate_decisions_payload({"video_overrides": {"V001": {"start_s": 5, "end_s": 3}}}, known, id_to_path)

    def test_html_uses_text_content_and_escapes_script_breakout(self) -> None:
        manifest = {
            "images": [{"cid": "P001", "name": "</script><img src=x onerror=alert(1)>.jpg", "type": "image", "group": "g1", "dt": "2026-01-01", "score": 50}],
            "videos": [],
        }
        html = rs.build_review_html(manifest, {"selected_ids": ["P001"]}, "tok123")
        self.assertNotIn("innerHTML", html)
        self.assertIn("textContent", html)
        self.assertNotIn("</script><img", html)
        self.assertIn("<\\/script><img", html)


class TestReviewHTTPServerLive(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.media_dir = self.root / "media"
        self.cur_dir = self.root / "curation"
        self.thumbs_dir = self.cur_dir / "thumbs"
        self.media_dir.mkdir()
        self.thumbs_dir.mkdir(parents=True)

        self.thumb = self.thumbs_dir / "p1.jpg"
        Image.new("RGB", (64, 48), (120, 150, 180)).save(self.thumb)
        self.vid = self.media_dir / "clip.mp4"
        self.vid.write_bytes(b"0123456789ABCDEFGHIJ")
        self.secret = self.root / "outside.txt"
        self.secret.write_text("SECRET", encoding="utf-8")

        manifest = {
            "images": [{"cid": "P001", "name": "p1.jpg", "type": "image", "path": str(self.media_dir / "p1.jpg"), "thumb": str(self.thumb), "group": "g1", "dt": "2026-01-01", "score": 50}],
            "videos": [
                {"cid": "V001", "name": "clip.mp4", "type": "video", "path": str(self.vid), "thumb": str(self.thumb), "group": "g1", "dt": "2026-01-01", "duration": 5.0, "score": 60},
                {"cid": "VBAD", "name": "outside.txt", "type": "video", "path": str(self.secret), "thumb": str(self.thumb), "group": "g1", "dt": "2026-01-01", "duration": 5.0, "score": 10},
            ],
        }
        (self.cur_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (self.cur_dir / "candidates.json").write_text(json.dumps({"selected_ids": ["P001", "V001"]}), encoding="utf-8")

        self.srv = rs.ReviewHTTPServer(("127.0.0.1", 0), self.cur_dir, self.media_dir, port_token="test-token")
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(timeout=3)
        self._td.cleanup()

    def _conn(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)

    def test_video_range_206_and_416_and_traversal_blocked(self) -> None:
        c = self._conn()
        c.request("GET", "/api/video/V001", headers={"Range": "bytes=4-9"})
        r = c.getresponse()
        body = r.read()
        self.assertEqual(r.status, 206)
        self.assertEqual(body, b"456789")
        self.assertEqual(r.getheader("Content-Range"), "bytes 4-9/20")

        c.request("GET", "/api/video/V001", headers={"Range": "bytes=99-120"})
        r2 = c.getresponse()
        r2.read()
        self.assertEqual(r2.status, 416)

        c.request("GET", "/api/video/VBAD")
        r3 = c.getresponse()
        r3.read()
        self.assertEqual(r3.status, 404)
        c.close()

    def test_save_requires_csrf_and_persists_atomically(self) -> None:
        c = self._conn()
        payload = json.dumps({"must": ["P001"], "exclude": ["V001"], "video_overrides": {}})

        # Missing CSRF token -> 403
        c.request("POST", "/api/save", body=payload, headers={"Content-Type": "application/json"})
        r_bad = c.getresponse()
        r_bad.read()
        self.assertEqual(r_bad.status, 403)

        # Bad Origin -> 403
        c.request("POST", "/api/save", body=payload, headers={"Content-Type": "application/json", "X-Review-Token": "test-token", "Origin": "https://evil.example"})
        r_orig = c.getresponse()
        r_orig.read()
        self.assertEqual(r_orig.status, 403)

        # Valid save -> 200 and persisted to disk
        c.request("POST", "/api/save", body=payload, headers={"Content-Type": "application/json", "X-Review-Token": "test-token"})
        r_ok = c.getresponse()
        resp = json.loads(r_ok.read())
        self.assertEqual(r_ok.status, 200)
        self.assertTrue(resp["ok"])
        saved = json.loads((self.cur_dir / "review_decisions.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["must"], ["P001"])
        self.assertIn(str(self.vid), saved["excluded_paths"])
        c.close()


if __name__ == "__main__":
    unittest.main()
