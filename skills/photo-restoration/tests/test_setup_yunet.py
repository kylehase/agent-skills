"""Unit tests for scripts/setup_yunet.py (fully offline, mocked network)."""

from __future__ import annotations

import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import setup_yunet  # noqa: E402


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class TestSetupYunet(unittest.TestCase):
    def test_downloads_verifies_sha256_and_saves_atomically(self) -> None:
        payload = b"fake-onnx-weights"
        digest = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "sub" / "model.onnx"
            with mock.patch.object(setup_yunet.urllib.request, "urlopen", return_value=_FakeResponse(payload)) as m_open:
                n = setup_yunet.download_verified("https://example.com/model.onnx", dest, expected_sha256=digest)
                m_open.assert_called_once()
                self.assertEqual(n, len(payload))
                self.assertEqual(dest.read_bytes(), payload)

    def test_rejects_non_https_url(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "model.onnx"
            with self.assertRaises(ValueError):
                setup_yunet.download_verified("http://example.com/model.onnx", dest, expected_sha256="")

    def test_rejects_sha256_mismatch_without_creating_dest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "model.onnx"
            with (
                mock.patch.object(setup_yunet.urllib.request, "urlopen", return_value=_FakeResponse(b"bad")),
                self.assertRaises(ValueError),
            ):
                setup_yunet.download_verified("https://example.com/model.onnx", dest, expected_sha256="0" * 64)
            self.assertFalse(dest.exists())

    def test_default_dest_points_to_models_dir(self) -> None:
        self.assertEqual(setup_yunet.DEFAULT_DEST.name, "face_detection_yunet_2023mar.onnx")
        self.assertEqual(setup_yunet.DEFAULT_DEST.parent.name, "models")


if __name__ == "__main__":
    unittest.main()
