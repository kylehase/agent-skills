"""Unit tests for scripts/setup_yunet.py (fully offline, mocked network)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import setup_yunet  # noqa: E402


class TestSetupYunet(unittest.TestCase):
    def test_downloads_to_explicit_output_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "sub" / "model.onnx"

            def fake_retrieve(url: str, target: str) -> None:
                self.assertEqual(url, setup_yunet.YUNET_URL)
                Path(target).write_bytes(b"fake-onnx-weights")

            with (
                mock.patch.object(setup_yunet.urllib.request, "urlretrieve", side_effect=fake_retrieve) as m_dl,
                mock.patch.object(sys, "argv", ["setup_yunet.py", "-o", str(dest)]),
            ):
                setup_yunet.main()
                m_dl.assert_called_once()
                self.assertTrue(dest.is_file())
                self.assertEqual(dest.read_bytes(), b"fake-onnx-weights")

    def test_default_dest_points_to_models_dir(self) -> None:
        self.assertEqual(setup_yunet.DEFAULT_DEST.name, "face_detection_yunet_2023mar.onnx")
        self.assertEqual(setup_yunet.DEFAULT_DEST.parent.name, "models")


if __name__ == "__main__":
    unittest.main()
