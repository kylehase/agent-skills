"""Unit tests for scripts/detect_tools.py."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import detect_tools  # noqa: E402


class TestDetectTools(unittest.TestCase):
    def test_find_binary_prefers_path_hit(self) -> None:
        with mock.patch.object(detect_tools.shutil, "which", return_value="/mock/bin/lightcraft-cli"):
            self.assertEqual(detect_tools.find_binary(["lightcraft-cli"]), "/mock/bin/lightcraft-cli")

    def test_find_binary_falls_back_to_candidate_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_exe = Path(td) / "photocraft-cli.exe"
            fake_exe.write_bytes(b"stub")
            with (
                mock.patch.object(detect_tools.shutil, "which", return_value=None),
                mock.patch.object(detect_tools, "_candidate_paths", return_value=[fake_exe]),
            ):
                self.assertEqual(detect_tools.find_binary(["photocraft-cli"]), str(fake_exe))

    def test_find_binary_returns_none_when_missing(self) -> None:
        with (
            mock.patch.object(detect_tools.shutil, "which", return_value=None),
            mock.patch.object(detect_tools, "_candidate_paths", return_value=[]),
        ):
            self.assertIsNone(detect_tools.find_binary(["nonexistent-tool"]))

    def test_find_yunet_model_uses_env_var(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "yunet.onnx"
            model.write_bytes(b"onnx")
            with mock.patch.dict(os.environ, {"YUNET_MODEL": str(model)}):
                self.assertEqual(detect_tools.find_yunet_model(), str(model.resolve()))

    def test_find_yunet_model_returns_none_when_absent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(detect_tools, "SKILL_DIR", Path(td)),
            ):
                os.environ.pop("YUNET_MODEL", None)
                self.assertIsNone(detect_tools.find_yunet_model())

    def test_probe_version_none_and_success(self) -> None:
        self.assertIsNone(detect_tools.probe_version(None))
        fake_proc = mock.Mock(stdout="lightcraft-cli 0.24.0\nextra", stderr="")
        with mock.patch.object(detect_tools.subprocess, "run", return_value=fake_proc):
            self.assertEqual(detect_tools.probe_version("/bin/lc"), "lightcraft-cli 0.24.0")

    def test_probe_version_handles_exception(self) -> None:
        with mock.patch.object(detect_tools.subprocess, "run", side_effect=OSError("boom")):
            self.assertIsNone(detect_tools.probe_version("/bin/broken"))

    def test_main_emits_valid_json_report(self) -> None:
        with (
            mock.patch.object(detect_tools, "find_binary", return_value=None),
            mock.patch.object(detect_tools, "find_yunet_model", return_value=None),
            mock.patch("builtins.print") as mock_print,
        ):
            detect_tools.main()
            payload = json.loads(mock_print.call_args[0][0])
            self.assertIn("platform", payload)
            self.assertIn("lightcraft", payload)
            self.assertIn("photocraft", payload)
            self.assertIn("python_deps", payload)
            self.assertIn("offline_cv", payload)


if __name__ == "__main__":
    unittest.main()
