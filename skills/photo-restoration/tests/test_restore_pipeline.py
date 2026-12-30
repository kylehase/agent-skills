"""Unit tests for scripts/restore_pipeline.py (mocked CLI calls, 100% offline)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import restore_pipeline  # noqa: E402


class TestRestorePipeline(unittest.TestCase):
    def test_build_lc_script_replaces_existing_export_and_sets_16bit_tiff(self) -> None:
        cmds = [
            {"command": "develop.set", "params": {"control": "light.contrast", "value": 10}},
            {"command": "app.export", "params": {"path": "/ignored/old.jpg"}},
        ]
        txt = restore_pipeline._build_lc_script(
            cmds,
            Path("/tmp/mid.tif"),
            bit_depth=16,
            long_edge=1600,
            color_space="srgb",
        )
        lines = [json.loads(line) for line in txt.strip().splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["command"], "develop.set")
        self.assertEqual(lines[1]["command"], "app.export")
        self.assertEqual(lines[1]["params"]["bitDepth"], 16)
        self.assertEqual(lines[1]["params"]["longEdge"], 1600)
        self.assertEqual(lines[1]["params"]["colorSpace"], "srgb")

    def test_load_jsonl_skips_blank_lines(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.jsonl"
            p.write_text('\n{"command":"a"}\n   \n{"command":"b","params":{"x":1}}\n', encoding="utf-8")
            cmds = restore_pipeline._load_jsonl(p)
            self.assertEqual(len(cmds), 2)
            self.assertEqual(cmds[1]["params"]["x"], 1)

    def test_default_pc_cmds_include_denoise_and_sharpen(self) -> None:
        cmds = restore_pipeline._default_pc_cmds()
        names = [c["cmd"] for c in cmds]
        self.assertEqual(names, ["filter.noise.reduceNoise", "filter.sharpen.smartSharpen"])

    def test_refuses_to_overwrite_input(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "photo.jpg"
            src.write_bytes(b"img")
            lc = Path(td) / "s.jsonl"
            lc.write_text('{"command":"develop.auto","params":{}}\n', encoding="utf-8")
            with (
                mock.patch.object(sys, "argv", ["restore_pipeline.py", str(src), "--lc-script", str(lc), "-o", str(src)]),
                self.assertRaises(SystemExit),
            ):
                restore_pipeline.main()

    def test_end_to_end_orchestration_mocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "input.jpg"
            src.write_bytes(b"orig-bytes")
            lc = Path(td) / "lc.jsonl"
            lc.write_text(
                '{"command":"crop.set","params":{"rect":[0,0,1,1]}}\n'
                '{"command":"spot.findFilmDefects","params":{"area":"crop"}}\n',
                encoding="utf-8",
            )
            dst = Path(td) / "out.jpg"
            pcraft = Path(td) / "out.pcraft"
            lib = Path(td) / "lc_lib"

            calls: list[list[str]] = []

            def fake_run(argv: list[str], capture_output: bool = True, text: bool = True) -> mock.Mock:
                calls.append(argv)
                if argv[0] == "/fake/lc":
                    # Read generated JSONL to create expected intermediate TIFF
                    s_idx = argv.index("--script") + 1
                    lines = [json.loads(x) for x in Path(argv[s_idx]).read_text(encoding="utf-8").splitlines() if x.strip()]
                    export_path = Path(lines[-1]["params"]["path"])
                    export_path.write_bytes(b"tiff-16bit")
                    out_stdout = (
                        json.dumps({"command": "crop.set", "ok": True, "result": None}) + "\n"
                        + json.dumps({"command": "spot.findFilmDefects", "ok": True, "result": {"added": 12}}) + "\n"
                        + json.dumps({"command": "app.export", "ok": True, "result": {}}) + "\n"
                    )
                    return mock.Mock(returncode=0, stdout=out_stdout, stderr="")
                # photocraft-cli mock
                o_idx = argv.index("--out") + 1
                Path(argv[o_idx]).write_bytes(b"final-bytes")
                return mock.Mock(returncode=0, stdout="{}", stderr="")

            with (
                mock.patch.object(restore_pipeline, "find_binary", side_effect=lambda names: "/fake/lc" if "lightcraft-cli" in names else "/fake/pc"),
                mock.patch.object(restore_pipeline.subprocess, "run", side_effect=fake_run),
                mock.patch("builtins.print") as mock_print,
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "restore_pipeline.py",
                        str(src),
                        "--lc-script",
                        str(lc),
                        "--library",
                        str(lib),
                        "--save-pcraft",
                        str(pcraft),
                        "--long-edge",
                        "1600",
                        "-o",
                        str(dst),
                    ],
                ),
            ):
                restore_pipeline.main()
                summary = json.loads(mock_print.call_args[0][0])
                self.assertEqual(summary["film_defects_healed"], 12)
                self.assertEqual(summary["bit_depth_intermediate"], 16)
                self.assertTrue(dst.is_file())
                self.assertTrue(pcraft.is_file())
                self.assertEqual(len(calls), 3)  # lc + pc(jpg) + pc(pcraft)


if __name__ == "__main__":
    unittest.main()
