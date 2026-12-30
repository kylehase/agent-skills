#!/usr/bin/env python3
"""Cross-platform LightCraft (16-bit TIFF) -> PhotoCraft finishing pipeline.

Benefits over ad-hoc shell commands:
- Auto-discovers binaries across Windows/macOS/Linux (portable, no hardcoded paths).
- Avoids Windows PowerShell 5.1 JSON quote-stripping bugs by passing exact argv JSON
  and writing LightCraft commands to a JSONL script.
- Uses a 16-bit lossless TIFF handoff between LightCraft and PhotoCraft to prevent
  8-bit banding when stretching collapsed vintage color channels.
- Refuses to overwrite the original input file.
- Verifies exit codes and non-empty outputs at every stage.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Allow importing sibling script directly
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from detect_tools import find_binary  # noqa: E402


def _run_checked(cmd: list[str], label: str) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{label} failed (exit {proc.returncode})\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _build_lc_script(
    lc_commands: list[dict[str, Any]],
    export_path: Path,
    bit_depth: int,
    long_edge: int | None,
    color_space: str | None,
) -> str:
    lines = []
    for entry in lc_commands:
        # Skip any user-provided app.export so the pipeline controls handoff format
        if entry.get("command") == "app.export":
            continue
        lines.append(json.dumps(entry))

    export_params: dict[str, Any] = {"path": str(export_path)}
    if export_path.suffix.lower() in (".tif", ".tiff"):
        export_params["bitDepth"] = bit_depth
    if long_edge:
        export_params["longEdge"] = int(long_edge)
    if color_space:
        export_params["colorSpace"] = color_space
    lines.append(json.dumps({"command": "app.export", "params": export_params}))
    return "\n".join(lines) + "\n"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    cmds = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        cmds.append(json.loads(line))
    return cmds


def _default_pc_cmds() -> list[dict[str, Any]]:
    return [
        {
            "cmd": "filter.noise.reduceNoise",
            "params": {
                "strength": 4,
                "preserveDetails": 70,
                "reduceColorNoise": 60,
                "sharpenDetails": 15,
                "removeJpegArtifact": True,
            },
        },
        {
            "cmd": "filter.sharpen.smartSharpen",
            "params": {
                "amount": 60,
                "radius": 0.8,
                "reduceNoise": 25,
            },
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LightCraft -> PhotoCraft restoration pipeline.")
    parser.add_argument("input", type=Path, help="Original image path (never modified)")
    parser.add_argument("--lc-script", type=Path, required=True, help="LightCraft JSONL commands file")
    parser.add_argument("--pc-config", type=Path, help="Optional JSON file listing PhotoCraft [{cmd, params}] steps")
    parser.add_argument("--skip-photocraft", action="store_true", help="Skip PhotoCraft stage (export from LightCraft only)")
    parser.add_argument("--library", type=Path, help="Optional persistent LightCraft library folder")
    parser.add_argument("--save-intermediate", type=Path, help="Keep the 16-bit TIFF intermediate at this path")
    parser.add_argument("--save-pcraft", type=Path, help="Also save an editable .pcraft layered document")
    parser.add_argument("--long-edge", type=int, help="Optional resize long edge (use 1600 for fast drafts)")
    parser.add_argument("--bit-depth", type=int, choices=(8, 16), default=16, help="Intermediate TIFF bit depth")
    parser.add_argument("--color-space", type=str, help="Optional export colorSpace (e.g. displayP3, srgb)")
    parser.add_argument("--quality", type=int, default=95, help="Final JPEG/WebP quality (1..100)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Final restored output path")
    args = parser.parse_args()

    src = args.input.resolve()
    dst = args.output.resolve()
    if src == dst:
        raise SystemExit("Refusing to overwrite input image; choose a different --output path.")
    if not src.is_file():
        raise SystemExit(f"Input file not found: {src}")

    lc_cli = find_binary(["lightcraft-cli"])
    if not lc_cli:
        raise SystemExit("lightcraft-cli not found. Run detect_tools.py to verify installation.")

    pc_cli = None
    if not args.skip_photocraft:
        pc_cli = find_binary(["photocraft-cli"])
        if not pc_cli:
            raise SystemExit("photocraft-cli not found (or pass --skip-photocraft).")

    lc_cmds = _load_jsonl(args.lc_script)
    pc_cmds = json.loads(args.pc_config.read_text(encoding="utf-8")) if args.pc_config else _default_pc_cmds()

    dst.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "input": str(src),
        "output": str(dst),
        "lightcraft_cli": lc_cli,
        "photocraft_cli": pc_cli,
        "bit_depth_intermediate": args.bit_depth,
        "long_edge": args.long_edge,
    }

    with tempfile.TemporaryDirectory(prefix="photo_restore_") as td:
        tmp_dir = Path(td)
        if args.skip_photocraft:
            lc_export_path = dst
        elif args.save_intermediate:
            lc_export_path = args.save_intermediate.resolve()
            lc_export_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            lc_export_path = tmp_dir / "intermediate.tif"

        generated_jsonl = tmp_dir / "lc_run.jsonl"
        generated_jsonl.write_text(
            _build_lc_script(lc_cmds, lc_export_path, args.bit_depth, args.long_edge, args.color_space),
            encoding="utf-8",
        )

        lc_argv = [lc_cli, "run", "--import", str(src)]
        if args.library:
            args.library.mkdir(parents=True, exist_ok=True)
            lc_argv.extend(["--library", str(args.library.resolve())])
        lc_argv.extend(["--script", str(generated_jsonl)])

        lc_proc = _run_checked(lc_argv, "lightcraft-cli")
        lc_events = []
        for line in lc_proc.stdout.splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    lc_events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        summary["lightcraft_commands_run"] = len(lc_events)
        for ev in lc_events:
            if ev.get("command") == "spot.findFilmDefects" and ev.get("ok"):
                summary["film_defects_healed"] = ev.get("result", {}).get("added")
            if ev.get("command") == "spot.findDust" and ev.get("ok"):
                summary["dust_spots_healed"] = ev.get("result", {}).get("added")

        if not lc_export_path.is_file() or lc_export_path.stat().st_size == 0:
            raise RuntimeError(f"LightCraft export missing or empty: {lc_export_path}")
        summary["intermediate_bytes"] = lc_export_path.stat().st_size

        if not args.skip_photocraft and pc_cli:
            pc_argv = [pc_cli, "run", str(lc_export_path)]
            for step in pc_cmds:
                pc_argv.extend(["--cmd", step["cmd"], "--params", json.dumps(step.get("params", {}))])
            pc_argv.extend(["--out", str(dst)])
            if dst.suffix.lower() in (".jpg", ".jpeg", ".webp"):
                pc_argv.extend(["--quality", str(args.quality)])
            _run_checked(pc_argv, "photocraft-cli")
            summary["photocraft_steps"] = [s["cmd"] for s in pc_cmds]

            if args.save_pcraft:
                pcraft_path = args.save_pcraft.resolve()
                pcraft_path.parent.mkdir(parents=True, exist_ok=True)
                p_argv = [pc_cli, "run", str(lc_export_path)]
                for step in pc_cmds:
                    p_argv.extend(["--cmd", step["cmd"], "--params", json.dumps(step.get("params", {}))])
                p_argv.extend(["--out", str(pcraft_path)])
                _run_checked(p_argv, "photocraft-cli (pcraft)")
                summary["pcraft_saved"] = str(pcraft_path)

    if not dst.is_file() or dst.stat().st_size == 0:
        raise RuntimeError(f"Final output missing or empty: {dst}")
    summary["output_bytes"] = dst.stat().st_size
    summary["library"] = str(args.library.resolve()) if args.library else None
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
