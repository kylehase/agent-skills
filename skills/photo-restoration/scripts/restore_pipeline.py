#!/usr/bin/env python3
"""Cross-platform LightCraft (16-bit TIFF) -> PhotoCraft finishing pipeline.

Benefits over ad-hoc shell commands:
- Auto-discovers binaries across Windows/macOS/Linux (portable, no hardcoded paths).
- Avoids Windows PowerShell 5.1 JSON quote-stripping bugs by passing exact argv JSON
  and writing LightCraft commands to a JSONL script.
- Uses a 16-bit lossless TIFF handoff between LightCraft and PhotoCraft to prevent
  8-bit banding when stretching collapsed vintage color channels.
- Saves `.pcraft` once and converts `.pcraft -> output` to avoid running heavy
  PhotoCraft filters twice.
- Refuses to overwrite the original input file.
"""

from __future__ import annotations

import argparse
import contextlib
import json
# Invoked only with argv lists and resolved local CLI binaries (shell=False).
import subprocess  # nosec B404
import sys
import tempfile
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from detect_tools import find_binary  # noqa: E402

LOSSY_EXTS = {".jpg", ".jpeg", ".webp"}
DEFAULT_TIMEOUT_S = 300


def _run_checked(cmd: list[str], label: str, timeout: int = DEFAULT_TIMEOUT_S) -> subprocess.CompletedProcess[str]:
    # Fixed argv list, shell=False, resolved local CLI binary.
    proc = subprocess.run(  # nosec B603
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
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
    lines = [
        json.dumps(entry)
        for entry in lc_commands
        if entry.get("command") != "app.export"
    ]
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
    cmds: list[dict[str, Any]] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        item = json.loads(line)
        if not isinstance(item, dict) or "command" not in item:
            raise ValueError(f"{path}:{lineno}: each JSONL entry must be an object with a 'command' key")
        cmds.append(item)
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


def _extract_lc_stats(stdout: str, summary: dict[str, Any]) -> None:
    events = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            with contextlib.suppress(json.JSONDecodeError):
                events.append(json.loads(line))
    summary["lightcraft_commands_run"] = len(events)
    for ev in events:
        if ev.get("command") == "spot.findFilmDefects" and ev.get("ok"):
            summary["film_defects_healed"] = ev.get("result", {}).get("added")
        elif ev.get("command") == "spot.findDust" and ev.get("ok"):
            summary["dust_spots_healed"] = ev.get("result", {}).get("added")


def _run_photocraft(
    pc_cli: str,
    intermediate: Path,
    dst: Path,
    pc_cmds: list[dict[str, Any]],
    quality: int,
    save_pcraft: Path | None,
    summary: dict[str, Any],
) -> None:
    pc_argv = [pc_cli, "run", str(intermediate)]
    for step in pc_cmds:
        pc_argv.extend(["--cmd", step["cmd"], "--params", json.dumps(step.get("params", {}))])

    if save_pcraft:
        pcraft_path = save_pcraft.resolve()
        pcraft_path.parent.mkdir(parents=True, exist_ok=True)
        pc_argv.extend(["--out", str(pcraft_path)])
        _run_checked(pc_argv, "photocraft-cli (run -> pcraft)")
        summary["pcraft_saved"] = str(pcraft_path)

        # Convert the already-filtered .pcraft once instead of re-running heavy filters
        conv_argv = [pc_cli, "convert", str(pcraft_path), str(dst)]
        if dst.suffix.lower() in LOSSY_EXTS:
            conv_argv.extend(["--quality", str(quality)])
        _run_checked(conv_argv, "photocraft-cli (convert pcraft -> output)")
    else:
        pc_argv.extend(["--out", str(dst)])
        if dst.suffix.lower() in LOSSY_EXTS:
            pc_argv.extend(["--quality", str(quality)])
        _run_checked(pc_argv, "photocraft-cli")

    summary["photocraft_steps"] = [s["cmd"] for s in pc_cmds]


def _resolve_binaries(skip_photocraft: bool) -> tuple[str, str | None]:
    lc_cli = find_binary(["lightcraft-cli"])
    if not lc_cli:
        raise RuntimeError("lightcraft-cli not found. Run detect_tools.py to verify installation.")
    if skip_photocraft:
        return lc_cli, None
    pc_cli = find_binary(["photocraft-cli"])
    if not pc_cli:
        raise RuntimeError("photocraft-cli not found (or pass --skip-photocraft).")
    return lc_cli, pc_cli


def _resolve_intermediate_path(
    skip_photocraft: bool,
    save_intermediate: Path | None,
    dst: Path,
    tmp_dir: Path,
) -> Path:
    if skip_photocraft:
        return dst
    if save_intermediate:
        out = save_intermediate.resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        return out
    return tmp_dir / "intermediate.tif"


def run_pipeline(
    src: Path,
    dst: Path,
    lc_script: Path,
    *,
    pc_config: Path | None = None,
    skip_photocraft: bool = False,
    library: Path | None = None,
    save_intermediate: Path | None = None,
    save_pcraft: Path | None = None,
    long_edge: int | None = None,
    bit_depth: int = 16,
    color_space: str | None = None,
    quality: int = 95,
) -> dict[str, Any]:
    """Execute the LightCraft -> (optional) PhotoCraft restoration pipeline."""
    src_r, dst_r = src.resolve(), dst.resolve()
    if src_r == dst_r:
        raise ValueError("Refusing to overwrite input image; choose a different output path.")
    if not src_r.is_file():
        raise FileNotFoundError(f"Input file not found: {src_r}")
    if not (1 <= quality <= 100):
        raise ValueError(f"Quality must be between 1 and 100, got {quality}")

    lc_cli, pc_cli = _resolve_binaries(skip_photocraft)
    lc_cmds = _load_jsonl(lc_script)
    pc_cmds = json.loads(pc_config.read_text(encoding="utf-8")) if pc_config else _default_pc_cmds()

    dst_r.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "input": str(src_r),
        "output": str(dst_r),
        "lightcraft_cli": lc_cli,
        "photocraft_cli": pc_cli,
        "bit_depth_intermediate": bit_depth,
        "long_edge": long_edge,
    }

    with tempfile.TemporaryDirectory(prefix="photo_restore_") as td:
        tmp_dir = Path(td)
        lc_export_path = _resolve_intermediate_path(skip_photocraft, save_intermediate, dst_r, tmp_dir)
        generated_jsonl = tmp_dir / "lc_run.jsonl"
        generated_jsonl.write_text(
            _build_lc_script(lc_cmds, lc_export_path, bit_depth, long_edge, color_space),
            encoding="utf-8",
        )

        lc_argv = [lc_cli, "run", "--import", str(src_r)]
        if library:
            library.mkdir(parents=True, exist_ok=True)
            lc_argv.extend(["--library", str(library.resolve())])
        lc_argv.extend(["--script", str(generated_jsonl)])

        lc_proc = _run_checked(lc_argv, "lightcraft-cli")
        _extract_lc_stats(lc_proc.stdout, summary)

        if not lc_export_path.is_file() or lc_export_path.stat().st_size == 0:
            raise RuntimeError(f"LightCraft export missing or empty: {lc_export_path}")
        summary["intermediate_bytes"] = lc_export_path.stat().st_size

        if pc_cli:
            _run_photocraft(pc_cli, lc_export_path, dst_r, pc_cmds, quality, save_pcraft, summary)

    if not dst_r.is_file() or dst_r.stat().st_size == 0:
        raise RuntimeError(f"Final output missing or empty: {dst_r}")
    summary["output_bytes"] = dst_r.stat().st_size
    summary["library"] = str(library.resolve()) if library else None
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LightCraft -> PhotoCraft restoration pipeline.")
    parser.add_argument("input", type=Path, help="Original image path (never modified)")
    parser.add_argument("--lc-script", type=Path, required=True, help="LightCraft JSONL commands file")
    parser.add_argument("--pc-config", type=Path, help="Optional JSON file listing PhotoCraft [{cmd, params}] steps")
    parser.add_argument("--skip-photocraft", action="store_true", help="Skip PhotoCraft stage")
    parser.add_argument("--library", type=Path, help="Optional persistent LightCraft library folder")
    parser.add_argument("--save-intermediate", type=Path, help="Keep the 16-bit TIFF intermediate at this path")
    parser.add_argument("--save-pcraft", type=Path, help="Also save an editable .pcraft layered document")
    parser.add_argument("--long-edge", type=int, help="Optional resize long edge (use 1600 for fast drafts)")
    parser.add_argument("--bit-depth", type=int, choices=(8, 16), default=16, help="Intermediate TIFF bit depth")
    parser.add_argument("--color-space", type=str, help="Optional export colorSpace (e.g. displayP3, srgb)")
    parser.add_argument("--quality", type=int, default=95, help="Final JPEG/WebP quality (1..100)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Final restored output path")
    args = parser.parse_args()

    try:
        summary = run_pipeline(
            args.input,
            args.output,
            args.lc_script,
            pc_config=args.pc_config,
            skip_photocraft=args.skip_photocraft,
            library=args.library,
            save_intermediate=args.save_intermediate,
            save_pcraft=args.save_pcraft,
            long_edge=args.long_edge,
            bit_depth=args.bit_depth,
            color_space=args.color_space,
            quality=args.quality,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
