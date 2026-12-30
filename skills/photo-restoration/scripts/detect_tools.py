#!/usr/bin/env python3
"""Cross-platform discovery for LightCraft and PhotoCraft CLI/GUI binaries.

Outputs JSON with resolved paths and availability so SKILL workflows stay
100% portable across Windows, macOS, and Linux (no hardcoded usernames).
"""

from __future__ import annotations

import json
import os
import platform
import shutil
# Invoked only with fixed argv lists and known local binaries (shell=False).
import subprocess  # nosec B404
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent


def _windows_candidates(names: list[str], home: Path) -> list[Path]:
    roots = [
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")),
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")),
        Path(os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local"))) / "Programs",
    ]
    subfolders = ("LightCraft", "PhotoCraft", r"ArtCraft\LightCraft", r"ArtCraft\PhotoCraft")
    return [root / sub / f"{name}.exe" for root in roots for sub in subfolders for name in names]


def _macos_candidates(names: list[str], home: Path) -> list[Path]:
    dirs = [
        app_dir / app_name / "Contents" / "MacOS"
        for app_dir in (Path("/Applications"), home / "Applications")
        for app_name in ("LightCraft.app", "PhotoCraft.app")
    ]
    dirs.extend((Path("/opt/homebrew/bin"), Path("/usr/local/bin")))
    return [d / name for d in dirs for name in names]


def _unix_candidates(names: list[str], home: Path) -> list[Path]:
    prefixes = (
        home / ".local" / "bin",
        Path("/usr/local/bin"),
        Path("/usr/bin"),
        Path("/opt/lightcraft/bin"),
        Path("/opt/photocraft/bin"),
        Path("/opt/artcraft/bin"),
    )
    return [prefix / name for prefix in prefixes for name in names]


def _candidate_paths(names: list[str]) -> list[Path]:
    system = platform.system()
    home = Path.home()
    if system == "Windows":
        return _windows_candidates(names, home)
    if system == "Darwin":
        return _macos_candidates(names, home)
    return _unix_candidates(names, home)


def find_binary(names: list[str]) -> str | None:
    for name in names:
        hit = shutil.which(name)
        if hit:
            return hit
    for cand in _candidate_paths(names):
        if cand.is_file():
            return str(cand)
    return None


def find_yunet_model() -> str | None:
    env_path = os.environ.get("YUNET_MODEL")
    if env_path and Path(env_path).is_file():
        return str(Path(env_path).resolve())
    local = SKILL_DIR / "models" / "face_detection_yunet_2023mar.onnx"
    if local.is_file():
        return str(local)
    return None


def probe_version(path: str | None) -> str | None:
    if not path:
        return None
    try:
        # Fixed argv list, shell=False, resolved local binary.
        proc = subprocess.run(  # nosec B603
            [path, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        out = (proc.stdout or proc.stderr or "").strip().splitlines()
        return out[0] if out else None
    except Exception:
        return None


def main() -> None:
    lc_cli = find_binary(["lightcraft-cli"])
    lc_gui = find_binary(["lightcraft"])
    pc_cli = find_binary(["photocraft-cli"])
    pc_gui = find_binary(["photocraft"])

    python_deps: dict[str, object] = {}
    for mod in ("PIL", "numpy", "cv2", "scipy"):
        try:
            m = __import__(mod)
            python_deps[mod] = getattr(m, "__version__", True)
        except ImportError:
            python_deps[mod] = False

    cv_features: dict[str, object] = {
        "yunet_api": False,
        "haar_api": False,
        "yunet_model": find_yunet_model(),
    }
    if python_deps.get("cv2"):
        import cv2

        cv_features["yunet_api"] = hasattr(cv2, "FaceDetectorYN")
        cv_features["haar_api"] = hasattr(cv2, "CascadeClassifier")

    report = {
        "platform": platform.system(),
        "lightcraft": {"cli": lc_cli, "gui": lc_gui, "version": probe_version(lc_cli)},
        "photocraft": {"cli": pc_cli, "gui": pc_gui, "version": probe_version(pc_cli)},
        "python_deps": python_deps,
        "offline_cv": cv_features,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
