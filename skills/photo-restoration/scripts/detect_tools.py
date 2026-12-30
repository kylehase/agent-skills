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
import subprocess
from pathlib import Path
from typing import Optional

SKILL_DIR = Path(__file__).resolve().parent.parent


def _candidate_paths(names: list[str]) -> list[Path]:
    system = platform.system()
    home = Path.home()
    candidates: list[Path] = []

    if system == "Windows":
        roots = [
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")),
            Path(os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local"))) / "Programs",
        ]
        subfolders = [
            "LightCraft",
            "PhotoCraft",
            r"ArtCraft\LightCraft",
            r"ArtCraft\PhotoCraft",
        ]
        for root in roots:
            for sub in subfolders:
                for name in names:
                    candidates.append(root / sub / f"{name}.exe")
    elif system == "Darwin":
        app_dirs = [Path("/Applications"), home / "Applications"]
        for app_dir in app_dirs:
            for app_name in ("LightCraft.app", "PhotoCraft.app"):
                macos_dir = app_dir / app_name / "Contents" / "MacOS"
                for name in names:
                    candidates.append(macos_dir / name)
        for prefix in (Path("/opt/homebrew/bin"), Path("/usr/local/bin")):
            for name in names:
                candidates.append(prefix / name)
    else:  # Linux / Unix
        for prefix in (
            home / ".local" / "bin",
            Path("/usr/local/bin"),
            Path("/usr/bin"),
            Path("/opt/lightcraft/bin"),
            Path("/opt/photocraft/bin"),
            Path("/opt/artcraft/bin"),
        ):
            for name in names:
                candidates.append(prefix / name)

    return candidates


def find_binary(names: list[str]) -> Optional[str]:
    for name in names:
        hit = shutil.which(name)
        if hit:
            return hit
    for cand in _candidate_paths(names):
        if cand.is_file():
            return str(cand)
    return None


def find_yunet_model() -> Optional[str]:
    env_path = os.environ.get("YUNET_MODEL")
    if env_path and Path(env_path).is_file():
        return str(Path(env_path).resolve())
    local = SKILL_DIR / "models" / "face_detection_yunet_2023mar.onnx"
    if local.is_file():
        return str(local)
    return None


def probe_version(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    try:
        proc = subprocess.run(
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

    cv_features = {"yunet_api": False, "haar_api": False, "yunet_model": find_yunet_model()}
    if python_deps.get("cv2"):
        import cv2

        cv_features["yunet_api"] = hasattr(cv2, "FaceDetectorYN")
        cv_features["haar_api"] = hasattr(cv2, "CascadeClassifier")

    report = {
        "platform": platform.system(),
        "lightcraft": {
            "cli": lc_cli,
            "gui": lc_gui,
            "version": probe_version(lc_cli),
        },
        "photocraft": {
            "cli": pc_cli,
            "gui": pc_gui,
            "version": probe_version(pc_cli),
        },
        "python_deps": python_deps,
        "offline_cv": cv_features,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
