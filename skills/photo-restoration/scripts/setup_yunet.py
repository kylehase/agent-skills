#!/usr/bin/env python3
"""Optional one-time downloader for the MIT-licensed OpenCV Zoo YuNet model (~232 KB).

Run manually when installing this skill on a new machine to enable offline
5-landmark face detection & cheek-skin diagnostics in Privacy Mode.
Never runs automatically during image restoration.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
DEFAULT_DEST = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"
DOWNLOAD_TIMEOUT_S = 30


def download_verified(url: str, dest: Path, expected_sha256: str = YUNET_SHA256) -> int:
    """Download an HTTPS file with timeout, SHA-256 verification, and atomic rename."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"Refusing non-HTTPS URL scheme: {parsed.scheme!r}")

    dest = dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Scheme explicitly asserted to be https above.
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as resp:  # nosec B310
        data = resp.read()

    actual = hashlib.sha256(data).hexdigest()
    if expected_sha256 and actual.lower() != expected_sha256.lower():
        raise ValueError(f"SHA-256 mismatch: expected {expected_sha256}, got {actual}")

    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return len(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download OpenCV Zoo YuNet ONNX model for offline use.")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args()

    print(f"Downloading YuNet ONNX model -> {args.output.resolve()}")
    nbytes = download_verified(YUNET_URL, args.output, expected_sha256=YUNET_SHA256)
    print(f"Verified SHA-256 and saved ({nbytes:,} bytes).")


if __name__ == "__main__":
    main()
