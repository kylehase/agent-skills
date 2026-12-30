#!/usr/bin/env python3
"""Optional one-time downloader for the MIT-licensed OpenCV Zoo YuNet model (~232 KB).

Run manually when installing this skill on a new machine to enable offline
5-landmark face detection & cheek-skin diagnostics in Privacy Mode.
Never runs automatically during image restoration.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
DEFAULT_DEST = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download OpenCV Zoo YuNet ONNX model for offline use.")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args()

    dest = args.output.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading YuNet ONNX model -> {dest}")
    urllib.request.urlretrieve(YUNET_URL, str(dest))
    print(f"Done ({dest.stat().st_size:,} bytes).")


if __name__ == "__main__":
    main()
