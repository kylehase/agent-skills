#!/usr/bin/env python3
"""Create a side-by-side before/after comparison image and optional 100% zoom crop.

NOTE:
- In Standard Mode, the agent may inspect the generated PNG/JPG with read_file.
- In Privacy Mode, generate this ONLY for the local user to inspect—the agent
  MUST NOT view or upload it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

LOSSY_EXTS = {".jpg", ".jpeg", ".webp"}


def _fit_height(img: Image.Image, target_h: int) -> Image.Image:
    w, h = img.size
    if h == target_h:
        return img
    new_w = max(1, round(w * (target_h / h)))
    return img.resize((new_w, target_h), Image.Resampling.LANCZOS)


def _crop_norm(img: Image.Image, rect: list[float]) -> Image.Image:
    w, h = img.size
    x0, y0, x1, y1 = rect
    box = (
        max(0, min(w - 1, round(x0 * w))),
        max(0, min(h - 1, round(y0 * h))),
        max(1, min(w, round(x1 * w))),
        max(1, min(h, round(y1 * h))),
    )
    return img.crop(box)


def _save_image(img: Image.Image, path: Path, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in LOSSY_EXTS:
        img.save(path, quality=quality)
    else:
        img.save(path)


def _compose_pair(
    left: Image.Image,
    right: Image.Image,
    left_label: str,
    right_label: str,
    target_h: int,
    gap: int = 12,
    bar_h: int = 34,
) -> Image.Image:
    l_img = _fit_height(left, target_h)
    r_img = _fit_height(right, target_h)
    canvas = Image.new("RGB", (l_img.width + gap + r_img.width, target_h + bar_h), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), left_label, fill=(230, 230, 230))
    draw.text((l_img.width + gap + 12, 10), right_label, fill=(180, 240, 180))
    canvas.paste(l_img, (0, bar_h))
    canvas.paste(r_img, (l_img.width + gap, bar_h))
    return canvas


def build_side_by_side(
    before_path: Path,
    after_path: Path,
    out_path: Path,
    max_height: int = 1200,
    crop_rect: list[float] | None = None,
    zoom_out: Path | None = None,
    zoom_rect: list[float] | None = None,
    quality: int = 92,
) -> dict[str, Any]:
    before = ImageOps.exif_transpose(Image.open(before_path)).convert("RGB")
    after = ImageOps.exif_transpose(Image.open(after_path)).convert("RGB")
    before_cmp = _crop_norm(before, crop_rect) if crop_rect else before

    target_h = min(max_height, max(before_cmp.height, after.height))
    canvas = _compose_pair(before_cmp, after, "BEFORE", "AFTER", target_h)
    _save_image(canvas, out_path, quality)

    result: dict[str, Any] = {
        "comparison": str(out_path),
        "comparison_size": list(canvas.size),
    }

    if zoom_out and zoom_rect:
        z_before = _crop_norm(before_cmp, zoom_rect)
        z_after = _crop_norm(after, zoom_rect)
        zh = max(z_before.height, z_after.height)
        z_canvas = _compose_pair(z_before, z_after, "BEFORE (100% CROP)", "AFTER (100% CROP)", zh)
        _save_image(z_canvas, zoom_out, quality)
        result["zoom_comparison"] = str(zoom_out)
        result["zoom_size"] = list(z_canvas.size)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Build before/after comparison image(s).")
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--max-height", type=int, default=1200)
    parser.add_argument("--crop-rect", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--zoom-out", type=Path)
    parser.add_argument("--zoom-rect", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--quality", type=int, default=92)
    args = parser.parse_args()

    res = build_side_by_side(
        before_path=args.before,
        after_path=args.after,
        out_path=args.output,
        max_height=args.max_height,
        crop_rect=args.crop_rect,
        zoom_out=args.zoom_out,
        zoom_rect=args.zoom_rect,
        quality=args.quality,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
