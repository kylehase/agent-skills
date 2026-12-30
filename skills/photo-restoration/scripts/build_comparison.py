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
from typing import Optional

from PIL import Image, ImageDraw, ImageOps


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


def build_side_by_side(
    before_path: Path,
    after_path: Path,
    out_path: Path,
    max_height: int = 1200,
    crop_rect: Optional[list[float]] = None,
    zoom_out: Optional[Path] = None,
    zoom_rect: Optional[list[float]] = None,
    quality: int = 92,
) -> dict:
    before = ImageOps.exif_transpose(Image.open(before_path)).convert("RGB")
    after = ImageOps.exif_transpose(Image.open(after_path)).convert("RGB")

    # Match full-frame crop before resizing for fair comparison if crop_rect provided
    before_cmp = _crop_norm(before, crop_rect) if crop_rect else before

    target_h = min(max_height, max(before_cmp.height, after.height))
    b_rs = _fit_height(before_cmp, target_h)
    a_rs = _fit_height(after, target_h)

    gap = 12
    bar_h = 34
    canvas = Image.new("RGB", (b_rs.width + gap + a_rs.width, target_h + bar_h), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), "BEFORE", fill=(230, 230, 230))
    draw.text((b_rs.width + gap + 12, 10), "AFTER", fill=(180, 240, 180))
    canvas.paste(b_rs, (0, bar_h))
    canvas.paste(a_rs, (b_rs.width + gap, bar_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = {"quality": quality} if out_path.suffix.lower() in {".jpg", ".jpeg", ".webp"} else {}
    canvas.save(out_path, **save_kwargs)

    result = {
        "comparison": str(out_path),
        "comparison_size": list(canvas.size),
    }

    if zoom_out and zoom_rect:
        z_before = _crop_norm(before_cmp, zoom_rect)
        z_after = _crop_norm(after, zoom_rect)
        zh = max(z_before.height, z_after.height)
        z_b = _fit_height(z_before, zh)
        z_a = _fit_height(z_after, zh)
        z_canvas = Image.new("RGB", (z_b.width + gap + z_a.width, zh + bar_h), (24, 24, 24))
        z_draw = ImageDraw.Draw(z_canvas)
        z_draw.text((12, 10), "BEFORE (100% CROP)", fill=(230, 230, 230))
        z_draw.text((z_b.width + gap + 12, 10), "AFTER (100% CROP)", fill=(180, 240, 180))
        z_canvas.paste(z_b, (0, bar_h))
        z_canvas.paste(z_a, (z_b.width + gap, bar_h))
        zoom_out.parent.mkdir(parents=True, exist_ok=True)
        z_kwargs = {"quality": quality} if zoom_out.suffix.lower() in {".jpg", ".jpeg", ".webp"} else {}
        z_canvas.save(zoom_out, **z_kwargs)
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
