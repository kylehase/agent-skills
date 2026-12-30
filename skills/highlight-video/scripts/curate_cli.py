"""General-purpose local zero-token curation CLI for any image/video folder."""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageDraw

from framing import FaceDetector, estimate_noise_sigma
from media_utils import (
    PHOTO_EXTS,
    VIDEO_EXTS,
    atomic_write_json,
    ffprobe_info,
    get_font,
    is_screenshot,
    load_image_rgb,
    pair_raw_jpg,
    parse_exif_meta,
    parse_ffprobe_datetime,
    parse_tz_offset,
    resolve_timestamp,
    run_cmd,
)


def hamming(h1: str, h2: str) -> int:
    return int(imagehash.hex_to_hash(h1) - imagehash.hex_to_hash(h2))


def score_image(img: Image.Image, detector: FaceDetector, weight_faces: bool = True) -> dict[str, Any]:
    """Score image quality (sharpness, exposure, contrast, color, noise, optional face bonus)."""
    sm = img.copy()
    sm.thumbnail((640, 640), Image.Resampling.BILINEAR)
    rgb = np.asarray(sm.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    lap = cv2.Laplacian(gray, cv2.CV_32F)
    sharp = float(np.var(lap))
    mean_luma = float(np.mean(gray))
    std_luma = float(np.std(gray))
    clip_frac = float(np.mean((gray <= 5) | (gray >= 250)))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    colorfulness = float(np.mean(hsv[:, :, 1])) / 255.0

    exp_score = max(0.0, 1.0 - abs(mean_luma - 128.0) / 128.0)
    sharp_score = min(1.0, math.log1p(max(0.0, sharp)) / 7.0)
    contrast_score = min(1.0, std_luma / 65.0)
    noise_sigma = estimate_noise_sigma(sm)

    boxes = detector.detect_boxes(img)
    face_count = len(boxes)
    face_bonus = 0.0
    if weight_faces and face_count > 0:
        img_area = float(max(1, img.size[0] * img.size[1]))
        max_area = max((b["w"] * b["h"]) / img_area for b in boxes)
        face_bonus = min(22.0, 8.0 * min(face_count, 2) + 35.0 * min(max_area, 0.25))

    total = (
        sharp_score * 38.0
        + exp_score * 22.0
        + contrast_score * 16.0
        + colorfulness * 14.0
        - clip_frac * 25.0
        + face_bonus
    )
    return {
        "score": round(float(total), 2),
        "sharpness": round(sharp, 2),
        "noise_sigma": float(noise_sigma),
        "face_count": int(face_count),
        "faces": boxes,
        "dhash": str(imagehash.dhash(sm)),
    }


def estimate_video_jitter(frames_bgr: list[np.ndarray]) -> float:
    """Cheap frame-to-frame camera jitter estimate via cv2.phaseCorrelate (no vidstab)."""
    if len(frames_bgr) < 2:
        return 0.0
    shifts: list[float] = []
    prev_g = cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
    for fr in frames_bgr[1:]:
        cur_g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if cur_g.shape != prev_g.shape:
            prev_g = cur_g
            continue
        (dx, dy), _ = cv2.phaseCorrelate(prev_g, cur_g)
        shifts.append(float(math.hypot(dx, dy)))
        prev_g = cur_g
    return round(float(np.std(shifts)) if shifts else 0.0, 2)


def assign_group(item: dict[str, Any], mode: str, root: Path, start_date: Optional[str] = None) -> str:
    """Assign a chapter/group key according to the chosen grouping mode."""
    if mode == "subfolder":
        rel = Path(item["path"]).resolve().relative_to(root.resolve())
        return rel.parts[0] if len(rel.parts) > 1 else "root"
    if mode == "milestone" and start_date:
        d0 = datetime.fromisoformat(start_date).date()
        d1 = datetime.fromisoformat(item["dt"]).date()
        if d1 < d0:
            return "pre"
        months = (d1.year - d0.year) * 12 + (d1.month - d0.month) - (1 if d1.day < d0.day else 0)
        return f"m{months:02d}"
    return str(item["dt"])[:7]  # YYYY-MM chronological default


def dedup_and_cluster(
    items: list[dict[str, Any]],
    burst_sec: float = 15.0,
    dup_window_sec: float = 12 * 3600,
    dup_hamming: int = 6,
    event_gap_sec: float = 2.5 * 3600,
) -> list[dict[str, Any]]:
    """Burst + perceptual-hash deduplication + time-gap event clustering. Never drops must=True."""
    if not items:
        return []
    ordered = sorted(items, key=lambda x: x["dt"])
    kept: list[dict[str, Any]] = []
    grp: list[dict[str, Any]] = []

    def flush(group: list[dict[str, Any]]) -> None:
        if not group:
            return
        musts = [x for x in group if x.get("must")]
        if musts:
            kept.extend(musts)
            rest = [x for x in group if not x.get("must")]
        else:
            rest = group
        if rest:
            best = max(rest, key=lambda x: x["score"])
            if not any(hamming(best["dhash"], m["dhash"]) <= 10 for m in musts if best.get("dhash") and m.get("dhash")):
                kept.append(best)

    prev_dt: Optional[datetime] = None
    for it in ordered:
        cur_dt = datetime.fromisoformat(it["dt"])
        if prev_dt is not None and (cur_dt - prev_dt).total_seconds() <= burst_sec:
            grp.append(it)
        else:
            flush(grp)
            grp = [it]
        prev_dt = cur_dt
    flush(grp)

    by_prio = sorted(kept, key=lambda x: (0 if x.get("must") else 1, -x["score"]))
    unique: list[dict[str, Any]] = []
    for it in by_prio:
        if it.get("must"):
            unique.append(it)
            continue
        idt = datetime.fromisoformat(it["dt"])
        is_dup = False
        for u in unique:
            udt = datetime.fromisoformat(u["dt"])
            if abs((idt - udt).total_seconds()) <= dup_window_sec and it.get("dhash") and u.get("dhash"):
                if hamming(it["dhash"], u["dhash"]) <= dup_hamming:
                    is_dup = True
                    break
        if not is_dup:
            unique.append(it)

    unique.sort(key=lambda x: x["dt"])
    ev_id = 0
    prev_ev_dt: Optional[datetime] = None
    for it in unique:
        cur_dt = datetime.fromisoformat(it["dt"])
        if prev_ev_dt is not None and (cur_dt - prev_ev_dt).total_seconds() > event_gap_sec:
            ev_id += 1
        it["event_id"] = ev_id
        prev_ev_dt = cur_dt
    return unique


def select_balanced(items: list[dict[str, Any]], target: int) -> list[dict[str, Any]]:
    """Select up to target items balanced round-robin across groups & events, always keeping must=True."""
    musts = [x for x in items if x.get("must")]
    must_paths = {x["path"] for x in musts}
    pool = [x for x in items if x["path"] not in must_paths and not x.get("is_screenshot")]
    if len(musts) + len(pool) <= target:
        return sorted(musts + pool, key=lambda x: x["dt"])

    rem = max(0, target - len(musts))
    by_grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in pool:
        by_grp[x["group"]].append(x)
    groups = sorted(by_grp.keys())
    weights = {g: math.sqrt(max(1, len({x["event_id"] for x in by_grp[g]}))) for g in groups}
    total_w = sum(weights.values()) or 1.0
    quota = {g: min(len(by_grp[g]), max(1, int(round(rem * weights[g] / total_w)))) for g in groups}

    while sum(quota.values()) > rem:
        cand = max((g for g in groups if quota[g] > 0), key=lambda g: quota[g] / max(0.1, weights[g]))
        quota[cand] -= 1
    while sum(quota.values()) < rem:
        elig = [g for g in groups if quota[g] < len(by_grp[g])]
        if not elig:
            break
        cand = max(elig, key=lambda g: weights[g] / (quota[g] + 1))
        quota[cand] += 1

    selected = list(musts)
    for g in groups:
        q = quota[g]
        by_ev: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for x in by_grp[g]:
            by_ev[x["event_id"]].append(x)
        for ev in by_ev:
            by_ev[ev].sort(key=lambda x: -x["score"])
        ev_order = sorted(by_ev.keys(), key=lambda ev: -by_ev[ev][0]["score"])
        picked_g: list[dict[str, Any]] = []
        r = 0
        while len(picked_g) < q:
            added = False
            for ev in ev_order:
                if len(picked_g) >= q:
                    break
                if r < len(by_ev[ev]):
                    picked_g.append(by_ev[ev][r])
                    added = True
            if not added:
                break
            r += 1
        selected.extend(picked_g)
    return sorted(selected, key=lambda x: x["dt"])


def render_contact_sheets(
    items: list[dict[str, Any]],
    out_dir: Path,
    sheet_prefix: str,
    title_label: str,
    cols: int = 5,
    rows: int = 5,
) -> list[Path]:
    """Render compact numbered 5x5 contact sheets for Standard Mode visual scanning or archiving."""
    out_dir.mkdir(parents=True, exist_ok=True)
    per = cols * rows
    cw, ch = 320, 220
    pad, hdr = 14, 54
    font_b = get_font(16, bold=True)
    font_s = get_font(13, bold=False)
    font_h = get_font(22, bold=True)
    written: list[Path] = []

    for si in range(0, len(items), per):
        chunk = items[si : si + per]
        W = pad + cols * (cw + pad)
        H = hdr + pad + rows * (ch + pad)
        sheet = Image.new("RGB", (W, H), (24, 26, 30))
        d = ImageDraw.Draw(sheet)
        page_num = si // per + 1
        total_pages = (len(items) + per - 1) // per
        d.text((pad, 14), f"{title_label}  ({page_num}/{total_pages})", font=font_h, fill=(242, 244, 248))

        for idx, it in enumerate(chunk):
            r, c = divmod(idx, cols)
            x0 = pad + c * (cw + pad)
            y0 = hdr + pad + r * (ch + pad)
            d.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=8, fill=(38, 41, 48))
            tp = Path(it.get("thumb", ""))
            if tp.exists():
                with Image.open(tp) as im:
                    th = im.convert("RGB")
                    th.thumbnail((cw - 8, ch - 38), Image.Resampling.BILINEAR)
                    sheet.paste(th, (x0 + (cw - th.width) // 2, y0 + 6 + (ch - 44 - th.height) // 2))
            badge_col = (210, 155, 25) if it.get("must") else (48, 120, 215)
            d.rounded_rectangle([x0 + 6, y0 + 6, x0 + 78, y0 + 28], radius=5, fill=badge_col)
            d.text((x0 + 42, y0 + 17), it["cid"], font=font_b, fill=(255, 255, 255), anchor="mm")
            if it.get("shaky"):
                d.rounded_rectangle([x0 + cw - 72, y0 + 6, x0 + cw - 6, y0 + 28], radius=5, fill=(210, 110, 28))
                d.text((x0 + cw - 39, y0 + 17), "SHAKY", font=font_s, fill=(255, 255, 255), anchor="mm")
            meta = f"{it['group']} · {it.get('score', 0):.0f}"
            if it.get("type") == "video":
                meta += f" · {it.get('duration', 0):.0f}s"
            d.text((x0 + 10, y0 + ch - 18), meta, font=font_s, fill=(215, 220, 228), anchor="lm")

        out_path = out_dir / f"{sheet_prefix}_{page_num:02d}.jpg"
        sheet.save(out_path, "JPEG", quality=86)
        written.append(out_path)
    return written


def _save_thumb(img: Image.Image, out_path: Path, max_side: int = 420) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    th = img.copy()
    th.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    th.save(out_path, "JPEG", quality=82)


def _process_photo(
    p: Path,
    thumbs_dir: Path,
    detector: FaceDetector,
    local_tz: timezone,
    must_prefixes: list[str],
    group_mode: str,
    root: Path,
    start_date: Optional[str],
) -> dict[str, Any]:
    with load_image_rgb(p) as img:
        exif = parse_exif_meta(img, local_tz)
        dt, dt_src = resolve_timestamp(p.name, exif["dt"], None, p.stat().st_mtime, local_tz)
        sc = score_image(img, detector)
        w, h = img.size
        shot = is_screenshot(p.name, w, h, bool(exif["camera_make"] or exif["camera_model"]))
        thumb = thumbs_dir / f"img_{abs(hash(str(p))) % 10**10:010d}_{p.stem[:20]}.jpg"
        _save_thumb(img, thumb)
    item = {
        "type": "image",
        "path": str(p),
        "name": p.name,
        "ext": p.suffix.lower(),
        "width": w,
        "height": h,
        "orientation": "portrait" if h > w else "landscape",
        "dt": dt.isoformat(),
        "dt_source": dt_src,
        "iso": exif["iso"],
        "gps": exif["gps"],
        "is_screenshot": shot,
        "must": any(p.name.startswith(pref) for pref in must_prefixes),
        "thumb": str(thumb),
        **sc,
    }
    item["group"] = assign_group(item, group_mode, root, start_date)
    return item


def _process_video(
    p: Path,
    thumbs_dir: Path,
    detector: FaceDetector,
    local_tz: timezone,
    must_prefixes: list[str],
    group_mode: str,
    root: Path,
    start_date: Optional[str],
) -> dict[str, Any]:
    info = ffprobe_info(p)
    fmt = info.get("format") or {}
    dur = float(fmt.get("duration") or 0.0)
    streams = info.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    w = int(v_stream.get("width") or 0)
    h = int(v_stream.get("height") or 0)
    probe_dt = parse_ffprobe_datetime(info, local_tz)
    dt, dt_src = resolve_timestamp(p.name, None, probe_dt, p.stat().st_mtime, local_tz)

    mid = max(0.0, dur * 0.5)
    thumb = thumbs_dir / f"vid_{abs(hash(str(p))) % 10**10:010d}_{p.stem[:20]}.jpg"
    thumb.parent.mkdir(parents=True, exist_ok=True)
    r = run_cmd(["ffmpeg", "-y", "-v", "error", "-ss", f"{mid:.2f}", "-i", str(p), "-frames:v", "1", "-q:v", "3", str(thumb)], timeout=30)
    score_val = 40.0 + (8.0 if has_audio else 0.0) + min(12.0, dur * 0.6)
    face_count = 0
    noise_sigma = 0.0
    if r.returncode == 0 and thumb.exists():
        with Image.open(thumb) as im:
            sc = score_image(im.convert("RGB"), detector)
            score_val = sc["score"] * 0.75 + (8.0 if has_audio else 0.0) + min(10.0, dur * 0.4)
            face_count = sc["face_count"]
            noise_sigma = sc["noise_sigma"]

    item = {
        "type": "video",
        "path": str(p),
        "name": p.name,
        "ext": p.suffix.lower(),
        "width": w,
        "height": h,
        "orientation": "portrait" if h > w else "landscape",
        "duration": round(dur, 2),
        "has_audio": has_audio,
        "dt": dt.isoformat(),
        "dt_source": dt_src,
        "score": round(float(score_val), 2),
        "face_count": face_count,
        "noise_sigma": noise_sigma,
        "shaky": False,
        "dhash": "",
        "is_screenshot": False,
        "must": any(p.name.startswith(pref) for pref in must_prefixes),
        "thumb": str(thumb),
    }
    item["group"] = assign_group(item, group_mode, root, start_date)
    return item


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Local zero-token media curation CLI")
    ap.add_argument("--input", required=True, help="Folder of images and videos")
    ap.add_argument("--out", required=True, help="Output curation directory")
    ap.add_argument("--tz", default="+00:00", help="Local timezone offset, e.g. +09:00 or -10:00")
    ap.add_argument("--group", choices=["chronological", "subfolder", "milestone"], default="chronological")
    ap.add_argument("--start-date", default=None, help="ISO YYYY-MM-DD for milestone grouping")
    ap.add_argument("--target-images", type=int, default=120)
    ap.add_argument("--target-videos", type=int, default=30)
    ap.add_argument("--must", action="append", default=[], help="Filename prefix to force-include")
    ap.add_argument("--model", default=None, help="Path to YuNet ONNX face detector model")
    ap.add_argument("--max-workers", type=int, default=4)
    args = ap.parse_args(argv)

    root = Path(args.input).resolve()
    out_dir = Path(args.out).resolve()
    thumbs_dir = out_dir / "thumbs"
    sheets_dir = out_dir / "sheets"
    local_tz = parse_tz_offset(args.tz)
    detector = FaceDetector(args.model)

    all_files = [p for p in root.rglob("*") if p.is_file()]
    primary_imgs, skipped_raws, standalone_raws = pair_raw_jpg(all_files)
    vid_files = [p for p in all_files if p.suffix.lower() in VIDEO_EXTS]

    images: list[dict[str, Any]] = []
    videos: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    max_w = max(1, min(8, args.max_workers))

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as ex:
        img_futs = {ex.submit(_process_photo, p, thumbs_dir, detector, local_tz, args.must, args.group, root, args.start_date): p for p in primary_imgs + standalone_raws}
        for f in concurrent.futures.as_completed(img_futs):
            try:
                images.append(f.result())
            except Exception as exc:
                errors.append({"path": str(img_futs[f]), "error": str(exc)})

        vid_futs = {ex.submit(_process_video, p, thumbs_dir, detector, local_tz, args.must, args.group, root, args.start_date): p for p in vid_files}
        for f in concurrent.futures.as_completed(vid_futs):
            try:
                videos.append(f.result())
            except Exception as exc:
                errors.append({"path": str(vid_futs[f]), "error": str(exc)})

    unique_imgs = dedup_and_cluster(images)
    sel_imgs = select_balanced(unique_imgs, args.target_images)
    sel_vids = select_balanced(videos, args.target_videos)

    for i, it in enumerate(unique_imgs, 1):
        it["cid"] = f"P{i:03d}"
    for i, it in enumerate(videos, 1):
        it["cid"] = f"V{i:03d}"

    manifest = {
        "created_at": datetime.now(local_tz).isoformat(),
        "input_dir": str(root),
        "skipped_paired_raws": len(skipped_raws),
        "standalone_raws": len(standalone_raws),
        "group_histogram": dict(sorted(Counter(x["group"] for x in unique_imgs + videos).items())),
        "images": unique_imgs,
        "videos": videos,
        "errors": errors,
    }
    candidates = {
        "images": sel_imgs,
        "videos": sel_vids,
        "selected_ids": [x["cid"] for x in sel_imgs + sel_vids],
    }
    atomic_write_json(out_dir / "manifest.json", manifest)
    atomic_write_json(out_dir / "candidates.json", candidates)
    render_contact_sheets(sel_imgs, sheets_dir, "images_sheet", "Selected Images")
    render_contact_sheets(sel_vids, sheets_dir, "videos_sheet", "Selected Videos")
    print(f"Curated {len(unique_imgs)} unique images + {len(videos)} videos in {time.time() - t0:.1f}s (errors={len(errors)}, skipped_raws={len(skipped_raws)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
