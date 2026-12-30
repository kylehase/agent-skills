#!/usr/bin/env python3
"""Local-only quantitative image analyzer for vintage photo restoration.

Runs 100% offline using Pillow, NumPy, and (optionally) OpenCV (`cv2`).
Emits ONLY numeric JSON telemetry—safe in Privacy Mode: never uploads,
embeds, or saves preview images.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:
    cv2 = None

SKILL_DIR = Path(__file__).resolve().parent.parent
PERCENTILES = [0.2, 0.5, 1, 2, 5, 25, 50, 75, 95, 98, 99, 99.5, 99.8]


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _round_list(values: list[float] | np.ndarray, digits: int = 2) -> list[float]:
    return [round(float(v), digits) for v in values]


def _luma_of(rgb: list[float] | np.ndarray) -> float:
    return float(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])


def _resolve_yunet_model(explicit: Path | None) -> Path | None:
    if explicit and explicit.is_file():
        return explicit.resolve()
    env_p = os.environ.get("YUNET_MODEL")
    if env_p and Path(env_p).is_file():
        return Path(env_p).resolve()
    default_p = SKILL_DIR / "models" / "face_detection_yunet_2023mar.onnx"
    return default_p if default_p.is_file() else None


def _diagnose_skin_rgb(rgb: list[float]) -> list[str]:
    r, g, b = rgb
    lum = _luma_of(rgb)
    checks = (
        (r >= 248 or g >= 248, "highlight_clipped"),
        (lum < 90, "underexposed"),
        (b >= g - 2.0, "magenta_lavender_cast"),
        (g > r + 2.0, "greenish_cast"),
        ((r - b) > 85.0 and (g - b) > 45.0, "yellow_amber_cast"),
    )
    flags = [label for cond, label in checks if cond]
    if flags:
        return flags
    return ["healthy_warm"] if r > g > b else ["check_balance"]


def _sample_patch_rgb(arr: np.ndarray, x_norm: float, y_norm: float, r_px: int) -> list[float]:
    h, w, _ = arr.shape
    cx, cy = int(round(x_norm * w)), int(round(y_norm * h))
    patch = arr[max(0, cy - r_px) : min(h, cy + r_px), max(0, cx - r_px) : min(w, cx + r_px)]
    if patch.size == 0:
        return [0.0, 0.0, 0.0]
    return _round_list(patch.mean(axis=(0, 1)), 1)


def _resize_to_bgr_u8(arr: np.ndarray, max_edge: float = 1280.0) -> tuple[np.ndarray, int, int]:
    """Resize float32 RGB array FIRST before uint8 conversion & BGR swap (saves memory on big scans)."""
    h, w, _ = arr.shape
    scale = min(1.0, max_edge / max(h, w))
    det_w, det_h = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    if scale < 1.0:
        small_rgb = np.asarray(
            Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize(
                (det_w, det_h), Image.Resampling.BILINEAR
            ),
            dtype=np.uint8,
        )
    else:
        small_rgb = np.clip(arr, 0, 255).astype(np.uint8)
    # Channel reversal (RGB -> BGR) avoids an extra OpenCV copy
    return np.ascontiguousarray(small_rgb[:, :, ::-1]), det_w, det_h


def _run_yunet(cv_mod: Any, bgr: np.ndarray, model_path: Path, det_w: int, det_h: int, thresh: float) -> list[dict[str, Any]]:
    detector = cv_mod.FaceDetectorYN.create(str(model_path), "", (det_w, det_h), thresh, 0.3, 50)
    _, detections = detector.detect(bgr)
    if detections is None:
        return []
    out: list[dict[str, Any]] = []
    for row in detections:
        fx, fy, fw, fh = (float(v) for v in row[:4])
        lm = {
            "right_eye": [float(row[4]) / det_w, float(row[5]) / det_h],
            "left_eye": [float(row[6]) / det_w, float(row[7]) / det_h],
            "nose": [float(row[8]) / det_w, float(row[9]) / det_h],
            "mouth_right": [float(row[10]) / det_w, float(row[11]) / det_h],
            "mouth_left": [float(row[12]) / det_w, float(row[13]) / det_h],
        }
        out.append({"score": float(row[14]), "bbox": [fx / det_w, fy / det_h, (fx + fw) / det_w, (fy + fh) / det_h], "landmarks": lm})
    return out


def _run_haar_fallback(cv_mod: Any, bgr: np.ndarray, det_w: int, det_h: int) -> list[dict[str, Any]]:
    data_mod = getattr(cv_mod, "data", None)
    cascade_cls = getattr(cv_mod, "CascadeClassifier", None)
    if data_mod is None or cascade_cls is None:
        return []
    haar_xml = Path(data_mod.haarcascades) / "haarcascade_frontalface_default.xml"
    if not haar_xml.is_file():
        return []
    gray = cv_mod.equalizeHist(cv_mod.cvtColor(bgr, cv_mod.COLOR_BGR2GRAY))
    min_sz = max(32, int(min(det_w, det_h) * 0.05))
    rects = cascade_cls(str(haar_xml)).detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_sz, min_sz))
    return [{"score": 0.75, "bbox": [fx / det_w, fy / det_h, (fx + fw) / det_w, (fy + fh) / det_h], "landmarks": None} for (fx, fy, fw, fh) in rects]


def _format_face_record(idx: int, rf: dict[str, Any], arr: np.ndarray) -> dict[str, Any]:
    h, w, _ = arr.shape
    x0, y0, x1, y1 = (_clamp(v, 0.0, 1.0) for v in rf["bbox"])
    bw, bh = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    patch_r = max(4, int(min(bw * w, bh * h) * 0.065))
    lm = rf["landmarks"]
    if lm:
        re_x, re_y = lm["right_eye"]
        le_x, le_y = lm["left_eye"]
        n_x, n_y = lm["nose"]
        c1 = (re_x * 0.65 + n_x * 0.35 - bw * 0.04, re_y * 0.35 + n_y * 0.65)
        c2 = (le_x * 0.65 + n_x * 0.35 + bw * 0.04, le_y * 0.35 + n_y * 0.65)
    else:
        c1, c2 = (cx - bw * 0.22, cy + bh * 0.08), (cx + bw * 0.22, cy + bh * 0.08)

    rgb1 = _sample_patch_rgb(arr, c1[0], c1[1], patch_r)
    rgb2 = _sample_patch_rgb(arr, c2[0], c2[1], patch_r)
    cheek_rgb = [round((rgb1[k] + rgb2[k]) * 0.5, 1) for k in range(3)]
    lm_rounded = {k: [round(v[0], 4), round(v[1], 4)] for k, v in lm.items()} if lm else None
    return {
        "id": f"face_{idx}",
        "confidence": round(rf["score"], 3),
        "bbox_norm": [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)],
        "radial_mask": {"center": [round(cx, 4), round(cy, 4)], "rx": round(bw * 0.68, 4), "ry": round(bh * 0.68, 4), "feather": 65},
        "landmarks_norm": lm_rounded,
        "cheek_skin_rgb": cheek_rgb,
        "skin_diagnosis": _diagnose_skin_rgb(cheek_rgb),
        "torso_below_hint": [
            round(_clamp(cx - bw * 1.1, 0.0, 1.0), 4),
            round(_clamp(y1 + bh * 0.25, 0.0, 1.0), 4),
            round(_clamp(cx + bw * 1.1, 0.0, 1.0), 4),
            round(_clamp(y1 + bh * 2.1, 0.0, 1.0), 4),
        ],
    }


def detect_faces_offline(
    arr: np.ndarray,
    yunet_model: Path | None = None,
    score_threshold: float = 0.55,
) -> dict[str, Any]:
    """Run offline face detection using OpenCV YuNet (preferred) or Haar (OpenCV 4.x)."""
    if cv2 is None:
        return {"backend": None, "available": False, "count": 0, "faces": []}

    bgr, det_w, det_h = _resize_to_bgr_u8(arr)
    model_path = _resolve_yunet_model(yunet_model)
    backend: str | None = None
    raw_faces: list[dict[str, Any]] = []

    if model_path and hasattr(cv2, "FaceDetectorYN"):
        backend = "opencv_yunet"
        raw_faces = _run_yunet(cv2, bgr, model_path, det_w, det_h, score_threshold)
    elif hasattr(cv2, "CascadeClassifier") and getattr(cv2, "data", None) is not None:
        raw_faces = _run_haar_fallback(cv2, bgr, det_w, det_h)
        backend = "opencv_haar" if raw_faces is not None else None

    raw_faces.sort(key=lambda d: (d["bbox"][0] + d["bbox"][2]) * 0.5)
    faces_out = [_format_face_record(i, rf, arr) for i, rf in enumerate(raw_faces, start=1)]
    return {
        "backend": backend,
        "available": backend is not None,
        "model_path": str(model_path) if backend == "opencv_yunet" and model_path else None,
        "count": len(faces_out),
        "faces": faces_out,
    }


def _in_any_box(x0: float, y0: float, x1: float, y1: float, boxes: list[list[float]], pad: float = 0.02) -> bool:
    return any(x1 >= (bx0 - pad) and x0 <= (bx1 + pad) and y1 >= (by0 - pad) and y0 <= (by1 + pad) for bx0, by0, bx1, by1 in boxes)


def find_neutral_candidates(
    arr: np.ndarray,
    crop_rect: list[float],
    exclude_boxes: list[list[float]],
    max_candidates: int = 5,
) -> list[dict[str, Any]]:
    """Find smooth, bright, low-chroma patches outside faces (likely walls/curbs/shirts)."""
    h, w, _ = arr.shape
    rx0, ry0, rx1, ry1 = crop_rect
    win_frac, step_frac = 0.045, 0.04
    candidates: list[dict[str, Any]] = []

    y = ry0 + 0.015
    while y + win_frac <= ry1 - 0.015:
        x = rx0 + 0.015
        while x + win_frac <= rx1 - 0.015:
            if not _in_any_box(x, y, x + win_frac, y + win_frac, exclude_boxes, pad=0.03):
                patch = arr[int(y * h) : int((y + win_frac) * h), int(x * w) : int((x + win_frac) * w)]
                if patch.size >= 100:
                    std_all = float(patch.std(axis=(0, 1)).mean())
                    mean_rgb = patch.mean(axis=(0, 1))
                    lum = _luma_of(mean_rgb)
                    if std_all < 7.5 and 115.0 <= lum <= 242.0:
                        chroma_spread = float(mean_rgb.max() - mean_rgb.min()) / max(1.0, lum)
                        score = chroma_spread * 2.4 + (std_all / 25.0) - (lum / 500.0)
                        candidates.append({
                            "norm_xy": [round(x + win_frac * 0.5, 4), round(y + win_frac * 0.5, 4)],
                            "mean_rgb": _round_list(mean_rgb, 1),
                            "std_mean": round(std_all, 2),
                            "r_minus_g": round(float(mean_rgb[0] - mean_rgb[1]), 1),
                            "b_minus_g": round(float(mean_rgb[2] - mean_rgb[1]), 1),
                            "luma": round(lum, 1),
                            "_score": score,
                        })
            x += step_frac
        y += step_frac

    candidates.sort(key=lambda c: c["_score"])
    picked: list[dict[str, Any]] = []
    for cand in candidates:
        cx, cy = cand["norm_xy"]
        if any(math.hypot(cx - p["norm_xy"][0], cy - p["norm_xy"][1]) < 0.16 for p in picked):
            continue
        picked.append({k: v for k, v in cand.items() if k != "_score"})
        if len(picked) >= max_candidates:
            break
    return picked


def _edge_candidate(profile: np.ndarray, max_scan: int, from_end: bool = False) -> tuple[int, float] | None:
    if max_scan < 16:
        return None
    seg = profile[-max_scan:][::-1] if from_end else profile[:max_scan]
    edge_band = seg[: max(6, min(20, max_scan // 5))]
    if float(np.std(edge_band)) > 14.0:
        return None
    diff = np.abs(seg - float(np.median(edge_band)))
    smooth_diff = np.convolve(diff, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    hits = np.where(smooth_diff > 14.0)[0]
    if len(hits) == 0 or int(hits[0]) < 4:
        return None
    idx = int(hits[0])
    strength = float(np.max(smooth_diff[max(0, idx - 2) : min(len(smooth_diff), idx + 8)]))
    pos = (len(profile) - 1 - idx) if from_end else idx
    return pos, strength


def _scan_strip_borders(luma: np.ndarray) -> tuple[list[tuple[int, int]], ...]:
    h, w = luma.shape
    xs = [int(w * f) for f in (0.16, 0.30, 0.50, 0.70, 0.84)]
    ys = [int(h * f) for f in (0.18, 0.34, 0.50, 0.66, 0.82)]
    max_y, max_x = min(int(h * 0.14), 450), min(int(w * 0.14), 450)
    top_pts: list[tuple[int, int]] = []
    bot_pts: list[tuple[int, int]] = []
    left_pts: list[tuple[int, int]] = []
    right_pts: list[tuple[int, int]] = []
    for x in xs:
        col = luma[:, max(0, x - 4) : min(w, x + 5)].mean(axis=1)
        if (t := _edge_candidate(col, max_y, False)) and t[1] > 16.0:
            top_pts.append((x, t[0]))
        if (b := _edge_candidate(col, max_y, True)) and b[1] > 16.0:
            bot_pts.append((x, b[0]))
    for y in ys:
        row = luma[max(0, y - 4) : min(h, y + 5), :].mean(axis=0)
        if (lf := _edge_candidate(row, max_x, False)) and lf[1] > 16.0:
            left_pts.append((y, lf[0]))
        if (rt := _edge_candidate(row, max_x, True)) and rt[1] > 16.0:
            right_pts.append((y, rt[0]))
    return top_pts, bot_pts, left_pts, right_pts


def _sobel_band_points(cv_mod: Any, band_u8: np.ndarray, axis: int, offset: int, positions: list[int], min_val: float = 14.0) -> list[tuple[int, int]]:
    """Run Sobel ONLY on a narrow margin band (avoids full-frame gradient passes)."""
    grad = np.abs(cv_mod.Sobel(band_u8, cv_mod.CV_32F, 1 - axis, axis, ksize=3))
    pts: list[tuple[int, int]] = []
    for pos in positions:
        strip = grad[:, max(0, pos - 4) : min(grad.shape[1], pos + 5)] if axis == 1 else grad[max(0, pos - 4) : min(grad.shape[0], pos + 5), :]
        prof = np.median(strip, axis=axis)
        if prof.size >= 8:
            rel = int(np.argmax(prof))
            if float(prof[rel]) >= min_val:
                pts.append((pos, offset + rel))
    return pts


def _refine_margins_sobel(
    luma: np.ndarray,
    top_pts: list[tuple[int, int]],
    bot_pts: list[tuple[int, int]],
    left_pts: list[tuple[int, int]],
    right_pts: list[tuple[int, int]],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    if cv2 is None:
        return top_pts, bot_pts, left_pts, right_pts
    h, w = luma.shape
    xs = [int(w * f) for f in (0.16, 0.30, 0.50, 0.70, 0.84)]
    ys = [int(h * f) for f in (0.18, 0.34, 0.50, 0.66, 0.82)]

    # Only refine with Sobel when strip scanning already sees strong uniform border
    # evidence (prevents false borders on noisy full-bleed photos).
    detected_sides = sum(len(pts) >= 3 for pts in (top_pts, bot_pts, left_pts, right_pts))
    if detected_sides < 2:
        return top_pts, bot_pts, left_pts, right_pts

    if len(top_pts) >= 3 and len(left_pts) >= 3 and len(right_pts) >= 3:
        b_lo = int(h * 0.86)
        b_band = np.clip(luma[b_lo : int(h * 0.965), :], 0, 255).astype(np.uint8)
        b_pts = _sobel_band_points(cv2, b_band, axis=1, offset=b_lo, positions=xs, min_val=14.0)
        if len(b_pts) >= 3:
            bot_pts = b_pts

    if len(left_pts) < 3:
        l_lo = int(w * 0.015)
        l_band = np.clip(luma[:, l_lo : int(w * 0.12)], 0, 255).astype(np.uint8)
        l_pts = _sobel_band_points(cv2, l_band, axis=0, offset=l_lo, positions=ys, min_val=14.0)
        if len(l_pts) >= 3:
            left_pts = l_pts

    if len(right_pts) < 3:
        r_lo = int(w * 0.88)
        r_band = np.clip(luma[:, r_lo : int(w * 0.985)], 0, 255).astype(np.uint8)
        r_pts = _sobel_band_points(cv2, r_band, axis=0, offset=r_lo, positions=ys, min_val=14.0)
        if len(r_pts) >= 3:
            right_pts = r_pts

    return top_pts, bot_pts, left_pts, right_pts


def _estimate_tilt_angle(
    top_pts: list[tuple[int, int]],
    bot_pts: list[tuple[int, int]],
    left_pts: list[tuple[int, int]],
    right_pts: list[tuple[int, int]],
) -> float:
    angles: list[float] = []
    for pts, sign in ((top_pts, -1.0), (bot_pts, -1.0), (left_pts, 1.0), (right_pts, 1.0)):
        if len(pts) >= 3 and len({p[1] for p in pts}) > 1:
            xs, ys = zip(*pts, strict=True)
            slope = float(np.polyfit(xs, ys, 1)[0])
            angles.append(sign * math.degrees(math.atan(slope)))
    if not angles:
        return 0.0
    est = float(np.median(angles))
    return round(_clamp(est, -5.0, 5.0), 2) if abs(est) > 0.08 else 0.0


def detect_print_border(arr: np.ndarray) -> dict[str, Any]:
    """Estimate flat outer print/scan borders and subtle tilt angle."""
    h, w, _ = arr.shape
    luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    top_pts, bot_pts, left_pts, right_pts = _scan_strip_borders(luma)
    top_pts, bot_pts, left_pts, right_pts = _refine_margins_sobel(luma, top_pts, bot_pts, left_pts, right_pts)

    has_top, has_bot = len(top_pts) >= 3, len(bot_pts) >= 3
    has_left, has_right = len(left_pts) >= 3, len(right_pts) >= 3
    has_border = sum([has_top, has_bot, has_left, has_right]) >= 2

    pad_x, pad_y = max(6, int(w * 0.006)), max(6, int(h * 0.006))
    x0 = (int(np.median([p[1] for p in left_pts])) + pad_x) / w if has_left else 0.0
    x1 = (int(np.median([p[1] for p in right_pts])) - pad_x) / w if has_right else 1.0
    y0 = (int(np.median([p[1] for p in top_pts])) + pad_y) / h if has_top else 0.0
    y1 = (int(np.median([p[1] for p in bot_pts])) - pad_y) / h if has_bot else 1.0
    est_angle = _estimate_tilt_angle(top_pts, bot_pts, left_pts, right_pts)

    if (x1 - x0) < 0.55 or (y1 - y0) < 0.55:
        has_border, x0, y0, x1, y1, est_angle = False, 0.0, 0.0, 1.0, 1.0, 0.0

    return {
        "has_border": bool(has_border),
        "method": "numpy+opencv_sobel" if cv2 is not None else "numpy_strips",
        "sides_detected": {"top": has_top, "bottom": has_bot, "left": has_left, "right": has_right},
        "suggested_rect": [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)],
        "suggested_angle_deg": est_angle,
    }


def estimate_noise_and_sharpness(inner: np.ndarray) -> dict[str, Any]:
    """Estimate luminance noise, chroma noise, and sharpness from inner frame."""
    h, w, _ = inner.shape
    scale = min(1.0, 1600.0 / max(h, w))
    if scale < 1.0:
        img = Image.fromarray(np.clip(inner, 0, 255).astype(np.uint8)).resize(
            (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR
        )
        work = np.asarray(img, dtype=np.float32)
    else:
        work = inner

    luma = 0.2126 * work[:, :, 0] + 0.7152 * work[:, :, 1] + 0.0722 * work[:, :, 2]
    rg, bg = work[:, :, 0] - work[:, :, 1], work[:, :, 2] - work[:, :, 1]
    lap = luma[:-2, 1:-1] + luma[2:, 1:-1] + luma[1:-1, :-2] + luma[1:-1, 2:] - 4.0 * luma[1:-1, 1:-1]
    lap_var = float(np.var(lap))

    tile = 32
    th, tw = luma.shape[0] // tile, luma.shape[1] // tile
    if th >= 4 and tw >= 4:
        luma_stds = [float(np.std(luma[iy * tile : (iy + 1) * tile, ix * tile : (ix + 1) * tile])) for iy in range(th) for ix in range(tw)]
        rg_stds = [float(np.std(rg[iy * tile : (iy + 1) * tile, ix * tile : (ix + 1) * tile])) for iy in range(th) for ix in range(tw)]
        bg_stds = [float(np.std(bg[iy * tile : (iy + 1) * tile, ix * tile : (ix + 1) * tile])) for iy in range(th) for ix in range(tw)]
        sel = np.argsort(luma_stds)[: max(4, len(luma_stds) // 5)]
        luma_noise = float(np.median([luma_stds[i] for i in sel]))
        chroma_rg_noise = float(np.median([rg_stds[i] for i in sel]))
        chroma_bg_noise = float(np.median([bg_stds[i] for i in sel]))
    else:
        luma_noise = float(np.median(np.abs(lap)) / 0.6745) / math.sqrt(20.0)
        chroma_rg_noise, chroma_bg_noise = float(np.std(rg)), float(np.std(bg))

    return {
        "luma_noise_std_flat": round(luma_noise, 2),
        "chroma_noise_std_flat": round(0.5 * (chroma_rg_noise + chroma_bg_noise), 2),
        "chroma_rg_std_flat": round(chroma_rg_noise, 2),
        "chroma_bg_std_flat": round(chroma_bg_noise, 2),
        "laplacian_variance": round(lap_var, 1),
    }


def analyze_spatial_falloff(
    inner: np.ndarray,
    crop_rect: list[float],
    face_boxes_full: list[list[float]],
) -> dict[str, Any]:
    """Compare 4 corners and top-band zones against center, masking out detected faces."""
    h, w, _ = inner.shape
    rx0, ry0, rx1, ry1 = crop_rect
    rw, rh = max(1e-4, rx1 - rx0), max(1e-4, ry1 - ry0)

    mask = np.ones((h, w), dtype=bool)
    for bx0, by0, bx1, by1 in face_boxes_full:
        mx0, mx1 = int(max(0.0, (bx0 - 0.04 - rx0) / rw) * w), int(min(1.0, (bx1 + 0.04 - rx0) / rw) * w)
        my0, my1 = int(max(0.0, (by0 - 0.08 - ry0) / rh) * h), int(min(1.0, (by1 + 0.06 - ry0) / rh) * h)
        if mx1 > mx0 and my1 > my0:
            mask[my0:my1, mx0:mx1] = False

    def _mean_rgb(y0: float, y1: float, x0: float, x1: float) -> list[float] | None:
        patch = inner[int(h * y0) : int(h * y1), int(w * x0) : int(w * x1)]
        pm = mask[int(h * y0) : int(h * y1), int(w * x0) : int(w * x1)]
        return _round_list(patch[pm].mean(axis=0), 1) if int(pm.sum()) >= 50 else None

    center = _mean_rgb(0.35, 0.65, 0.35, 0.65) or _round_list(inner.mean(axis=(0, 1)), 1)
    corners = {
        "top_left": _mean_rgb(0.0, 0.16, 0.0, 0.16),
        "top_right": _mean_rgb(0.0, 0.16, 0.84, 1.0),
        "bottom_left": _mean_rgb(0.84, 1.0, 0.0, 0.16),
        "bottom_right": _mean_rgb(0.84, 1.0, 0.84, 1.0),
    }
    top_band = {
        "top_left_band": _mean_rgb(0.02, 0.18, 0.02, 0.25),
        "top_center_band": _mean_rgb(0.02, 0.18, 0.38, 0.62),
        "top_right_band": _mean_rgb(0.02, 0.18, 0.75, 0.98),
    }
    tc, tl, tr = top_band["top_center_band"], top_band["top_left_band"], top_band["top_right_band"]
    valid_corners = [v for v in corners.values() if v is not None]
    avg_corner_luma = float(np.mean([_luma_of(v) for v in valid_corners])) if valid_corners else _luma_of(center)
    return {
        "faces_excluded": bool(face_boxes_full),
        "center_rgb": center,
        "corners_rgb": corners,
        "top_band_rgb": top_band,
        "top_left_vs_center_luma_delta": round(_luma_of(tl) - _luma_of(tc), 1) if (tl and tc) else None,
        "top_right_vs_center_luma_delta": round(_luma_of(tr) - _luma_of(tc), 1) if (tr and tc) else None,
        "corners_vs_center_luma_delta": round(avg_corner_luma - _luma_of(center), 1),
    }


def _curve_for_channel(ch_p: list[float], idx: dict[float, int], black_margin: float = 0.015, high_headroom: float = 0.06) -> list[list[float]]:
    lo = _clamp(ch_p[idx[0.5]] / 255.0 - black_margin, 0.0, 0.14)
    hi_in = _clamp(ch_p[idx[99.5]] / 255.0 + high_headroom, 0.55, 1.0)
    return [
        [round(lo, 3), 0.0],
        [round(lo + 0.25 * (hi_in - lo), 3), 0.23],
        [round(lo + 0.55 * (hi_in - lo), 3), 0.54],
        [round(lo + 0.80 * (hi_in - lo), 3), 0.84],
        [round(hi_in, 3), 1.0],
    ]


def _detect_archetypes(pcts: dict[str, list[float]], zones: dict[str, list[float]], idx: dict[float, int]) -> tuple[list[str], float]:
    r_p, g_p, b_p = pcts["R"], pcts["G"], pcts["B"]
    avg_span = ((r_p[idx[99]] - r_p[idx[1]]) + (g_p[idx[99]] - g_p[idx[1]]) + (b_p[idx[99]] - b_p[idx[1]])) / 3.0
    sh, mid = zones["shadows_median_rgb"], zones["midtones_median_rgb"]

    archetypes: list[str] = []
    if (r_p[idx[99]] - b_p[idx[99]]) > 45 and (mid[0] - mid[2]) > 35:
        archetypes.append("yellow_amber_blue_fade")
    if (sh[0] - sh[1]) > 7 and (sh[2] - sh[1]) > 3:
        archetypes.append("magenta_shadow_fade")
    elif (mid[0] - mid[1]) > 14 and (mid[2] - mid[1]) > 2:
        archetypes.append("magenta_midtone_fade")
    if (g_p[idx[95]] - r_p[idx[95]]) > 25 and (b_p[idx[95]] - r_p[idx[95]]) > 25:
        archetypes.append("cyan_red_fade")
    if avg_span < 185 or min(r_p[idx[1]], g_p[idx[1]], b_p[idx[1]]) > 16 or max(r_p[idx[99]], g_p[idx[99]], b_p[idx[99]]) < 215:
        archetypes.append("low_contrast_haze")
    return (archetypes or ["mild_or_balanced"]), avg_span


def _recommend_curves(archetypes: list[str], pcts: dict[str, list[float]], idx: dict[float, int], chroma_noise: float) -> tuple[dict[str, int], dict[str, Any], int]:
    r_p, g_p, b_p = pcts["R"], pcts["G"], pcts["B"]
    if "yellow_amber_blue_fade" in archetypes:
        wb = {"wb.temp": 5200, "wb.tint": -8}
        curves = {
            "red": [[round(_clamp(r_p[idx[0.5]] / 255.0 - 0.02, 0.02, 0.10), 3), 0.0], [0.30, 0.28], [0.60, 0.61], [0.90, 0.92], [1.0, 1.0]],
            "green": [[round(_clamp(g_p[idx[0.5]] / 255.0 - 0.015, 0.01, 0.08), 3), 0.0], [0.28, 0.25], [0.55, 0.55], [0.80, 0.84], [0.96, 1.0]],
            "blue": [[round(_clamp(b_p[idx[0.5]] / 255.0 + 0.02, 0.02, 0.08), 3), 0.0], [0.22, 0.21], [0.38, 0.45], [0.54, 0.80], [round(_clamp(b_p[idx[99.5]] / 255.0 + 0.12, 0.62, 0.85), 3), 1.0]],
        }
        return wb, curves, int(_clamp(65 + chroma_noise * 4, 60, 85))
    if "magenta_shadow_fade" in archetypes or "magenta_midtone_fade" in archetypes:
        wb = {"wb.temp": 5300, "wb.tint": -14}
        curves = {
            "red": _curve_for_channel(r_p, idx, black_margin=0.03, high_headroom=0.08),
            "green": _curve_for_channel(g_p, idx, black_margin=0.005, high_headroom=0.08),
            "blue": _curve_for_channel(b_p, idx, black_margin=0.015, high_headroom=0.08),
        }
        curves["red"][0][0] = round(min(curves["red"][0][0], 0.05), 3)
        return wb, curves, int(_clamp(55 + chroma_noise * 5, 45, 80))
    return (
        {"wb.temp": 6000, "wb.tint": 0},
        {"red": _curve_for_channel(r_p, idx), "green": _curve_for_channel(g_p, idx), "blue": _curve_for_channel(b_p, idx)},
        int(_clamp(35 + chroma_noise * 5, 25, 75)),
    )


def _build_face_mask_suggestions(face_info: dict[str, Any]) -> list[dict[str, Any]]:
    face_masks: list[dict[str, Any]] = []
    for f in face_info.get("faces", []):
        diag = f.get("skin_diagnosis", [])
        adj: dict[str, float] = {"clarity": 8, "sharpness": 20, "texture": -6, "saturation": 6}
        if "magenta_lavender_cast" in diag:
            adj["temp"], adj["tint"] = 14, -12
        elif "greenish_cast" in diag:
            adj["temp"], adj["tint"] = 8, 10
        elif "yellow_amber_cast" in diag:
            adj["temp"], adj["tint"] = -4, 2
        adj["exposure"] = 0.14 if "underexposed" in diag else (-0.10 if "highlight_clipped" in diag else 0.06)
        face_masks.append({"name": f["id"], "shape": f["radial_mask"], "suggested_adjust": adj})
    return face_masks


def classify_and_recommend(
    pcts: dict[str, list[float]],
    zones: dict[str, list[float]],
    noise: dict[str, Any],
    falloff: dict[str, Any],
    face_info: dict[str, Any],
) -> dict[str, Any]:
    """Classify vintage print aging archetype and emit conservative LightCraft defaults."""
    idx = {float(p): i for i, p in enumerate(PERCENTILES)}
    archetypes, avg_span = _detect_archetypes(pcts, zones, idx)
    recommended_wb, curves, nr_color = _recommend_curves(archetypes, pcts, idx, noise["chroma_noise_std_flat"])
    nr_luma = int(_clamp(12 + noise["luma_noise_std_flat"] * 3.5, 12, 40))

    tl_d, tr_d = falloff.get("top_left_vs_center_luma_delta"), falloff.get("top_right_vs_center_luma_delta")
    if tl_d is not None and tr_d is not None and min(tl_d, tr_d) < -8:
        vignette_lift = int(_clamp(-((tl_d + tr_d) * 0.5) * 1.1, 8, 22))
    elif falloff["corners_vs_center_luma_delta"] < -10:
        vignette_lift = int(_clamp(-falloff["corners_vs_center_luma_delta"] * 0.45, 0, 24))
    else:
        vignette_lift = 0

    return {
        "archetypes": archetypes,
        "avg_dynamic_span_p1_p99": round(avg_span, 1),
        "recommended_start": {
            "wb": recommended_wb,
            "curves": curves,
            "detail": {"nrColor": nr_color, "nrLuminance": nr_luma, "nrDetail": 50, "sharpenAmount": 0},
            "vignette_amount": vignette_lift,
            "face_masks": _build_face_mask_suggestions(face_info),
            "photocraft_finish": {
                "reduceNoise": {
                    "strength": 3 if noise["luma_noise_std_flat"] < 4 else 4,
                    "preserveDetails": 70,
                    "reduceColorNoise": min(75, nr_color),
                    "sharpenDetails": 15,
                    "removeJpegArtifact": True,
                },
                "smartSharpen": {"amount": 55 if noise["laplacian_variance"] > 120 else 68, "radius": 0.8, "reduceNoise": 25},
            },
        },
        "warnings": [
            "Avoid stacking extreme wb.temp (<4900K) on top of steep Blue curves; adjust one at a time.",
            "Keep Red curve toe <= 0.05 on dark hair/blazers to prevent clipped-Red greenish shadows.",
        ],
    }


def parse_sample_spec(spec: str) -> tuple[str, float, float, int]:
    parts = spec.split(":")
    if len(parts) not in (3, 4):
        raise ValueError(f"Invalid --sample '{spec}'. Use name:x:y or name:x:y:radius_px")
    return parts[0], float(parts[1]), float(parts[2]), (int(parts[3]) if len(parts) == 4 else 15)


def analyze_file(
    path: Path,
    crop_rect: list[float] | None = None,
    samples: list[str] | None = None,
    yunet_model: Path | None = None,
    disable_cv: bool = False,
) -> dict[str, Any]:
    raw_im = Image.open(path)
    exif_orient = raw_im.getexif().get(274)
    has_icc = "icc_profile" in raw_im.info
    im = ImageOps.exif_transpose(raw_im).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    h, w, _ = arr.shape

    border = detect_print_border(arr)
    rect = crop_rect if crop_rect else (border["suggested_rect"] if border["has_border"] else [0.0, 0.0, 1.0, 1.0])
    inner = arr[max(0, int(h * rect[1])) : max(1, int(h * rect[3])), max(0, int(w * rect[0])) : max(1, int(w * rect[2]))]

    face_info = {"backend": None, "available": False, "count": 0, "faces": []} if disable_cv else detect_faces_offline(arr, yunet_model=yunet_model)
    face_boxes = [f["bbox_norm"] for f in face_info.get("faces", [])]

    pcts, clipping = {}, {}
    for ch, name in enumerate(("R", "G", "B")):
        vals = inner[:, :, ch]
        pcts[name] = _round_list(np.percentile(vals, PERCENTILES), 1)
        clipping[name] = {
            "black_le_2_pct": round(float(np.mean(vals <= 2.0) * 100.0), 3),
            "white_ge_253_pct": round(float(np.mean(vals >= 253.0) * 100.0), 3),
        }

    luma = 0.2126 * inner[:, :, 0] + 0.7152 * inner[:, :, 1] + 0.0722 * inner[:, :, 2]
    q10, q40, q60, q90 = np.percentile(luma, [10, 40, 60, 90])
    zones = {
        "shadows_median_rgb": _round_list(np.median(inner[luma <= q10], axis=0), 1),
        "midtones_median_rgb": _round_list(np.median(inner[(luma >= q40) & (luma <= q60)], axis=0), 1),
        "highlights_median_rgb": _round_list(np.median(inner[luma >= q90], axis=0), 1),
    }

    noise = estimate_noise_and_sharpness(inner)
    falloff = analyze_spatial_falloff(inner, rect, face_boxes)
    neutrals = find_neutral_candidates(arr, rect, face_boxes)
    diagnosis = classify_and_recommend(pcts, zones, noise, falloff, face_info)

    custom_samples = {}
    for spec in samples or []:
        name, xf, yf, r = parse_sample_spec(spec)
        cx, cy = int(w * xf), int(h * yf)
        patch = arr[max(0, cy - r) : min(h, cy + r), max(0, cx - r) : min(w, cx + r)]
        custom_samples[name] = {"norm_xy": [xf, yf], "mean_rgb": _round_list(patch.mean(axis=(0, 1)), 1), "std_rgb": _round_list(patch.std(axis=(0, 1)), 1)}

    return {
        "file": str(path),
        "size": [w, h],
        "exif_orientation": exif_orient,
        "has_icc_profile": has_icc,
        "analysis_rect": rect,
        "border_detection": border,
        "faces": face_info,
        "neutral_candidates": neutrals,
        "percentiles_keys": PERCENTILES,
        "percentiles_rgb": pcts,
        "clipping_pct": clipping,
        "zones": zones,
        "noise_and_sharpness": noise,
        "spatial_falloff": falloff,
        "custom_samples": custom_samples,
        "diagnosis": diagnosis,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze vintage photo locally (numeric JSON only).")
    parser.add_argument("image", type=Path, help="Path to source or restored image")
    parser.add_argument("--crop-rect", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--sample", action="append", default=[], help="Sample patch as name:x:y[:radius_px]")
    parser.add_argument("--compare", type=Path, help="Optional restored image path for before/after metrics")
    parser.add_argument("--yunet-model", type=Path, help="Optional path to face_detection_yunet_2023mar.onnx")
    parser.add_argument("--no-cv", action="store_true", help="Disable offline OpenCV face detection")
    parser.add_argument("-o", "--output", type=Path, help="Write JSON report to file instead of stdout")
    args = parser.parse_args()

    report = analyze_file(args.image, crop_rect=args.crop_rect, samples=args.sample, yunet_model=args.yunet_model, disable_cv=args.no_cv)
    if args.compare:
        report = {"before": report, "after": analyze_file(args.compare, crop_rect=[0.0, 0.0, 1.0, 1.0], samples=args.sample, yunet_model=args.yunet_model, disable_cv=args.no_cv)}

    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
