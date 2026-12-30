#!/usr/bin/env python3
"""Local-only quantitative image analyzer for vintage photo restoration.

Runs 100% offline using Pillow, NumPy, and (optionally) OpenCV (`cv2`).
Emits ONLY numeric JSON telemetry—safe in Privacy Mode: never uploads,
embeds, or saves preview images.

Optional offline CV enhancements (auto-enabled when `cv2` is installed):
- YuNet (`cv2.FaceDetectorYN`) 5-landmark face detection (or Haar fallback on OpenCV 4.x)
- Cheek-skin RGB sampling & cast diagnostics (lavender/magenta, green, yellow, clipping)
- Ready-to-use LightCraft radial mask coordinates per face
- Neutral-patch discovery (smooth, bright, low-chroma patches outside faces)
- Improved print-border inner-edge detection using Sobel gradients
- Face-masked top-band falloff (prevents dark hair from spoofing corner vignetting)
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False

SKILL_DIR = Path(__file__).resolve().parent.parent
PERCENTILES = [0.2, 0.5, 1, 2, 5, 25, 50, 75, 95, 98, 99, 99.5, 99.8]


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _round_list(values: list[float] | np.ndarray, digits: int = 2) -> list[float]:
    return [round(float(v), digits) for v in values]


def _luma_of(rgb: list[float] | np.ndarray) -> float:
    return float(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])


def _resolve_yunet_model(explicit: Optional[Path]) -> Optional[Path]:
    if explicit and explicit.is_file():
        return explicit.resolve()
    env_p = os.environ.get("YUNET_MODEL")
    if env_p and Path(env_p).is_file():
        return Path(env_p).resolve()
    default_p = SKILL_DIR / "models" / "face_detection_yunet_2023mar.onnx"
    if default_p.is_file():
        return default_p
    return None


def _diagnose_skin_rgb(rgb: list[float]) -> list[str]:
    r, g, b = rgb
    lum = _luma_of(rgb)
    flags = []
    if r >= 248 or g >= 248:
        flags.append("highlight_clipped")
    if lum < 90:
        flags.append("underexposed")
    if b >= g - 2.0:
        flags.append("magenta_lavender_cast")
    if g > r + 2.0:
        flags.append("greenish_cast")
    if (r - b) > 85.0 and (g - b) > 45.0:
        flags.append("yellow_amber_cast")
    if not flags and r > g > b:
        flags.append("healthy_warm")
    elif not flags:
        flags.append("check_balance")
    return flags


def _sample_patch_rgb(arr: np.ndarray, x_norm: float, y_norm: float, r_px: int) -> list[float]:
    h, w, _ = arr.shape
    cx, cy = int(round(x_norm * w)), int(round(y_norm * h))
    patch = arr[max(0, cy - r_px) : min(h, cy + r_px), max(0, cx - r_px) : min(w, cx + r_px)]
    if patch.size == 0:
        return [0.0, 0.0, 0.0]
    return _round_list(patch.mean(axis=(0, 1)), 1)


def detect_faces_offline(
    arr: np.ndarray,
    yunet_model: Optional[Path] = None,
    score_threshold: float = 0.55,
) -> dict[str, Any]:
    """Run offline face detection using OpenCV YuNet (preferred) or Haar (OpenCV 4.x)."""
    if not HAS_CV2:
        return {"backend": None, "available": False, "count": 0, "faces": []}

    h, w, _ = arr.shape
    # Work on RGB->BGR copy resized so max edge <= 1280 for fast, accurate detection
    max_edge = 1280.0
    scale = min(1.0, max_edge / max(h, w))
    det_w, det_h = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    bgr_full = cv2.cvtColor(np.clip(arr, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    bgr = cv2.resize(bgr_full, (det_w, det_h), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr_full

    raw_faces: list[dict[str, Any]] = []
    backend = None
    model_path = _resolve_yunet_model(yunet_model)

    if model_path and hasattr(cv2, "FaceDetectorYN"):
        backend = "opencv_yunet"
        detector = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (det_w, det_h),
            score_threshold,
            0.3,  # nms_threshold
            50,   # top_k
        )
        _, detections = detector.detect(bgr)
        if detections is not None:
            for row in detections:
                fx, fy, fw, fh = [float(v) for v in row[:4]]
                score = float(row[14])
                # 5 landmarks: right_eye, left_eye, nose, mouth_right, mouth_left
                lm = {
                    "right_eye": [float(row[4]) / det_w, float(row[5]) / det_h],
                    "left_eye": [float(row[6]) / det_w, float(row[7]) / det_h],
                    "nose": [float(row[8]) / det_w, float(row[9]) / det_h],
                    "mouth_right": [float(row[10]) / det_w, float(row[11]) / det_h],
                    "mouth_left": [float(row[12]) / det_w, float(row[13]) / det_h],
                }
                raw_faces.append(
                    {
                        "score": score,
                        "bbox": [fx / det_w, fy / det_h, (fx + fw) / det_w, (fy + fh) / det_h],
                        "landmarks": lm,
                    }
                )
    elif hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        haar_xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if haar_xml.is_file():
            backend = "opencv_haar"
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            clf = cv2.CascadeClassifier(str(haar_xml))
            min_sz = max(32, int(min(det_w, det_h) * 0.05))
            rects = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_sz, min_sz))
            for (fx, fy, fw, fh) in rects:
                raw_faces.append(
                    {
                        "score": 0.75,
                        "bbox": [fx / det_w, fy / det_h, (fx + fw) / det_w, (fy + fh) / det_h],
                        "landmarks": None,
                    }
                )

    faces_out: list[dict[str, Any]] = []
    # Sort left-to-right for deterministic naming
    raw_faces.sort(key=lambda d: (d["bbox"][0] + d["bbox"][2]) * 0.5)

    for i, rf in enumerate(raw_faces, start=1):
        x0, y0, x1, y1 = rf["bbox"]
        x0, y0 = _clamp(x0, 0.0, 1.0), _clamp(y0, 0.0, 1.0)
        x1, y1 = _clamp(x1, 0.0, 1.0), _clamp(y1, 0.0, 1.0)
        bw, bh = x1 - x0, y1 - y0
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5

        # Sample left & right cheeks (avoiding eyes, nose bridge, mouth, hair)
        patch_r = max(4, int(min(bw * w, bh * h) * 0.065))
        lm = rf["landmarks"]
        if lm:
            # Left-side cheek in image coordinates: halfway between right_eye & mouth_right, shifted slightly outward
            re_x, re_y = lm["right_eye"]
            le_x, le_y = lm["left_eye"]
            n_x, n_y = lm["nose"]
            c1 = (re_x * 0.65 + n_x * 0.35 - bw * 0.04, (re_y * 0.35 + n_y * 0.65))
            c2 = (le_x * 0.65 + n_x * 0.35 + bw * 0.04, (le_y * 0.35 + n_y * 0.65))
        else:
            c1 = (cx - bw * 0.22, cy + bh * 0.08)
            c2 = (cx + bw * 0.22, cy + bh * 0.08)

        rgb1 = _sample_patch_rgb(arr, c1[0], c1[1], patch_r)
        rgb2 = _sample_patch_rgb(arr, c2[0], c2[1], patch_r)
        cheek_rgb = [round((rgb1[k] + rgb2[k]) * 0.5, 1) for k in range(3)]
        lm_rounded = (
            {k: [round(v[0], 4), round(v[1], 4)] for k, v in lm.items()} if lm else None
        )

        # Ready-to-use LightCraft radial mask slightly padded around face
        faces_out.append(
            {
                "id": f"face_{i}",
                "confidence": round(rf["score"], 3),
                "bbox_norm": [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)],
                "radial_mask": {
                    "center": [round(cx, 4), round(cy, 4)],
                    "rx": round(bw * 0.68, 4),
                    "ry": round(bh * 0.68, 4),
                    "feather": 65,
                },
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
        )

    return {
        "backend": backend,
        "available": backend is not None,
        "model_path": str(model_path) if backend == "opencv_yunet" and model_path else None,
        "count": len(faces_out),
        "faces": faces_out,
    }


def _in_any_box(x0: float, y0: float, x1: float, y1: float, boxes: list[list[float]], pad: float = 0.02) -> bool:
    for bx0, by0, bx1, by1 in boxes:
        if x1 >= (bx0 - pad) and x0 <= (bx1 + pad) and y1 >= (by0 - pad) and y0 <= (by1 + pad):
            return True
    return False


def find_neutral_candidates(
    arr: np.ndarray,
    crop_rect: list[float],
    exclude_boxes: list[list[float]],
    max_candidates: int = 5,
) -> list[dict[str, Any]]:
    """Find smooth, bright, low-chroma patches outside faces (likely walls/curbs/shirts)."""
    h, w, _ = arr.shape
    rx0, ry0, rx1, ry1 = crop_rect
    win_frac = 0.045
    step_frac = 0.04
    candidates: list[dict[str, Any]] = []

    y = ry0 + 0.015
    while y + win_frac <= ry1 - 0.015:
        x = rx0 + 0.015
        while x + win_frac <= rx1 - 0.015:
            x1, y1 = x + win_frac, y + win_frac
            if not _in_any_box(x, y, x1, y1, exclude_boxes, pad=0.03):
                patch = arr[int(y * h) : int(y1 * h), int(x * w) : int(x1 * w)]
                if patch.size >= 100:
                    std_all = float(patch.std(axis=(0, 1)).mean())
                    mean_rgb = patch.mean(axis=(0, 1))
                    lum = _luma_of(mean_rgb)
                    # Smooth & bright/upper-midtone neutral candidate
                    if std_all < 7.5 and 115.0 <= lum <= 242.0:
                        chroma_spread = float(mean_rgb.max() - mean_rgb.min()) / max(1.0, lum)
                        # Lower score = better neutral reference (smooth + bright + low chroma)
                        score = chroma_spread * 2.4 + (std_all / 25.0) - (lum / 500.0)
                        candidates.append(
                            {
                                "norm_xy": [round(x + win_frac * 0.5, 4), round(y + win_frac * 0.5, 4)],
                                "mean_rgb": _round_list(mean_rgb, 1),
                                "std_mean": round(std_all, 2),
                                "r_minus_g": round(float(mean_rgb[0] - mean_rgb[1]), 1),
                                "b_minus_g": round(float(mean_rgb[2] - mean_rgb[1]), 1),
                                "luma": round(lum, 1),
                                "_score": score,
                            }
                        )
            x += step_frac
        y += step_frac

    candidates.sort(key=lambda c: c["_score"])
    # Greedy spatial diversity so patches cover different areas of the frame
    picked: list[dict[str, Any]] = []
    for cand in candidates:
        cx, cy = cand["norm_xy"]
        if any(math.hypot(cx - p["norm_xy"][0], cy - p["norm_xy"][1]) < 0.16 for p in picked):
            continue
        clean = {k: v for k, v in cand.items() if k != "_score"}
        picked.append(clean)
        if len(picked) >= max_candidates:
            break
    return picked


def detect_print_border(arr: np.ndarray) -> dict[str, Any]:
    """Estimate flat outer print/scan borders and subtle tilt angle.

    Uses strip uniformity + luminance transitions, refined with an inner Sobel
    edge check when OpenCV is available (helps catch thick white borders).
    """
    h, w, _ = arr.shape
    luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]

    xs = [int(w * f) for f in (0.16, 0.30, 0.50, 0.70, 0.84)]
    ys = [int(h * f) for f in (0.18, 0.34, 0.50, 0.66, 0.82)]

    max_y = min(int(h * 0.14), 450)
    max_x = min(int(w * 0.14), 450)

    def _edge_candidates(profile: np.ndarray, max_scan: int, from_end: bool = False) -> tuple[int, float] | None:
        if max_scan < 16:
            return None
        seg = profile[-max_scan:][::-1] if from_end else profile[:max_scan]
        edge_band = seg[: max(6, min(20, max_scan // 5))]
        if float(np.std(edge_band)) > 14.0:
            return None
        edge_med = float(np.median(edge_band))
        diff = np.abs(seg - edge_med)
        kernel = np.ones(5, dtype=np.float32) / 5.0
        smooth_diff = np.convolve(diff, kernel, mode="same")
        hits = np.where(smooth_diff > 14.0)[0]
        if len(hits) == 0:
            return None
        idx = int(hits[0])
        if idx < 4:
            return None
        strength = float(np.max(smooth_diff[max(0, idx - 2) : min(len(smooth_diff), idx + 8)]))
        pos = (len(profile) - 1 - idx) if from_end else idx
        return pos, strength

    top_pts, bot_pts, left_pts, right_pts = [], [], [], []
    for x in xs:
        col = luma[:, max(0, x - 4) : min(w, x + 5)].mean(axis=1)
        t = _edge_candidates(col, max_y, from_end=False)
        b = _edge_candidates(col, max_y, from_end=True)
        if t and t[1] > 16.0:
            top_pts.append((x, t[0]))
        if b and b[1] > 16.0:
            bot_pts.append((x, b[0]))
    for y in ys:
        row = luma[max(0, y - 4) : min(h, y + 5), :].mean(axis=0)
        lf = _edge_candidates(row, max_x, from_end=False)
        rt = _edge_candidates(row, max_x, from_end=True)
        if lf and lf[1] > 16.0:
            left_pts.append((y, lf[0]))
        if rt and rt[1] > 16.0:
            right_pts.append((y, rt[0]))

    # OpenCV refinement: look for a strong continuous straight border line inside
    # each margin band (catches thick off-white print borders with dark outer scanner edges).
    if HAS_CV2:
        luma_u8 = np.clip(luma, 0, 255).astype(np.uint8)
        grad_y = np.abs(cv2.Sobel(luma_u8, cv2.CV_32F, 0, 1, ksize=3))
        grad_x = np.abs(cv2.Sobel(luma_u8, cv2.CV_32F, 1, 0, ksize=3))

        # Horizontal row-mean gradient peaks in outer 12% top/bottom
        gy_row = np.median(grad_y[:, int(w * 0.12) : int(w * 0.88)], axis=1)
        gx_col = np.median(grad_x[int(h * 0.12) : int(h * 0.88), :], axis=0)

        def _refine_line(prof: np.ndarray, lo: int, hi: int, min_val: float = 18.0) -> Optional[int]:
            seg = prof[lo:hi]
            if seg.size < 8:
                return None
            # Peak gradient line inside band
            rel = int(np.argmax(seg))
            if float(seg[rel]) >= min_val:
                return lo + rel
            return None

        # Only refine bottom if a strong straight horizontal inner border exists (y in 88%..97%)
        if len(top_pts) >= 3 and len(left_pts) >= 3 and len(right_pts) >= 3:
            b_ref = _refine_line(gy_row, int(h * 0.86), int(h * 0.965), min_val=14.0)
            if b_ref is not None:
                bot_pts = [(x, b_ref) for x in xs]
            t_ref = _refine_line(gy_row, int(h * 0.015), int(h * 0.12), min_val=14.0)
            if t_ref is not None and abs(t_ref - float(np.median([p[1] for p in top_pts]))) < h * 0.03:
                # Keep original multi-point fit for tilt, only shift if much stronger
                pass
            l_ref = _refine_line(gx_col, int(w * 0.015), int(w * 0.12), min_val=14.0)
            r_ref = _refine_line(gx_col, int(w * 0.88), int(w * 0.985), min_val=14.0)
            if l_ref is not None and len(left_pts) < 3:
                left_pts = [(y, l_ref) for y in ys]
            if r_ref is not None and len(right_pts) < 3:
                right_pts = [(y, r_ref) for y in ys]

    has_top = len(top_pts) >= 3
    has_bot = len(bot_pts) >= 3
    has_left = len(left_pts) >= 3
    has_right = len(right_pts) >= 3
    has_border = sum([has_top, has_bot, has_left, has_right]) >= 2

    pad_x = max(6, int(w * 0.006))
    pad_y = max(6, int(h * 0.006))

    x0 = (int(np.median([p[1] for p in left_pts])) + pad_x) / w if has_left else 0.0
    x1 = (int(np.median([p[1] for p in right_pts])) - pad_x) / w if has_right else 1.0
    y0 = (int(np.median([p[1] for p in top_pts])) + pad_y) / h if has_top else 0.0
    y1 = (int(np.median([p[1] for p in bot_pts])) - pad_y) / h if has_bot else 1.0

    # Estimate tilt angle from detected horizontal/vertical edges (ignore synthetic flat lines)
    angles = []
    if len(top_pts) >= 3 and len({p[1] for p in top_pts}) > 1:
        tx, ty = zip(*top_pts)
        slope = float(np.polyfit(tx, ty, 1)[0])
        angles.append(-math.degrees(math.atan(slope)))
    if len(bot_pts) >= 3 and len({p[1] for p in bot_pts}) > 1:
        bx, by = zip(*bot_pts)
        slope = float(np.polyfit(bx, by, 1)[0])
        angles.append(-math.degrees(math.atan(slope)))
    if len(left_pts) >= 3 and len({p[1] for p in left_pts}) > 1:
        ly, lx = zip(*left_pts)
        slope = float(np.polyfit(ly, lx, 1)[0])
        angles.append(math.degrees(math.atan(slope)))
    if len(right_pts) >= 3 and len({p[1] for p in right_pts}) > 1:
        ry, rx = zip(*right_pts)
        slope = float(np.polyfit(ry, rx, 1)[0])
        angles.append(math.degrees(math.atan(slope)))

    est_angle = float(np.median(angles)) if angles else 0.0
    est_angle = _clamp(est_angle, -5.0, 5.0) if abs(est_angle) > 0.08 else 0.0

    if (x1 - x0) < 0.55 or (y1 - y0) < 0.55:
        has_border = False
        x0, y0, x1, y1 = 0.0, 0.0, 1.0, 1.0
        est_angle = 0.0

    return {
        "has_border": bool(has_border),
        "method": "numpy+opencv_sobel" if HAS_CV2 else "numpy_strips",
        "sides_detected": {
            "top": has_top,
            "bottom": has_bot,
            "left": has_left,
            "right": has_right,
        },
        "suggested_rect": [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)],
        "suggested_angle_deg": round(est_angle, 2),
    }


def estimate_noise_and_sharpness(inner: np.ndarray) -> dict[str, Any]:
    """Estimate luminance noise, chroma noise, and sharpness from inner frame."""
    h, w, _ = inner.shape
    scale = min(1.0, 1600.0 / max(h, w))
    if scale < 1.0:
        img = Image.fromarray(np.clip(inner, 0, 255).astype(np.uint8)).resize(
            (max(1, round(w * scale)), max(1, round(h * scale))),
            Image.Resampling.BILINEAR,
        )
        work = np.asarray(img, dtype=np.float32)
    else:
        work = inner

    luma = 0.2126 * work[:, :, 0] + 0.7152 * work[:, :, 1] + 0.0722 * work[:, :, 2]
    rg = work[:, :, 0] - work[:, :, 1]
    bg = work[:, :, 2] - work[:, :, 1]

    lap = (
        luma[:-2, 1:-1]
        + luma[2:, 1:-1]
        + luma[1:-1, :-2]
        + luma[1:-1, 2:]
        - 4.0 * luma[1:-1, 1:-1]
    )
    lap_var = float(np.var(lap))

    tile = 32
    th, tw = luma.shape[0] // tile, luma.shape[1] // tile
    luma_stds, chroma_rg_stds, chroma_bg_stds = [], [], []
    if th >= 4 and tw >= 4:
        for iy in range(th):
            for ix in range(tw):
                sy, ey = iy * tile, (iy + 1) * tile
                sx, ex = ix * tile, (ix + 1) * tile
                luma_stds.append(float(np.std(luma[sy:ey, sx:ex])))
                chroma_rg_stds.append(float(np.std(rg[sy:ey, sx:ex])))
                chroma_bg_stds.append(float(np.std(bg[sy:ey, sx:ex])))
        order = np.argsort(luma_stds)
        keep = max(4, len(order) // 5)
        sel = order[:keep]
        luma_noise = float(np.median([luma_stds[i] for i in sel]))
        chroma_rg_noise = float(np.median([chroma_rg_stds[i] for i in sel]))
        chroma_bg_noise = float(np.median([chroma_bg_stds[i] for i in sel]))
    else:
        luma_noise = float(np.median(np.abs(lap)) / 0.6745) / math.sqrt(20.0)
        chroma_rg_noise = float(np.std(rg))
        chroma_bg_noise = float(np.std(bg))

    chroma_noise = 0.5 * (chroma_rg_noise + chroma_bg_noise)
    return {
        "luma_noise_std_flat": round(luma_noise, 2),
        "chroma_noise_std_flat": round(chroma_noise, 2),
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
        # Expand slightly upward to exclude hair above face too
        mx0 = int(max(0.0, (bx0 - 0.04 - rx0) / rw) * w)
        mx1 = int(min(1.0, (bx1 + 0.04 - rx0) / rw) * w)
        my0 = int(max(0.0, (by0 - 0.08 - ry0) / rh) * h)
        my1 = int(min(1.0, (by1 + 0.06 - ry0) / rh) * h)
        if mx1 > mx0 and my1 > my0:
            mask[my0:my1, mx0:mx1] = False

    def _mean_rgb(y0: float, y1: float, x0: float, x1: float) -> Optional[list[float]]:
        py0, py1 = int(h * y0), int(h * y1)
        px0, px1 = int(w * x0), int(w * x1)
        patch = inner[py0:py1, px0:px1]
        pm = mask[py0:py1, px0:px1]
        if int(pm.sum()) < 50:
            return None
        return _round_list(patch[pm].mean(axis=0), 1)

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

    tc = top_band["top_center_band"]
    tl = top_band["top_left_band"]
    tr = top_band["top_right_band"]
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


def classify_and_recommend(
    pcts: dict[str, list[float]],
    zones: dict[str, list[float]],
    noise: dict[str, Any],
    falloff: dict[str, Any],
    face_info: dict[str, Any],
) -> dict[str, Any]:
    """Classify vintage print aging archetype and emit conservative LightCraft defaults."""
    r_p, g_p, b_p = pcts["R"], pcts["G"], pcts["B"]
    idx = {p: i for i, p in enumerate(PERCENTILES)}

    span_r = r_p[idx[99]] - r_p[idx[1]]
    span_g = g_p[idx[99]] - g_p[idx[1]]
    span_b = b_p[idx[99]] - b_p[idx[1]]
    avg_span = (span_r + span_g + span_b) / 3.0

    sh = zones["shadows_median_rgb"]
    mid = zones["midtones_median_rgb"]

    archetypes = []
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
    if not archetypes:
        archetypes.append("mild_or_balanced")

    def _curve_for_channel(ch_p: list[float], black_margin: float = 0.015, high_headroom: float = 0.06) -> list[list[float]]:
        lo = _clamp(ch_p[idx[0.5]] / 255.0 - black_margin, 0.0, 0.14)
        hi_in = _clamp(ch_p[idx[99.5]] / 255.0 + high_headroom, 0.55, 1.0)
        return [
            [round(lo, 3), 0.0],
            [round(lo + 0.25 * (hi_in - lo), 3), 0.23],
            [round(lo + 0.55 * (hi_in - lo), 3), 0.54],
            [round(lo + 0.80 * (hi_in - lo), 3), 0.84],
            [round(hi_in, 3), 1.0],
        ]

    if "yellow_amber_blue_fade" in archetypes:
        recommended_wb = {"wb.temp": 5200, "wb.tint": -8}
        curves = {
            "red": [[round(_clamp(r_p[idx[0.5]] / 255.0 - 0.02, 0.02, 0.10), 3), 0.0], [0.30, 0.28], [0.60, 0.61], [0.90, 0.92], [1.0, 1.0]],
            "green": [[round(_clamp(g_p[idx[0.5]] / 255.0 - 0.015, 0.01, 0.08), 3), 0.0], [0.28, 0.25], [0.55, 0.55], [0.80, 0.84], [0.96, 1.0]],
            "blue": [[round(_clamp(b_p[idx[0.5]] / 255.0 + 0.02, 0.02, 0.08), 3), 0.0], [0.22, 0.21], [0.38, 0.45], [0.54, 0.80], [round(_clamp(b_p[idx[99.5]] / 255.0 + 0.12, 0.62, 0.85), 3), 1.0]],
        }
        nr_color = int(_clamp(65 + noise["chroma_noise_std_flat"] * 4, 60, 85))
    elif "magenta_shadow_fade" in archetypes or "magenta_midtone_fade" in archetypes:
        recommended_wb = {"wb.temp": 5300, "wb.tint": -14}
        curves = {
            "red": _curve_for_channel(r_p, black_margin=0.03, high_headroom=0.08),
            "green": _curve_for_channel(g_p, black_margin=0.005, high_headroom=0.08),
            "blue": _curve_for_channel(b_p, black_margin=0.015, high_headroom=0.08),
        }
        curves["red"][0][0] = round(min(curves["red"][0][0], 0.05), 3)
        nr_color = int(_clamp(55 + noise["chroma_noise_std_flat"] * 5, 45, 80))
    else:
        recommended_wb = {"wb.temp": 6000, "wb.tint": 0}
        curves = {
            "red": _curve_for_channel(r_p),
            "green": _curve_for_channel(g_p),
            "blue": _curve_for_channel(b_p),
        }
        nr_color = int(_clamp(35 + noise["chroma_noise_std_flat"] * 5, 25, 75))

    nr_luma = int(_clamp(12 + noise["luma_noise_std_flat"] * 3.5, 12, 40))

    # Prefer top-band falloff delta when available (less biased by dark foregrounds)
    tl_d = falloff.get("top_left_vs_center_luma_delta")
    tr_d = falloff.get("top_right_vs_center_luma_delta")
    if tl_d is not None and tr_d is not None and min(tl_d, tr_d) < -8:
        vignette_lift = int(_clamp(-((tl_d + tr_d) * 0.5) * 1.1, 8, 22))
    elif falloff["corners_vs_center_luma_delta"] < -10:
        vignette_lift = int(_clamp(-falloff["corners_vs_center_luma_delta"] * 0.45, 0, 24))
    else:
        vignette_lift = 0

    # Suggested per-face radial masks from offline detection
    face_masks = []
    for f in face_info.get("faces", []):
        diag = f.get("skin_diagnosis", [])
        adj: dict[str, float] = {"clarity": 8, "sharpness": 20, "texture": -6, "saturation": 6}
        if "magenta_lavender_cast" in diag:
            adj["temp"] = 14
            adj["tint"] = -12
        elif "greenish_cast" in diag:
            adj["tint"] = 10
            adj["temp"] = 8
        elif "yellow_amber_cast" in diag:
            adj["temp"] = -4
            adj["tint"] = 2
        if "underexposed" in diag:
            adj["exposure"] = 0.14
        elif "highlight_clipped" in diag:
            adj["exposure"] = -0.10
        else:
            adj["exposure"] = 0.06
        face_masks.append({"name": f["id"], "shape": f["radial_mask"], "suggested_adjust": adj})

    return {
        "archetypes": archetypes,
        "avg_dynamic_span_p1_p99": round(avg_span, 1),
        "recommended_start": {
            "wb": recommended_wb,
            "curves": curves,
            "detail": {
                "nrColor": nr_color,
                "nrLuminance": nr_luma,
                "nrDetail": 50,
                "sharpenAmount": 0,  # Defer sharpening to PhotoCraft smartSharpen
            },
            "vignette_amount": vignette_lift,
            "face_masks": face_masks,
            "photocraft_finish": {
                "reduceNoise": {
                    "strength": 3 if noise["luma_noise_std_flat"] < 4 else 4,
                    "preserveDetails": 70,
                    "reduceColorNoise": min(75, nr_color),
                    "sharpenDetails": 15,
                    "removeJpegArtifact": True,
                },
                "smartSharpen": {
                    "amount": 55 if noise["laplacian_variance"] > 120 else 68,
                    "radius": 0.8,
                    "reduceNoise": 25,
                },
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
    yunet_model: Optional[Path] = None,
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
    x0, y0 = int(w * rect[0]), int(h * rect[1])
    x1, y1 = int(w * rect[2]), int(h * rect[3])
    inner = arr[max(0, y0) : max(1, y1), max(0, x0) : max(1, x1)]

    face_info = (
        {"backend": None, "available": False, "count": 0, "faces": []}
        if disable_cv
        else detect_faces_offline(arr, yunet_model=yunet_model)
    )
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
    if samples:
        for spec in samples:
            name, xf, yf, r = parse_sample_spec(spec)
            cx, cy = int(w * xf), int(h * yf)
            patch = arr[max(0, cy - r) : min(h, cy + r), max(0, cx - r) : min(w, cx + r)]
            custom_samples[name] = {
                "norm_xy": [xf, yf],
                "mean_rgb": _round_list(patch.mean(axis=(0, 1)), 1),
                "std_rgb": _round_list(patch.std(axis=(0, 1)), 1),
            }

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

    report = analyze_file(
        args.image,
        crop_rect=args.crop_rect,
        samples=args.sample,
        yunet_model=args.yunet_model,
        disable_cv=args.no_cv,
    )
    if args.compare:
        after = analyze_file(
            args.compare,
            crop_rect=[0.0, 0.0, 1.0, 1.0],
            samples=args.sample,
            yunet_model=args.yunet_model,
            disable_cv=args.no_cv,
        )
        report = {"before": report, "after": after}

    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
