"""Subject-safe cropping (full-face union box + non-human saliency), noise estimation, and framing."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


class FaceDetector:
    """Thread-safe OpenCV YuNet face detector (returns empty list when model is absent)."""

    def __init__(self, model_path: Optional[Path | str], score_threshold: float = 0.65) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.score_threshold = score_threshold
        self._tls = threading.local()

    def available(self) -> bool:
        return bool(self.model_path and self.model_path.exists())

    def _get_detector(self) -> Any:
        if not self.available():
            return None
        det = getattr(self._tls, "det", None)
        if det is None:
            det = cv2.FaceDetectorYN.create(
                str(self.model_path),
                "",
                (320, 320),
                score_threshold=self.score_threshold,
                nms_threshold=0.3,
                top_k=20,
            )
            self._tls.det = det
        return det

    def detect_boxes(self, img: Image.Image) -> list[dict[str, float]]:
        """Detect faces and return bounding boxes in original image pixel coords."""
        det = self._get_detector()
        if det is None:
            return []
        orig_w, orig_h = img.size
        if orig_w == 0 or orig_h == 0:
            return []
        scale = min(1.0, 640.0 / max(orig_w, orig_h))
        sm = img if scale >= 1.0 else img.resize((max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))), Image.Resampling.BILINEAR)
        bgr = cv2.cvtColor(np.asarray(sm.convert("RGB")), cv2.COLOR_RGB2BGR)
        sh, sw = bgr.shape[:2]
        det.setInputSize((sw, sh))
        _, faces = det.detect(bgr)
        if faces is None or len(faces) == 0:
            return []

        sx = orig_w / float(sw)
        sy = orig_h / float(sh)
        boxes: list[dict[str, float]] = []
        for f in faces:
            x, y, w, h, conf = float(f[0]) * sx, float(f[1]) * sy, float(f[2]) * sx, float(f[3]) * sy, float(f[14])
            if w > 0 and h > 0:
                boxes.append({"x": x, "y": y, "w": w, "h": h, "conf": conf})
        return boxes


def saliency_center(img: Image.Image) -> tuple[float, float]:
    """Estimate normalized (cx, cy) focus point via edge-energy centroid for non-human shots."""
    sm = img.copy()
    sm.thumbnail((256, 256), Image.Resampling.BILINEAR)
    gray = cv2.cvtColor(np.asarray(sm.convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    total = float(mag.sum())
    if total <= 1e-3:
        return (0.5, 0.5)
    h, w = mag.shape
    ys, xs = np.mgrid[0:h, 0:w]
    cx = float((xs * mag).sum() / total) / max(1.0, w - 1)
    cy = float((ys * mag).sum() / total) / max(1.0, h - 1)
    return (max(0.15, min(0.85, cx)), max(0.15, min(0.85, cy)))


def compute_safe_crop_box(
    img_w: int,
    img_h: int,
    faces: list[dict[str, float]],
    target_w: int,
    target_h: int,
    fallback_center: tuple[float, float] = (0.5, 0.45),
    pad_x: float = 0.18,
    pad_top: float = 0.35,
    pad_bottom: float = 0.24,
) -> Optional[tuple[int, int, int, int]]:
    """
    Compute a crop box matching target_w:target_h that keeps ALL detected faces intact
    with generous headroom and chin margin. Returns None if fitting every face isn't
    possible (caller should fall back to framed/blurred-background layout).
    """
    if img_w <= 0 or img_h <= 0 or target_w <= 0 or target_h <= 0:
        return None
    tar = target_w / float(target_h)
    sar = img_w / float(img_h)
    if abs(sar - tar) < 0.02:
        return (0, 0, img_w, img_h)

    if sar > tar:
        cw = int(round(img_h * tar))
        ch = img_h
    else:
        cw = img_w
        ch = int(round(img_w / tar))

    if not faces:
        cx, cy = fallback_center
        x0 = max(0, min(img_w - cw, int(round(cx * img_w - cw / 2.0))))
        y0 = max(0, min(img_h - ch, int(round(cy * img_h - ch / 2.0))))
        return (x0, y0, x0 + cw, y0 + ch)

    # Union bounding box enclosing every detected face plus headroom/side/chin padding
    min_x = min(f["x"] - f["w"] * pad_x for f in faces)
    max_x = max(f["x"] + f["w"] * (1.0 + pad_x) for f in faces)
    min_y = min(f["y"] - f["h"] * pad_top for f in faces)
    max_y = max(f["y"] + f["h"] * (1.0 + pad_bottom) for f in faces)

    ux0 = max(0.0, min_x)
    ux1 = min(float(img_w), max_x)
    uy0 = max(0.0, min_y)
    uy1 = min(float(img_h), max_y)

    # If the padded union of all faces exceeds the crop window, refuse to slice any face
    if (ux1 - ux0) > cw or (uy1 - uy0) > ch:
        return None

    ucx = (ux0 + ux1) * 0.5
    ucy = (uy0 + uy1) * 0.5
    x0 = int(round(ucx - cw * 0.5))
    y0 = int(round(ucy - ch * 0.5))

    # Clamp while guaranteeing ux0..ux1 and uy0..uy1 remain strictly inside
    x0 = max(0, min(img_w - cw, x0))
    y0 = max(0, min(img_h - ch, y0))
    if x0 > ux0:
        x0 = max(0, int(ux0))
    if x0 + cw < ux1:
        x0 = min(img_w - cw, int(np.ceil(ux1 - cw)))
    if y0 > uy0:
        y0 = max(0, int(uy0))
    if y0 + ch < uy1:
        y0 = min(img_h - ch, int(np.ceil(uy1 - ch)))

    if x0 > ux0 or x0 + cw < ux1 or y0 > uy0 or y0 + ch < uy1:
        return None
    return (x0, y0, x0 + cw, y0 + ch)


def smart_frame_16x9(
    img: Image.Image,
    faces: list[dict[str, float]],
    target_w: int = 1920,
    target_h: int = 1080,
) -> tuple[Image.Image, str]:
    """
    Frame any image to target_w x target_h without cropping any detected face.
    Returns (image, mode) where mode is 'cover' or 'framed'.
    """
    sw, sh = img.size
    is_portrait = sh > sw * 1.05
    center = saliency_center(img) if not faces else (0.5, 0.45)
    box = None if is_portrait else compute_safe_crop_box(sw, sh, faces, target_w, target_h, fallback_center=center)
    if box is not None:
        return img.crop(box).resize((target_w, target_h), Image.Resampling.LANCZOS), "cover"

    # Framed layout over softly blurred darkened duplicate background
    bg_box = compute_safe_crop_box(sw, sh, [], target_w, target_h, fallback_center=(0.5, 0.5))
    bg = img.crop(bg_box).resize((target_w, target_h), Image.Resampling.BILINEAR) if bg_box else img.resize((target_w, target_h), Image.Resampling.BILINEAR)
    bg = ImageEnhance.Brightness(bg.filter(ImageFilter.GaussianBlur(34))).enhance(0.75)
    canvas = bg.convert("RGBA")

    margin_x = int(round(target_w * 0.08))
    margin_y = int(round(target_h * 0.045))
    scale = min((target_w - margin_x * 2) / float(sw), (target_h - margin_y * 2) / float(sh))
    fg = img.resize((max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))), Image.Resampling.LANCZOS)
    border = 12
    card = Image.new("RGBA", (fg.width + border * 2, fg.height + border * 2), (252, 250, 246, 255))
    card.paste(fg, (border, border))

    px, py = (target_w - card.width) // 2, (target_h - card.height) // 2
    shd = Image.new("RGBA", (card.width + 44, card.height + 44), (0, 0, 0, 0))
    ImageDraw.Draw(shd).rectangle([22, 26, 22 + card.width, 26 + card.height], fill=(0, 0, 0, 105))
    shd = shd.filter(ImageFilter.GaussianBlur(14))
    canvas.alpha_composite(shd, (px - 22, py - 22))
    canvas.alpha_composite(card, (px, py))
    return canvas.convert("RGB"), "framed"


def estimate_noise_sigma(img: Image.Image) -> float:
    """Fast Immerkaer-style Laplacian residual noise estimate (for Privacy Mode denoise triggers)."""
    sm = img.copy()
    sm.thumbnail((512, 512), Image.Resampling.BILINEAR)
    gray = cv2.cvtColor(np.asarray(sm.convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32)
    if gray.shape[0] < 8 or gray.shape[1] < 8:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    conv = cv2.filter2D(gray, cv2.CV_32F, kernel)
    h, w = gray.shape
    sigma = float(np.sum(np.abs(conv[1:-1, 1:-1])) * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2)))
    return round(sigma, 3)


def gentle_denoise_photo(img: Image.Image, h: float = 4.5, h_color: float = 4.5) -> Image.Image:
    """Apply mild non-ML denoising AFTER downscaling to output size (never on 50 MP originals)."""
    arr = np.asarray(img.convert("RGB"))
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    out = cv2.fastNlMeansDenoisingColored(bgr, None, h, h_color, 7, 21)
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
