"""Cache-keyed still/video processing, non-ML denoising, trim merging, validation, and cosine music dips."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from framing import FaceDetector, estimate_noise_sigma, gentle_denoise_photo, smart_frame_16x9
from media_utils import atomic_write_json, compute_cache_key, load_image_rgb, run_cmd


def merge_trims(
    review_decisions: dict[str, Any],
    existing_trims: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """
    Seed video_trims.json from review_decisions.json video_overrides.
    Explicit entries in existing_trims take precedence per field.
    """
    merged: dict[str, dict[str, Any]] = {}
    rev_ov = review_decisions.get("video_overrides") or {}
    all_ids = set(rev_ov.keys()) | set(existing_trims.keys())
    for cid in sorted(all_ids):
        base = dict(rev_ov.get(cid) or {})
        override = existing_trims.get(cid) or {}
        base.update(override)
        merged[cid] = base
    return merged


def should_skip_auto_grade(path: Path) -> bool:
    """Preserve already-graded exports (-LR, _edited, DSLR renders) and tiny PNGs."""
    name = path.stem
    if "-LR" in name or "_edited" in name.lower() or name.startswith("DSC"):
        return True
    if path.suffix.lower() == ".png":
        try:
            with Image.open(path) as im:
                return min(im.size) < 600
        except OSError:
            return True
    return False


def build_lightcraft_cmd(
    lightcraft_cli: str,
    src_path: Path | str,
    out_jpg: Path | str,
    nr_luminance: int = 0,
    nr_color: int = 0,
    vignette: float = 0.0,
    straighten: bool = False,
) -> list[str]:
    """
    Build a safe LightCraft CLI argument list using ONLY non-ML develop controls.
    Never invokes enhance.denoise, denoise.models.*, or denoise.queue.
    """
    cmd = [lightcraft_cli, "run", "--import", str(src_path), "develop.auto"]
    if straighten:
        cmd.append("crop.autoStraighten")
    if nr_luminance > 0:
        cmd.extend(["develop.set", f"control=detail.nrLuminance", f"value={min(100, max(0, int(nr_luminance)))}"])
    if nr_color > 0:
        cmd.extend(["develop.set", f"control=detail.nrColor", f"value={min(100, max(0, int(nr_color)))}"])
    if vignette != 0.0:
        v = max(-100.0, min(100.0, float(vignette)))
        cmd.extend(["develop.set", "control=vignette.amount", f"value={v:.1f}"])
    cmd.extend(["app.export", f"path={out_jpg}", "shortEdge=1080", "dontEnlarge=true"])
    return cmd


def _gentle_pillow_grade(img: Image.Image) -> Image.Image:
    out = ImageOps.autocontrast(img, cutoff=0.3)
    out = ImageEnhance.Color(out).enhance(1.05)
    out = ImageEnhance.Contrast(out).enhance(1.03)
    return ImageEnhance.Sharpness(out).enhance(1.05)


def build_still_asset(
    item: dict[str, Any],
    out_png: Path,
    cache_index_path: Path,
    detector: FaceDetector,
    lightcraft_cli: Optional[str] = None,
    target_w: int = 1920,
    target_h: int = 1080,
    iso_denoise_threshold: int = 800,
    noise_sigma_threshold: float = 4.5,
) -> dict[str, Any]:
    """Build cache-keyed 1080p PNG still with optional non-ML denoise and subject-safe framing."""
    src = Path(item["path"])
    stat = src.stat()
    iso = item.get("iso") or 0
    needs_denoise = bool(item.get("denoise")) or iso >= iso_denoise_threshold or float(item.get("noise_sigma") or 0.0) >= noise_sigma_threshold
    skip_grade = should_skip_auto_grade(src)
    key = compute_cache_key({
        "kind": "still",
        "src": str(src),
        "size": stat.st_size,
        "mtime": int(stat.st_mtime),
        "tw": target_w,
        "th": target_h,
        "denoise": needs_denoise,
        "skip_grade": skip_grade,
        "lc": bool(lightcraft_cli),
    })
    cache_idx = json.loads(cache_index_path.read_text(encoding="utf-8")) if cache_index_path.exists() else {}
    if out_png.exists() and cache_idx.get(str(out_png)) == key:
        return {"status": "cached", "fallback": False, "denoised": needs_denoise, "cache_key": key}

    used_lc = False
    used_fallback = False
    img: Optional[Image.Image] = None
    tmp_lc = out_png.parent / f"_lc_{key}.jpg"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not skip_grade and lightcraft_cli and src.suffix.lower() in (".jpg", ".jpeg"):
            nr_l = 16 if needs_denoise else 0
            nr_c = 20 if needs_denoise else 0
            cmd = build_lightcraft_cmd(lightcraft_cli, src, tmp_lc, nr_luminance=nr_l, nr_color=nr_c)
            r = run_cmd(cmd, timeout=45.0)
            if r.returncode == 0 and tmp_lc.exists() and tmp_lc.stat().st_size > 10_000:
                with Image.open(tmp_lc) as lc_im:
                    img = lc_im.convert("RGB")
                used_lc = True
            else:
                used_fallback = True
    finally:
        try:
            if tmp_lc.exists():
                tmp_lc.unlink()
        except OSError:
            pass

    if img is None:
        img = load_image_rgb(src)
        if not skip_grade:
            img = _gentle_pillow_grade(img)

    faces = detector.detect_boxes(img)
    framed, mode = smart_frame_16x9(img, faces, target_w=target_w, target_h=target_h)
    if needs_denoise and not used_lc and not skip_grade:
        if estimate_noise_sigma(framed) >= noise_sigma_threshold or iso >= iso_denoise_threshold or item.get("denoise"):
            framed = gentle_denoise_photo(framed)
    framed.save(out_png, "PNG")

    cache_idx[str(out_png)] = key
    atomic_write_json(cache_index_path, cache_idx)
    return {"status": "built", "mode": mode, "fallback": used_fallback, "denoised": needs_denoise, "cache_key": key}


def build_video_clip_cmd(
    src_path: Path | str,
    out_mp4: Path | str,
    start_s: float,
    end_s: float,
    source_duration: float,
    orientation: str = "landscape",
    has_audio: bool = True,
    muted: bool = False,
    denoise: bool = False,
    highpass: bool = False,
    audio_denoise: bool = False,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
) -> list[str]:
    """Build a safe FFmpeg command list with -ss BEFORE -i, conditional hqdn3d, and gentle adaptive afftdn."""
    if start_s < 0 or end_s <= start_s:
        raise ValueError(f"Invalid trim window: start_s={start_s}, end_s={end_s}")
    if source_duration > 0 and end_s > source_duration + 0.05:
        raise ValueError(f"Trim end {end_s}s exceeds source duration {source_duration}s")
    dur = end_s - start_s

    denoise_f = ",hqdn3d=1.5:1.5:6:6" if denoise else ""
    if orientation == "portrait":
        vf = (
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},"
            f"boxblur=28:5,eq=brightness=-0.15:saturation=0.82[bgb];"
            f"[fg]scale=-2:{height - 40}:force_original_aspect_ratio=decrease{denoise_f},"
            f"eq=contrast=1.03:saturation=1.05[fgc];"
            f"[bgb][fgc]overlay=(W-w)/2:(H-h)/2,fps={fps},format=yuv420p[vout]"
        )
    else:
        vf = (
            f"[0:v]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height}{denoise_f},eq=contrast=1.03:saturation=1.05,"
            f"fps={fps},format=yuv420p[vout]"
        )

    fo = max(0.1, dur - 0.25)
    # Fast keyframe seeking: -ss BEFORE -i
    if has_audio and not muted:
        af_parts = ["aresample=48000", "aformat=channel_layouts=stereo"]
        if highpass:
            af_parts.append("highpass=f=80")
        if audio_denoise:
            af_parts.append("afftdn=nr=8:nf=-35:tn=1")
        af_parts.extend([
            "loudnorm=I=-16:TP=-1.5:LRA=11",
            "afade=t=in:st=0:d=0.22",
            f"afade=t=out:st={fo:.3f}:d=0.25",
        ])
        return [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{start_s:.3f}", "-t", f"{dur:.3f}", "-i", str(src_path),
            "-filter_complex", vf, "-map", "[vout]", "-map", "0:a",
            "-af", ",".join(af_parts),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart",
            str(out_mp4),
        ]
    return [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{start_s:.3f}", "-t", f"{dur:.3f}", "-i", str(src_path),
        "-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
        "-filter_complex", vf, "-map", "[vout]", "-map", "1:a", "-shortest",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart",
        str(out_mp4),
    ]


def apply_music_dips_db(
    wav_in: Path | str,
    wav_out: Path | str,
    dip_windows: list[tuple[float, float, float]],
    lead_s: float = 1.0,
    settle_s: float = 0.5,
) -> float:
    """
    Apply silky raised-cosine S-curve dips in dB space onto an unducked PCM16 WAV.
    dip_windows: list of (start_s, end_s, dip_db) where dip_db < 0 (e.g. -3.5).
    Returns minimum applied gain in dB.
    """
    with wave.open(str(wav_in), "rb") as w:
        params = w.getparams()
        sr = w.getframerate()
        ch = w.getnchannels()
        if w.getsampwidth() != 2:
            raise ValueError("apply_music_dips_db expects 16-bit PCM WAV input")
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, ch).astype(np.float32)

    n = data.shape[0]
    t = np.arange(n, dtype=np.float32) / float(sr)
    db_env = np.zeros(n, dtype=np.float32)

    for s0, s1, dip_db in dip_windows:
        if dip_db >= 0 or s1 <= s0:
            continue
        cur = np.zeros(n, dtype=np.float32)
        down_start, down_end = s0 - lead_s, s0 + settle_s
        up_start, up_end = s1 - settle_s, s1 + lead_s
        if down_end > down_start:
            m_dn = (t >= down_start) & (t < down_end)
            u = (t[m_dn] - down_start) / (down_end - down_start)
            cur[m_dn] = dip_db * 0.5 * (1.0 - np.cos(np.pi * u))
        m_hd = (t >= down_end) & (t <= up_start)
        cur[m_hd] = dip_db
        if up_end > up_start:
            m_up = (t > up_start) & (t <= up_end)
            u = (t[m_up] - up_start) / (up_end - up_start)
            cur[m_up] = dip_db * 0.5 * (1.0 + np.cos(np.pi * u))
        db_env = np.minimum(db_env, cur)

    gain = (10.0 ** (db_env / 20.0)).reshape(-1, 1)
    out = np.clip(np.round(data * gain), -32768, 32767).astype(np.int16)
    Path(wav_out).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_out), "wb") as w:
        w.setparams(params)
        w.writeframes(out.tobytes())
    return float(db_env.min()) if n else 0.0


def validate_plan(
    items: list[dict[str, Any]],
    excluded_paths: set[str],
    must_ids: set[str],
    forbidden_terms: tuple[str, ...] = (),
) -> None:
    """Validate timeline plan invariants; raises ValueError listing all violations (never sys.exit)."""
    errors: list[str] = []
    seen_paths: set[str] = set()
    used_ids: set[str] = set()

    for it in items:
        cid = str(it.get("id", ""))
        if cid:
            used_ids.add(cid)
        src = str(it.get("src_path") or it.get("path") or "")
        if src:
            if src in excluded_paths:
                errors.append(f"EXCLUDED PATH LEAKED: {cid} ({src})")
            if src in seen_paths and it.get("kind") not in ("title", "chapter", "outro"):
                errors.append(f"DUPLICATE PATH: {cid} ({src})")
            seen_paths.add(src)
            if it.get("check_exists") and not Path(src).exists():
                errors.append(f"MISSING SOURCE: {cid} ({src})")

        if it.get("kind") == "video" and "start_s" in it and "end_s" in it:
            s0, s1 = float(it["start_s"]), float(it["end_s"])
            sdur = float(it.get("source_duration") or 0.0)
            if s0 < 0 or s1 <= s0:
                errors.append(f"INVALID TRIM: {cid} ({s0}..{s1})")
            if sdur > 0 and s1 > sdur + 0.05:
                errors.append(f"TRIM PAST END: {cid} ({s1} > {sdur})")

        label = str(it.get("label") or "")
        for term in forbidden_terms:
            if term.lower() in label.lower():
                errors.append(f"FORBIDDEN LABEL '{term}': {cid} ({label})")

        dr = it.get("date_range")
        item_date = str(it.get("date") or "")
        if dr and item_date and not (dr[0] <= item_date <= dr[1]):
            errors.append(f"DATE OUT OF RANGE: {cid} ({item_date} not in {dr[0]}..{dr[1]})")

        if it.get("kind") == "collage":
            dates = [str(d) for d in it.get("member_dates", []) if d]
            if dates != sorted(dates):
                errors.append(f"COLLAGE ORDER: {cid} ({dates})")

    missing_must = must_ids - used_ids
    if missing_must:
        errors.append(f"MISSING MUST IDS: {sorted(missing_must)}")

    if errors:
        raise ValueError("Plan validation failed:\n  - " + "\n  - ".join(errors))
