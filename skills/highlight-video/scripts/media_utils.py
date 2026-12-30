"""Shared safe I/O, metadata, RAW-pair, screenshot, font, and caching helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, Optional

from PIL import Image, ImageFont, ImageOps

PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".webp", ".dng", ".cr2", ".arw", ".nef"}
RAW_EXTS = {".dng", ".cr2", ".arw", ".nef"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".avi"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".aac"}

_DT_PATTERNS: list[tuple[re.Pattern[str], bool]] = [
    (re.compile(r"PXL_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})"), True),
    (re.compile(r"vlcsnap-(\d{4})-(\d{2})-(\d{2})-(\d{2})h(\d{2})m(\d{2})s"), False),
    (re.compile(r"(?:IMG|VID|MVIMG)_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})"), False),
    (re.compile(r"(?<!\d)(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})(?!\d)"), False),
    (re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})[ _T](\d{2})[-:](\d{2})[-:](\d{2})(?!\d)"), False),
]

_SCREENSHOT_RE = re.compile(r"(?:^|[_ -])(screenshot|screen[_ -]?shot|scr_)", re.IGNORECASE)
_COMMON_PHONE_SIZES = {
    (1080, 1920), (1080, 2160), (1080, 2280), (1080, 2340), (1080, 2400),
    (1125, 2436), (1170, 2532), (1179, 2556), (1242, 2688), (1284, 2778),
    (1290, 2796), (1440, 2560), (1440, 2960), (1440, 3040), (1440, 3120),
    (1440, 3200), (750, 1334), (828, 1792),
}

_FONT_CANDIDATES_REGULAR = [
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\georgia.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_FONT_CANDIDATES_BOLD = [
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\georgiab.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def parse_tz_offset(tz_str: str) -> timezone:
    """Parse an offset like '+09:00', '-10:00', 'UTC+9', or 'Z' into a timezone."""
    s = tz_str.strip().upper()
    if s in ("Z", "UTC", "GMT", ""):
        return timezone.utc
    s = s.removeprefix("UTC").removeprefix("GMT")
    m = re.fullmatch(r"([+-])(\d{1,2})(?::?(\d{2}))?", s)
    if not m:
        raise ValueError(f"Unsupported timezone offset: {tz_str!r} (expected e.g. +09:00 or -10:00)")
    sign = 1 if m.group(1) == "+" else -1
    hours = int(m.group(2))
    mins = int(m.group(3) or "0")
    if hours > 14 or mins >= 60:
        raise ValueError(f"Out-of-range timezone offset: {tz_str!r}")
    return timezone(timedelta(hours=sign * hours, minutes=sign * mins))


def run_cmd(args: list[str], timeout: float = 60.0, check: bool = False) -> subprocess.CompletedProcess[str]:
    """Run an external command safely via argument list (never shell=True)."""
    if not args or not isinstance(args, list):
        raise ValueError("args must be a non-empty list of strings")
    return subprocess.run(
        args,
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=check,
    )


def ffprobe_info(path: Path | str, timeout: float = 30.0) -> dict[str, Any]:
    """Return parsed ffprobe JSON metadata for a media file."""
    r = run_cmd(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        timeout=timeout,
    )
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"ffprobe failed for {path}: {r.stderr.strip()[-300:]}")
    return json.loads(r.stdout)


def dms_to_deg(dms: Any, ref: str) -> Optional[float]:
    """Convert EXIF DMS tuple + hemisphere ref to signed decimal degrees."""
    try:
        d, m, s = (float(x) for x in dms)
        val = d + m / 60.0 + s / 3600.0
        if ref in ("S", "W"):
            val = -val
        return round(val, 6)
    except (TypeError, ValueError):
        return None


def parse_exif_meta(img: Image.Image, local_tz: timezone) -> dict[str, Any]:
    """Extract capture timestamp, ISO, camera Make/Model, and optional GPS from EXIF."""
    out: dict[str, Any] = {"dt": None, "iso": None, "camera_make": "", "camera_model": "", "gps": None}
    try:
        exif = img.getexif()
    except Exception:
        return out
    if not exif:
        return out

    out["camera_make"] = str(exif.get(271) or "").strip()
    out["camera_model"] = str(exif.get(272) or "").strip()

    raw_dt = exif.get(36867) or exif.get(36868) or exif.get(306)
    if raw_dt:
        try:
            dt = datetime.strptime(str(raw_dt).strip(), "%Y:%m:%d %H:%M:%S")
            out["dt"] = dt.replace(tzinfo=local_tz)
        except ValueError:
            pass

    try:
        sub = exif.get_ifd(34665)
        if sub:
            iso = sub.get(34855) or sub.get(34864)
            if isinstance(iso, (int, float)):
                out["iso"] = int(iso)
            if out["dt"] is None:
                sdt = sub.get(36867) or sub.get(36868)
                if sdt:
                    out["dt"] = datetime.strptime(str(sdt).strip(), "%Y:%m:%d %H:%M:%S").replace(tzinfo=local_tz)
    except (KeyError, ValueError, TypeError):
        pass

    try:
        gps = exif.get_ifd(34853)
        if gps and 2 in gps and 4 in gps:
            lat = dms_to_deg(gps[2], str(gps.get(1, "N")))
            lon = dms_to_deg(gps[4], str(gps.get(3, "E")))
            if lat is not None and lon is not None:
                out["gps"] = [lat, lon]
    except (KeyError, ValueError, TypeError):
        pass

    return out


def parse_filename_datetime(name: str, local_tz: timezone) -> Optional[datetime]:
    """Parse capture datetime from common camera/phone/epoch filename patterns."""
    for pat, is_utc in _DT_PATTERNS:
        m = pat.search(name)
        if m:
            try:
                y, mo, d, H, M, S = (int(x) for x in m.groups())
                tz = timezone.utc if is_utc else local_tz
                return datetime(y, mo, d, H, M, S, tzinfo=tz).astimezone(local_tz)
            except ValueError:
                continue
    m = re.match(r"^(\d{10})(\d{3})?\D", name)
    if m:
        try:
            ts = int(m.group(1))
            if 946684800 <= ts <= 2524608000:  # 2000..2050
                return datetime.fromtimestamp(ts, tz=local_tz)
        except (ValueError, OSError):
            pass
    return None


def parse_ffprobe_datetime(info: dict[str, Any], local_tz: timezone) -> Optional[datetime]:
    """Extract creation_time from ffprobe metadata and convert to local_tz."""
    tags = (info.get("format") or {}).get("tags") or {}
    ct = tags.get("creation_time") or tags.get("com.apple.quicktime.creationdate")
    if not ct:
        return None
    try:
        dt = datetime.fromisoformat(str(ct).strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(local_tz)
    except ValueError:
        return None


def resolve_timestamp(
    name: str,
    exif_dt: Optional[datetime],
    probe_dt: Optional[datetime],
    mtime_ts: float,
    local_tz: timezone,
    valid_years: tuple[int, int] = (1995, 2035),
) -> tuple[datetime, str]:
    """Resolve best capture datetime with sanity check against reset/copy timestamps."""
    min_y, max_y = valid_years
    fn_dt = parse_filename_datetime(name, local_tz)

    if exif_dt is not None and min_y <= exif_dt.year <= max_y:
        return exif_dt, "exif"
    if probe_dt is not None and min_y <= probe_dt.year <= max_y:
        return probe_dt, "ffprobe"
    if fn_dt is not None and min_y <= fn_dt.year <= max_y:
        return fn_dt, "filename"
    if exif_dt is not None:
        return exif_dt, "exif_outlier"
    if probe_dt is not None:
        return probe_dt, "ffprobe_outlier"
    return datetime.fromtimestamp(mtime_ts, tz=local_tz), "mtime"


def is_screenshot(name: str, width: int, height: int, has_camera_exif: bool) -> bool:
    """Heuristically detect phone/desktop screenshots without relying on vision models."""
    if _SCREENSHOT_RE.search(name):
        return True
    if not has_camera_exif and Path(name).suffix.lower() in (".png", ".jpg", ".jpeg"):
        lo, hi = sorted((int(width), int(height)))
        if (lo, hi) in _COMMON_PHONE_SIZES:
            return True
    return False


def pair_raw_jpg(paths: Iterable[Path]) -> tuple[list[Path], list[Path], list[Path]]:
    """Split media paths into (primary_images, skipped_paired_raws, standalone_raws)."""
    non_raw_stems: set[str] = set()
    pixel_prefixes: set[str] = set()
    pxl_re = re.compile(r"^(PXL_\d{8}_\d{9})")
    all_paths = list(paths)

    for p in all_paths:
        ext = p.suffix.lower()
        if ext in PHOTO_EXTS and ext not in RAW_EXTS:
            non_raw_stems.add(f"{p.parent.as_posix().lower()}::{p.stem.lower()}")
            m = pxl_re.match(p.name)
            if m:
                pixel_prefixes.add(m.group(1))

    primary: list[Path] = []
    skipped_raws: list[Path] = []
    standalone_raws: list[Path] = []
    for p in all_paths:
        ext = p.suffix.lower()
        if ext not in PHOTO_EXTS:
            continue
        if ext not in RAW_EXTS:
            primary.append(p)
            continue
        stem_key = f"{p.parent.as_posix().lower()}::{p.stem.lower()}"
        m = pxl_re.match(p.name)
        is_paired = stem_key in non_raw_stems or (m is not None and m.group(1) in pixel_prefixes)
        if is_paired:
            skipped_raws.append(p)
        else:
            standalone_raws.append(p)
    return primary, skipped_raws, standalone_raws


def load_image_rgb(path: Path | str, timeout: float = 45.0) -> Image.Image:
    """Load an image into RGB with EXIF transpose; decode tiled HEIC/RAW via ffmpeg without -vf scale."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".jpg", ".jpeg", ".png", ".webp"):
        with Image.open(p) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(p), "-frames:v", "1", "-q:v", "2", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
        shell=False,
        capture_output=True,
        timeout=timeout,
    )
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"ffmpeg image decode failed for {p}: {r.stderr.decode('utf-8', 'replace')[-250:]}")
    with Image.open(BytesIO(r.stdout)) as im:
        im.load()
        return im.convert("RGB")


def compute_cache_key(payload: dict[str, Any]) -> str:
    """Return a stable 16-hex SHA-256 cache key for asset invalidation."""
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def atomic_write_json(path: Path | str, data: Any) -> None:
    """Atomically write JSON via same-directory temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=float)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def get_font(size: int, bold: bool = False, font_path: Optional[str] = None) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a requested or system TrueType font with safe default fallback."""
    candidates = ([font_path] if font_path else []) + (_FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REGULAR)
    for cand in candidates:
        if cand and Path(cand).exists():
            try:
                return ImageFont.truetype(cand, size)
            except OSError:
                continue
    return ImageFont.load_default()
