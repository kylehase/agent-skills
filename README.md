# Agent Skills

Reusable, portable skills for Google Antigravity and local creative/engineering workflows.

## Skills

### [`photo-restoration`](skills/photo-restoration/SKILL.md)
Non-GenAI **vintage photo restoration** powered by local **LightCraft** and **PhotoCraft** CLIs:
- **Two enforced modes** (always asks before reading any image):
  - **Privacy Mode (`privacy`)**: Image never leaves your machine and is never viewed or uploaded by the AI. Driven purely by local numeric JSON telemetry + optional offline OpenCV YuNet face detection, cheek-skin diagnostics, neutral-patch discovery, and Sobel print-border detection.
  - **Standard Mode (`standard`)**: Local editing (zero GenAI modifications) combined with AI visual review of drafts and 100% zoom crops.
- **16-bit TIFF handoff**: `lightcraft-cli` (crop, curves, WB, HSL, vignette, film-defect healing, local masks, chroma NR) → lossless 16-bit TIFF → `photocraft-cli` (`reduceNoise` + single-pass `smartSharpen`).
- **Cross-platform discovery**: Auto-locates binaries on Windows, macOS, and Linux via `detect_tools.py` with zero hardcoded usernames or paths.

### [`highlight-video`](skills/highlight-video/SKILL.md)
Low-token, **zero-GenAI-on-media** workflow turning any local folder of images and videos (trips, events, sports, pets, products, portfolios, or personal milestones) into a cohesive, editable **FilmCraft** `.fcproj` timeline and 1080p30 MP4:
- **Two privacy modes** (required gate before opening any image/preview):
  - **Privacy Mode (`privacy`)**: Zero media leaves the PC; user reviews in an auto-saving local webpage (`review_server.py`, `127.0.0.1` only) and the agent reads only `review_decisions.json`.
  - **Standard Mode (`standard`)**: Raw full-res files stay local; agent inspects compact 5×5 contact sheets, filmstrips, card previews, and spot-check frames.
- **Bundled Python toolkit (`scripts/`)**: `media_utils.py` (safe `shell=False` runner, EXIF/filename/ffprobe timestamps, RAW+JPG pairing, screenshot filtering, atomic JSON), `framing.py` (YuNet full-face union-box crop with framed fallback + non-human saliency + noise estimation), `curate_cli.py`, `review_server.py` (HTTP `Range 206`, CSRF token, `textContent` XSS safety, atomic saves), `media_pipeline.py` (hash-keyed cache, non-ML LightCraft/FFmpeg denoising, validation, raised-cosine dB music dips), and `filmcraft_client.py` (canonical `audio`/`video`/`items` schema + `muted: bool` guard).
- **Starter docs**: Includes [SETUP.md](skills/highlight-video/SETUP.md) and a copy-paste [PROMPT.md](skills/highlight-video/PROMPT.md).

## Quick Setup

### Requirements
- [LightCraft](https://github.com/ArtCraft/LightCraft) (`lightcraft-cli` + `lightcraft`)
- [PhotoCraft](https://github.com/ArtCraft/PhotoCraft) (`photocraft-cli` + `photocraft`) — for `photo-restoration`
- [FilmCraft](https://github.com/ArtCraft/FilmCraft) (`filmcraft-cli` + `filmcraft`) & FFmpeg — for `highlight-video`
- Python 3.10+ with `pillow` and `numpy` (plus `opencv-python-headless` and `imagehash` for `highlight-video`)
- Optional (recommended for Privacy Mode): `opencv-python` + YuNet ONNX model (~232 KB, MIT):
  ```bash
  pip install opencv-python pillow numpy
  python skills/photo-restoration/scripts/setup_yunet.py
  ```

### Install Into Antigravity Global Skills
Copy (or symlink) any skill directory into `~/.gemini/config/skills/`:

**PowerShell (Windows):**
```powershell
Copy-Item -Recurse -Force ".\skills\photo-restoration" "$env:USERPROFILE\.gemini\config\skills\photo-restoration"
```

**macOS / Linux:**
```bash
cp -r ./skills/photo-restoration ~/.gemini/config/skills/photo-restoration
```

### Run Unit Tests
```bash
python -m unittest discover -s skills/photo-restoration/tests -v
python -m unittest discover -s skills/highlight-video/tests -v
```
