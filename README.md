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

## Quick Setup

### Requirements
- [LightCraft](https://github.com/ArtCraft/LightCraft) (`lightcraft-cli` + `lightcraft`)
- [PhotoCraft](https://github.com/ArtCraft/PhotoCraft) (`photocraft-cli` + `photocraft`)
- Python 3.10+ with `pillow` and `numpy`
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
```
