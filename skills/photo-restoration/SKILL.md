---
name: photo-restoration
description: >-
  Non-GenAI vintage photo restoration workflow using local LightCraft and PhotoCraft
  CLIs (16-bit TIFF handoff, per-channel dye-fade curve correction, HSL/masks,
  film defect healing, spatial noise reduction, halo-free sharpening, and
  optional offline OpenCV YuNet face/skin/neutral detection). Use this skill
  whenever the user asks to restore, color-correct, denoise, straighten, or
  enhance old, faded, or scanned vintage photographs without generative AI.
---

# Vintage Photo Restoration (Non-GenAI, LightCraft + PhotoCraft)

Restore old, faded, noisy, or scanned vintage photographs as if shot yesterday on a modern camera using **only classical/in-app tools** in local **LightCraft** and **PhotoCraft**. Never use external generative AI image editors or image-generation tools (only local in-app utilities like `spot.findDust` / `spot.findFilmDefects` / Smart Fill when appropriate).

## Mandatory Step 0: Ask the User Which Mode to Use

**Before calling `read_file` on any image or generating/viewing any preview**, ask the user to choose a mode (unless they already explicitly specified one in the current request):

1. **Privacy Mode (`privacy`)** — Strict local-only processing:
   - The image stays strictly on the local machine and is **only** analyzed by local scripts and apps (`analyze_image.py`, optional offline OpenCV YuNet face detection, `lightcraft-cli`, `photocraft-cli`).
   - **HARD RULE**: Do **NOT** call `read_file` (or any vision/upload/web tool) on the original image, intermediate exports, crops, comparison images, or final output. Never upload or transmit image pixels to the AI.
   - Drive all decisions from numeric JSON telemetry (`percentiles`, `clipping_pct`, `zones`, `faces`, `cheek_skin_rgb`, `neutral_candidates`, `noise_and_sharpness`, `spatial_falloff`, `develop.wbSample`, and optional user-supplied `(x, y)` landmark coordinates).
   - Optionally generate a side-by-side comparison image on disk **for the user to inspect locally** (never view it yourself).
2. **Standard Mode (`standard`)** — Local editing + AI visual review:
   - Same strict local-only editing (zero GenAI modifications), plus the AI **may** inspect the original, draft renders, 100% zoom crops, and before/after comparisons via `read_file` (which sends image content to the configured AI model for analysis).
   - Enables visual confirmation of neutral references, skin tone warmth, tilt/wire alignment, non-uniform wall casts, radial mask placement, and safe defect-healing bounds.

---

## Optimized Workflow

### 1. Discover Tools & Verify Environment
Run the portable discovery script first (works on Windows, macOS, and Linux):
```bash
python "<SKILL_DIR>/scripts/detect_tools.py"
```
Verify `lightcraft.cli`, `photocraft.cli`, `PIL`, and `numpy`. Optional `cv2` + local YuNet model (`scripts/setup_yunet.py`, ~232 KB MIT-licensed ONNX model) enables offline 5-landmark face detection, cheek-skin diagnostics, Sobel border refinement, and face-masked falloff telemetry. Never run `setup_yunet.py` automatically during Privacy Mode restoration—only as an explicit one-time install step.

### 2. Copy Original Safely (Non-Destructive)
- Leave the user's original file **100% untouched**.
- Save outputs beside the original with a `-restored` suffix (e.g., `<stem>-restored.jpg`) or at the user's requested path.
- Keep scratch JSONL scripts, LightCraft libraries, and drafts inside a temporary/scratch directory.

### 3. Diagnose Locally (Quantitative + Optional Offline CV)
Always run the local-only analyzer first (works identically in both modes):
```bash
python "<SKILL_DIR>/scripts/analyze_image.py" "<source>" -o "<scratch>/analysis_before.json"
```
Optional flags:
- `--crop-rect X0 Y0 X1 Y1` to override auto-detected border bounds
- `--sample name:x:y[:radius_px]` (repeatable) to inspect specific patches numerically
- `--yunet-model PATH` to point at an explicit local `face_detection_yunet_2023mar.onnx`
- `--no-cv` to disable OpenCV face detection

Review the JSON output for:
- `border_detection` (`has_border`, `method`, `suggested_rect`, `suggested_angle_deg`)
- `faces` (offline detected bounding boxes, 5 landmarks, `cheek_skin_rgb`, `skin_diagnosis`, ready-to-use `radial_mask`, and `torso_below_hint`)
- `neutral_candidates` (top 5 smooth, bright, low-chroma patches outside faces—likely white walls, curbs, shirts, or concrete!)
- `diagnosis.archetypes` (`magenta_shadow_fade`, `yellow_amber_blue_fade`, `cyan_red_fade`, `low_contrast_haze`)
- `clipping_pct`, `zones`, `noise_and_sharpness`, `spatial_falloff` (`faces_excluded: true` when faces are detected)
- `diagnosis.recommended_start` (conservative curves, WB, NR, vignette, `face_masks`, and PhotoCraft defaults)

**Standard Mode only**: Read the original image via `read_file` (`MediaResolution: "high"`) to visually confirm neutral references, tilt lines, dust/specks, and safe regions for local masks and `spot.findFilmDefects`.

**Privacy Mode only**: Never open the image via `read_file`. Use `faces`, `neutral_candidates`, and `develop.wbSample` to target masks and white balance automatically—and optionally ask the user if they want to confirm or supply `(x, y)` coordinates for any special area.

### 4. Stage 1 — LightCraft Restoration Script (JSONL)
Consult [restoration_recipes.md](./references/restoration_recipes.md) for verified schemas, curve recipes, and dye-fade fixes.

Write `<scratch>/restore_lc.jsonl` covering:
1. **Crop & Straighten**: Try `crop.toFilmFrame` on film-strip scans; otherwise use `crop.set` with `suggested_rect` and `suggested_angle_deg`.
2. **White Balance & Per-Channel RGB Curves**: Neutralize nonlinear dye fade across shadows, midtones, and highlights. Protect the Red toe (`<= 0.05`) on dark hair/clothing to prevent greenish-black clipping, and avoid stacking extreme `wb.temp` (`<4900K`) on top of steep Blue curves.
3. **HSL Mixer & Shadow Calibration**: Remove residual purple/magenta in shadows/walls, warm pink skin toward natural peach (`red.hue`, `orange.lum/sat`), restore foliage greens/yellows, and neutralize deep shadows (`calibration.shadowsTint`).
4. **Tone, Presence & Corner Falloff**: Recover dynamic range (`highlights`, `shadows`, `whites`, `blacks`, `dehaze`, gentle `clarity`), keep `texture <= 0` on grainy scans, and lift uneven corners via `vignette.amount` or linear gradient masks.
5. **Film Defect / Dust Removal**: Use `spot.findDust` or scoped `spot.findFilmDefects` on smooth areas (walls, sky, or `torso_below_hint` when clearly bare skin)—avoid eyes, lips, foliage, artwork, and patterns.
6. **Local Masks (`mask.add` + `mask.adjust`)**: Apply the analyzer's per-face `face_masks` (or visually refined masks in Standard Mode) to keep skin tones healthy and crisp independently of cooler neutral backgrounds, skies/water, grass, or dark corners.
7. **Color Noise Reduction Only**: Set strong `detail.nrColor` (especially when stretching a faded Blue channel), moderate `detail.nrLuminance`, and **`detail.sharpenAmount: 0`** so PhotoCraft handles the single final sharpening pass without double-sharpening halos.

### 5. Run the 2-Stage Pipeline (16-Bit TIFF Handoff)
Always invoke via the cross-platform runner (prevents shell quoting bugs and avoids 8-bit banding during heavy channel recovery):
```bash
# Fast draft pass (long edge 1600px)
python "<SKILL_DIR>/scripts/restore_pipeline.py" "<source>" \
  --lc-script "<scratch>/restore_lc.jsonl" \
  --long-edge 1600 \
  --quality 92 \
  -o "<scratch>/draft.jpg"
```
Tune iteratively (typically 1–3 fast drafts):
- Re-measure after every pass:
  ```bash
  python "<SKILL_DIR>/scripts/analyze_image.py" "<source>" --compare "<scratch>/draft.jpg" -o "<scratch>/compare.json"
  ```
- **Privacy Mode**: Check `after.faces[*].cheek_skin_rgb`, `after.faces[*].skin_diagnosis`, `after.neutral_candidates`, `after.clipping_pct`, `after.zones`, and `after.noise_and_sharpness` using the numeric troubleshooting guide in [restoration_recipes.md](./references/restoration_recipes.md#4-privacy-mode-numeric-troubleshooting-guide).
- **Standard Mode**: Also inspect the draft and a 100% zoom crop (`build_comparison.py`) via `read_file` to catch subtle casts, skin tone shifts, halos, waxy denoise, or tilt issues.

### 6. Full-Resolution Final Export (16-Bit TIFF → PhotoCraft)
Once tuned, render at **full native cropped resolution** with a persistent editable LightCraft library (and optional `.pcraft` file):
```bash
python "<SKILL_DIR>/scripts/restore_pipeline.py" "<source>" \
  --lc-script "<scratch>/restore_lc.jsonl" \
  --library "<scratch>/lc_library" \
  --bit-depth 16 \
  --quality 95 \
  -o "<output_restored_jpg>"
```
Generate a side-by-side before/after comparison for user review:
```bash
python "<SKILL_DIR>/scripts/build_comparison.py" "<source>" "<output_restored_jpg>" \
  --crop-rect X0 Y0 X1 Y1 \
  -o "<scratch>/before_after.jpg"
```
- **Standard Mode**: Inspect `<scratch>/before_after.jpg` (and optional `--zoom-out` 100% crop) to verify final quality.
- **Privacy Mode**: Provide the local file path so **the user** can inspect it—do **not** open it via `read_file`.

### 7. Open Result for Live Inspection & Report
Launch LightCraft (with the editable library) and/or PhotoCraft (with the exported image) so the user can inspect and tweak live. Report:
- Clickable links to the original, restored export, editable LightCraft library, JSONL recipe, and (if generated) local comparison image
- Active mode used (`privacy` or `standard`)
- Concise before → after table of objective metrics (RGB neutral/skin/shadow deltas, clipping, dynamic span, noise reduction, defect counts)
- Honest note on any remaining optical focus limits or specks that would require manual brush retouching.

## Scripts & References
- [detect_tools.py](./scripts/detect_tools.py) — Cross-platform LightCraft/PhotoCraft + OpenCV/YuNet discovery
- [setup_yunet.py](./scripts/setup_yunet.py) — Optional one-time downloader for the 232 KB MIT-licensed YuNet ONNX model
- [analyze_image.py](./scripts/analyze_image.py) — Local-only numeric JSON analyzer + offline CV face/skin/neutral/border detector (safe in Privacy Mode)
- [restore_pipeline.py](./scripts/restore_pipeline.py) — 16-bit TIFF LightCraft → PhotoCraft orchestrator
- [build_comparison.py](./scripts/build_comparison.py) — Side-by-side before/after & 100% zoom crop builder
- [restoration_recipes.md](./references/restoration_recipes.md) — Verified CLI schemas, dye-fade recipes, Privacy Mode tuning guide
