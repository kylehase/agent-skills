# Photo Restoration Recipes & Tool Reference

Verified command schemas, color-science recipes, and troubleshooting notes for **LightCraft** and **PhotoCraft** (no external GenAI).

## 1. Verified LightCraft Commands (JSONL Format)

Always pass LightCraft commands via `--script <file.jsonl>` (one JSON object per line) to avoid shell quote-stripping—especially in Windows PowerShell 5.1.

### Crop & Frame Detection
```json
{"command":"crop.toFilmFrame","params":{"margin":0.5,"method":"auto"}}
{"command":"crop.set","params":{"rect":[0.036,0.056,0.953,0.905],"angle":-0.25}}
```
- `rect` is `[x0, y0, x1, y1]` normalized `0..1` inside the straightened frame.
- `crop.toFilmFrame` works best on scans showing film strip borders/sprockets; flatbed print scans often return no distinct frame, so fall back to `analyze_image.py`'s `border_detection`.

### White Balance Sampling & Adjustment
```json
{"command":"develop.wbSample","params":{"x":0.52,"y":0.18,"size":51}}
{"command":"develop.wbPick","params":{"x":0.52,"y":0.18,"size":51}}
{"command":"develop.set","params":{"values":{"wb.temp":5220,"wb.tint":-14}}}
```
- `develop.wbSample` is read-only and returns `{rgb: [r, g, b]}` in percent `0..100` before exposure/tone (ideal in **Privacy Mode** when the user supplies coordinates of a neutral wall/shirt/concrete patch!).
- **Pitfall**: Don't stack aggressive `wb.temp` swings (e.g., `<4900K`) *on top of* steep Blue curves—this clips Red and turns sunlit skin/concrete cyan.

### Per-Channel Tone Curves
```json
{"command":"develop.curve","params":{"channel":"red","points":[[0.045,0.0],[0.22,0.19],[0.50,0.50],[0.76,0.87],[1.0,1.0]]}}
{"command":"develop.curve","params":{"channel":"green","points":[[0.025,0.0],[0.22,0.24],[0.50,0.545],[0.76,0.875],[1.0,1.0]]}}
{"command":"develop.curve","params":{"channel":"blue","points":[[0.048,0.0],[0.22,0.19],[0.50,0.475],[0.76,0.86],[1.0,1.0]]}}
```
- Channels: `master`, `red`, `green`, `blue`.
- Points are `[[x, y], ...]` normalized `0..1` in tone-mapped space.

### Core Develop Controls
- **Light**: `light.exposure` (`-5..5`), `light.contrast`, `light.highlights`, `light.shadows`, `light.whites`, `light.blacks` (`-100..100`)
- **Color**: `color.vibrance`, `color.saturation`, `mixer.<color>.hue|sat|lum` (`red`, `orange`, `yellow`, `green`, `aqua`, `blue`, `purple`, `magenta`)
- **Calibration**: `calibration.shadowsTint` (great for removing subtle maroon/green tints in deepest shadows!)
- **Grading**: `grading.shadows|midtones|highlights|global.hue|sat|lum`
- **Presence**: `effects.dehaze`, `effects.clarity`, `effects.texture` (keep `texture <= 0` on grainy scans!)
- **Vignette**: `vignette.amount` (`+` lifts dark vintage corners), `vignette.midpoint`, `vignette.feather`
- **Detail**: `detail.nrColor`, `detail.nrLuminance`, `detail.nrDetail`, `detail.sharpenAmount`, `detail.sharpenRadius`, `detail.sharpenMasking`
  - **Optimization**: When handing off to PhotoCraft, set `detail.sharpenAmount: 0` in LightCraft and let PhotoCraft `smartSharpen` do the single final sharpening pass (prevents double-sharpening halos).

### Defect & Dust Healing
```json
{"command":"spot.findDust","params":{"sensitivity":50,"add":true}}
{"command":"spot.findFilmDefects","params":{"area":{"x0":0.38,"y0":0.26,"x1":0.66,"y1":0.47},"sensitivity":70,"add":true}}
```
- `area` must be `"crop"` or `{x0, y0, x1, y1}` (numbers `0..1`).
- Prefer scoping `spot.findFilmDefects` to smooth skin/sky/wall regions so it doesn't mistakenly heal fine artwork, foliage, eyes, or patterned fabric.

### Local Masks
```json
{"command":"mask.add","params":{"kind":"radial","name":"Subject Skin","center":[0.52,0.32],"rx":0.16,"ry":0.24,"feather":68}}
{"command":"mask.adjust","params":{"values":{"exposure":0.06,"temp":14,"tint":8,"clarity":8,"sharpness":20,"texture":-6,"saturation":6}}}
{"command":"mask.add","params":{"kind":"linear","name":"Upper Corner Lift","start":[0.0,0.0],"end":[0.35,0.35]}}
{"command":"mask.adjust","params":{"values":{"exposure":0.16,"temp":-6,"tint":-4}}}
```
- `mask.add` kinds: `brush`, `linear`, `radial`, `sky`, `subject`, `background`, `luminanceRange`, `colorRange`.
- `mask.adjust` keys: `exposure`, `contrast`, `highlights`, `shadows`, `whites`, `blacks`, `temp`, `tint`, `texture`, `clarity`, `dehaze`, `hue`, `saturation`, `sharpness`, `noise`, `amount`.

---

## 2. Verified PhotoCraft Commands (Finishing Pass)

Invoke via `restore_pipeline.py` (uses Python `subprocess.run` with exact argv JSON so quoting works identically on Windows, macOS, and Linux).

- **Reduce Noise**:
  `filter.noise.reduceNoise`: `{"strength": 0..10 (default 6), "preserveDetails": 0..100 (60), "reduceColorNoise": 0..100 (45), "sharpenDetails": 0..100 (25), "removeJpegArtifact": bool}`
  - Recommended for restored scans: `strength: 3..4`, `preserveDetails: 70`, `reduceColorNoise: 55..70`, `sharpenDetails: 15`, `removeJpegArtifact: true`.
- **Smart Sharpen**:
  `filter.sharpen.smartSharpen`: `{"amount": 1..500 (100), "radius": 0.1..64 (1), "reduceNoise": 0..100 (10)}`
  - Recommended for modern lens crispness without halos: `amount: 55..68`, `radius: 0.8`, `reduceNoise: 25`.
- **Dust & Scratches** (use cautiously—only light settings or masked flat regions):
  `filter.noise.dustAndScratches`: `{"radius": 1..500 (1), "threshold": 0..255 (0)}`

---

## 3. Dye-Fade Diagnosis & Curve Playbook

### Archetype A: Magenta / Green-Dye Fade (`R > B > G` in shadows/midtones)
Typical of older C-print indoor/portrait prints (black blazers look plum/maroon, walls look dusty mauve, skin looks cool-pink).
- **Fix**: Anchor Black points cleanly *without* clipping Red below `0.045` (clipping Red leaves dark-green cast in black hair!), lift Green midtones slightly above Blue so skin reads `R > G > B`, desaturate residual `purple` (`-45..-60`) and `magenta` (`-25..-40`), nudge `red.hue: +15..+22`, `orange.lum: +4..+6`, `wb.temp: 5200..5500`, `wb.tint: -10..-18`.

### Archetype B: Yellow / Amber / Blue-Dye Fade (`R > G >> B`, peak B compressed)
Typical of sunlit outdoor prints where the Blue dye layer faded/collapsed (concrete & sky look mustard-amber, shadows look muddy brown, highlights blow hot in Red).
- **Fix**: Lift Blue curve smoothly across midtones/highlights (pair with strong `nrColor: 70..85` to suppress amplified Blue-channel noise), keep `wb.temp` moderate (`4950..5400`) so sunlit skin doesn't turn cyan, shift `yellow.hue: +12..+20`, boost `green.sat: +14..+26`, pull `highlights: -25..-30`, protect skin warmth via a radial mask if cooling the global scene.

### Archetype C: Cyan / Red-Dye Fade (`G, B >> R`)
Typical of prints with faded red/magenta dyes.
- **Fix**: Lift Red curve gently in midtones/highlights, keep `wb.temp` slightly warmer (`5800..6800K`), `wb.tint: +6..+16`, raise `nrColor` modestly (`45..65`).

### Archetype D: Low-Contrast Haze (narrow `p1..p99` span)
- **Fix**: Tighten channel black points (`p0.5` minus `0.01..0.02`), add `dehaze: +8..+14`, `contrast: +10..+16`, `whites: +8..+16`, `blacks: -12..-22`.

---

## 4. Privacy Mode Numeric Troubleshooting Guide

When operating **without seeing the image**, use `analyze_image.py --compare <after>` JSON output:
- **Red black clipping > 0.5%** (hair turning teal/green): Lower Red curve toe X from e.g. `0.075` → `0.045`.
- **White clipping > 1.0%** (blown skin/curb): Pull `light.exposure` down `-0.10..-0.20` and `light.highlights: -25..-35`.
- **Detected face `skin_diagnosis` contains `magenta_lavender_cast`** (`B >= G - 2`): Add/increase face radial mask `temp: +12..+18, tint: -10..-14`, or lift global Green curve midtone slightly and drop Blue curve midtone.
- **Detected face `skin_diagnosis` contains `greenish_cast`** (`G > R + 2`): Raise face radial mask `tint: +8..+14` or relax global Green curve midtone.
- **Detected face `skin_diagnosis` contains `yellow_amber_cast`**: Cool global `wb.temp` by `200..300K` or lift Blue curve upper anchor slightly.
- **Top `neutral_candidates` patch shows `r_minus_g > 15` and `b_minus_g < -15`**: Still too warm/yellow → cool `wb.temp` slightly or lift upper Blue curve.
- **Top `neutral_candidates` patch shows `r_minus_g > 10` and `b_minus_g > 2`**: Still magenta → lower `wb.tint` by `4..8`.
- **Shadow RGB shows `R, B > G` by > 5** (plum blacks): Lower `wb.tint` by `4..8` or `calibration.shadowsTint: -4`.
- **Shadow RGB shows `G > R, B` by > 5** (greenish blacks): Raise `wb.tint` by `4..6` or slightly lift Red toe output / raise Green toe X.
- **Top-left/right corners darker than top-center by > 12 luma**: Increase `vignette.amount` (`+12..+22`) or add a gentle linear gradient mask on the darker corner.
- **Flat-area `chroma_noise_std_flat` rises sharply after curve stretch**: Increase LightCraft `nrColor` (`+10..+15`) and PhotoCraft `reduceColorNoise` (`+10`).
- **Residual warm/yellow highlights (`R - B > 25` on neutral areas)**: Lower `wb.temp` by `200..300K` or raise upper Blue curve anchor by `+0.03..+0.05`.
- **Cyan/blue highlights (`B > R` by > 15 on non-sky areas)**: Raise `wb.temp` by `250..400K` or relax the upper Blue curve anchor by `-0.04..-0.06`.
- Ask the user for normalized `(x, y)` coordinates (optional) if they want pinpoint `wbSample` neutrality on a known white wall/shirt/concrete patch or targeted face/sky masks.
