---
name: highlight-video
description: >-
  Create polished, authentic 16:9 highlight videos from any local folder of images
  and videos (trips, events, projects, sports, pets, products, portfolios, recaps,
  or personal/family milestones) with zero GenAI on source media. Curates large
  folders locally (0 LLM tokens), generates 5x5 contact sheets and timestamped
  video filmstrips, supports flexible grouping (date, GPS, event gap, subfolder,
  or custom milestones), applies authentic color/denoise polish in LightCraft and
  FFmpeg, and assembles an editable FilmCraft (.fcproj) timeline and 1080p30 MP4.
---

# Highlight Video Workflow

End-to-end, **low-token**, **zero-GenAI-on-media** workflow turning **any** local folder of images and videos (dozens to thousands of files — travel, events, weddings, conferences, sports, pets, hardware/product recaps, portfolios, year-in-review, or family milestones) into a cohesive, editable **FilmCraft** project and 1080p30 MP4.

> **Single source of truth:** This file defines all workflow, privacy, editing, and validation rules. [SETUP.md](./SETUP.md) covers installation only; [PROMPT.md](./PROMPT.md) provides a copy-paste starter prompt pointing here.
>
> **Bundled reusable toolkit (`scripts/`):** Run the tested Python modules directly instead of rewriting boilerplate each project — `media_utils.py`, `framing.py` (full-face union box + non-human saliency + noise estimation), `curate_cli.py`, `review_server.py` (auto-saving `127.0.0.1` picker with HTTP `Range 206`, CSRF token, `textContent` XSS safety, atomic writes), `media_pipeline.py` (hash-keyed cache, non-ML LightCraft/FFmpeg denoising, validation, raised-cosine dB music dips), and `filmcraft_client.py` (canonical `audio`/`video`/`items` schema + `muted: bool` guard). Tests live in `tests/` (`python -m unittest discover -s tests -v`).

---

## Privacy Modes (Required Gate — Ask User in Step 1 if Unspecified)

**Do NOT open any image, video frame, contact sheet, filmstrip, or preview render until the user explicitly chooses a mode** (especially important for personal photos, people's faces, unreleased products, or NDA/client footage):

- **Privacy Mode (`privacy`) — Strict Local-Only (Zero Media Sent):**
  - The agent **must NOT** call `read_file` on any image, video frame, contact sheet, replacement sheet, filmstrip, spot-check render, **or any title/chapter/outro card that embeds user media or artwork**. Do not browse private/shared albums in the browser subagent.
  - Save all previews and launch the local auto-saving `review.html` picker (Step 3) with clickable links so the **user** clicks Keep / Must / Exclude (or replies with IDs/overrides). The agent reads **only** the tiny `curation/review_decisions.json` text file — zero images!
  - *(Only generic, media-free card mockups containing zero user assets may be inspected, and only if the user permits.)*
  - **Benefits:** Maximum privacy (zero media leaves the computer) and lowest LLM token usage.
  - **Drawbacks:** More manual review effort — the agent cannot visually spot blinks, rotated clips, awkward crops, duplicates, tilt, or visual grain (rely on local numeric heuristics and user flags instead).
- **Standard Mode (`standard`) — Local Editing + Low-Token Visual Review:**
  - Raw full-resolution images and videos **never** leave the PC (all scoring, cropping, grading, denoising, trimming, and export run 100% locally).
  - Only compact **5×5 contact sheets**, **replacement sheets**, **video filmstrips**, **card previews**, and a handful of **spot-check preview frames** are opened by the agent (at `medium` resolution).
  - Remind the user that any image opened by the agent is sent to the LLM API under their account/plan's retention and training policy (check Antigravity/provider privacy settings).
  - **Benefits:** Faster, higher-polish curation — the agent acts as a second pair of eyes for framing, orientation, duplicates, sharpness, and pacing before export.
  - **Drawbacks:** Uses slightly more LLM tokens, and compressed preview images are transmitted to the LLM API.

**Metadata & repo hygiene:** `curation/manifest.json` can contain exact GPS coordinates (home/venue addresses) or camera serials. Do **not** paste raw coordinates into chat logs or commits; keep `media/`, `curation/`, `project/assets/`, and `exports/` out of Git (`.gitignore`).

---

## Core Design Principles

1. **Zero GenAI on source media.** Use authentic edits only (see the defaults table in Step 4). **Do NOT** run automated depth-of-field / background-blur masking (auto-masks often clip hair, edges, or small objects) and **do NOT** download/invoke LightCraft's ML raw-photo denoiser (`enhance.denoise`, `denoise.models.*`, `denoise.queue`) unless the user explicitly opts in.
2. **Subject-safe cropping (humans and non-humans).**
   - If human faces are detected (YuNet), enclose **all** face bounding boxes with generous headroom and chin margin.
   - If **no** faces are detected (landscapes, architecture, food, products, pets, hardware, action shots), use **saliency / center-edge framing**.
   - Whenever a 16:9 or collage cover crop would cut off any important subject, **fall back to a framed / softly blurred duplicate background layout**.
3. **Low-token curation funnel.** Score and deduplicate *all* raw files locally in Python (0 LLM tokens). Generate numbered **5×5 contact sheets** for review — **only** inspect them via `read_file` if the user chose **Standard Mode**.
4. **Flexible, strictly validated grouping.** Pick the grouping strategy that fits the folder (chronological, GPS/location clusters, time-gap events, subfolder/manual chapters, or milestone/age-relative). Validate programmatically that every item belongs in its assigned chapter and that multi-image layouts follow the chapter's sort order.
5. **Never fabricate unverified labels.** Do not guess people's names, relationships, job titles, locations, or event names in captions unless verified by metadata (e.g., folder name/GPS) or confirmed by the user. Use neutral, factual captions or omit captions when unsure.
6. **Respect existing edits & special formats.** Skip auto-grading and auto-denoising on already-graded exports (e.g., `-LR.jpg`, `_edited`, `DSC*` RAW renders) and tiny PNGs so intentional color stays intact.
7. **Safe subprocess execution.** Always invoke `ffmpeg`, `ffprobe`, `lightcraft-cli`, and `filmcraft-cli` via **argument lists (`subprocess.run([...], shell=False)`)** — never interpolated shell strings. Filenames routinely contain spaces, apostrophes, `&`, `;`, parentheses, or Unicode.
8. **Confirm before long steps.** Pause for user review on contact sheets, filmstrips, and static card previews before running full renders or exports.

---

## Choosing a Project Profile (Ask in Step 1 if Unspecified)

| Dimension | Options (mix & match) |
| :--- | :--- |
| **Grouping** | **Chronological** (hour/day/month/season) · **GPS / location clusters** (trips, site visits) · **Event / time-gap clusters** (weddings, conferences, shoots) · **Subfolder / manual chapters** (products, portfolios, talks) · **Milestone / relative timeline** (Day 1..N, Week 1..N, age in months) |
| **Card style** | **Minimal / Modern** (clean sans-serif, subtle gradient or blurred still) · **Editorial / Travel** (date/location pills, warm paper/tone) · **Documentary / Corporate / Demo** (crisp lower-thirds, high-contrast slates) · **Scrapbook / Celebration** (Polaroid collages, textured backgrounds, optional drifting motifs) |
| **Audio** | **0–N music tracks** (single track, crossfaded playlist, or pure original audio / voiceover) — target video duration matches audio (or user-specified length if no music) |

---

## Step-by-Step Procedure

### Step 1: Privacy Mode, Scope, Timezone, Inventory & Disk Check
- **Confirm privacy mode** (Privacy Mode (`privacy`) vs. Standard Mode (`standard`)) — stop and ask if unspecified or ambiguous.
- **Confirm project profile:** grouping rule, target length, card/caption style, audio/music preference (0–N tracks or original audio only), and whether faces are expected.
- **Confirm home timezone** (if timestamps matter) and note any cross-timezone travel (e.g., `UTC-10` vs. `UTC+9`) so UTC timestamps aren't shifted onto the wrong day.
- Confirm local disk space (**≥ 2× archive size** temporarily if extracting a zip; use `bsdtar`, 7-Zip, or WinRAR for ZIP64 archives > 4 GB).
- Inventory the folder recursively by extension, count, total size, subfolders, and audio tracks (`ffprobe` duration + `silencedetect` on music files to spot dead leading/trailing silence).
- **Source-specific duplicate checks:**
  - *RAW+JPG pairs:* Many cameras and phones store RAW+JPG siblings (e.g., DSLR `.CR2`/`.ARW`/`.NEF` + `.jpg`, or Google Pixel `PXL_YYYYMMDD_HHMMSSmmm...RAW-02.ORIGINAL.dng` + `...RAW-01.jpg`/`.MP.jpg`). Match by stem/prefix: skip paired RAW duplicates when the processed JPG exists, and report standalone RAW files.
- Verify every user **must-include** filename prefix exists on disk before scoring.
- If media came from a temporary shared cloud link, remind the user to disable link sharing once downloaded locally.

### Step 2: Local Zero-Token Curation (`curate.py`)
Score every image and video locally using a **bounded `ThreadPoolExecutor(max_workers=4..6)`** (higher concurrency can thrash RAM/disk on large 4K/8K folders):
- **Timestamps & sanity check:** Prefer EXIF `DateTimeOriginal` / `DateTimeDigitized` (camera local time) → `ffprobe` `creation_time` (convert UTC to local/travel TZ) → filename pattern (`PXL_` is UTC → convert to local TZ; also handle `YYYYMMDD_HHMMSS`, `IMG_YYYYMMDD`, `vlcsnap-YYYY-MM-DD-HHhMMmSSs`, Unix epoch) → file mtime (flag items falling back to download/copy date!). If EXIF date is missing *or implausible* (reset camera clock, future date, copy timestamp, clearly outside the folder's range), parse the filename date and prefer it (or flag the conflict for user confirmation).
- **GPS extraction:** Read EXIF GPS IFD (`34853`) locally when present to assist location grouping. Keep raw coordinates out of chat/commits.
- **Decoding quirks:**
  - Decode `.heic` with `ffmpeg` **without** `-vf scale` first (tiled HEIC streams can fail with `-vf scale`), then resize in Pillow.
  - Cast NumPy `float32` scalars to Python `float()` (or pass `default=float` to `json.dumps`).
  - Use OpenCV **YuNet** (`cv2.FaceDetectorYN` + `face_detection_yunet_2023mar.onnx`, verified SHA-256 in [SETUP.md](./SETUP.md)). OpenCV 5.x removed `CascadeClassifier` and Haar XMLs.
- **Scoring & local heuristics:** Weighted sharpness (Laplacian variance, center-biased), exposure balance, contrast, colorfulness, clipping penalty, optional YuNet face bonus (when people are relevant — don't penalize non-human shots when `has_people` is false/mixed!), and video duration/audio/motion bonuses. Also record EXIF `ISOSpeedRatings` and a fast high-frequency residual noise estimate for Privacy Mode denoising triggers.
- **Fast video shakiness pre-check (no auto-stabilization):** Do **not** blindly run 2-pass `vidstab` (slow, can warp edges). Estimate frame-to-frame jitter cheaply on downscaled consecutive frames (`cv2.phaseCorrelate`). Flag significantly shaky clips so you can suggest a steadier replacement **or** ask before spending extra time stabilizing.
- **Burst, near-dup & screenshot filtering:** Cluster near-identical images within short time windows (e.g., 15s, or same 12h + `dhash` Hamming distance ≤ 6) and keep the highest-scoring frame. Exclude screenshots automatically (detect via `Screenshot*`/`SCR_*` filenames, PNG/JPG matching common device screen dimensions with missing camera EXIF Make/Model). **Never drop user must-include items during dedup.**
- **Grouping & balancing:** Apply the chosen grouping rule (chronological, GPS cluster, time-gap event, subfolder, or milestone/relative date). Balance picks across chapters/events (e.g., round-robin across events or subfolders) so one busy session doesn't crowd out the rest.
- **Output:**
  - `curation/manifest.json` (all unique scored items + errors + distribution histogram)
  - `curation/candidates.json` (selected subset)
  - Numbered **5×5 contact sheets** (`images_sheet_01..N.jpg`, `videos_sheet_01..M.jpg`) with ID badge (`P001`/`V001`), gold `MUST` badge, orientation (`L`/`P`), date/group tag, duration/`MUTE` tag, face count (if detected), and score.
- Inspect the chapter/date histogram for outliers (stripped-EXIF downloads, reset clocks, wrong-year files) and flag them clearly.

### Step 3: Interactive Review Webpage (Auto-Saved) & Replacement Loop
- **Interactive local picker (`curation/review.html` + `curation/review_server.py`):**
  - Generate a lightweight, self-contained local review page backed by a tiny **Python stdlib** HTTP server (`ThreadingHTTPServer`) bound strictly to **`127.0.0.1`** on an open port (e.g., `8765`, zero extra installs).
  - *(Sandbox note: ensure the server is launched outside any isolated sandbox — or give the user the one-line `python curation/review_server.py` command — so their desktop browser can reach `http://127.0.0.1:<port>`.)*
  - **UI features:** Responsive thumbnail grid (`loading="lazy"` so 1,000+ items stay fast) with overlay buttons on every card — **Keep**, **Must ★** (locks inclusion, skips dedup), and **Exclude ✕** (dims card) — plus filter tabs (group/chapter, images vs. videos, **Selected vs. Alternates** to rescue shots), keyboard shortcuts (`K`/`M`/`X`), and inline `<video controls preload="none">` playback + **Mute** toggle and **In/Out** trim inputs. Render all filenames, dates, and labels via DOM **`textContent`** (never `innerHTML`) so maliciously named files cannot execute scripts.
  - **Video seeking (`Range` support):** Python's stdlib `SimpleHTTPRequestHandler` does **not** send HTTP `206 Partial Content`. Implement a small byte-range handler (`Accept-Ranges: bytes`, validate `start <= end < size`, return `416` on invalid ranges) so seeking/scrubbing works smoothly in every browser. Serve media **by ID** (`/api/thumb/<ID>`, `/api/video/<ID>`) mapped server-side from `manifest.json` rather than accepting filesystem paths in query strings.
  - **True auto-save (no copy/paste):** Every click or trim edit triggers a debounced (`~250ms`) `POST /api/save` writing **atomically** (write temp file → `os.replace`) directly to **`curation/review_decisions.json`**, showing a live `"Saved ✓ HH:MM:SS"` badge. Set `Cache-Control: no-store` on API responses, mirror drafts in `localStorage`, and **never** swallow save errors — if a save fails, show a clear red **`Not saved — Download JSON`** warning. On reload, compare `updated_at` between `GET /api/state` and `localStorage` so unsaved drafts aren't lost. *(Zero-server Chromium fallback: Chrome/Edge also support `showSaveFilePicker()` for single-prompt auto-save on `file://`.)*
  - **Local server security guardrails:** Bind `127.0.0.1` only (never `0.0.0.0`). On `POST /api/save` and `POST /api/shutdown`, verify **both** the `Host`/`Origin` header (loopback only, blocks DNS rebinding) and a per-session random CSRF token (`X-Review-Token` via `secrets.token_urlsafe`), require `Content-Type: application/json`, enforce a max body size (e.g., 1 MB), validate schema and known IDs, resolve served file paths with `Path.resolve().is_relative_to(...)` (blocks traversal/symlinks outside `thumbs/` and `media/`), and flush any pending save before **Finish & Close** triggers `POST /api/shutdown`.
  - **Decision file schema (`curation/review_decisions.json`):** Partial `video_overrides` fields inherit existing/auto defaults; persist `excluded_paths` across replacement rounds so removed files never re-enter.
    ```json
    {
      "updated_at": "2026-12-30T23:25:00+09:00",
      "must": ["P045", "V040"],
      "exclude": ["P012", "P013", "V006"],
      "excluded_paths": ["/path/to/P012.jpg", "/path/to/P013.jpg"],
      "video_overrides": {
        "V044": { "start_s": 18.0, "end_s": 24.0, "muted": false, "denoise": false, "audio_gain_db": -9.0, "music_dip_db": 0.0 },
        "V008": { "muted": true }
      }
    }
    ```
  - **5×5 contact sheets (parallel):** Still generate compact 5×5 JPG contact sheets (`images_sheet_01..N.jpg`, `videos_sheet_01..M.jpg`) for **Standard Mode** LLM visual scanning (at `medium` resolution) and quick printable/shareable overviews. In **Privacy Mode**, do **not** open contact sheets or `review.html` images — read **only** `curation/review_decisions.json`.
- **Replacement loop (after user finishes reviewing):**
  - Read `curation/review_decisions.json` (plus any chat notes) and merge into `excluded_paths`.
  - Pick replacements from the **same chapter/group** and preferably a **different `event_id`** (never a burst shot seconds away).
  - Update `review.html` with green **`NEW`** badges (and regenerate `replacements_sheet_01.jpg` / updated `v2` sheets for Standard Mode inspection) before building the edit.

### Step 3b: Video Segment Preview, Trim & Mute Selection (`video_trims.json`)
`curation/review_decisions.json` **seeds** `curation/video_trims.json` (any explicit edits written to `video_trims.json` take precedence). If the user already reviewed and approved every selected video's trim/mute inside `review.html`, **skip** the second pause and go straight to Step 4; otherwise run Step 3b on the remaining/unreviewed clips:
1. **Auto-score candidate windows (0 tokens):** Sample each selected video every `0.5–1.0s` (plus RMS audio energy via `ffmpeg` and jitter via `cv2.phaseCorrelate`) to score sliding `4–6s` windows for **sharpness + subject/face visibility + steady camera + active audio** (speech, applause, action, laughter, music cues).
2. **Generate horizontal filmstrip contact sheets** (`curation/video_filmstrips_01..N.jpg`, ~6–8 videos/sheet):
   - 6–8 evenly spaced frames per row stamped with `MM:SS` timestamps.
   - Green bracket around the auto-selected default window (`AUTO: 0:12–0:17`).
   - Mini **audio-energy bar** beneath each row and amber **`SHAKY`** badge if jitter exceeds threshold.
   - Clickable `file://` links to the source videos so the user can play/hear them directly.
3. **Pause for user overrides** (inspect filmstrips via `read_file` **only in Standard Mode**). Accept trim, mute, and denoise overrides — e.g., `V044: 0:18–0:24`, `V006: mute`, `V058: 0:06–0:15 (boost audio / soft music dip)`, `V070: denoise` — and save them to `curation/video_trims.json`:
   ```json
   {
     "V044": { "start_s": 18.0, "end_s": 24.0, "muted": false, "denoise": false, "audio_gain_db": -9.0, "music_dip_db": 0.0, "shaky": false },
     "V006": { "start_s": 2.0,  "end_s": 6.0,  "muted": true,  "denoise": false, "audio_gain_db": 0.0,  "music_dip_db": 0.0, "shaky": false },
     "V058": { "start_s": 6.0,  "end_s": 15.0, "muted": false, "denoise": false, "audio_gain_db": 0.0,  "music_dip_db": -3.5, "shaky": false }
   }
   ```

### Step 4: Asset Preparation (`build_assets.py`)

#### Authentic Edit & Denoising Defaults

| Media | Edit | Tool / Verified Parameter | Trigger (incl. Privacy Mode heuristic) | Skip / Caution |
| :--- | :--- | :--- | :--- | :--- |
| **Image (JPG/photo)** | Color/exposure | `lightcraft-cli run --import <src> develop.auto app.export path=<tmp> shortEdge=1080 dontEnlarge=true` (`shortEdge=1080` keeps >2:1 panoramas ≥1080px tall; or `longEdge=2200 dontEnlarge=true` for ≤2:1) | Standard camera/phone photos | Skip pre-graded exports (`-LR`, `DSC*`) and tiny PNGs; clean up temp `_lc_*.jpg` in `try/finally` |
| **Image (JPG/photo)** | Mild photo denoise | LightCraft `develop.set` → `detail.nrLuminance` (`10–25`), `detail.nrColor` (`15–25`) — or `cv2.fastNlMeansDenoisingColored` **after** resizing to `~1920px` | EXIF `ISO >= 800`, high noise estimate, or user flag | Skip crisp daylight and graded exports; avoid over-smoothing; **do NOT call** `enhance.denoise` / `denoise.models.*` / `denoise.queue` (ML models) |
| **Image (photo)** | Horizon level | LightCraft `crop.autoStraighten` | Visibly tilted horizons/architecture (Standard Mode) or user flag | Skip close-ups and portraits |
| **Image (photo)** | Subtle vignette | LightCraft `vignette.amount` (`-5` to `-10`) | Optional mood/focus polish | Keep very gentle |
| **Video** | Conditional denoise | FFmpeg `hqdn3d=1.5:1.5:6:6` | Visibly grainy (Standard Mode), high residual noise estimate, or `denoise: true` | Skip crisp daylight video (avoids motion smearing & extra render time) |
| **Video** | Stabilization | Optional `vidstab` / FilmCraft stab | **Only** if flagged `SHAKY` **and** user approves extra render time | Prefer swapping for a steadier clip |
| **Audio (A1)** | Wind / hiss cleanup | `highpass=f=80`, gentle adaptive `afftdn=nr=8:nf=-35:tn=1` **before** `loudnorm=I=-16:TP=-1.5:LRA=11` + `0.22s`/`0.25s` fades | Outdoor wind rumble / noisy indoor room tone | Avoid fixed aggressive floors (e.g., `nf=-25`) that clip quiet speech or soft ambience |
| **Audio (A2)** | Soft music dip | Raised-cosine S-curve in **dB space** (`-3.0` to `-4.0 dB`, `~1.5s` ramps centered across clip edges) | Featured clips kept loud (`audio_gain_db: 0.0`, `music_dip_db < 0`) | Avoid short linear ramps (e.g., `0.5s` to `-6.5 dB`) that sound abrupt; compute **after** final `timeline_plan.json` durations! |

- **Soundtrack (optional):** If using 1+ music files, trim dead silence (`silencedetect`), add gentle fades (`1.0s` in, `2.6s` out), and join multiple tracks with `ffmpeg acrossfade` (`4.5s`, `48 kHz` stereo PCM WAV). Keep an **unducked master WAV** so music-dip versions can be regenerated deterministically after any trim edit. Match total video length within **±1s** of the soundtrack (or skip the music track if the user wants pure original audio).
- **Title & Chapter Cards (`1920×1080`, `30 fps`):**
  - Match the chosen style preset (minimal/modern, editorial/travel, documentary/demo, or scrapbook/celebration with optional animated motifs).
  - Verify fonts exist locally for all characters in titles/captions (standard system sans/serif for Latin; install/verify CJK/Unicode fonts only if using non-Latin text).
  - **Preview before rendering video:** Output **static PNG previews** of the intro, chapter cards, and outro for user design/text approval *before* encoding card MP4s. *(If a card embeds user imagery/artwork, Privacy Mode prohibits `read_file` on it!)*
- **Hero Single Stills (`1920×1080` PNG):** Apply subject-safe cropping (Rule 2). Frame portraits and small images centered with a crisp border + subtle drop shadow over a blurred, darkened duplicate (or clean themed solid/gradient) background.
- **Multi-Image Collages (`1920×1080` PNG, optional):** When several related vertical/event shots fit together cleanly, arrange 2–3 images in chronological/logical order left-to-right (clean grid for modern/corporate styles, or slightly tilted Polaroid frames with soft shadows + date tags for scrapbook/travel styles). Subject-safe crop inside every slot.
- **Video Highlights (`1920×1080`, `30 fps`, H.264 `yuv420p`, `48 kHz` stereo):**
  - Place `-ss <start_s>` **before** `-i <src>` for fast keyframe seeking on large 4K source clips (`10–50×` faster than post-input seeking).
  - Use approved `[start_s, end_s]`, `muted`, and `denoise` values from `curation/video_trims.json`.
  - Landscape: subject-safe `cover` scale + subtle contrast/saturation/warmth match.
  - Portrait / non-16:9: centered sharp clip over blurred, darkened duplicate background (`boxblur=28:5, eq=brightness=-0.15:saturation=0.82`).
  - Silent or `muted: true` clips: pad with `anullsrc` (optional for uniform MP4 container) **and** store `"muted": true, "has_audio": false` in `timeline_plan.json` so Step 5 never places them on `A1`.
- **Cache Invalidation (do NOT rely only on `out_mp4.exists()`):** Store a sidecar/manifest hash per generated asset covering `(src_path, mtime, size, start_s, end_s, muted, denoise, crop_mode)` so changing trims, mute, or denoise flags automatically re-encodes *only* affected assets without manual deletion.
- **Automated Pre-Build Validation:** Assert:
  - 0 removed/excluded IDs leaked; 0 duplicate source paths; 100% of must-includes & requested adds present
  - Every source file exists on disk; every trim satisfies `0 <= start_s < end_s <= source_duration`
  - Every item fits its assigned chapter's date range / group rule
  - Every collage/multi-image slide is ordered cleanly (chronological or user order)
  - No unverified/forbidden labels in any caption or cover card
  - Log counts of LightCraft → Pillow fallbacks, denoised items, and muted/shaky clips.

### Step 5: FilmCraft Project Assembly (`build_filmcraft.py`)
Drive **`filmcraft-cli mcp`** (single headless JSON-RPC stdio session):
1. `file.newProject` → `file.newSequence` (`1920×1080`, `30 fps`, `48000 Hz`, `video: 2`, `audio: 2`).
2. Create organized bins (`00_Titles`, one bin per chapter/group, optional `Music` bin) and import assets via `media_import`.
3. Name tracks (`V1`: `Story`, `A1`: `Clip Audio`, `A2`: `Music`).
4. Place visuals back-to-back on `V1` via `timeline.place`. Set `audioTrack: "A1"` **only** when `kind == "video" and has_audio and not muted` (never rely on `ffprobe` alone when silent/muted clips carry `anullsrc`!).
5. Apply transitions (`sequence.applyVideoTransition`): subtle `dip_to_black` or `dip_to_white` (`18–24` frames) into chapter cards & outro; `cross_dissolve` (`12–14` frames) between stills/collages; `film_dissolve` (`12–14` frames) into videos (or crisp straight cuts for fast-paced demo/sports reels).
6. Apply subtle **Ken Burns** scale keyframes (`effects.setParam`, `effect: "motion"`, `param: "scale"`, `keyframe: true`): `100 ↔ 105.5` on stills (alternating in/out), `100 → 103.5` on collages.
7. If using music, place the **final** soundtrack WAV on `A2` (with any raised-cosine dB music dips generated from probed `timeline_plan.json` timestamps!) and apply a `2.0s` (`60` frames) `exponential_fade` out on its tail.
8. **Level `A1` clip audio:** Inspect `sequence_inspect` — FilmCraft uses **`"audio"`** and **`"video"`** keys (not `"audioTracks"`/`"videoTracks"`). Set `clip.audioGain` (`mode: "set"`, `db: item["audio_gain_db"]`, typically `-7.5` to `-12.0` under music, or `0.0` for featured clips / no-music edits) on every clip in `audio[0]["items"]`, and assert count matches expected unmuted clips.
9. Save the editable project with `file.saveAs` (`.fcproj`).

### Step 6: Verify & Export
- Render 4–6 spot-check frames from FilmCraft:
  `filmcraft-cli --project <file.fcproj> render --seconds S --out preview.png --scale 0.65`
  Share clickable links (inspect via `read_file` **only in Standard Mode**). Confirm zero offline media.
- Export the 1080p30 master:
  `filmcraft-cli --project <file.fcproj> export <out.mp4> --format h264 --quality 85`
  *(Avoid complex inline JSON `--settings` strings on Windows PowerShell due to quote stripping.)*
- Confirm exit code `0`, `offlineMedia: []`, `warnings: []`, and verify final streams/duration with `ffprobe`. For clips with a music dip, run `ffmpeg -af volumedetect` on the featured window vs. a neighboring music-only segment to confirm balanced loudness with zero clipping.
- Optionally generate **final 5×5 contact sheets** of only used media (`F001..Fxxx`) for targeted follow-up swaps, and offer a compact shareable copy (~100–250 MB) for messaging/web sharing.

---

## Common Pitfalls Checklist
- **Do not place massive raw source videos directly in the timeline** — pre-trim to `1920×1080` `30fps` clips with `-ss` before `-i`.
- **Do not call `enhance.denoise` / `denoise.models.*` / `denoise.queue` in LightCraft** when keeping strictly non-ML/Zero-GenAI; use `develop.set` `detail.nrLuminance` / `detail.nrColor`.
- **FilmCraft `sequence_inspect` schema:** Uses `"video"` and `"audio"` arrays. Verify unmuted `A1` clip count matches `timeline_plan.json` before exporting!
- **FilmCraft CLI `render_frame` in MCP** may not write to a disk `path`; use `filmcraft-cli --project ... render --seconds S --out f.png`.
- **OpenCV 5.x** ships without Haar cascades; use `cv2.FaceDetectorYN` (YuNet ONNX).
- **Mixed exports** often contain RAW+JPG pairs, tiled `.heic` images, accidental screenshots, and stripped-EXIF downloads — detect and report them clearly (exclude screenshots automatically).
- **Local `review_server.py` gotchas:** `SimpleHTTPRequestHandler` lacks HTTP `Range` (`206`) seeking — add a byte-range handler; serve files by ID (not path query params); render filenames with `textContent` (avoid DOM XSS); check `Host`/`Origin` + `X-Review-Token` + size cap on `POST /api/save` and `POST /api/shutdown`; and surface a visible red warning if auto-save fails.
