# Copy-Paste Prompt — Create a Highlight Video from Any Media Folder

Copy and paste the prompt below into Antigravity (or another agentic assistant with local CLI access) after completing [SETUP.md](./SETUP.md). Replace every `[bracketed]` field!

Works for **any** folder of images and videos: travel/trips, weddings/events, conferences, sports, pets, hardware/product demos, portfolios, year-in-review, or family/milestone videos.

> Technical details, filter defaults, and JSON schemas live in [SKILL.md](./SKILL.md) (single source of truth).

---

```text
I want to create a polished, authentic 16:9 (1920x1080, 30 fps) highlight video using FilmCraft (and LightCraft for gentle image enhancement) from a local folder of images and videos.

Project details:
- Media folder: [FULL PATH TO FOLDER CONTAINING IMAGES, VIDEOS, AND OPTIONAL AUDIO/MUSIC]
- Title / subject: [e.g., "Summer Road Trip 2026", "Product Launch Recap", "Conference Highlights", "Year in Review"]
- Grouping rule: [CHOOSE: "chronological (day/month/season)" | "GPS / location clusters" | "event time-gap clusters" | "subfolder / manual chapters" | "milestone / relative timeline from YYYY-MM-DD"]
- Home timezone (+ any travel timezones): [e.g., "UTC+9; trip days were UTC-10" — or "use file/camera timestamps as-is"]
- Visual style / card theme: [CHOOSE: "minimal/modern" | "editorial/travel" | "documentary/corporate" | "scrapbook/celebration" + any custom colors/motifs]
- Subjects: [e.g., "people present — keep faces intact" OR "mostly landscapes/products/pets/action"]
- Audio / music: [e.g., "use the MP3/WAV files in the folder in order, crossfaded" OR "original clip audio only (no background music)"]
- Target length / audience: [e.g., "match music length (~3–8 min)" OR "target ~2:30 highlight reel"]
- Must-include files (optional):
  - [filename prefix 1]
  - [filename prefix 2]
- Privacy mode (DELETE ONE — if left ambiguous, STOP and ask me first):
  - "Privacy Mode (`privacy`)" (zero media sent; lowest tokens; manual review of sheets/filmstrips/cards/previews)
  - "Standard Mode (`standard`)" (raw full-res files stay local; agent inspects compact 5x5 contact sheets, filmstrips, card previews, and spot-check frames via read_file under your LLM account's privacy policy)

Rules to follow (see SKILL.md for exact CLI parameters and defaults):
1. Privacy gate: Before opening ANY image, video frame, contact sheet, filmstrip, preview render, or card PNG embedding user media/artwork, confirm whether I selected Privacy Mode (`privacy`) or Standard Mode (`standard`). In Privacy Mode, never call read_file on any of those (share clickable file:// links instead). Do not paste raw GPS coordinates into chat or commit media/manifests/exports.
2. Zero GenAI & authentic edits only: Use LightCraft develop.auto on standard camera/phone photos (preserving pre-graded exports like -LR/DSC and tiny PNGs), classic non-ML denoising (LightCraft develop.set detail.nrLuminance/nrColor — NEVER call enhance.denoise or denoise.models.*), light video hqdn3d only on grainy clips (use local noise/ISO heuristics in Privacy Mode; skip on daylight), gentle audio cleanup (highpass=f=80 + mild adaptive afftdn before loudnorm), crop.autoStraighten on tilted horizons, subtle vignette (-5 to -10 where appropriate), subject-safe cropping (Rule 3), and optional clean collages. No automated DoF/background-blur masking.
3. Subject-safe cropping: When human faces are detected (YuNet), enclose all face boxes with generous headroom/chin margin. When no faces are detected, use saliency/center framing. Fall back to a framed / blurred-background (or solid) layout whenever a cover crop would cut off an important subject.
4. Low-token local curation: Score and deduplicate locally in Python (0 tokens, bounded ThreadPoolExecutor) using Pillow, NumPy, OpenCV YuNet, imagehash, and FFmpeg/ffprobe. Always run subprocesses with argument lists (shell=False). Skip paired RAW duplicates when matching JPGs exist (report standalone RAW), decode .heic without -vf scale, cast NumPy float32 to float for JSON, fall back to filename date if EXIF date is missing/implausible, and run a fast phaseCorrelate jitter pre-check (no auto-stabilization — flag shaky clips and ask before stabilizing).
5. Interactive auto-saving review page + contact sheets: Build `curation/review.html` backed by a tiny Python stdlib `127.0.0.1` server (`curation/review_server.py`: byte-Range `206` video scrubbing, ID-based `/api/thumb/<ID>` and `/api/video/<ID>` routes with `Path.resolve().is_relative_to(...)`, `textContent` DOM rendering, `Host`/`Origin` + `X-Review-Token` + size-capped JSON validation on `/api/save` and `/api/shutdown`, atomic temp-file writes via `os.replace`, `Cache-Control: no-store`) with Keep / Must ★ / Exclude ✕ overlay buttons, group & Selected/Alternates filters, lazy-loaded thumbnails, and inline video Mute/In/Out controls — auto-saving every change to `curation/review_decisions.json` (with `excluded_paths` persisted across rounds), showing a live "Saved ✓" badge, red failure warning + `localStorage` backup + Download fallback. Launch outside any isolated sandbox (or give me the one-line start command) so my browser can open it. Also generate 5x5 contact sheets for Standard Mode visual scanning (inspect sheets via read_file ONLY in Standard Mode; under Privacy Mode read only `review_decisions.json`). STOP until I finish reviewing.
6. No fabricated labels: Never guess people's names, relationships, job titles, or locations unless verified by metadata or confirmed by me.
7. Replacement loop: Read `curation/review_decisions.json` (plus any notes), exclude removed paths, replace removed items from the same chapter/group and a different event (never a burst shot seconds away), mark replacements as NEW in `review.html` (and regenerate a replacement contact sheet for Standard Mode review), and confirm before building.
8. Video filmstrips, trims & mutes: Seed `video_trims.json` from `review_decisions.json` (`video_trims.json` wins on conflict; skip a second pause if all selected videos were already trimmed/muted in `review.html`). Otherwise score sliding 4–6s windows on unreviewed videos (sharpness, subject/face visibility, low jitter, active audio), render horizontal timestamped filmstrip sheets with AUTO brackets, audio-energy bars, SHAKY badges, and clickable source links, and STOP for overrides (`V044: 0:18–0:24`, `V006: mute`, `V058: 0:06–0:15, boost audio`). (Only inspect filmstrips via read_file in Standard Mode.)
9. Build, validate & assemble:
   - Share static PNG previews of intro, chapter cards, and outro for approval BEFORE encoding animated card MP4s. (Do not read_file any card embedding user media/artwork in Privacy Mode.)
   - Pre-trim videos with -ss BEFORE -i, key caches by content/param hash (never just out_mp4.exists()), track explicit muted: bool so anullsrc-padded clips never attach to A1, and validate all trim bounds, source existence, chapter/date rules, collage order, removed IDs, duplicates, and must-includes. Log LightCraft->Pillow fallbacks.
   - Assemble the editable FilmCraft (.fcproj) via headless filmcraft-cli mcp JSON-RPC: organized bins, style-appropriate transitions (or clean cuts), subtle Ken Burns keyframes, A1 gain leveling (using sequence_inspect "audio"/"video" keys; verify unmuted count), and (if using music) an unducked master WAV + smooth raised-cosine A2 music dip (-3 to -4 dB, ~1.5s S-curve in dB) computed AFTER final timeline_plan.json durations for any featured 0 dB clips + 2.0s exponential fade-out.
10. Verify & export: Render 4–6 spot-check frames via filmcraft-cli render (inspect only in Standard Mode; confirm 0 offline media), export 1080p30 H.264 MP4 (--format h264 --quality 85), verify streams/duration with ffprobe (plus volumedetect on any music-dipped clip), and optionally generate final 5x5 contact sheets of only used media.

Start by confirming my privacy mode, project profile (grouping/style/audio), and timezone, inventorying my media folder, verifying disk space and decoders, and reporting what you find before launching curation.
```
