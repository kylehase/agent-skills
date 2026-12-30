# Setup & Installation Guide — Highlight Video Workflow

This guide covers installing every app, dependency, and optional MCP setting needed to run the **Highlight Video** skill on any local folder of images and videos (Windows default paths shown; notes included for macOS/Linux). For workflow, privacy, denoising, and editing rules, see [SKILL.md](./SKILL.md).

> **Short answer on MCP:** **No MCP configuration is strictly required!** The workflow drives `filmcraft-cli mcp` (headless stdio JSON-RPC) and `lightcraft-cli` directly from Python scripts out of the box. Section 5 shows the *optional* `mcp_config.json` setup if you also want live MCP tools in Antigravity.

---

## 1. Install the ArtCraft Apps

Install the ArtCraft suite via the **ArtCraft Launcher**:

| App | Purpose in this workflow | CLI Binary (Windows default) |
| :--- | :--- | :--- |
| **FilmCraft** *(required)* | Timeline editing, transitions, Ken Burns keyframes, audio mixing, `.fcproj`, final H.264 export | `C:\Program Files\FilmCraft\filmcraft-cli.exe` |
| **LightCraft** *(recommended)* | Non-destructive `develop.auto`, classic `detail.nr*` denoising, `crop.autoStraighten`, subtle vignette | `C:\Program Files\LightCraft\lightcraft-cli.exe` |
| **EffectCraft** *(optional)* | Custom After Effects–style `.jsx` motion graphics / titles | `C:\Program Files\EffectCraft\effectcraft-cli.exe` |
| **PhotoCraft** *(optional)* | Advanced manual/scripted collage or layer edits | `C:\Program Files\ArtCraft\PhotoCraft\photocraft-cli.exe` |

Verify installation in PowerShell:
```powershell
& "C:\Program Files\FilmCraft\filmcraft-cli.exe" --version
& "C:\Program Files\LightCraft\lightcraft-cli.exe" --version
& "C:\Program Files\EffectCraft\effectcraft-cli.exe" --version
& "C:\Program Files\ArtCraft\PhotoCraft\photocraft-cli.exe" --version
```

---

## 2. Install FFmpeg (and FFprobe)

FFmpeg handles video probing, fast `-ss`-before-`-i` trimming, keyframe sampling, blurred/solid backgrounds for non-16:9 media, `.heic` / RAW decoding, light video/audio denoising (`hqdn3d`, `highpass`, `afftdn`), loudness normalization (`loudnorm`), and song crossfading.

**Windows (winget):**
```powershell
winget install Gyan.FFmpeg
```
*(Restart your terminal after installing.)*

**macOS (Homebrew):** `brew install ffmpeg`  
**Verify:** `ffmpeg -version` and `ffprobe -version`

---

## 3. Install Python & Required Libraries

1. Install **Python 3.11+** (tested on **Python 3.14.11** on Windows). Check *"Add python.exe to PATH"*.
2. Install the lightweight curation/imaging packages:
   ```powershell
   pip install pillow numpy opencv-python-headless imagehash
   ```
   *(Dependencies `scipy` and `PyWavelets` install automatically.)*
   - `pillow`: EXIF reading, contact sheets, title cards, collages
   - `numpy`: fast image/gradient/audio envelope math
   - `opencv-python-headless`: sharpness/jitter scoring + **YuNet** face detection (`cv2.FaceDetectorYN`)
   - `imagehash`: perceptual hashing (`dhash`) for burst/near-duplicate removal
   - *(Python stdlib `http.server` / `secrets` / `json` power the auto-saving local `review.html` picker — no extra web framework needed!)*

---

## 4. Download & Verify the YuNet Face Detector Model (~233 KB)

*(Recommended whenever media may contain people; optional for purely object/landscape folders.)*  
OpenCV 5.x does not bundle Haar cascade XML files. Download the official **YuNet** ONNX model once and **verify its SHA-256 hash** (the GitHub URL tracks `main`, so verifying integrity after download is essential):

```powershell
$modelDir = "$env:USERPROFILE\.gemini\antigravity\scratch\models"
$modelPath = "$modelDir\face_detection_yunet_2023mar.onnx"
New-Item -ItemType Directory -Force -Path $modelDir
Invoke-WebRequest `
  -Uri "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" `
  -OutFile $modelPath

# Expected: 232589 bytes, SHA256 8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4
$hash = (Get-FileHash -Path $modelPath -Algorithm SHA256).Hash
if ($hash -ne "8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4") {
  throw "Unexpected YuNet SHA-256: $hash"
}
Write-Output "YuNet OK ($((Get-Item $modelPath).Length) bytes)"
```
*(Update `MODEL_PATH` in your curation script if you save it elsewhere.)*

---

## 5. Optional: Configure MCP Servers in Antigravity

You **do not** need to configure MCP for the script-driven CLI workflow. If you **also** want live MCP tools exposed directly in Antigravity:

1. In **ArtCraft Launcher**, open **Settings > AI agents** and enable agent access for the apps you want.
2. Add the servers to **`~/.gemini/config/mcp_config.json`** (Windows: `C:\Users\<YourName>\.gemini\config\mcp_config.json`):

```json
{
  "mcpServers": {
    "filmcraft": {
      "command": "C:\\Program Files\\FilmCraft\\filmcraft-cli.exe",
      "args": ["mcp"]
    },
    "effectcraft": {
      "command": "C:\\Program Files\\EffectCraft\\effectcraft-cli.exe",
      "args": ["mcp", "--headless"]
    },
    "lightcraft": {
      "command": "C:\\Program Files\\LightCraft\\lightcraft-cli.exe",
      "args": ["mcp", "--headless"]
    },
    "photocraft": {
      "command": "C:\\Program Files\\ArtCraft\\PhotoCraft\\photocraft-cli.exe",
      "args": ["mcp"]
    }
  }
}
```

> **Live GUI editing tip:** Launch FilmCraft with `--control 7980` (`filmcraft.exe --control 7980`) and add `"--bridge", "127.0.0.1:7980"` to the `filmcraft` args above (omit `--headless` on EffectCraft/LightCraft if driving open GUI windows). Check connected servers in Antigravity under **Additional Options (...) > MCP Servers**.

---

## 6. Installing This Skill in Antigravity

- **Global (all workspaces):** copy `highlight-video/` to:
  ```text
  ~/.gemini/config/skills/highlight-video/
  ```
- **Per-workspace (shareable via Git):** copy it to:
  ```text
  <your-workspace>/.agents/skills/highlight-video/
  ```

Only `SKILL.md` is required by Antigravity; keep `SETUP.md`, `PROMPT.md`, `scripts/`, and `tests/` alongside it so you have the full tested toolkit ready to run:

```powershell
# 1) Curate locally (0 LLM tokens)
python scripts\curate_cli.py --input "D:\MyMedia" --out "D:\MyProject\curation" --tz "+09:00" --model "$env:USERPROFILE\.gemini\antigravity\scratch\models\face_detection_yunet_2023mar.onnx"

# 2) Launch the auto-saving local review webpage (127.0.0.1 only)
python scripts\review_server.py --curation "D:\MyProject\curation" --media "D:\MyMedia" --port 8765

# 3) Run the toolkit unit tests
python -m unittest discover -s tests -v
```

---

## 7. Preparing Media, Audio & Repo Hygiene

- **Any local source works:** Camera SD cards, phone transfers, cloud exports (Google Photos, iCloud, OneDrive, Dropbox), or curated project/event folders (flat or organized in chapter subfolders).
- **Large cloud downloads:** Avoid *Download all* on massive multi-year archives; stage just the target date range/event first, or download in smaller batches / via official takeout tools. Disable any temporary share links once downloaded locally.
- **Disk space:** Plan **~2× zip size** temporarily when extracting an archive, plus ~1–2 GB per final 1080p master MP4.
- **Large ZIP64 archives (> 4 GB):** Use **WinRAR**, **7-Zip**, or built-in `tar -xf archive.zip` (Windows Explorer can stall).
- **Audio / music (optional):** Drop **1–N MP3/WAV/M4A files** into the folder (or skip background music to use original clip audio only). Total audio length can drive the final cut (~2–9 min).
- **Fonts:** Any local system TTF/OTF font works for titles/captions (e.g., `Segoe UI`, `Georgia`, `Inter`, `Arial` on Windows/macOS). Only verify a CJK/Unicode font (e.g., `NotoSerifJP-VF.ttf`, `yumin.ttf`) if your captions include non-Latin scripts.
- **Git hygiene (if inside a repo):** Add these lines to `.gitignore` so source media, EXIF/GPS manifests, temp caches, and exports are never committed:
  ```gitignore
  media/
  curation/
  project/assets/
  exports/
  *.fcproj
  _lc_*.jpg
  ```

---

## 8. Privacy Summary

All processing (scoring, face/saliency detection, dedup, denoising, grading, trimming, FilmCraft assembly, and MP4 export) runs **100% locally**. Before starting any project, choose **Privacy Mode (`privacy`)** or **Standard Mode (`standard`)** — see [SKILL.md](./SKILL.md#privacy-modes-required-gate--ask-user-in-step-1-if-unspecified) for exact restrictions, benefits, and drawbacks.
