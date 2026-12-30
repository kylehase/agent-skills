"""Hardened local auto-saving review webpage & HTTP Range server (127.0.0.1 only, stdlib)."""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import secrets
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from media_utils import atomic_write_json

MAX_BODY_BYTES = 1_048_576  # 1 MB safety cap for /api/save
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def parse_byte_range(header: Optional[str], file_size: int) -> Optional[tuple[int, int]]:
    """Parse HTTP Range header into inclusive (start, end). Returns None if invalid/unsatisfiable."""
    if not header or file_size <= 0:
        return None
    m = _RANGE_RE.match(header.strip())
    if not m:
        return None
    s_raw, e_raw = m.group(1), m.group(2)
    if not s_raw and not e_raw:
        return None
    if not s_raw:
        length = int(e_raw)
        if length <= 0:
            return None
        start = max(0, file_size - length)
        end = file_size - 1
    else:
        start = int(s_raw)
        end = int(e_raw) if e_raw else file_size - 1
        if start >= file_size or start > end:
            return None
        end = min(end, file_size - 1)
    return (start, end)


def validate_decisions_payload(payload: Any, known_ids: set[str], id_to_path: dict[str, str]) -> dict[str, Any]:
    """Validate and normalize /api/save JSON payload, enforcing known IDs and preserving excluded_paths."""
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object")

    def _clean_id_list(key: str) -> list[str]:
        raw = payload.get(key, [])
        if not isinstance(raw, list):
            raise ValueError(f"{key} must be a list")
        out: list[str] = []
        seen: set[str] = set()
        for item in raw:
            if not isinstance(item, str) or item not in known_ids:
                raise ValueError(f"Unknown or invalid ID in {key}: {item!r}")
            if item not in seen:
                out.append(item)
                seen.add(item)
        return out

    must = _clean_id_list("must")
    exclude = _clean_id_list("exclude")
    overlap = set(must) & set(exclude)
    if overlap:
        raise ValueError(f"IDs cannot be in both must and exclude: {sorted(overlap)}")

    raw_excl_paths = payload.get("excluded_paths", [])
    if not isinstance(raw_excl_paths, list) or not all(isinstance(p, str) for p in raw_excl_paths):
        raise ValueError("excluded_paths must be a list of strings")
    excl_paths = sorted(set(raw_excl_paths) | {id_to_path[cid] for cid in exclude if cid in id_to_path})

    raw_ov = payload.get("video_overrides", {})
    if not isinstance(raw_ov, dict):
        raise ValueError("video_overrides must be an object")
    clean_ov: dict[str, dict[str, Any]] = {}
    for cid, ov in raw_ov.items():
        if cid not in known_ids or not isinstance(ov, dict):
            raise ValueError(f"Invalid video_overrides entry: {cid!r}")
        entry: dict[str, Any] = {}
        for nk in ("start_s", "end_s", "audio_gain_db", "music_dip_db"):
            if nk in ov and ov[nk] is not None:
                if not isinstance(ov[nk], (int, float)) or isinstance(ov[nk], bool):
                    raise ValueError(f"{cid}.{nk} must be a number")
                entry[nk] = float(ov[nk])
        if "start_s" in entry and "end_s" in entry and entry["end_s"] <= entry["start_s"]:
            raise ValueError(f"{cid}: end_s must be greater than start_s")
        for bk in ("muted", "denoise"):
            if bk in ov:
                if not isinstance(ov[bk], bool):
                    raise ValueError(f"{cid}.{bk} must be boolean")
                entry[bk] = ov[bk]
        if entry:
            clean_ov[cid] = entry

    return {
        "updated_at": str(payload.get("updated_at") or datetime.now(timezone.utc).isoformat()),
        "must": must,
        "exclude": exclude,
        "excluded_paths": excl_paths,
        "video_overrides": clean_ov,
    }


def _safe_child_path(base_dir: Path, raw_path: str) -> Optional[Path]:
    """Ensure resolved path stays strictly inside base_dir (blocks traversal/symlinks)."""
    try:
        resolved = Path(raw_path).resolve()
        root = base_dir.resolve()
        if resolved.is_relative_to(root) and resolved.is_file():
            return resolved
    except (OSError, ValueError):
        return None
    return None


def build_review_html(manifest: dict[str, Any], candidates: dict[str, Any], token: str) -> str:
    """Build self-contained XSS-safe review.html (uses DOM textContent only, never innerHTML)."""
    selected_set = set(candidates.get("selected_ids", []))
    items_payload = []
    for it in manifest.get("images", []) + manifest.get("videos", []):
        items_payload.append({
            "cid": it["cid"],
            "name": it["name"],
            "type": it["type"],
            "group": it.get("group", ""),
            "dt": str(it.get("dt", ""))[:10],
            "score": it.get("score", 0),
            "duration": it.get("duration"),
            "shaky": bool(it.get("shaky")),
            "selected": it["cid"] in selected_set,
            "default_must": bool(it.get("must")),
        })
    embedded = json.dumps(items_payload, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Media Review Picker</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 0; background: #14161a; color: #e8ecf2; }}
  header {{ position: sticky; top: 0; z-index: 10; background: #1d2026; border-bottom: 1px solid #303642; padding: 12px 18px; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  .badge {{ padding: 4px 10px; border-radius: 999px; font-size: 13px; background: #264d36; color: #b7f5cc; }}
  .badge.err {{ background: #6b2222; color: #ffd0d0; }}
  button, select, input {{ background: #262b34; color: #eef2f7; border: 1px solid #3d4554; border-radius: 6px; padding: 6px 10px; cursor: pointer; }}
  button.active {{ background: #2d6cdf; border-color: #4d88ff; }}
  main {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px; padding: 16px; }}
  .card {{ background: #1e222a; border: 2px solid #2e3440; border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; }}
  .card.must {{ border-color: #e6b325; }}
  .card.exclude {{ opacity: 0.42; border-color: #d9534f; }}
  .thumb-wrap {{ position: relative; background: #0f1115; aspect-ratio: 16/10; display: flex; align-items: center; justify-content: center; }}
  .thumb-wrap img, .thumb-wrap video {{ max-width: 100%; max-height: 100%; object-fit: contain; }}
  .actions {{ display: flex; gap: 6px; padding: 8px; }}
  .actions button {{ flex: 1; font-size: 12px; padding: 5px; }}
  .meta {{ padding: 0 10px 8px; font-size: 12px; color: #b8c0cc; word-break: break-all; }}
  .vid-ctrl {{ padding: 0 10px 10px; display: flex; gap: 6px; align-items: center; font-size: 12px; flex-wrap: wrap; }}
  .vid-ctrl input[type=number] {{ width: 58px; }}
</style>
</head>
<body>
<header>
  <strong>Review Picker</strong>
  <select id="groupFilter"><option value="">All groups</option></select>
  <select id="typeFilter"><option value="">Images &amp; Videos</option><option value="image">Images</option><option value="video">Videos</option></select>
  <select id="selFilter"><option value="selected">Selected</option><option value="all">All (incl. Alternates)</option><option value="must">Must</option><option value="exclude">Excluded</option></select>
  <span id="saveStatus" class="badge">Ready</span>
  <button id="downloadBtn" type="button">Download JSON</button>
  <button id="finishBtn" type="button">Finish &amp; Close</button>
</header>
<main id="grid"></main>
<script id="itemsData" type="application/json">{embedded}</script>
<script>
const TOKEN = {json.dumps(token)};
const STORAGE_KEY = "highlight_review_draft_v1";
const ITEMS = JSON.parse(document.getElementById("itemsData").textContent);
let state = {{ updated_at: "", must: [], exclude: [], excluded_paths: [], video_overrides: {{}} }};
let saveTimer = null;

function setBadge(text, isErr) {{
  const el = document.getElementById("saveStatus");
  el.textContent = text;
  el.className = isErr ? "badge err" : "badge";
}}

function persistLocal() {{
  try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); }} catch (_e) {{}}
}}

async function saveServer() {{
  state.updated_at = new Date().toISOString();
  persistLocal();
  try {{
    const res = await fetch("/api/save", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json", "X-Review-Token": TOKEN }},
      body: JSON.stringify(state),
    }});
    if (!res.ok) throw new Error("HTTP " + res.status);
    setBadge("Saved \\u2713 " + new Date().toLocaleTimeString(), false);
  }} catch (_err) {{
    setBadge("Not saved \\u2014 Download JSON", true);
  }}
}}

function scheduleSave() {{
  persistLocal();
  setBadge("Saving...", false);
  if (saveTimer) clearTimeout(saveTimer);
  saveTimer = setTimeout(saveServer, 250);
}}

function setStatus(cid, kind) {{
  state.must = state.must.filter(x => x !== cid);
  state.exclude = state.exclude.filter(x => x !== cid);
  if (kind === "must") state.must.push(cid);
  if (kind === "exclude") state.exclude.push(cid);
  scheduleSave();
  render();
}}

function render() {{
  const gf = document.getElementById("groupFilter").value;
  const tf = document.getElementById("typeFilter").value;
  const sf = document.getElementById("selFilter").value;
  const grid = document.getElementById("grid");
  grid.replaceChildren();
  const mustSet = new Set(state.must);
  const exclSet = new Set(state.exclude);

  for (const it of ITEMS) {{
    if (gf && it.group !== gf) continue;
    if (tf && it.type !== tf) continue;
    const isMust = mustSet.has(it.cid);
    const isExcl = exclSet.has(it.cid);
    if (sf === "selected" && !it.selected && !isMust) continue;
    if (sf === "must" && !isMust) continue;
    if (sf === "exclude" && !isExcl) continue;

    const card = document.createElement("div");
    card.className = "card" + (isMust ? " must" : isExcl ? " exclude" : "");
    const tw = document.createElement("div");
    tw.className = "thumb-wrap";
    if (it.type === "video") {{
      const v = document.createElement("video");
      v.controls = true; v.preload = "none";
      v.poster = "/api/thumb/" + encodeURIComponent(it.cid);
      v.src = "/api/video/" + encodeURIComponent(it.cid);
      tw.appendChild(v);
    }} else {{
      const img = document.createElement("img");
      img.loading = "lazy";
      img.src = "/api/thumb/" + encodeURIComponent(it.cid);
      img.alt = it.cid;
      tw.appendChild(img);
    }}
    card.appendChild(tw);

    const acts = document.createElement("div");
    acts.className = "actions";
    for (const [label, kind, active] of [["Keep", "keep", !isMust && !isExcl], ["Must \\u2605", "must", isMust], ["Exclude \\u2715", "exclude", isExcl]]) {{
      const b = document.createElement("button");
      b.type = "button"; b.textContent = label;
      if (active) b.className = "active";
      b.addEventListener("click", () => setStatus(it.cid, kind));
      acts.appendChild(b);
    }}
    card.appendChild(acts);

    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = it.cid + " \\u00b7 " + it.group + " \\u00b7 " + it.dt + " \\u00b7 " + it.name;
    card.appendChild(meta);

    if (it.type === "video") {{
      const ov = state.video_overrides[it.cid] || {{}};
      const vc = document.createElement("div");
      vc.className = "vid-ctrl";
      const lbl = document.createElement("label");
      const cb = document.createElement("input");
      cb.type = "checkbox"; cb.checked = !!ov.muted;
      cb.addEventListener("change", () => {{
        state.video_overrides[it.cid] = Object.assign({{}}, state.video_overrides[it.cid], {{ muted: cb.checked }});
        scheduleSave();
      }});
      lbl.appendChild(cb); lbl.appendChild(document.createTextNode(" Mute"));
      vc.appendChild(lbl);
      const inB = document.createElement("input");
      inB.type = "number"; inB.step = "0.5"; inB.placeholder = "In s";
      if (ov.start_s !== undefined) inB.value = ov.start_s;
      inB.addEventListener("change", () => {{
        const val = inB.value === "" ? undefined : Number(inB.value);
        const cur = Object.assign({{}}, state.video_overrides[it.cid]);
        if (val === undefined) delete cur.start_s; else cur.start_s = val;
        state.video_overrides[it.cid] = cur; scheduleSave();
      }});
      const outB = document.createElement("input");
      outB.type = "number"; outB.step = "0.5"; outB.placeholder = "Out s";
      if (ov.end_s !== undefined) outB.value = ov.end_s;
      outB.addEventListener("change", () => {{
        const val = outB.value === "" ? undefined : Number(outB.value);
        const cur = Object.assign({{}}, state.video_overrides[it.cid]);
        if (val === undefined) delete cur.end_s; else cur.end_s = val;
        state.video_overrides[it.cid] = cur; scheduleSave();
      }});
      vc.appendChild(inB); vc.appendChild(outB);
      card.appendChild(vc);
    }}
    grid.appendChild(card);
  }}
}}

async function init() {{
  const groups = [...new Set(ITEMS.map(x => x.group))].sort();
  const gs = document.getElementById("groupFilter");
  for (const g of groups) {{
    const o = document.createElement("option");
    o.value = g; o.textContent = g; gs.appendChild(o);
  }}
  let diskState = null;
  try {{
    const r = await fetch("/api/state", {{ cache: "no-store" }});
    if (r.ok) diskState = await r.json();
  }} catch (_e) {{}}
  let localState = null;
  try {{ localState = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null"); }} catch (_e) {{}}
  if (localState && (!diskState || (localState.updated_at || "") > (diskState.updated_at || ""))) {{
    state = Object.assign(state, localState);
    scheduleSave();
  }} else if (diskState) {{
    state = Object.assign(state, diskState);
  }}
  for (const id of ["groupFilter", "typeFilter", "selFilter"]) {{
    document.getElementById(id).addEventListener("change", render);
  }}
  document.getElementById("downloadBtn").addEventListener("click", () => {{
    const blob = new Blob([JSON.stringify(state, null, 2)], {{ type: "application/json" }});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = "review_decisions.json"; a.click();
  }});
  document.getElementById("finishBtn").addEventListener("click", async () => {{
    if (saveTimer) {{ clearTimeout(saveTimer); await saveServer(); }}
    await fetch("/api/shutdown", {{ method: "POST", headers: {{ "X-Review-Token": TOKEN }} }}).catch(() => {{}});
    setBadge("Closed \\u2014 safe to close tab", false);
  }});
  render();
}}
init();
</script>
</body>
</html>"""


class ReviewHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], curation_dir: Path, media_root: Path, port_token: Optional[str] = None) -> None:
        self.curation_dir = curation_dir.resolve()
        self.media_root = media_root.resolve()
        self.thumbs_root = (self.curation_dir / "thumbs").resolve()
        self.decisions_path = self.curation_dir / "review_decisions.json"
        self.manifest = json.loads((self.curation_dir / "manifest.json").read_text(encoding="utf-8"))
        self.candidates = json.loads((self.curation_dir / "candidates.json").read_text(encoding="utf-8"))
        self.token = port_token or secrets.token_urlsafe(24)
        self.items_by_id: dict[str, dict[str, Any]] = {}
        for it in self.manifest.get("images", []) + self.manifest.get("videos", []):
            self.items_by_id[it["cid"]] = it
        self.known_ids = set(self.items_by_id.keys())
        self.id_to_path = {cid: it["path"] for cid, it in self.items_by_id.items()}
        self.html = build_review_html(self.manifest, self.candidates, self.token).encode("utf-8")
        (self.curation_dir / "review.html").write_bytes(self.html)
        super().__init__(server_address, _ReviewHandler)


class _ReviewHandler(BaseHTTPRequestHandler):
    server: ReviewHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _is_loopback_host(self) -> bool:
        host = (self.headers.get("Host") or "").split(":")[0].lower()
        if host not in ("127.0.0.1", "localhost"):
            return False
        origin = self.headers.get("Origin")
        if origin:
            oh = (urlparse(origin).hostname or "").lower()
            if oh not in ("127.0.0.1", "localhost"):
                return False
        return True

    def _check_post_auth(self) -> bool:
        if not self._is_loopback_host():
            self.send_error(HTTPStatus.FORBIDDEN, "Invalid host/origin")
            return False
        tok = self.headers.get("X-Review-Token") or ""
        if not secrets.compare_digest(tok, self.server.token):
            self.send_error(HTTPStatus.FORBIDDEN, "Invalid CSRF token")
            return False
        return True

    def _send_json(self, code: int, obj: Any) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _serve_file(self, path: Path, allow_range: bool = False) -> None:
        size = path.stat().st_size
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        rng = parse_byte_range(self.headers.get("Range"), size) if allow_range else None
        if allow_range and self.headers.get("Range") and rng is None:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return
        start, end = rng if rng else (0, size - 1)
        length = end - start + 1
        self.send_response(HTTPStatus.PARTIAL_CONTENT if rng else HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(65536, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_GET(self) -> None:
        if not self._is_loopback_host():
            self.send_error(HTTPStatus.FORBIDDEN, "Invalid host")
            return
        route = urlparse(self.path).path
        if route == "/":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(self.server.html)))
            self.end_headers()
            self.wfile.write(self.server.html)
            return
        if route == "/api/state":
            if self.server.decisions_path.exists():
                data = json.loads(self.server.decisions_path.read_text(encoding="utf-8"))
            else:
                data = {"updated_at": "", "must": [], "exclude": [], "excluded_paths": [], "video_overrides": {}}
            self._send_json(HTTPStatus.OK, data)
            return
        if route.startswith("/api/thumb/"):
            cid = route.removeprefix("/api/thumb/")
            it = self.server.items_by_id.get(cid)
            p = _safe_child_path(self.server.thumbs_root, it["thumb"]) if it else None
            if not p:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self._serve_file(p, allow_range=False)
            return
        if route.startswith("/api/video/"):
            cid = route.removeprefix("/api/video/")
            it = self.server.items_by_id.get(cid)
            if not it or it.get("type") != "video":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            p = _safe_child_path(self.server.media_root, it["path"])
            if not p:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self._serve_file(p, allow_range=True)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if not self._check_post_auth():
            return
        route = urlparse(self.path).path
        if route == "/api/shutdown":
            self._send_json(HTTPStatus.OK, {"ok": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if route == "/api/save":
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Expected application/json"})
                return
            try:
                clen = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return
            if clen <= 0 or clen > MAX_BODY_BYTES:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Body size out of range"})
                return
            try:
                raw = json.loads(self.rfile.read(clen).decode("utf-8"))
                clean = validate_decisions_payload(raw, self.server.known_ids, self.server.id_to_path)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            atomic_write_json(self.server.decisions_path, clean)
            self._send_json(HTTPStatus.OK, {"ok": True, "updated_at": clean["updated_at"]})
            return
        self.send_error(HTTPStatus.NOT_FOUND)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Start auto-saving local review webpage (127.0.0.1 only)")
    ap.add_argument("--curation", required=True, help="Curation dir containing manifest.json & candidates.json")
    ap.add_argument("--media", required=True, help="Media root folder")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    srv = ReviewHTTPServer(("127.0.0.1", args.port), Path(args.curation), Path(args.media))
    print(f"Review picker running at http://127.0.0.1:{srv.server_address[1]}/  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
