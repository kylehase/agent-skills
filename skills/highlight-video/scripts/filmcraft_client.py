"""Standalone headless FilmCraft MCP JSON-RPC client & safe sequence assembler."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Optional

TICKS_PER_SEC = 254_016_000_000
DEFAULT_FILMCRAFT_CLI = r"C:\Program Files\FilmCraft\filmcraft-cli.exe"


def sec_to_ticks(sec: float) -> int:
    return int(round(float(sec) * TICKS_PER_SEC))


class FilmCraftSession:
    """Headless stdio JSON-RPC session for `filmcraft-cli mcp`."""

    def __init__(self, cli_path: str = DEFAULT_FILMCRAFT_CLI) -> None:
        self.proc = subprocess.Popen(
            [cli_path, "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            shell=False,
        )
        self._id = 0
        self._rpc("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "highlight-video-toolkit", "version": "1.0"},
        })
        self._notify("notifications/initialized")

    def __enter__(self) -> "FilmCraftSession":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _notify(self, method: str, params: Optional[dict[str, Any]] = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._id += 1
        msg = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"FilmCraft MCP closed unexpectedly: {err}")
        return json.loads(line)

    def tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        resp = self._rpc("tools/call", {"name": name, "arguments": args})
        res = resp.get("result", {})
        txt = next((c.get("text", "") for c in res.get("content", []) if c.get("type") == "text"), "")
        if res.get("isError", False):
            raise RuntimeError(f"FilmCraft tool {name} error: {txt}")
        try:
            return json.loads(txt) if txt else {}
        except json.JSONDecodeError:
            return {"raw": txt}

    def cmd(self, cid: str, params: Optional[dict[str, Any]] = None, allow_fail: bool = False) -> dict[str, Any]:
        try:
            return self.tool("execute_command", {"command": cid, "params": params or {}})
        except RuntimeError as exc:
            if allow_fail:
                return {"_error": str(exc)}
            raise

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.terminate()


def assemble_sequence(
    plan: dict[str, Any],
    fcproj_path: Path | str,
    session: Any,
    project_name: str = "Highlight Video",
    sequence_name: str = "Main Edit",
) -> dict[str, Any]:
    """
    Assemble a complete FilmCraft timeline using the canonical `audio`/`video`/`items` schema.
    Respects explicit `muted: bool` so anullsrc-padded clips are NEVER placed on A1.
    """
    items = plan["items"]
    soundtrack = plan.get("soundtrack")
    soundtrack_dur = float(plan.get("soundtrack_duration") or 0.0)

    session.cmd("file.newProject", {"name": project_name})
    session.cmd("file.newSequence", {
        "name": sequence_name,
        "width": int(plan["width"]),
        "height": int(plan["height"]),
        "fps": int(plan["fps"]),
        "sampleRate": 48000,
        "video": 2,
        "audio": 2,
    })

    session.cmd("timeline.setTrack", {"track": "V1", "name": "Story"}, allow_fail=True)
    session.cmd("timeline.setTrack", {"track": "A1", "name": "Clip Audio"}, allow_fail=True)
    session.cmd("timeline.setTrack", {"track": "A2", "name": "Music"}, allow_fail=True)

    bins: dict[str, list[str]] = {}
    for it in items:
        bn = "00_Titles" if it["kind"] in ("title", "chapter", "outro") else str(it.get("bin") or it.get("chapter") or "01_Media")
        bins.setdefault(bn, [])
        if it["path"] not in bins[bn]:
            bins[bn].append(it["path"])

    item_by_path: dict[str, Any] = {}
    for bn in sorted(bins.keys()):
        br = session.cmd("file.newBin", {"name": bn}, allow_fail=True)
        bid = br.get("bin") or br.get("item") or br.get("id")
        imp_args: dict[str, Any] = {"paths": bins[bn]}
        if bid is not None:
            imp_args["bin"] = bid
        imp = session.tool("media_import", imp_args)
        for ps, iid in zip(bins[bn], imp.get("items", [])):
            item_by_path[ps] = iid

    placed: list[dict[str, Any]] = []
    gain_map: dict[str, float] = {}
    expected_a1 = 0
    t_cur = 0.0

    for idx, it in enumerate(items):
        iid = item_by_path[it["path"]]
        dur = float(it["duration"])
        muted = bool(it.get("muted", False))
        use_a1 = (it["kind"] == "video") and bool(it.get("has_audio")) and not muted
        if use_a1:
            expected_a1 += 1
            gain_map[Path(it["path"]).name] = float(it.get("audio_gain_db", -9.0))
        params: dict[str, Any] = {
            "item": iid,
            "track": "V1",
            "time": sec_to_ticks(t_cur),
            "duration": sec_to_ticks(dur),
            "video": True,
            "audio": use_a1,
        }
        if use_a1:
            params["audioTrack"] = "A1"
        pr = session.cmd("timeline.place", params)
        vid = pr.get("videoClip") or pr.get("clip")
        placed.append({
            "idx": idx,
            "kind": it["kind"],
            "v_clip": vid,
            "start": t_cur,
            "dur": dur,
            "tr": it.get("transition_in", "cross_dissolve"),
            "kb": it.get("kb_dir", "in"),
        })
        t_cur += dur

    tr_ok = kb_ok = 0
    for i, pc in enumerate(placed):
        cid = pc["v_clip"]
        if cid is None:
            continue
        if i > 0 and pc["tr"] and pc["tr"] != "none":
            frames = 20 if pc["tr"] in ("dip_to_white", "dip_to_black") else 12
            r = session.cmd("sequence.applyVideoTransition", {"clip": cid, "effect": pc["tr"], "frames": frames, "edge": "in", "align": "center"}, allow_fail=True)
            if "_error" not in r:
                tr_ok += 1
        if pc["kind"] in ("still", "collage"):
            s0, s1 = (100.0, 105.5) if pc["kb"] == "in" else (105.5, 100.0)
            if pc["kind"] == "collage":
                s0, s1 = 100.0, 103.5
            r1 = session.cmd("effects.setParam", {"clip": cid, "effect": "motion", "param": "scale", "value": s0, "time": sec_to_ticks(pc["start"]), "keyframe": True}, allow_fail=True)
            r2 = session.cmd("effects.setParam", {"clip": cid, "effect": "motion", "param": "scale", "value": s1, "time": sec_to_ticks(pc["start"] + pc["dur"]), "keyframe": True}, allow_fail=True)
            if "_error" not in r1 and "_error" not in r2:
                kb_ok += 1

    if soundtrack:
        m_br = session.cmd("file.newBin", {"name": "99_Music"}, allow_fail=True)
        m_bid = m_br.get("bin") or m_br.get("item") or m_br.get("id")
        m_args: dict[str, Any] = {"paths": [soundtrack]}
        if m_bid is not None:
            m_args["bin"] = m_bid
        music_id = session.tool("media_import", m_args)["items"][0]
        session.cmd("timeline.place", {
            "item": music_id,
            "track": "A2",
            "time": 0,
            "duration": sec_to_ticks(min(soundtrack_dur or t_cur, t_cur)),
            "video": False,
            "audio": True,
        })

    # Canonical FilmCraft schema uses "audio" / "video" and "items" (NOT "audioTracks"/"clips")
    seq = session.tool("sequence_inspect", {})
    aud = seq.get("audio", [])
    gain_ok = 0
    if aud:
        for c in aud[0].get("items", []):
            rg = session.cmd("clip.audioGain", {"clips": [c["clip"]], "mode": "set", "db": gain_map.get(c.get("name", ""), -9.0)}, allow_fail=True)
            if "_error" not in rg:
                gain_ok += 1
        if soundtrack and len(aud) >= 2 and aud[1].get("items"):
            session.cmd("sequence.applyAudioTransition", {"clip": aud[1]["items"][0]["clip"], "effect": "exponential_fade", "frames": 60, "edge": "out"}, allow_fail=True)

    session.cmd("file.saveAs", {"path": str(fcproj_path)})
    return {
        "clips": len(placed),
        "duration": round(t_cur, 3),
        "transitions": tr_ok,
        "ken_burns": kb_ok,
        "a1_expected": expected_a1,
        "a1_leveled": gain_ok,
    }
