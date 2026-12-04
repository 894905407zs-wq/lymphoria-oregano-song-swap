#!/usr/bin/env python3
"""Side-by-side single-page 3-column comparison board for NutriSecret song-swap skills
(garlic-song-swap, oil-of-oregano-song-swap, lymphoria-oregano-song-swap).

Single-page 3-column layout (no homepage jump):
- Left sidebar (batch mode, --runs): vertical list of all videos in the batch — click to switch in place.
- Top header center: live word-diff rewrite banner following playback across both visual segments and Suno lyric graft windows.
- Center stage: synced original vs delivered 9:16 players + 3 timeline lanes (visual / Suno lyric / watermark) + controls + "仅连播替换段".
- Right sidebar: chronological replaced segments & audio-only Suno windows that auto-follow playback, each with an inline feedback textarea + persistent /api/feedback save + one-click copy all feedback.

Usage:
    compare_board.py --run RUN [--edited FINAL.mp4] [--out DIR] [--serve] [--port 8769] [--copy-media]
    compare_board.py --runs RUN1 RUN2 ... --serve [--port 8769] [--copy-media]
    (In --runs, each entry may also be "RUN=EDITED.mp4" to specify an explicit final MP4.)
"""
from __future__ import annotations

import argparse
import html
import http.server
import json
import mimetypes
import os
import re
import shutil
import socketserver
import subprocess
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
SKILL = HERE.parent

KIND_LABEL = {
    "replace": "首生换镜",
    "regen": "定向补做",
    "both": "换镜+改词",
    "audio": "Suno 改词",
    "issue": "轻微瑕疵",
}


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_skill_brand() -> dict:
    prof = SKILL / "assets" / "product-profile.json"
    brand_to = "NutriSecret"
    brand_from = "Resilia"
    wm = "NUTRISECRET"
    if prof.is_file():
        try:
            d = read_json(prof)
            if d.get("product_name"):
                brand_to = str(d["product_name"])
            if d.get("brand"):
                wm = re.split(r"[\s®™]+", str(d["brand"]).strip())[0].upper() or wm
            br = d.get("brand_replacement") or {}
            if isinstance(br, dict) and br:
                brand_from = next(iter(br.keys()))
        except Exception:
            pass
    return {"brandFrom": brand_from, "brandTo": brand_to, "productWm": wm}


def probe_video(path: Path) -> dict:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=r_frame_rate,duration:format=duration",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    info = json.loads(out)
    stream = (info.get("streams") or [{}])[0]
    fmt = info.get("format") or {}
    rfr = stream.get("r_frame_rate") or "24/1"
    num, den = (int(x) for x in rfr.split("/")) if "/" in rfr else (int(float(rfr)), 1)
    fps = num / den if den else 24.0
    dur = float(stream.get("duration") or fmt.get("duration") or 0.0)
    return {"fps": round(fps, 4), "duration": round(dur, 4)}


def find_delivered_video(run: Path) -> Path:
    patterns = (
        "*-nutrisecret-*-final*.mp4",
        "*-nutrisecret*.mp4",
        "delivered-*.mp4",
        "*-final*.mp4",
        "delivered/*.mp4",
    )
    for pattern in patterns:
        candidates = sorted(
            (p for p in run.glob(pattern) if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]
    for rel in ("recut/strict-recut.mp4", "recut/final.mp4"):
        p = run / rel
        if p.is_file():
            return p
    # Check production-run.json delivered output if recorded
    pr = run / "production-run.json"
    if pr.is_file():
        try:
            st = read_json(pr)
            for k in ("delivered_video", "final_video", "output_video"):
                v = st.get(k) or ((st.get("stages") or {}).get("deliver") or {}).get("output")
                if v and Path(v).is_file():
                    return Path(v)
        except Exception:
            pass
    raise FileNotFoundError(f"No delivered/final MP4 or recut/strict-recut.mp4 found in {run}")


def _strip_tc_prefix(text: str) -> str:
    return re.sub(r"^\s*\d{2}:\d{2}:\d{2}:\d{2}\s*[-–]\s*\d{2}:\d{2}:\d{2}:\d{2}\s*", "", str(text or "")).strip()


def _describe_segment(run: Path, sid: str, det_by_id: dict) -> str:
    if sid in det_by_id and det_by_id[sid].get("competitor_evidence"):
        return _strip_tc_prefix(det_by_id[sid]["competitor_evidence"])
    for pdir in (run / "prompts-r1", run / "prompts"):
        fpath = pdir / f"{sid}-facts.json"
        if fpath.is_file():
            try:
                shots = read_json(fpath).get("shots") or []
                seen = [str(s.get("what_is_seen") or "").strip() for s in shots if s.get("what_is_seen")]
                if seen:
                    return " → ".join(seen)
            except Exception:
                pass
    m = re.match(r"^(S\d+[a-z]?)-(\d+)(?:-R\d+)?$", sid)
    if m:
        base_id, shot_idx_str = m.group(1), m.group(2)
        shot_idx = int(shot_idx_str) - 1
        for pdir in (run / "prompts", run / "prompts-r1"):
            fpath = pdir / f"{base_id}-facts.json"
            if fpath.is_file():
                try:
                    shots = read_json(fpath).get("shots") or []
                    if 0 <= shot_idx < len(shots) and shots[shot_idx].get("what_is_seen"):
                        return str(shots[shot_idx]["what_is_seen"]).strip()
                except Exception:
                    pass
    pm = re.match(r"^(S\d+)", sid)
    if pm and pm.group(1) in det_by_id:
        ev = _strip_tc_prefix(det_by_id[pm.group(1)].get("competitor_evidence") or "")
        if ev:
            return ev
    return ""


def _defect_matches_row(defect_text: str, sid: str, s0: float, s1: float) -> bool:
    if sid in defect_text:
        return True
    for m in re.finditer(r"(\d{2}):(\d{2}(?:\.\d+)?)", defect_text):
        t = int(m.group(1)) * 60.0 + float(m.group(2))
        if s0 - 0.5 <= t <= s1 + 0.5:
            return True
    return False


def render_page(payload: dict, title: str) -> str:
    return (
        TEMPLATE.replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False).replace("</", "<\\/"))
        .replace("__TITLE__", html.escape(title))
    )


def build_board(args: argparse.Namespace) -> Path:
    run = Path(args.run).resolve()
    edit_plan = read_json(run / "edit-plan.json")
    source_video = Path(edit_plan["source_video"]).resolve()
    delivered_video = Path(args.edited).resolve() if getattr(args, "edited", None) else find_delivered_video(run)

    det_path = run / "visual-detection" / "detected-segments.json"
    det_by_id = {}
    if det_path.is_file():
        for seg in read_json(det_path).get("segments", []):
            det_by_id[seg["id"]] = seg

    vr_path = run / "visual-review.json"
    vr_by_id = {}
    if vr_path.is_file():
        for item in read_json(vr_path).get("items", []):
            vr_by_id[item["id"]] = item

    graft_path = run / "audio" / "graft" / "graft-report.json"
    graft = read_json(graft_path) if graft_path.is_file() else {}
    changes_path = run / "audio" / "changes.json"
    changes_spec = read_json(changes_path) if changes_path.is_file() else {}
    changes_by_id = {c["id"]: c for c in changes_spec.get("changes", [])}

    audit_path = run / "final-audit.json"
    audit = read_json(audit_path) if audit_path.is_file() else {}
    known_defects = audit.get("known_defects") or []

    recut_report_path = run / "recut" / "strict-recut-report.json"
    recut_report = read_json(recut_report_path) if recut_report_path.is_file() else {}
    wm_stamps = []
    if isinstance(recut_report.get("watermark_stamp"), dict):
        for span in recut_report["watermark_stamp"].get("spans") or []:
            if isinstance(span, (list, tuple)) and len(span) >= 2:
                wm_stamps.append([round(float(span[0]), 3), round(float(span[1]), 3)])

    src_info = probe_video(source_video)
    out_info = probe_video(delivered_video)
    fps = src_info["fps"]

    # Build audio graft windows
    audio_windows = []
    for w in graft.get("windows", []):
        entry = round(float(w.get("entry_s", w.get("start_s", 0))), 3)
        exit_ = round(float(w.get("exit_s", w.get("end_s", 0))), 3)
        lyric_start = round(float(w.get("start_s", entry)), 3)
        lyric_end = round(float(w.get("end_s", exit_)), 3)
        uids = w.get("unit_ids") or []
        rewrites = []
        for uid in uids:
            c = changes_by_id.get(uid)
            if c:
                rewrites.append({"old": c.get("lyric", ""), "new": c.get("revised", "")})
        audio_windows.append(
            {
                "id": w["id"],
                "start": entry,
                "end": exit_,
                "lyricStart": lyric_start,
                "lyricEnd": lyric_end,
                "rewrites": rewrites,
                "basis": w.get("selection_basis") or "",
            }
        )

    # Build visual replacement rows
    rows = []
    matched_wids = set()
    for rep in sorted(edit_plan.get("replacements", []), key=lambda x: float(x["source_start"])):
        sid = rep["id"]
        s0 = round(float(rep["source_start"]), 3)
        s1 = round(float(rep["source_end"]), 3)
        vr = vr_by_id.get(sid) or {}
        gen_file = Path(rep.get("generated_file", "")).name
        attempts = vr.get("attempts") or []
        is_regen = (
            len(attempts) > 1
            or ("-R1" in sid)
            or ("-R2" in sid)
            or ("R1" in gen_file)
            or ("R2" in gen_file)
            or ("final" in gen_file)
        )

        overlapping_audio = [
            w for w in audio_windows if not (w["lyricEnd"] <= s0 or w["lyricStart"] >= s1)
        ]
        for w in overlapping_audio:
            matched_wids.add(w["id"])
        rewrites = [rw for w in overlapping_audio for rw in w["rewrites"]]

        issue_parts = [str(d) for d in known_defects if _defect_matches_row(str(d), sid, s0, s1)]
        issue_text = "；".join(issue_parts)

        if overlapping_audio:
            kind = "both"
        elif is_regen:
            kind = "regen"
        else:
            kind = "replace"

        note_parts = []
        if is_regen:
            note_parts.append("局部单镜定向补做后按帧无缝拼回")
        else:
            note_parts.append("首轮一次生成通过")
        if overlapping_audio:
            note_parts.append("同步叠加 Suno 改词嫁接 + 字幕重绘")

        rows.append(
            {
                "slot": sid,
                "kind": kind,
                "isRegen": is_regen,
                "isAudioOnly": False,
                "src": [s0, s1],
                "out": [s0, s1],
                "dur": round(s1 - s0, 2),
                "what": _describe_segment(run, sid, det_by_id),
                "rewrites": rewrites,
                "model": "100x-minimax-h3 (768P)" + (" + Suno replaceMusic" if overlapping_audio else ""),
                "file": gen_file,
                "attempts": len(attempts) or 1,
                "issue": issue_text,
                "note": "；".join(note_parts),
            }
        )

    # Also include audio-only Suno lyric graft windows so the right sidebar covers every lyric change too
    for w in audio_windows:
        if w["id"] in matched_wids:
            continue
        s0, s1 = w["lyricStart"], w["lyricEnd"]
        if s1 <= s0:
            s0, s1 = w["start"], w["end"]
        rows.append(
            {
                "slot": w["id"],
                "kind": "audio",
                "isRegen": False,
                "isAudioOnly": True,
                "src": [s0, s1],
                "out": [s0, s1],
                "dur": round(max(0.0, s1 - s0), 2),
                "what": "保留原片画面 · 仅 Suno 唱词嫁接 + 字幕重绘",
                "rewrites": w["rewrites"],
                "model": "Suno replaceMusic",
                "file": "",
                "attempts": 1,
                "issue": "",
                "note": w.get("basis") or "Suno 改词嫁接窗口",
            }
        )
    rows.sort(key=lambda r: (r["src"][0], 0 if not r["isAudioOnly"] else 1))

    # Read Suno audio cost if ledger exists
    audio_cost = 0.0
    for ledger_path in (run / "audio" / "graft" / "graft-ledger.json", run / "audio" / "graft-slice" / "graft-ledger.json"):
        if ledger_path.is_file():
            led = read_json(ledger_path)
            cost = 0.0
            cost += float((led.get("source") or {}).get("upload_cost") or 0)
            for c in (led.get("chunks") or {}).values():
                cost += float(c.get("upload_cost") or 0)
            for w in (led.get("windows") or {}).values():
                for a in w.get("attempts") or []:
                    cost += float(a.get("cost") or 0)
            if cost > 0:
                audio_cost = cost
                break

    board = Path(args.out).resolve() if getattr(args, "out", None) else (run / "对比看板")
    media_dir = board / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    def link_or_copy(src_file: Path, name: str) -> str:
        dst = media_dir / name
        if getattr(args, "copy_media", False):
            if not dst.is_file() or dst.is_symlink() or dst.stat().st_size != src_file.stat().st_size:
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                shutil.copy2(src_file, dst)
        else:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(src_file, dst)
        return f"media/{name}"

    sbrand = load_skill_brand()
    data = {
        "title": getattr(args, "title", None) or source_video.stem,
        "id": source_video.stem,
        "brandFrom": changes_spec.get("competitor_brand") or sbrand["brandFrom"],
        "brandTo": sbrand["brandTo"],
        "productWm": sbrand["productWm"],
        "fps": fps,
        "source": link_or_copy(source_video, "original.mp4"),
        "edited": link_or_copy(delivered_video, "edited.mp4"),
        "originalDuration": src_info["duration"],
        "editedDuration": out_info["duration"],
        "rows": rows,
        "audioWindows": audio_windows,
        "stamped": wm_stamps,
        "kindLabel": KIND_LABEL,
        "audioCost": round(audio_cost, 4),
        "knownDefects": known_defects,
    }

    (board / "board_data.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    payload = {"batchTitle": data["title"], "apiEnabled": False, "boards": [data]}
    (board / "index.html").write_text(render_page(payload, data["title"]), encoding="utf-8")
    print(
        json.dumps(
            {
                "board": str(board / "index.html"),
                "segments": sum(1 for r in rows if not r.get("isAudioOnly")),
                "regen_segments": sum(1 for r in rows if r["isRegen"]),
                "audio_windows": len(audio_windows),
                "audio_cost": round(audio_cost, 4),
                "original_duration": src_info["duration"],
                "edited_duration": out_info["duration"],
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    return board.resolve()


def _load_board_data(bdir: Path) -> dict:
    dj = bdir / "board_data.json"
    if dj.is_file():
        return read_json(dj)
    idx = bdir / "index.html"
    if idx.is_file():
        txt = idx.read_text(encoding="utf-8")
        m = re.search(r'<script type="application/json" id="data">([\s\S]*?)</script>', txt)
        if m:
            raw = json.loads(m.group(1).replace("<\\/", "</"))
            if isinstance(raw, dict) and "boards" in raw and raw["boards"]:
                return raw["boards"][0]
            return raw
    raise SystemExit(f"Cannot load board_data.json from {bdir}")


def _prefix_media(data: dict, prefix: str) -> dict:
    d = json.loads(json.dumps(data))
    p = prefix.rstrip("/") + "/"
    for k in ("source", "edited"):
        if d.get(k) and not str(d[k]).startswith(("http://", "https://", "/")):
            d[k] = p + str(d[k]).lstrip("/")
    return d


TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>换品对比 · __TITLE__</title>
<style>
:root{color-scheme:dark;--bg:#0f1211;--surface:#161a18;--panel:#1b201d;--line:#28312c;--line2:#34413a;--ink:#eef4f0;--muted:#9aa89f;--dim:#6f7f76;--accent:#a9e8c8;--accent-bg:#21372c;
--k-replace:#77ba95;--k-regen:#a993ef;--k-both:#e5b567;--k-audio:#f0d36b;--k-issue:#df8c82;--k-stamp:#d9dee0;--warn:#f0c36d}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;background:var(--bg);color:var(--ink);font-family:Inter,-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft Yahei",sans-serif;font-size:13px;display:flex;flex-direction:column;overflow:hidden}
button,select,textarea,input{font:inherit;color:inherit}
button{cursor:pointer}
button:focus-visible,select:focus-visible,input:focus-visible,textarea:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
h1,h2,p{margin:0}

/* TOP HEADER WITH LIVE REWRITE BAR */
.top{flex:none;display:grid;grid-template-columns:minmax(210px,auto) minmax(260px,1fr) auto;align-items:center;gap:12px;border-bottom:1px solid var(--line);padding:10px 16px;background:#131715;min-height:66px}
.brand-box{min-width:0}
h1{font-size:16px;font-weight:700;letter-spacing:-.02em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.meta{margin-top:3px;color:var(--muted);font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}

/* LIVE REWRITE BANNER IN HEADER CENTER */
.top-rw{display:flex;align-items:center;gap:10px;min-width:0;border:1px solid var(--line2);border-radius:9px;padding:7px 12px;background:#191f1c;min-height:46px;transition:border-color .15s,background .15s}
.top-rw.has-rw{border-color:#8b7537;background:linear-gradient(90deg,rgba(240,211,107,.13),rgba(169,232,200,.06))}
.top-rw-badge{flex:none;font-size:11px;font-weight:700;padding:3px 8px;border-radius:5px;background:#26302a;color:var(--muted);white-space:nowrap}
.top-rw.has-rw .top-rw-badge{background:var(--k-audio);color:#18160c}
.top-rw-body{flex:1;min-width:0;display:flex;flex-direction:column;gap:2px;max-height:56px;overflow-y:auto;scrollbar-width:thin}
.top-rw-line{font-size:12.5px;line-height:1.38;display:flex;align-items:baseline;gap:6px;flex-wrap:wrap}
.top-rw-line .rw-old{color:#c9aba6;text-decoration:line-through}
.top-rw-line .rw-old mark{background:rgba(223,140,130,.24);color:#ffd0c9;padding:0 3px;border-radius:3px;text-decoration:line-through}
.top-rw-line .rw-arr{color:var(--dim);font-weight:700}
.top-rw-line .rw-new{color:#e7f7ee;font-weight:600}
.top-rw-line .rw-new mark{background:rgba(169,232,200,.24);color:#b7f5d5;padding:0 3px;border-radius:3px;font-weight:700}
.top-rw-empty{font-size:11.5px;color:var(--muted);display:flex;align-items:center;gap:5px;flex-wrap:wrap;line-height:1.45}
.rw-jump-pill{border:1px solid #4c4529;background:#252216;color:#f0d36b;border-radius:4px;padding:1px 6px;font-size:11px;font-weight:600}
.rw-jump-pill:hover{background:#35301d;border-color:#f0d36b}

.stats{display:flex;gap:6px;flex-wrap:nowrap}
.stat{border:1px solid var(--line);border-radius:7px;padding:5px 8px;background:var(--surface);min-width:72px}
.stat b{display:block;font-size:13px;font-variant-numeric:tabular-nums;white-space:nowrap}
.stat span{font-size:10px;color:var(--muted);white-space:nowrap}

/* 3-COLUMN APP SHELL */
.shell{flex:1;min-height:0;display:grid;grid-template-columns:228px minmax(0,1fr) 340px;gap:0;overflow:hidden}
.shell.single-mode{grid-template-columns:minmax(0,1fr) 340px}
.shell.single-mode .left-rail{display:none}

/* LEFT SIDEBAR: BATCH VIDEO LIST */
.left-rail{border-right:1px solid var(--line);background:#121614;display:flex;flex-direction:column;min-height:0}
.rail-head{flex:none;padding:10px 12px;border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between;gap:6px}
.rail-head h2{font-size:12.5px;font-weight:700;color:#dce8e0}
.rail-sub{font-size:11px;color:var(--muted)}
.video-list{flex:1;overflow-y:auto;padding:8px;display:flex;flex-direction:column;gap:6px;scrollbar-width:thin}
.v-item{width:100%;text-align:left;border:1px solid var(--line);border-radius:8px;padding:8px 10px;background:var(--surface);transition:background .12s,border-color .12s;display:flex;flex-direction:column;gap:4px}
.v-item:hover{background:#1c231f;border-color:#3f5146}
.v-item.active{background:var(--accent-bg);border-color:var(--accent);box-shadow:inset 3px 0 0 var(--accent)}
.v-row1{display:flex;align-items:center;justify-content:space-between;gap:6px}
.v-idx{font-size:10px;font-weight:700;color:var(--muted);font-variant-numeric:tabular-nums;background:#232b26;padding:1px 5px;border-radius:4px}
.v-item.active .v-idx{background:var(--accent);color:#102118}
.v-id{font-size:12px;font-weight:650;font-variant-numeric:tabular-nums;flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.v-fb-dot{flex:none;font-size:10px;font-weight:700;padding:1px 6px;border-radius:99px;background:rgba(240,195,109,.18);color:#f3cf7c;border:1px solid rgba(240,195,109,.45)}
.v-row2{display:flex;align-items:center;justify-content:space-between;gap:6px;font-size:10.5px;color:var(--muted);font-variant-numeric:tabular-nums}

/* CENTER STAGE */
.center-stage{min-width:0;min-height:0;overflow-y:auto;padding:12px 14px 18px;display:flex;flex-direction:column;gap:10px;scrollbar-width:thin}
.players{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.player{border:1px solid var(--line);border-radius:10px;overflow:hidden;background:var(--surface);min-width:0}
.player-title{height:34px;padding:0 10px;display:flex;gap:6px;justify-content:space-between;align-items:center;border-bottom:1px solid var(--line)}
.player-label{display:flex;gap:6px;align-items:center;font-weight:650;font-size:12px;white-space:nowrap}
.player-label::before{content:"";width:6px;height:6px;border-radius:50%;background:#909f95}
.edited .player-label::before{background:var(--accent)}
.video-time{font-variant-numeric:tabular-nums;color:var(--muted);font-size:11px;white-space:nowrap}
.viewport{height:clamp(280px,calc(100dvh - 345px),620px);background:#090c0a;display:grid;place-items:center;cursor:pointer;position:relative}
video{position:absolute;inset:0;display:block;width:100%;height:100%;object-fit:contain;background:#090c0a}
.badge{position:absolute;left:8px;top:8px;font-size:11px;padding:2px 7px;border-radius:5px;background:rgba(16,19,18,.84);border:1px solid var(--line);pointer-events:none}

.deck{border:1px solid var(--line);border-radius:10px;background:var(--surface);padding:8px 10px}
.lane{display:grid;grid-template-columns:64px minmax(0,1fr);align-items:center;gap:8px}
.lane-name{font-size:10px;color:var(--muted);text-align:right;white-space:nowrap}
.timeline{position:relative;height:28px}
.track{position:absolute;left:6px;right:6px;top:9px;height:10px;border-radius:4px;background:#2c3530;overflow:hidden;pointer-events:none}
.mark{position:absolute;top:0;height:100%;opacity:.92;border-left:1px solid rgba(255,255,255,.35)}
.playhead{position:absolute;top:4px;bottom:4px;width:2px;background:#fff;pointer-events:none;margin-left:-1px}
.timeline input{position:absolute;inset:0;width:100%;height:28px;margin:0;appearance:none;background:transparent;cursor:pointer}
.timeline input::-webkit-slider-runnable-track{height:28px;background:transparent}
.timeline input::-webkit-slider-thumb{appearance:none;width:4px;height:28px;background:transparent}
.timeline input::-moz-range-thumb{width:4px;height:28px;background:transparent;border:0}
.thin{position:relative;height:8px;margin:2px 6px}
.thin .bg{position:absolute;inset:0;border-radius:3px;background:#222927}
.thin .mark{border:0}
.toolbar{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;padding-top:6px}
.group{display:flex;align-items:center;gap:5px;flex-wrap:wrap}
.control{border:1px solid #36413a;background:#202722;border-radius:6px;height:30px;padding:0 10px;font-size:11.5px;white-space:nowrap}
.control:hover{background:#2a362e;border-color:#55705d}
.control[aria-pressed="true"]{background:#2a4737;border-color:var(--accent);color:#d7f9e7}
.play{background:#b0eacb;border-color:#b0eacb;color:#17271e;min-width:72px;font-weight:700}
.play:hover{background:#caefda;color:#17271e}
.clock{font-variant-numeric:tabular-nums;font-size:11.5px;color:#dce9e1;white-space:nowrap}
.segmented{display:flex;gap:2px;background:#121713;border:1px solid #36413a;border-radius:6px;padding:2px}
.segmented button{border:0;background:transparent;color:var(--muted);font-size:11px;padding:4px 7px;border-radius:4px}
.segmented button[aria-pressed="true"]{color:#c8efda;background:#2a4737}
.rate{height:28px;padding:0 6px;background:#202722;border:1px solid #36413a;border-radius:6px;font-size:11px}
.chips{display:flex;gap:5px;overflow-x:auto;padding:7px 2px 2px;scrollbar-width:thin}
.chip{flex:none;height:24px;padding:0 7px;border:1px solid #35453b;border-radius:5px;background:#1b251e;font-size:11px;font-variant-numeric:tabular-nums;display:flex;align-items:center;gap:4px}
.chip i{width:6px;height:6px;border-radius:2px;display:inline-block}
.chip.active{background:#355344;border-color:#7fb197}
.chip.has-fb{border-color:#b79144}
.legend{display:flex;gap:10px;flex-wrap:wrap;color:var(--muted);font-size:10.5px;margin-top:6px}
.legend span{display:flex;align-items:center;gap:4px}
.legend i{width:8px;height:8px;border-radius:2px;display:inline-block}
.hint{font-size:10.5px;color:var(--dim);line-height:1.5;margin-top:5px}

/* RIGHT SIDEBAR: AUTO-FOLLOW REPLACED SEGMENTS + FEEDBACK INPUTS */
.right-rail{border-left:1px solid var(--line);background:#121614;display:flex;flex-direction:column;min-height:0}
.right-tools{flex:none;padding:8px 12px;border-bottom:1px solid var(--line);display:flex;flex-direction:column;gap:7px;background:#141917}
.right-tools-row{display:flex;align-items:center;justify-content:space-between;gap:6px}
.chk{display:flex;align-items:center;gap:5px;font-size:11px;color:var(--muted);cursor:pointer;user-select:none}
.chk input{accent-color:var(--accent);margin:0}
.btn-copy{width:100%;height:32px;border-radius:7px;border:1px solid #4d7d63;background:#213a2d;color:#d6f7e5;font-size:12px;font-weight:650;display:flex;align-items:center;justify-content:center;gap:6px}
.btn-copy:hover{background:#294938;border-color:var(--accent)}
.btn-copy.has-items{background:#2d523e;border-color:var(--accent)}
.btn-mini{height:24px;padding:0 8px;border:1px solid var(--line2);background:#1c221f;border-radius:5px;font-size:10.5px;color:var(--muted)}
.btn-mini:hover{color:var(--ink);border-color:#586e60}
.btn-mini.active{background:#2d3d33;color:var(--accent);border-color:var(--accent)}

.seg-list{flex:1;overflow-y:auto;padding:8px 10px 16px;display:flex;flex-direction:column;gap:8px;scrollbar-width:thin}
.seg-card{border:1px solid var(--line);border-radius:9px;background:var(--surface);padding:9px 10px;display:flex;flex-direction:column;gap:6px;transition:border-color .15s,background .15s,box-shadow .15s}
.seg-card:hover{border-color:#3e4f45}
.seg-card.active{border-color:var(--accent);background:#1a2620;box-shadow:0 0 0 1px rgba(169,232,200,.25)}
.seg-card.has-fb{border-left:3px solid var(--warn)}
.seg-card.active.has-fb{border-color:var(--accent);border-left:3px solid var(--warn)}
.seg-head{display:flex;align-items:center;justify-content:space-between;gap:6px;cursor:pointer}
.seg-head-l{display:flex;align-items:center;gap:6px;min-width:0}
.seg-id{font-weight:750;font-size:12.5px;color:var(--ink)}
.seg-time{font-size:11px;color:var(--muted);font-variant-numeric:tabular-nums}
.seg-play{border:1px solid #35463b;background:#1e2822;color:#b9e6ce;border-radius:4px;padding:1px 6px;font-size:10.5px}
.seg-play:hover{background:#2c4034;border-color:var(--accent)}
.seg-rw-mini{font-size:11px;line-height:1.45;padding:4px 7px;border-radius:5px;background:rgba(240,211,107,.08);border:1px solid rgba(240,211,107,.24);color:#ebdca3}
.seg-rw-mini s{color:#a8918d}
.seg-what{font-size:11px;color:var(--muted);line-height:1.4;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.seg-input{width:100%;min-height:46px;resize:vertical;border:1px solid #303a34;border-radius:6px;background:#101412;color:var(--ink);padding:6px 8px;font-size:12px;line-height:1.45}
.seg-input::placeholder{color:#617067}
.seg-input:focus{border-color:var(--accent);background:#0d110f}
.seg-card.has-fb .seg-input{border-color:#7d6635;background:#17150e}
.seg-foot{display:flex;align-items:center;justify-content:space-between;font-size:10px;color:var(--dim)}
.seg-saved{color:var(--warn)}

.notice{font-size:12px;line-height:1.6;color:#f2c3b9;background:#2b201e;border:1px solid #57392f;border-radius:8px;padding:8px 10px}
.notice ul{margin:4px 0 0;padding-left:16px}
details{border:1px solid var(--line);border-radius:9px;background:var(--surface)}
summary{padding:9px 12px;cursor:pointer;font-weight:650;font-size:12px;color:var(--muted)}
.table-wrap{overflow-x:auto;padding:0 6px 8px}
table{border-collapse:collapse;width:100%;font-size:11.5px;min-width:740px}
th,td{border-top:1px solid var(--line);padding:6px;text-align:left;vertical-align:top;line-height:1.45}
th{color:var(--muted);font-weight:600;font-size:10.5px;white-space:nowrap}
td.num{font-variant-numeric:tabular-nums;white-space:nowrap}
tr.row{cursor:pointer}
tr.row:hover{background:#1f2622}
.tag{display:inline-block;padding:1px 5px;border-radius:4px;font-size:10px;color:#101312;white-space:nowrap;font-weight:650}
.rw{color:#e8d48f}.rw s{color:#9a8f86}

.toast{position:fixed;bottom:18px;right:18px;background:#244433;border:1px solid var(--accent);color:#eefaf3;padding:9px 14px;border-radius:8px;font-size:12px;font-weight:600;box-shadow:0 8px 24px rgba(0,0,0,.45);opacity:0;transform:translateY(8px);pointer-events:none;transition:opacity .18s,transform .18s;z-index:99}
.toast.show{opacity:1;transform:translateY(0)}

@media(max-width:1180px){
  body{overflow:auto;height:auto}
  .top{grid-template-columns:1fr;gap:8px}
  .stats{flex-wrap:wrap}
  .shell,.shell.single-mode{grid-template-columns:1fr;overflow:visible}
  .left-rail{border-right:0;border-bottom:1px solid var(--line);max-height:220px}
  .right-rail{border-left:0;border-top:1px solid var(--line);max-height:520px}
  .viewport{height:auto;aspect-ratio:9/16;max-height:58svh}
}
</style>
</head>
<body>
<header class="top">
  <div class="brand-box"><h1 id="title"></h1><p class="meta" id="meta"></p></div>
  <div class="top-rw" id="top-rw" aria-live="polite">
    <span class="top-rw-badge" id="top-rw-badge">改词对照</span>
    <div class="top-rw-body" id="top-rw-body"></div>
  </div>
  <div class="stats" id="stats"></div>
</header>

<div class="shell" id="shell">
  <aside class="left-rail" id="left-rail">
    <div class="rail-head">
      <h2 id="left-title">批量视频</h2>
      <span class="rail-sub" id="left-sub"></span>
    </div>
    <div class="video-list" id="video-list"></div>
  </aside>

  <main class="center-stage">
    <div class="players">
      <section class="player">
        <div class="player-title"><span class="player-label">原片</span><span class="video-time" id="t-src"></span></div>
        <div class="viewport" data-play><video id="src" playsinline preload="auto"></video><span class="badge" id="b-src">原片</span></div>
      </section>
      <section class="player edited">
        <div class="player-title"><span class="player-label" id="out-label">成片</span><span class="video-time" id="t-out"></span></div>
        <div class="viewport" data-play><video id="out" playsinline preload="auto"></video><span class="badge" id="b-out"></span></div>
      </section>
    </div>

    <div class="deck">
      <div class="lane"><span class="lane-name">画面换镜</span>
        <div class="timeline"><div class="track" id="marks"></div><div class="playhead" id="ph"></div>
          <input id="seek" type="range" min="0" max="100" step="0.001" value="0" aria-label="按时间定位"></div></div>
      <div class="lane"><span class="lane-name">Suno 改词</span><div class="thin"><div class="bg"></div><div id="mutes"></div></div></div>
      <div class="lane"><span class="lane-name">水印盖章</span><div class="thin"><div class="bg"></div><div id="stamps"></div></div></div>
      <div class="toolbar">
        <div class="group">
          <button class="control play" id="play">▶ 播放</button>
          <button class="control" id="prev" title="上一处替换段">⟨ 上一处</button>
          <button class="control" id="next" title="下一处替换段">下一处 ⟩</button>
          <button class="control" id="only-swapped" aria-pressed="false" title="只连续播放替换与改词片段，自动跳过原片未改段">仅连播替换段</button>
          <span class="clock" id="clock"></span>
        </div>
        <div class="group">
          <span style="font-size:11px;color:var(--muted)">声音</span>
          <div class="segmented" id="audio">
            <button data-a="src" aria-pressed="false">原片</button><button data-a="out" aria-pressed="true">成片</button><button data-a="mute" aria-pressed="false">静音</button>
          </div>
          <select class="rate" id="rate"><option>0.5</option><option>0.75</option><option selected>1</option><option>1.25</option><option>1.5</option></select>
        </div>
      </div>
      <div class="chips" id="chips"></div>
      <div class="legend" id="legend"></div>
      <p class="hint">原时间轴 0.000s 帧同步对齐。空格播放/暂停，←/→ 跳上一处/下一处，Shift+←/→ 逐帧（在右侧输入框打字时自动屏蔽快捷键）。</p>
    </div>

    <div class="notice" id="notice" hidden></div>
    <details><summary>逐段技术明细（展开查看全表）</summary><div class="table-wrap"><table>
      <thead><tr><th>段/窗</th><th>处理</th><th>时间段</th><th>时长</th><th>画面内容</th><th>Suno 改词</th><th>渠道 / 说明</th></tr></thead>
      <tbody id="rows"></tbody></table></div></details>
  </main>

  <aside class="right-rail">
    <div class="rail-head">
      <h2 id="right-title">替换段审片</h2>
      <span class="rail-sub" id="right-sub"></span>
    </div>
    <div class="right-tools">
      <div class="right-tools-row">
        <label class="chk"><input type="checkbox" id="auto-follow" checked> 跟随播放自动跳转</label>
        <div style="display:flex;gap:4px">
          <button class="btn-mini" id="filter-fb" title="只看已填写修改意见的段">只看意见</button>
          <button class="btn-mini" id="clear-fb" title="清空当前视频意见">清空本片</button>
        </div>
      </div>
      <button class="btn-copy" id="copy-fb">📋 一键复制全部修改意见（0）</button>
    </div>
    <div class="seg-list" id="seg-list"></div>
  </aside>
</div>
<div class="toast" id="toast"></div>

<script type="application/json" id="data">__PAYLOAD__</script>
<script>
const P = JSON.parse(document.getElementById('data').textContent);
const BOARDS = P.boards || [P];
const $ = id => document.getElementById(id);
const src = $('src'), out = $('out');
const COLOR = k => getComputedStyle(document.documentElement).getPropertyValue('--k-' + k).trim() || '#77ba95';
const fmt = t => { t = Math.max(0, t || 0); const m = Math.floor(t / 60), s = t - m * 60; return `${String(m).padStart(2,'0')}:${s.toFixed(2).padStart(5,'0')}`; };
const fmtShort = t => { t = Math.max(0, t || 0); const m = Math.floor(t / 60), s = Math.floor(t - m * 60); return `${String(m).padStart(2,'0')}:${String(s).padStart(2,'0')}`; };
const esc = s => String(s || '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

function diffPairHtml(oldStr, newStr) {
  const a = String(oldStr || '').trim().split(/\s+/).filter(Boolean);
  const b = String(newStr || '').trim().split(/\s+/).filter(Boolean);
  let i = 0;
  while (i < a.length && i < b.length && a[i].toLowerCase() === b[i].toLowerCase()) i++;
  let j = 0;
  while (j < a.length - i && j < b.length - i && a[a.length - 1 - j].toLowerCase() === b[b.length - 1 - j].toLowerCase()) j++;
  const wrap = (arr, start, end) => {
    const pre = arr.slice(0, start).map(esc).join(' ');
    const mid = arr.slice(start, arr.length - end).map(esc).join(' ');
    const suf = end > 0 ? arr.slice(arr.length - end).map(esc).join(' ') : '';
    return [pre, mid ? `<mark>${mid}</mark>` : '', suf].filter(Boolean).join(' ');
  };
  return `<span class="rw-old">${wrap(a, i, j) || esc(oldStr)}</span><span class="rw-arr">→</span><span class="rw-new">${wrap(b, i, j) || esc(newStr)}</span>`;
}

// Persistent feedback store
const LS_KEY = 'nutrisecret_song_board_feedback_v1:' + BOARDS.map(b => b.id).join(',');
let feedback = {};
try { feedback = JSON.parse(localStorage.getItem(LS_KEY) || '{}') || {}; } catch { feedback = {}; }
let saveTimer = null;
function persistFeedback() {
  try { localStorage.setItem(LS_KEY, JSON.stringify(feedback)); } catch {}
  if (!P.apiEnabled) return;
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    fetch('/api/feedback', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(feedback) }).catch(() => {});
  }, 280);
}
if (P.apiEnabled) {
  fetch('/api/feedback').then(r => r.ok ? r.json() : null).then(serverData => {
    if (!serverData || typeof serverData !== 'object') return;
    let merged = false;
    for (const [vid, segs] of Object.entries(serverData)) {
      if (!segs || typeof segs !== 'object') continue;
      feedback[vid] = feedback[vid] || {};
      for (const [slot, txt] of Object.entries(segs)) {
        if (txt && !feedback[vid][slot]) { feedback[vid][slot] = txt; merged = true; }
      }
    }
    if (merged) {
      try { localStorage.setItem(LS_KEY, JSON.stringify(feedback)); } catch {}
      renderVideoList();
      renderSegCards();
      updateCopyButton();
    }
  }).catch(() => {});
}

function getFb(vid, slot) { return ((feedback[vid] || {})[slot] || '').trim(); }
function setFb(vid, slot, val) {
  feedback[vid] = feedback[vid] || {};
  if (val.trim()) feedback[vid][slot] = val;
  else delete feedback[vid][slot];
  if (Object.keys(feedback[vid]).length === 0) delete feedback[vid];
  persistFeedback();
}
function videoFbCount(vid) { return Object.values(feedback[vid] || {}).filter(v => String(v || '').trim()).length; }
function totalFbCount() { return BOARDS.reduce((s, b) => s + videoFbCount(b.id), 0); }

let toastTimer = null;
function showToast(msg) {
  const t = $('toast'); t.textContent = msg; t.classList.add('show');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove('show'), 2200);
}

let activeBoardIdx = 0;
let D = BOARDS[0];
let dur = D.originalDuration;
let playing = false;
let audioSide = 'out';
let onlySwapped = false;
let lastActiveKey = null;
let onlyFbFilter = false;

const lead = () => audioSide === 'src' ? src : out;
const follower = () => audioSide === 'src' ? out : src;
const rowAt = t => D.rows.find(r => t >= r.src[0] && t < r.src[1]);
const audioWinAt = t => (D.audioWindows || []).find(w => t >= w.lyricStart && t < w.lyricEnd) || (D.audioWindows || []).find(w => t >= w.start && t < w.end);

function applyRate() {
  const r = Number($('rate').value) || 1;
  src.playbackRate = r; out.playbackRate = r;
}
function startVideo(v) {
  const p = v.play();
  if (p && p.catch) p.catch(() => { if (v === lead()) setPlaying(false); });
}
function syncFollower(force = false) {
  const l = lead(), f = follower();
  const target = Math.min(Math.max(0, l.currentTime), Math.max(0.05, (f === out ? D.editedDuration : dur) - 0.05));
  if (force || Math.abs(f.currentTime - target) > 0.12) f.currentTime = target;
  if (playing && f.paused && !f.ended) startVideo(f);
}
function seekTo(t) {
  t = Math.min(Math.max(0, t), Math.max(0.05, dur - 0.05));
  src.currentTime = t;
  out.currentTime = Math.min(t, Math.max(0.05, D.editedDuration - 0.05));
  updateUI();
}
function jump(item, autoPlay = false) {
  if (!item) return;
  const t = item.src ? item.src[0] : (item.lyricStart ?? item.start ?? 0);
  seekTo(t + 0.02);
  if (autoPlay && !playing) setPlaying(true);
}

// Left sidebar: batch videos
function renderVideoList() {
  $('shell').classList.toggle('single-mode', BOARDS.length <= 1);
  if (BOARDS.length <= 1) return;
  const totalFb = totalFbCount();
  $('left-title').textContent = `批量视频 (${BOARDS.length})`;
  $('left-sub').textContent = totalFb ? `${totalFb} 条意见` : '点击即切换';
  $('video-list').innerHTML = BOARDS.map((b, i) => {
    const visCnt = b.rows.filter(r => !r.isAudioOnly).length;
    const wCnt = (b.audioWindows || []).length;
    const fbCnt = videoFbCount(b.id);
    const active = i === activeBoardIdx ? ' active' : '';
    return `<button class="v-item${active}" data-b="${i}">
      <div class="v-row1">
        <span class="v-idx">${String(i + 1).padStart(2, '0')}</span>
        <span class="v-id" title="${esc(b.title)}">${esc(b.title)}</span>
        ${fbCnt ? `<span class="v-fb-dot">${fbCnt} 意见</span>` : ''}
      </div>
      <div class="v-row2">
        <span>${fmtShort(b.originalDuration)} · ${visCnt}换镜 · ${wCnt}改词窗</span>
      </div>
    </button>`;
  }).join('');
}
$('video-list').onclick = e => {
  const btn = e.target.closest('.v-item');
  if (!btn) return;
  const idx = +btn.dataset.b;
  if (idx !== activeBoardIdx) loadBoard(idx);
};

function renderStats() {
  const visRows = D.rows.filter(r => !r.isAudioOnly);
  const swappedS = visRows.reduce((s, r) => s + (r.src[1] - r.src[0]), 0);
  const regenCnt = visRows.filter(r => r.isRegen).length;
  const items = [
    [fmtShort(dur), '片长'],
    [visRows.length + ' 段', '换镜 (' + (dur > 0 ? (swappedS / dur * 100).toFixed(1) : '0') + '%)'],
    [(D.audioWindows || []).length + ' 窗', 'Suno 改词'],
    [regenCnt + ' 段', '定向补做'],
    [(D.knownDefects || []).length + ' 处', '已知瑕疵'],
  ];
  $('stats').innerHTML = items.map(([b, s]) => `<div class="stat"><b>${b}</b><span>${s}</span></div>`).join('');
  $('meta').textContent = `${D.id} · ${D.brandFrom} → ${D.brandTo} · ${D.fps}fps 帧同步${D.audioCost ? ' · Suno $' + D.audioCost.toFixed(2) : ''}`;
  $('out-label').textContent = D.brandTo || '成片';
}

function renderTopRewrite(r, w) {
  const box = $('top-rw'), badge = $('top-rw-badge'), body = $('top-rw-body');
  const wins = (D.audioWindows || []).filter(x => x.rewrites && x.rewrites.length);
  const activeRewrites = (w && w.rewrites && w.rewrites.length) ? w.rewrites : ((r && r.rewrites && r.rewrites.length) ? r.rewrites : []);
  if (activeRewrites.length) {
    box.classList.add('has-rw');
    const lbl = (r && w && !r.isAudioOnly) ? `${r.slot} / ${w.id} 改词` : ((w ? w.id : r.slot) + ' 改词');
    badge.textContent = lbl;
    body.innerHTML = activeRewrites.map(x => `<div class="top-rw-line">${diffPairHtml(x.old, x.new)}</div>`).join('');
    return;
  }
  box.classList.remove('has-rw');
  if (r && !r.isAudioOnly) {
    badge.textContent = `${r.slot} · 纯换画面`;
    const nextW = wins.find(x => x.lyricStart > r.src[0]);
    body.innerHTML = `<div class="top-rw-empty"><span>当前段原曲保留，无改词。</span>` +
      (wins.length ? `<span>Suno 改词窗：</span>` + wins.map(x => `<button class="rw-jump-pill" data-wid="${esc(x.id)}">${esc(x.id)}</button>`).join('') : '<span>本片无改词</span>') +
      (nextW ? `<button class="rw-jump-pill" data-wid="${esc(nextW.id)}">下一改词 ${esc(nextW.id)} ⟩</button>` : '') + `</div>`;
  } else {
    badge.textContent = '原片画面';
    body.innerHTML = `<div class="top-rw-empty"><span>当前播放原片。</span>` +
      (wins.length ? `<span>本片 ${wins.length} 处 Suno 改词（点击直达）：</span>` + wins.map(x => `<button class="rw-jump-pill" data-wid="${esc(x.id)}">${esc(x.id)}</button>`).join('') : '<span>本片无改词</span>') + `</div>`;
  }
}
$('top-rw-body').onclick = e => {
  const b = e.target.closest('.rw-jump-pill');
  if (!b) return;
  const w = (D.audioWindows || []).find(x => x.id === b.dataset.wid);
  if (w) jump(w, false);
};

function drawAxis() {
  $('marks').innerHTML = ''; $('mutes').innerHTML = ''; $('stamps').innerHTML = '';
  const pct = t => (dur > 0 ? (t / dur * 100) : 0) + '%';
  const bar = (el, a, b, color, title) => {
    const d = document.createElement('div'); d.className = 'mark';
    d.style.left = pct(a); d.style.width = `max(2px, ${dur > 0 ? ((b - a) / dur * 100) : 0}%)`;
    d.style.background = color; if (title) d.title = title; el.appendChild(d);
  };
  D.rows.filter(r => !r.isAudioOnly).forEach(r => bar($('marks'), r.src[0], r.src[1], COLOR(r.kind), `${r.slot} ${D.kindLabel[r.kind]} ${fmt(r.src[0])}–${fmt(r.src[1])}`));
  (D.audioWindows || []).forEach(w => bar($('mutes'), w.lyricStart, w.lyricEnd, COLOR('audio'), `${w.id} 改词：` + (w.rewrites || []).map(x => x.old + ' → ' + x.new).join('；')));
  const wm = D.productWm || 'NUTRISECRET';
  (D.stamped || []).forEach(s => bar($('stamps'), s[0], s[1], COLOR('stamp'), `水印盖 ${wm}`));
  $('legend').innerHTML =
    `<span><i style="background:${COLOR('replace')}"></i>首生换镜</span>` +
    `<span><i style="background:${COLOR('regen')}"></i>定向补做</span>` +
    `<span><i style="background:${COLOR('both')}"></i>换镜+改词</span>` +
    `<span><i style="background:${COLOR('audio')}"></i>Suno 改词窗</span>` +
    `<span><i style="background:${COLOR('stamp')}"></i>水印盖 ${esc(wm)}</span>`;
  $('chips').innerHTML = D.rows.map((r, i) => {
    const hasFb = getFb(D.id, r.slot) ? ' has-fb' : '';
    return `<button class="chip${hasFb}" data-i="${i}"><i style="background:${COLOR(r.kind)}"></i>${esc(r.slot)} ${fmtShort(r.src[0])}</button>`;
  }).join('');
}
$('chips').onclick = e => { const b = e.target.closest('.chip'); if (b) jump(D.rows[+b.dataset.i]); };

function renderTable() {
  $('rows').innerHTML = D.rows.map((r, i) =>
    `<tr class="row" data-i="${i}"><td><b>${esc(r.slot)}</b></td><td><span class="tag" style="background:${COLOR(r.kind)}">${D.kindLabel[r.kind] || r.kind}</span></td>` +
    `<td class="num">${fmt(r.src[0])}–${fmt(r.src[1])}</td><td class="num">${r.dur.toFixed(2)}s</td>` +
    `<td>${esc(r.what)}</td><td class="rw">${(r.rewrites || []).map(x => `<s>${esc(x.old)}</s> → ${esc(x.new)}`).join('<br>')}</td>` +
    `<td>${esc(r.model)}<br><span style="color:var(--muted)">${esc(r.note)}</span>${r.issue ? '<br><span style="color:#f2b9ac">' + esc(r.issue) + '</span>' : ''}</td></tr>`
  ).join('');
}
$('rows').onclick = e => { const tr = e.target.closest('tr.row'); if (tr) jump(D.rows[+tr.dataset.i]); };

function updateCopyButton() {
  const n = totalFbCount();
  const btn = $('copy-fb');
  btn.textContent = `📋 一键复制全部修改意见（${n}）`;
  btn.classList.toggle('has-items', n > 0);
  const curN = videoFbCount(D.id);
  $('right-sub').textContent = curN ? `本片已写 ${curN} 条` : `共 ${D.rows.length} 项`;
  if (BOARDS.length > 1) $('left-sub').textContent = n ? `${n} 条意见` : '点击即切换';
}

function renderSegCards() {
  $('right-title').textContent = `替换段 / 改词审片 (${D.rows.length})`;
  const list = onlyFbFilter ? D.rows.filter(r => getFb(D.id, r.slot)) : D.rows;
  if (!list.length) {
    $('seg-list').innerHTML = `<div style="padding:20px 10px;text-align:center;color:var(--muted);font-size:12px">${onlyFbFilter ? '本片暂无已填写的修改意见' : '本片无替换段'}</div>`;
    updateCopyButton();
    return;
  }
  $('seg-list').innerHTML = list.map(r => {
    const fb = (feedback[D.id] || {})[r.slot] || '';
    const hasFb = fb.trim().length > 0;
    const rwHtml = r.rewrites && r.rewrites.length
      ? `<div class="seg-rw-mini">${r.rewrites.map(x => `<s>${esc(x.old)}</s> → <b>${esc(x.new)}</b>`).join('<br>')}</div>` : '';
    const whatHtml = r.what ? `<div class="seg-what" title="${esc(r.what)}">${esc(r.what)}</div>` : '';
    return `<div class="seg-card${hasFb ? ' has-fb' : ''}" data-slot="${esc(r.slot)}">
      <div class="seg-head" data-jump="${esc(r.slot)}">
        <div class="seg-head-l">
          <span class="seg-id">${esc(r.slot)}</span>
          <span class="tag" style="background:${COLOR(r.kind)}">${D.kindLabel[r.kind] || r.kind}</span>
          <span class="seg-time">${fmtShort(r.src[0])} · ${r.dur.toFixed(1)}s</span>
        </div>
        <button class="seg-play" data-play-slot="${esc(r.slot)}" title="跳到此段并播放">▶ 播</button>
      </div>
      ${rwHtml}
      ${whatHtml}
      <textarea class="seg-input" data-fb-slot="${esc(r.slot)}" rows="2" placeholder="对 ${esc(r.slot)} 有意见？直接写（如：换镜穿帮 / 唱词含糊 / 字幕错位…）">${esc(fb)}</textarea>
      <div class="seg-foot">
        <span>${fmtShort(r.src[0])}–${fmtShort(r.src[1])}</span>
        <span class="seg-saved">${hasFb ? '● 已记录意见' : ''}</span>
      </div>
    </div>`;
  }).join('');
  updateCopyButton();
}

$('seg-list').addEventListener('click', e => {
  const playBtn = e.target.closest('[data-play-slot]');
  if (playBtn) {
    e.stopPropagation();
    const r = D.rows.find(x => x.slot === playBtn.dataset.playSlot);
    if (r) jump(r, true);
    return;
  }
  const head = e.target.closest('[data-jump]');
  if (head) {
    const r = D.rows.find(x => x.slot === head.dataset.jump);
    if (r) jump(r, false);
  }
});

$('seg-list').addEventListener('input', e => {
  const ta = e.target.closest('textarea[data-fb-slot]');
  if (!ta) return;
  const slot = ta.dataset.fbSlot;
  setFb(D.id, slot, ta.value);
  const hasFb = ta.value.trim().length > 0;
  const card = ta.closest('.seg-card');
  if (card) {
    card.classList.toggle('has-fb', hasFb);
    const saved = card.querySelector('.seg-saved');
    if (saved) saved.textContent = hasFb ? '● 已记录意见' : '';
  }
  const ci = D.rows.findIndex(x => x.slot === slot);
  if (ci >= 0) {
    const chip = $('chips').querySelector(`.chip[data-i="${ci}"]`);
    if (chip) chip.classList.toggle('has-fb', hasFb);
  }
  renderVideoList();
  updateCopyButton();
});

$('filter-fb').onclick = () => {
  onlyFbFilter = !onlyFbFilter;
  $('filter-fb').classList.toggle('active', onlyFbFilter);
  renderSegCards();
  highlightActiveCard(rowAt(lead().currentTime)?.slot || null, false);
};

$('clear-fb').onclick = () => {
  if (!videoFbCount(D.id)) return;
  if (!confirm(`确定清空 ${D.id} 的全部已写意见？`)) return;
  delete feedback[D.id];
  persistFeedback();
  renderVideoList();
  drawAxis();
  renderSegCards();
  showToast(`已清空 ${D.id} 的意见`);
};

function formatAllFeedback() {
  const lines = [];
  for (const b of BOARDS) {
    const mapFb = feedback[b.id] || {};
    const ordered = b.rows.filter(r => mapFb[r.slot] && mapFb[r.slot].trim()).map(r => `${r.slot}：${mapFb[r.slot].trim()}`);
    if (ordered.length) lines.push(`${b.id}（${ordered.join('；')}）`);
  }
  return lines.join('\n');
}

$('copy-fb').onclick = async () => {
  const txt = formatAllFeedback();
  if (!txt) { showToast('还没有填写任何修改意见'); return; }
  try {
    await navigator.clipboard.writeText(txt);
    const vCnt = txt.split('\n').length;
    showToast(`已复制 ${vCnt} 条视频共 ${totalFbCount()} 条修改意见，可直接粘贴发送！`);
  } catch {
    prompt('请复制以下全部修改意见：', txt);
  }
};

function highlightActiveCard(slot, shouldScroll) {
  const cards = $('seg-list').querySelectorAll('.seg-card');
  let targetCard = null;
  cards.forEach(c => {
    const on = Boolean(slot) && c.dataset.slot === slot;
    c.classList.toggle('active', on);
    if (on) targetCard = c;
  });
  if (targetCard && shouldScroll && $('auto-follow').checked) {
    const ae = document.activeElement;
    if (ae && ae.classList && ae.classList.contains('seg-input') && ae.closest('.seg-card') !== targetCard) return;
    const container = $('seg-list');
    const cRect = container.getBoundingClientRect();
    const tRect = targetCard.getBoundingClientRect();
    const offset = (tRect.top - cRect.top) - (cRect.height / 2) + (tRect.height / 2);
    container.scrollTo({ top: Math.max(0, container.scrollTop + offset), behavior: 'smooth' });
  }
}

function updateUI() {
  const t = lead().currentTime || 0;
  const r = rowAt(t);
  const w = audioWinAt(t);
  const activeKey = `${r ? r.slot : ''}|${w ? w.id : ''}`;
  $('seek').max = dur; $('seek').value = t;
  $('ph').style.left = `calc(6px + (100% - 12px) * ${dur > 0 ? t / dur : 0})`;
  $('t-src').textContent = fmt(src.currentTime) + ' / ' + fmt(dur);
  $('t-out').textContent = fmt(out.currentTime) + ' / ' + fmt(D.editedDuration);
  $('clock').textContent = `${fmt(t)} / ${fmt(dur)}`;
  $('b-src').textContent = r ? `原片 · ${r.slot}` : (w ? `原片 · ${w.id}` : '原片');
  $('b-out').textContent = r ? `${r.slot} · ${D.kindLabel[r.kind] || r.kind}` : (w ? `${w.id} · Suno 改词` : '原片画面');
  let activeChip = null;
  $('chips').querySelectorAll('.chip').forEach(c => {
    const on = D.rows[+c.dataset.i] === r;
    c.classList.toggle('active', on);
    if (on) activeChip = c;
  });
  if (activeKey !== lastActiveKey) {
    lastActiveKey = activeKey;
    renderTopRewrite(r, w);
    highlightActiveCard(r ? r.slot : null, true);
    if (activeChip) activeChip.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
  }
}

function setAudio(which) {
  const t = lead().currentTime;
  audioSide = which;
  src.muted = which !== 'src'; out.muted = which !== 'out';
  document.querySelectorAll('#audio button').forEach(b => b.setAttribute('aria-pressed', b.dataset.a === which));
  if (playing) { seekTo(t); startVideo(lead()); syncFollower(true); }
}
$('audio').onclick = e => { const b = e.target.closest('button'); if (b) setAudio(b.dataset.a); };

function setPlaying(on) {
  if (on && lead().ended) seekTo(0);
  playing = on; $('play').textContent = on ? '❚❚ 暂停' : '▶ 播放';
  applyRate();
  if (on) { startVideo(lead()); syncFollower(true); }
  else { src.pause(); out.pause(); }
}
$('play').onclick = () => setPlaying(!playing);
document.querySelectorAll('[data-play]').forEach(v => v.onclick = () => setPlaying(!playing));
$('seek').oninput = () => seekTo(+$('seek').value);
$('rate').onchange = applyRate;
$('only-swapped').onclick = () => {
  onlySwapped = !onlySwapped;
  $('only-swapped').setAttribute('aria-pressed', String(onlySwapped));
  if (onlySwapped && D.rows.length && !rowAt(lead().currentTime)) jump(D.rows[0], playing);
};
function stepSeg(dir) {
  const t = lead().currentTime;
  const list = D.rows.map(r => r.src[0]);
  const n = dir > 0 ? list.find(x => x > t + 0.05) : [...list].reverse().find(x => x < t - 0.3);
  if (n !== undefined) seekTo(n + 0.02);
}
$('prev').onclick = () => stepSeg(-1);
$('next').onclick = () => stepSeg(1);

document.addEventListener('keydown', e => {
  const tag = e.target.tagName;
  if (tag === 'TEXTAREA' || tag === 'SELECT' || (tag === 'INPUT' && e.target.type !== 'range')) return;
  if (e.code === 'Space') { e.preventDefault(); setPlaying(!playing); }
  else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
    e.preventDefault();
    const d = e.key === 'ArrowRight' ? 1 : -1;
    if (e.shiftKey) { setPlaying(false); seekTo(lead().currentTime + d / D.fps); } else stepSeg(d);
  }
});

function loadBoard(idx) {
  setPlaying(false);
  activeBoardIdx = idx;
  D = BOARDS[idx];
  dur = D.originalDuration;
  lastActiveKey = '__force__';
  $('title').textContent = '换品对比 · ' + D.title;
  document.title = `换品对比 · ${D.title}`;
  src.src = D.source; out.src = D.edited;
  src.load(); out.load();
  if (D.knownDefects && D.knownDefects.length) {
    $('notice').hidden = false;
    $('notice').innerHTML = '<b>已知瑕疵</b><ul>' + D.knownDefects.map(n => `<li>${esc(n)}</li>`).join('') + '</ul>';
  } else {
    $('notice').hidden = true; $('notice').innerHTML = '';
  }
  renderVideoList();
  renderStats();
  drawAxis();
  renderTable();
  renderSegCards();
  renderTopRewrite(null, null);
  setAudio(audioSide);
  src.addEventListener('loadedmetadata', () => { seekTo(0); }, {once: true});
  updateUI();
}

setInterval(() => {
  if (!playing) return;
  applyRate();
  const t = lead().currentTime;
  if (onlySwapped && D.rows.length) {
    const active = D.rows.find(r => t >= r.src[0] - 0.45 && t <= r.src[1] + 0.4);
    if (!active) {
      const nextR = D.rows.find(r => r.src[0] > t);
      if (nextR) { jump(nextR, true); return; }
      else { setPlaying(false); return; }
    }
  }
  if (lead().ended) setPlaying(false);
  else syncFollower();
  updateUI();
}, 80);
src.addEventListener('seeked', updateUI);
out.addEventListener('seeked', updateUI);
src.addEventListener('loadedmetadata', updateUI);

loadBoard(0);
</script>
</body>
</html>
'''


def _make_range_handler(roots: dict[str, Path], index_html: str, feedback_file: Path | None = None):
    class RangeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: object):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            raw = unquote(self.path.split("?", 1)[0])
            if raw == "/api/feedback" and feedback_file is not None:
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(min(n, 2_000_000))
                try:
                    data = json.loads(body.decode("utf-8") or "{}")
                    if not isinstance(data, dict):
                        raise ValueError("not dict")
                except Exception:
                    self._send_json(400, {"ok": False, "error": "invalid json"})
                    return
                feedback_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = feedback_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(tmp, feedback_file)
                self._send_json(200, {"ok": True, "saved": str(feedback_file)})
                return
            self.send_error(404, "Not found")

        def _resolve(self):
            raw = unquote(self.path.split("?", 1)[0])
            if raw == "/api/feedback":
                return ("API_FEEDBACK", None)
            if raw in ("", "/", "/index.html"):
                return None
            for prefix, base in roots.items():
                if raw.startswith(prefix):
                    rel = raw[len(prefix):] or "index.html"
                    if ".." in Path(rel).parts:
                        return ("FORBIDDEN", None)
                    logical = base / rel
                    target = logical.resolve()
                    if not target.is_file():
                        return ("NOT_FOUND", None)
                    return target
            return ("NOT_FOUND", None)

        def do_HEAD(self):
            self._serve(head_only=True)

        def do_GET(self):
            self._serve(head_only=False)

        def _serve(self, head_only: bool = False):
            target = self._resolve()
            if isinstance(target, tuple) and target[0] == "API_FEEDBACK":
                if feedback_file is not None and feedback_file.is_file():
                    try:
                        self._send_json(200, json.loads(feedback_file.read_text(encoding="utf-8")))
                        return
                    except Exception:
                        pass
                self._send_json(200, {})
                return
            if target is None:
                data = index_html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if not head_only:
                    self.wfile.write(data)
                return
            if isinstance(target, tuple):
                kind = target[0]
                self.send_error(403 if kind == "FORBIDDEN" else 404, kind)
                return
            size = target.stat().st_size
            ctype, _ = mimetypes.guess_type(str(target))
            ctype = ctype or "application/octet-stream"
            if ctype == "text/html":
                ctype = "text/html; charset=utf-8"
            rng = self.headers.get("Range")
            start, end = 0, size - 1
            status = 200
            if rng:
                m = re.match(r"bytes=(\d*)-(\d*)", rng)
                if m:
                    s, e = m.groups()
                    if s:
                        start = int(s)
                    if e:
                        end = min(int(e), size - 1)
                    if start >= size:
                        self.send_error(416, "Range Not Satisfiable")
                        return
                    status = 206
            length = max(0, end - start + 1)
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-cache")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if head_only:
                return
            with target.open("rb") as f:
                f.seek(start)
                rem = length
                while rem > 0:
                    chunk = f.read(min(131072, rem))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        break
                    rem -= len(chunk)

    return RangeHandler


def serve_boards(board_dirs: list[tuple[str, Path]], port: int = 8769, host: str = "127.0.0.1", feedback_file: Path | None = None) -> None:
    class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    roots: dict[str, Path] = {}
    boards_payload = []
    for idx, (_label, bdir) in enumerate(board_dirs, 1):
        bpath = Path(bdir).resolve()
        prefix = f"/b{idx}/"
        roots[prefix] = bpath
        boards_payload.append(_prefix_media(_load_board_data(bpath), prefix))

    if feedback_file is None and board_dirs:
        first_base = Path(board_dirs[0][1]).resolve()
        feedback_file = (first_base.parent.parent / "board_feedback.json") if len(board_dirs) > 1 else (first_base / "board_feedback.json")

    title = boards_payload[0]["title"] if len(boards_payload) == 1 else f"批量审片 ({len(boards_payload)} 条)"
    payload = {"batchTitle": title, "apiEnabled": True, "boards": boards_payload}
    index_html = render_page(payload, title)
    handler = _make_range_handler(roots, index_html=index_html, feedback_file=feedback_file)
    with ThreadedTCPServer((host, int(port)), handler) as httpd:
        print(f"Serving single-page song-swap comparison board ({len(boards_payload)} video(s)) at http://{host}:{port}/", flush=True)
        print(f"  Feedback file: {feedback_file}", flush=True)
        for prefix, base in roots.items():
            print(f"  media mount {prefix} -> {base}", flush=True)
        httpd.serve_forever()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="Single production run directory")
    ap.add_argument("--runs", nargs="+", help="Multiple run directories (or RUN=EDITED.mp4) served in one single-page 3-column UI")
    ap.add_argument("--out", help="Output board directory (single-run mode; default: RUN/对比看板)")
    ap.add_argument("--edited", help="Override delivered/edited MP4 path (single-run mode)")
    ap.add_argument("--title", help="Custom board title")
    ap.add_argument("--copy-media", action="store_true", help="Copy videos instead of symlinking")
    ap.add_argument("--serve", action="store_true", help="Start Range-capable HTTP server after building")
    ap.add_argument("--port", type=int, default=8769, help="Port for --serve (default 8769)")
    args = ap.parse_args()

    if args.runs:
        board_dirs = []
        for entry in args.runs:
            if "=" in entry and not Path(entry).exists():
                run_s, ed_s = entry.split("=", 1)
            else:
                run_s, ed_s = entry, None
            rp = Path(run_s).resolve()
            bdir = rp / "对比看板"
            if ed_s or not (bdir / "board_data.json").is_file():
                sub = argparse.Namespace(run=str(rp), out=None, edited=ed_s, title=None, copy_media=args.copy_media)
                bdir = build_board(sub)
            board_dirs.append((rp.name, bdir))
        if args.serve:
            serve_boards(board_dirs, port=args.port)
        return 0

    if not args.run:
        ap.error("--run or --runs is required")
    board = build_board(args)
    if args.serve:
        serve_boards([(Path(args.run).resolve().name, board)], port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
