#!/usr/bin/env python3
"""Side-by-side comparison board for Oil of Oregano-song-swap:
original film on the left, delivered NutriSecret film on the right, played in sync with every
visually replaced segment and Suno lyric graft window marked on the progress bar.

Usage:
    compare_board.py --run RUN [--out DIR] [--serve] [--port 8766] [--copy-media]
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
import sys
from pathlib import Path
from urllib.parse import unquote

KIND_LABEL = {
    "replace": "首生换镜",
    "regen": "定向补做",
    "both": "换镜+改词",
    "audio": "Suno 改词",
    "issue": "轻微瑕疵",
}


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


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
    delivered = sorted(run.glob("delivered-*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if delivered:
        return delivered[0]
    recut = run / "recut" / "strict-recut.mp4"
    if recut.is_file():
        return recut
    raise FileNotFoundError(f"No delivered-*.mp4 or recut/strict-recut.mp4 found in {run}")


def build_board(args: argparse.Namespace) -> Path:
    run = Path(args.run).resolve()
    edit_plan = read_json(run / "edit-plan.json")
    source_video = Path(edit_plan["source_video"]).resolve()
    delivered_video = Path(args.edited).resolve() if args.edited else find_delivered_video(run)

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
                "rewrites": rewrites,
                "basis": w.get("selection_basis") or "",
            }
        )

    # Build visual replacement rows
    rows = []
    for rep in sorted(edit_plan.get("replacements", []), key=lambda x: float(x["source_start"])):
        sid = rep["id"]
        s0 = round(float(rep["source_start"]), 3)
        s1 = round(float(rep["source_end"]), 3)
        det = det_by_id.get(sid) or {}
        vr = vr_by_id.get(sid) or {}
        gen_file = Path(rep.get("generated_file", "")).name
        attempts = vr.get("attempts") or []
        is_regen = len(attempts) > 1 or ("final" in gen_file) or ("R2" in gen_file)

        overlapping_audio = [w for w in audio_windows if not (w["end"] <= s0 or w["start"] >= s1)]
        rewrites = [rw for w in overlapping_audio for rw in w["rewrites"]]

        issue_text = ""
        for d in known_defects:
            if sid in str(d):
                issue_text = str(d)
                break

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
            note_parts.append("同步叠加 Suno 品牌改词嫁接 + 字幕重绘")

        rows.append(
            {
                "slot": sid,
                "kind": kind,
                "src": [s0, s1],
                "out": [s0, s1],
                "dur": round(s1 - s0, 2),
                "what": det.get("competitor_evidence") or "",
                "rewrites": rewrites,
                "model": "100x-minimax-h3 (768P)" + (" + Suno replaceMusic" if overlapping_audio else ""),
                "file": gen_file,
                "attempts": len(attempts) or 1,
                "issue": issue_text,
                "note": "；".join(note_parts),
            }
        )

    # Read Suno audio cost if ledger exists
    audio_cost = 0.0
    ledger_path = run / "audio" / "graft" / "graft-ledger.json"
    if ledger_path.is_file():
        led = read_json(ledger_path)
        audio_cost += float((led.get("source") or {}).get("upload_cost") or 0)
        for c in (led.get("chunks") or {}).values():
            audio_cost += float(c.get("upload_cost") or 0)
        for w in (led.get("windows") or {}).values():
            for a in w.get("attempts") or []:
                audio_cost += float(a.get("cost") or 0)

    board = Path(args.out).resolve() if args.out else (run / "对比看板")
    media_dir = board / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    def link_or_copy(src_file: Path, name: str) -> str:
        dst = media_dir / name
        if args.copy_media:
            if not dst.is_file() or dst.is_symlink() or dst.stat().st_size != src_file.stat().st_size:
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                shutil.copy2(src_file, dst)
        else:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(src_file, dst)
        return f"media/{name}"

    data = {
        "title": args.title or source_video.stem,
        "id": source_video.stem,
        "brandFrom": changes_spec.get("competitor_brand") or "Resilia",
        "brandTo": "NutriSecret® Oil of Oregano",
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

    page = (
        TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
        .replace("__TITLE__", html.escape(data["title"]))
    )
    (board / "index.html").write_text(page, encoding="utf-8")
    print(
        json.dumps(
            {
                "board": str(board / "index.html"),
                "segments": len(rows),
                "audio_windows": len(audio_windows),
                "original_duration": src_info["duration"],
                "edited_duration": out_info["duration"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return board


TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>换品对比看板 · __TITLE__</title>
<style>
:root{
  color-scheme:dark;
  --bg:#0e1210;--surface:#151a17;--panel:#1b221e;--line:#29332d;
  --ink:#eef4f0;--muted:#9fb0a5;--dim:#738479;--accent:#a9e8c8;
  --k-replace:#68c493;--k-regen:#a792f2;--k-both:#f0c45d;--k-audio:#f0c45d;--k-issue:#e88c7d;--k-stamp:#d9dee0;
}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--ink);font-family:Inter,-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft Yahei",sans-serif;font-size:14px}
button,select{font:inherit;color:inherit}
button{cursor:pointer}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
h1,h2,p{margin:0}
.top{display:flex;align-items:center;justify-content:space-between;gap:16px;border-bottom:1px solid var(--line);padding:14px 26px;background:#121714;flex-wrap:wrap}
h1{font-size:18px;font-weight:700;letter-spacing:-.02em}
.meta{margin-top:4px;color:var(--muted);font-size:12px}
.stats{display:flex;gap:8px;flex-wrap:wrap}
.stat{border:1px solid var(--line);border-radius:8px;padding:6px 11px;background:var(--surface);min-width:96px}
.stat b{display:block;font-size:15px;font-variant-numeric:tabular-nums;color:#eef7f1}
.stat span{font-size:10px;color:var(--muted)}
.workspace{padding:16px clamp(14px,3vw,36px) 32px;max-width:1360px;margin:0 auto}
.players{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.player{border:1px solid var(--line);border-radius:12px;overflow:hidden;background:var(--surface);min-width:0;transition:border-color .18s}
.player.swapped-now{border-color:#68c493;box-shadow:0 0 0 1px rgba(104,196,147,.25)}
.player-title{height:40px;padding:0 12px;display:flex;gap:8px;justify-content:space-between;align-items:center;border-bottom:1px solid var(--line);background:#171d1a}
.player-label{display:flex;gap:7px;align-items:center;font-weight:650;font-size:13px;white-space:nowrap}
.player-label::before{content:"";width:7px;height:7px;border-radius:50%;background:#8f9e94}
.edited .player-label::before{background:var(--accent)}
.video-time{font-variant-numeric:tabular-nums;color:var(--muted);font-size:12px;white-space:nowrap}
.viewport{height:clamp(300px,calc(100dvh - 395px),640px);background:#080b09;display:grid;place-items:center;cursor:pointer;position:relative}
video{position:absolute;inset:0;display:block;width:100%;height:100%;object-fit:contain;background:#080b09}
.badge{position:absolute;left:10px;top:10px;font-size:11px;font-weight:600;padding:4px 9px;border-radius:6px;background:rgba(14,18,16,.84);border:1px solid var(--line);pointer-events:none;backdrop-filter:blur(4px)}
.badge.active-swap{background:rgba(28,62,45,.92);border-color:#68c493;color:#c9f6df}
.badge.active-audio{background:rgba(70,56,20,.92);border-color:#f0c45d;color:#fde7a9}
.deck{margin-top:14px;border:1px solid var(--line);border-radius:12px;background:var(--surface);padding:12px 14px}
.lane{display:grid;grid-template-columns:72px minmax(0,1fr);align-items:center;gap:10px}
.lane-name{font-size:11px;color:var(--muted);text-align:right;white-space:nowrap}
.timeline{position:relative;height:38px}
.track{position:absolute;left:8px;right:8px;top:12px;height:14px;border-radius:5px;background:#26302a;overflow:hidden;pointer-events:none}
.played{position:absolute;left:0;top:0;bottom:0;background:rgba(255,255,255,.12);pointer-events:none}
.mark{position:absolute;top:0;height:100%;opacity:.95;border-left:1px solid rgba(255,255,255,.45);border-right:1px solid rgba(0,0,0,.35)}
.playhead{position:absolute;top:5px;bottom:5px;width:2px;background:#ffffff;pointer-events:none;margin-left:-1px;box-shadow:0 0 6px rgba(255,255,255,.8)}
.timeline input{position:absolute;inset:0;width:100%;height:38px;margin:0;appearance:none;background:transparent;cursor:pointer}
.timeline input::-webkit-slider-runnable-track{height:38px;background:transparent}
.timeline input::-webkit-slider-thumb{appearance:none;width:10px;height:38px;background:transparent}
.timeline input::-moz-range-thumb{width:10px;height:38px;background:transparent;border:0}
.thin{position:relative;height:10px;margin:3px 8px}
.thin .bg{position:absolute;inset:0;border-radius:4px;background:#202824}
.thin .mark{border:0;border-radius:2px}
.toolbar{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;padding-top:10px;margin-top:4px;border-top:1px solid #222b26}
.group{display:flex;align-items:center;gap:7px;flex-wrap:wrap}
.control{border:1px solid #35423a;background:#1f2722;border-radius:8px;height:34px;padding:0 12px;font-size:12px;white-space:nowrap;transition:background .15s,border-color .15s}
.control:hover{background:#29362e;border-color:#537360}
.control[aria-pressed="true"]{background:#244333;border-color:#68c493;color:#c9f6df;font-weight:600}
.play{background:#a9e8c8;border-color:#a9e8c8;color:#112319;min-width:82px;font-weight:700}
.play:hover{background:#c5f3dc;border-color:#c5f3dc;color:#112319}
.clock{font-variant-numeric:tabular-nums;font-size:12px;color:#dceae1;white-space:nowrap;padding:0 4px}
.segmented{display:flex;gap:2px;background:#101512;border:1px solid #35423a;border-radius:8px;padding:2px}
.segmented button{border:0;background:transparent;color:var(--muted);font-size:11px;padding:6px 10px;border-radius:5px}
.segmented button[aria-pressed="true"]{color:#c9f6df;background:#274736;font-weight:600}
.rate{height:34px;padding:0 8px;background:#1f2722;border:1px solid #35423a;border-radius:8px;font-size:12px}
.chips{display:flex;gap:6px;overflow-x:auto;padding:10px 2px 4px;scrollbar-width:thin}
.chip{flex:none;height:28px;padding:0 9px;border:1px solid #324138;border-radius:6px;background:#1a231e;font-size:11px;font-variant-numeric:tabular-nums;display:flex;align-items:center;gap:5px;transition:background .15s,border-color .15s}
.chip:hover{background:#25332b;border-color:#5a7d69}
.chip i{width:8px;height:8px;border-radius:2px;display:inline-block}
.chip.active{background:#2d4f3d;border-color:#88d6ae;color:#ffffff;font-weight:650}
.legend{display:flex;gap:14px;flex-wrap:wrap;color:var(--muted);font-size:11px;margin-top:8px}
.legend span{display:flex;align-items:center;gap:6px}
.legend i{width:10px;height:10px;border-radius:3px;display:inline-block}
.now{padding:10px 12px;margin-top:10px;border-radius:8px;background:#111613;border:1px solid #242e28;color:#d6e4db;font-size:12px;line-height:1.65;min-height:40px}
.hint{font-size:11px;color:var(--dim);line-height:1.6;margin-top:8px}
.notice{font-size:12px;line-height:1.65;color:#f3d6b2;background:#262018;border:1px solid #57452c;border-radius:10px;padding:10px 14px;margin-top:12px}
details{margin-top:14px;border:1px solid var(--line);border-radius:12px;background:var(--surface)}
summary{padding:12px 16px;cursor:pointer;font-weight:650;font-size:13px}
.table-wrap{overflow-x:auto;padding:0 8px 12px}
table{border-collapse:collapse;width:100%;font-size:12px;min-width:820px}
th,td{border-top:1px solid var(--line);padding:9px 8px;text-align:left;vertical-align:top;line-height:1.55}
th{color:var(--muted);font-weight:600;font-size:11px;white-space:nowrap}
td.num{font-variant-numeric:tabular-nums;white-space:nowrap}
tr.row{cursor:pointer}
tr.row:hover{background:#1e2621}
tr.row.active-row{background:#1f3027}
.tag{display:inline-block;padding:2px 7px;border-radius:4px;font-size:10px;font-weight:650;color:#0e1210;white-space:nowrap}
.rw{color:#f5db8a}
.rw s{color:#8c8279}
@media(max-width:760px){
  .top{padding:12px 14px}.workspace{padding:12px 10px}
  .players{gap:8px}.viewport{height:auto;aspect-ratio:9/16;max-height:54svh}
  .lane{grid-template-columns:52px minmax(0,1fr);gap:6px}.lane-name{font-size:10px}
}
</style>
</head>
<body>
<header class="top">
  <div>
    <h1 id="title"></h1>
    <p class="meta" id="meta"></p>
  </div>
  <div class="stats" id="stats"></div>
</header>
<main class="workspace">
  <div class="players">
    <section class="player" id="card-src">
      <div class="player-title">
        <span class="player-label" id="lbl-src">原片</span>
        <span class="video-time" id="t-src">00:00.00 / 00:00.00</span>
      </div>
      <div class="viewport" data-play>
        <video id="src" playsinline preload="metadata"></video>
        <span class="badge" id="b-src">原片</span>
      </div>
    </section>
    <section class="player edited" id="card-out">
      <div class="player-title">
        <span class="player-label" id="lbl-out">替换成片</span>
        <span class="video-time" id="t-out">00:00.00 / 00:00.00</span>
      </div>
      <div class="viewport" data-play>
        <video id="out" playsinline preload="metadata"></video>
        <span class="badge" id="b-out">原片画面</span>
      </div>
    </section>
  </div>

  <div class="deck">
    <div class="lane">
      <span class="lane-name">替换进度轴</span>
      <div class="timeline">
        <div class="track" id="marks"><div class="played" id="played"></div></div>
        <div class="playhead" id="ph"></div>
        <input id="seek" type="range" min="0" max="100" step="0.01" value="0" aria-label="同步进度条">
      </div>
    </div>
    <div class="lane">
      <span class="lane-name">Suno 改词</span>
      <div class="thin"><div class="bg"></div><div id="audio-marks"></div></div>
    </div>
    <div class="lane" id="stamp-lane" hidden>
      <span class="lane-name">水印盖章</span>
      <div class="thin"><div class="bg"></div><div id="stamps"></div></div>
    </div>

    <div class="toolbar">
      <div class="group">
        <button class="control play" id="play">▶ 播放</button>
        <button class="control" id="prev" title="快捷键 ←">⟨ 上一段</button>
        <button class="control" id="next" title="快捷键 →">下一段 ⟩</button>
        <button class="control" id="only-swapped" aria-pressed="false" title="播放完当前替换段后自动跳至下一处替换段，省去等待未改动段落">⏩ 仅连播替换段</button>
        <span class="clock" id="clock">00:00.00 / 00:00.00</span>
      </div>
      <div class="group">
        <span style="font-size:11px;color:var(--muted)">听哪边</span>
        <div class="segmented" id="audio">
          <button data-a="src" aria-pressed="false">原片</button>
          <button data-a="out" aria-pressed="true">成片</button>
          <button data-a="mute" aria-pressed="false">静音</button>
        </div>
        <select class="rate" id="rate" aria-label="倍速">
          <option value="0.5">0.5x</option>
          <option value="0.75">0.75x</option>
          <option value="1" selected>1.0x</option>
          <option value="1.25">1.25x</option>
          <option value="1.5">1.5x</option>
          <option value="2">2.0x</option>
        </select>
      </div>
    </div>

    <div class="chips" id="chips"></div>
    <div class="legend" id="legend"></div>
    <div class="now" id="now" aria-live="polite"></div>
    <p class="hint">快捷键：<code>Space</code> 播放/暂停 · <code>← / →</code> 跳上一处/下一处替换段 · <code>Shift + ← / →</code> 逐帧步进（1/24 秒） · 开启「⏩ 仅连播替换段」可连续审阅全部 17 处替换画面与改词段落。</p>
  </div>

  <div class="notice" id="notice" hidden></div>

  <details open>
    <summary>全部替换段明细（点击任意一行立即同步跳转）</summary>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>段号</th>
            <th>类型</th>
            <th>时间区间</th>
            <th>时长</th>
            <th>替换内容</th>
            <th>改词 / 字幕</th>
            <th>通道与说明</th>
          </tr>
        </thead>
        <tbody id="rows"></tbody>
      </table>
    </div>
  </details>
</main>

<script type="application/json" id="data">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const $ = id => document.getElementById(id);
const src = $('src'), out = $('out');
const COLOR = k => getComputedStyle(document.documentElement).getPropertyValue('--k-' + k).trim();
const fmt = t => {
  t = Math.max(0, t || 0);
  const m = Math.floor(t / 60), s = t - m * 60;
  return `${String(m).padStart(2, '0')}:${s.toFixed(2).padStart(5, '0')}`;
};
const dur = D.originalDuration;

// Header & stats
$('title').textContent = `换品对比看板 · ${D.title}`;
$('lbl-src').textContent = `原片（${D.brandFrom}）`;
$('lbl-out').textContent = `替换成片（${D.brandTo}）`;
const replacedSec = D.rows.reduce((s, r) => s + (r.src[1] - r.src[0]), 0);
const regenCount = D.rows.filter(r => r.kind === 'regen').length;
const statsItems = [
  [fmt(dur), '总时长（逐帧等长）'],
  [`${D.rows.length} 段`, `视觉换镜（${replacedSec.toFixed(1)} 秒 / ${(replacedSec / dur * 100).toFixed(1)}%）`],
  [`${regenCount} 段`, '单镜定向补做'],
  [`${D.audioWindows.length} 处`, `Suno 改词（$${D.audioCost.toFixed(4)}）`],
  [`${D.knownDefects.length} 处`, '轻微备注瑕疵'],
];
$('stats').innerHTML = statsItems.map(([b, s]) => `<div class="stat"><b>${b}</b><span>${s}</span></div>`).join('');
$('meta').textContent = `${D.id} · ${D.brandFrom} → ${D.brandTo} · 24 fps 精确同步对比（绿色=首生换镜，紫色=定向补做，金色=换镜+Suno改词）`;

src.src = D.source;
out.src = D.edited;

// Timeline marks
const pct = t => (t / dur * 100) + '%';
function addMark(parent, a, b, color, title) {
  const d = document.createElement('div');
  d.className = 'mark';
  d.style.left = pct(a);
  d.style.width = `max(3px, ${((b - a) / dur * 100)}%)`;
  d.style.background = color;
  if (title) d.title = title;
  parent.appendChild(d);
}
D.rows.forEach(r => addMark($('marks'), r.src[0], r.src[1], COLOR(r.kind), `${r.slot} [${D.kindLabel[r.kind]}] ${fmt(r.src[0])}–${fmt(r.src[1])} · ${r.what}`));
D.audioWindows.forEach(w => addMark($('audio-marks'), w.start, w.end, COLOR('audio'), `${w.id} Suno 改词 ${fmt(w.start)}–${fmt(w.end)}`));
if (D.stamped.length) {
  $('stamp-lane').hidden = false;
  D.stamped.forEach(s => addMark($('stamps'), s[0], s[1], COLOR('stamp'), '漂浮水印替换'));
}

$('legend').innerHTML = [
  ['replace', '首生一次通过换镜'],
  ['regen', '局部单镜定向补做'],
  ['both', '视觉换镜 + Suno 改词/改字幕'],
  ['audio', 'Suno 局部改词窗口'],
].map(([k, label]) => `<span><i style="background:${COLOR(k)}"></i>${label}</span>`).join('');

// Quick-jump chips
$('chips').innerHTML = D.rows.map((r, i) =>
  `<button class="chip" data-i="${i}" title="${r.what}"><i style="background:${COLOR(r.kind)}"></i>${r.slot} · ${fmt(r.src[0])}</button>`
).join('');
$('chips').onclick = e => {
  const b = e.target.closest('.chip');
  if (b) jumpToSegment(+b.dataset.i);
};

// Known defects notice
if (D.knownDefects.length) {
  $('notice').hidden = false;
  $('notice').innerHTML = '<b>终检轻微备注（非阻塞）</b>：' + D.knownDefects.map(x => `<span>${x}</span>`).join('；');
}

// Table
const esc = s => String(s || '').replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
$('rows').innerHTML = D.rows.map((r, i) => `
  <tr class="row" data-i="${i}">
    <td><b>${r.slot}</b></td>
    <td><span class="tag" style="background:${COLOR(r.kind)}">${D.kindLabel[r.kind]}</span></td>
    <td class="num">${fmt(r.src[0])} – ${fmt(r.src[1])}</td>
    <td class="num">${r.dur.toFixed(2)}s</td>
    <td>${esc(r.what)}</td>
    <td class="rw">${r.rewrites.length ? r.rewrites.map(x => `<s>${esc(x.old)}</s><br>→ ${esc(x.new)}`).join('<br>') : '<span style="color:var(--dim)">原声保持</span>'}</td>
    <td>${esc(r.model)}<br><span style="color:var(--muted)">${esc(r.note)}</span>${r.issue ? `<br><span style="color:#f3b5a7">${esc(r.issue)}</span>` : ''}</td>
  </tr>
`).join('');
$('rows').onclick = e => {
  const tr = e.target.closest('tr.row');
  if (tr) jumpToSegment(+tr.dataset.i);
};

// Synchronized playback
let playing = false;
let audioSide = 'out';
let onlySwapped = false;
const lead = () => audioSide === 'src' ? src : out;
const follower = () => audioSide === 'src' ? out : src;
const rowIndexAt = t => D.rows.findIndex(r => t >= r.src[0] && t < r.src[1]);
const audioAt = t => D.audioWindows.find(w => t >= w.start && t < w.end);

function applyRate() {
  const r = Number($('rate').value) || 1;
  src.playbackRate = r;
  out.playbackRate = r;
}

function safePlay(v) {
  const p = v.play();
  if (p && p.catch) p.catch(() => { if (v === lead()) setPlaying(false); });
}

function syncFollower(force = false) {
  const l = lead(), f = follower();
  if (force || Math.abs(f.currentTime - l.currentTime) > 0.08) {
    f.currentTime = l.currentTime;
  }
  if (playing && f.paused) safePlay(f);
}

function seekTo(t) {
  t = Math.min(Math.max(0, t), Math.max(0, dur - 0.04));
  src.currentTime = t;
  out.currentTime = t;
  if (playing) syncFollower(true);
  updateUI();
}

function jumpToSegment(idx) {
  if (idx < 0 || idx >= D.rows.length) return;
  const r = D.rows[idx];
  // Start 0.35s before the cut so you can inspect the entry seam cleanly
  seekTo(Math.max(0, r.src[0] - 0.35));
}

function setPlaying(on) {
  if (on && onlySwapped) {
    const t = lead().currentTime;
    const inside = D.rows.some(r => t >= r.src[0] - 0.5 && t <= r.src[1] + 0.5);
    if (!inside) {
      const nextIdx = D.rows.findIndex(r => r.src[0] > t);
      jumpToSegment(nextIdx >= 0 ? nextIdx : 0);
    }
  }
  if (on && lead().ended) seekTo(0);
  playing = on;
  $('play').textContent = on ? '❚❚ 暂停' : '▶ 播放';
  applyRate();
  if (on) {
    safePlay(lead());
    syncFollower(true);
  } else {
    src.pause();
    out.pause();
  }
}

function setAudio(which) {
  const t = lead().currentTime;
  audioSide = which;
  src.muted = which !== 'src';
  out.muted = which !== 'out';
  document.querySelectorAll('#audio button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.a === which)));
  if (playing) {
    lead().currentTime = t;
    syncFollower(true);
    safePlay(lead());
  }
}

function updateUI() {
  const t = lead().currentTime || 0;
  const idx = rowIndexAt(t);
  const r = idx >= 0 ? D.rows[idx] : null;
  const aw = audioAt(t);

  $('seek').max = dur;
  $('seek').value = t;
  const ratio = Math.min(1, Math.max(0, t / dur));
  $('ph').style.left = `calc(8px + (100% - 16px) * ${ratio})`;
  $('played').style.width = `${ratio * 100}%`;

  $('t-src').textContent = `${fmt(src.currentTime)} / ${fmt(dur)}`;
  $('t-out').textContent = `${fmt(out.currentTime)} / ${fmt(D.editedDuration)}`;
  $('clock').textContent = `${fmt(t)} / ${fmt(dur)}`;

  $('card-out').classList.toggle('swapped-now', Boolean(r || aw));
  const bOut = $('b-out');
  bOut.classList.remove('active-swap', 'active-audio');
  if (r && aw) {
    bOut.textContent = `${r.slot} · 换镜 + Suno 改词`;
    bOut.classList.add('active-audio');
  } else if (r) {
    bOut.textContent = `${r.slot} · ${D.kindLabel[r.kind]}`;
    bOut.classList.add('active-swap');
  } else if (aw) {
    bOut.textContent = `${aw.id} · Suno 改词`;
    bOut.classList.add('active-audio');
  } else {
    bOut.textContent = '原片画面（未改动）';
  }
  $('b-src').textContent = r ? `原片 · ${r.slot}` : '原片';

  document.querySelectorAll('.chip').forEach((el, i) => el.classList.toggle('active', i === idx));
  document.querySelectorAll('tr.row').forEach((el, i) => el.classList.toggle('active-row', i === idx));

  if (r) {
    $('now').innerHTML =
      `<b>${r.slot}（${D.kindLabel[r.kind]}）</b> ${fmt(r.src[0])} – ${fmt(r.src[1])}（${r.dur.toFixed(2)}s）：${esc(r.what)}` +
      (r.rewrites.length ? `<br><span class="rw">改词：${r.rewrites.map(x => `<s>${esc(x.old)}</s> → ${esc(x.new)}`).join('；')}</span>` : '');
  } else if (aw) {
    $('now').innerHTML = `<b>${aw.id}（Suno 改词）</b> ${fmt(aw.start)} – ${fmt(aw.end)}：${aw.rewrites.map(x => `${esc(x.old)} → ${esc(x.new)}`).join('；')}`;
  } else {
    const nextR = D.rows.find(x => x.src[0] > t);
    $('now').innerHTML = nextR
      ? `当前为未改动原片画面与原声。下一处替换段：<b>${nextR.slot}</b>（${fmt(nextR.src[0])}），按 <code>→</code> 或点击「下一段」可直达。`
      : '当前为片尾未改动画面。';
  }
}

$('play').onclick = () => setPlaying(!playing);
document.querySelectorAll('[data-play]').forEach(el => el.onclick = () => setPlaying(!playing));
$('seek').oninput = () => seekTo(+$('seek').value);
$('rate').onchange = applyRate;
$('audio').onclick = e => { const b = e.target.closest('button'); if (b) setAudio(b.dataset.a); };
$('only-swapped').onclick = () => {
  onlySwapped = !onlySwapped;
  $('only-swapped').setAttribute('aria-pressed', String(onlySwapped));
  if (onlySwapped) {
    const t = lead().currentTime;
    const inside = D.rows.some(r => t >= r.src[0] - 0.5 && t <= r.src[1] + 0.5);
    if (!inside) {
      const nextIdx = D.rows.findIndex(r => r.src[0] > t);
      jumpToSegment(nextIdx >= 0 ? nextIdx : 0);
    }
  }
};

function stepSeg(dir) {
  const t = lead().currentTime;
  if (dir > 0) {
    const idx = D.rows.findIndex(r => r.src[0] > t + 0.5);
    jumpToSegment(idx >= 0 ? idx : 0);
  } else {
    for (let i = D.rows.length - 1; i >= 0; i--) {
      if (D.rows[i].src[0] < t - 0.8) { jumpToSegment(i); return; }
    }
    jumpToSegment(D.rows.length - 1);
  }
}
$('prev').onclick = () => stepSeg(-1);
$('next').onclick = () => stepSeg(1);

document.addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT' || (e.target.tagName === 'INPUT' && e.target.type !== 'range')) return;
  if (e.code === 'Space') { e.preventDefault(); setPlaying(!playing); }
  else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
    e.preventDefault();
    const d = e.key === 'ArrowRight' ? 1 : -1;
    if (e.shiftKey) { setPlaying(false); seekTo(lead().currentTime + d / D.fps); }
    else stepSeg(d);
  }
});

setInterval(() => {
  if (!playing) return;
  applyRate();
  const t = lead().currentTime;
  if (onlySwapped) {
    const active = D.rows.find(r => t >= r.src[0] - 0.5 && t <= r.src[1] + 0.45);
    if (!active) {
      const nextIdx = D.rows.findIndex(r => r.src[0] > t);
      if (nextIdx >= 0) {
        jumpToSegment(nextIdx);
        return;
      } else {
        setPlaying(false);
        return;
      }
    }
  }
  if (lead().ended) setPlaying(false);
  else syncFollower();
  updateUI();
}, 80);

src.addEventListener('seeked', updateUI);
out.addEventListener('seeked', updateUI);
src.addEventListener('loadedmetadata', () => {
  // Jump right to S001 (10:38) on initial load? Keep at 0 so user sees full bar, or let chips jump.
  updateUI();
});
setAudio('out');
updateUI();
</script>
</body>
</html>
'''


def _make_range_handler(root: Path):
    root_abs = root.resolve()

    class RangeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _resolve(self):
            raw = unquote(self.path.split("?", 1)[0]).lstrip("/") or "index.html"
            # Allow symlinks inside board/media/ while preventing directory traversal outside root
            logical = (root_abs / raw)
            try:
                os.path.normpath(str(logical)).index(str(root_abs))
            except ValueError:
                return None
            if ".." in Path(raw).parts:
                return None
            target = logical.resolve()
            if not target.is_file():
                return None
            return target

        def do_HEAD(self):
            self._serve(head_only=True)

        def do_GET(self):
            self._serve(head_only=False)

        def _serve(self, head_only: bool = False):
            target = self._resolve()
            if target is None:
                self.send_error(404, "Not found")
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


def serve_board(board_dir: Path, port: int = 8766, host: str = "127.0.0.1") -> None:
    class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    handler = _make_range_handler(board_dir)
    with ThreadedTCPServer((host, int(port)), handler) as httpd:
        print(f"Serving Oil of Oregano comparison board at http://{host}:{port}/index.html", flush=True)
        httpd.serve_forever()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="Production run directory")
    ap.add_argument("--out", help="Output board directory (default: RUN/对比看板)")
    ap.add_argument("--edited", help="Override delivered/edited MP4 path")
    ap.add_argument("--title", help="Custom board title")
    ap.add_argument("--copy-media", action="store_true", help="Copy videos instead of symlinking")
    ap.add_argument("--serve", action="store_true", help="Start Range-capable HTTP server after building")
    ap.add_argument("--port", type=int, default=8766, help="Port for --serve (default 8766)")
    args = ap.parse_args()
    board = build_board(args)
    if args.serve:
        serve_board(board, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
