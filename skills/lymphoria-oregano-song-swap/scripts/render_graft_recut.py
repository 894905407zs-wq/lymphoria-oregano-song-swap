#!/usr/bin/env python3
"""Recut for the graft audio path: keep the visual master on the ORIGINAL timeline.

The grafted song keeps the source timing, so no per-caption retiming is done. Only the frame-snapped
deletion cuts recorded in graft-report.json are removed from the picture and the grafted audio is muxed.
In the same single pass (one decode, one encode, 2026-11-22): generated shots get the source caption
timeline drawn (caption_render), kept shots get replaced caption words rewritten (caption_fix), and the
floating watermark gets white NUTRISECRET (watermark_stamp). Frame count, duration and stamps are verified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

from workflow import h264_encode_args, media_tools, probe
from runtime_state import atomic_json, file_sha256 as file_hash


def run(command):
    subprocess.run(list(map(str, command)), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def final_media_details(path: Path, ffprobe: str) -> dict:
    result = subprocess.run([ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                            check=True, capture_output=True, text=True)
    data = json.loads(result.stdout)
    videos = [stream for stream in data["streams"] if stream.get("codec_type") == "video"]
    audios = [stream for stream in data["streams"] if stream.get("codec_type") == "audio"]
    if len(videos) != 1 or len(audios) != 1:
        raise ValueError("the recut must deliver exactly one video and one new-audio stream")
    frame_count = videos[0].get("nb_frames")
    if not str(frame_count).isdigit():
        counted = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
                                  "-show_entries", "stream=nb_read_frames", "-of", "json", str(path)],
                                 check=True, capture_output=True, text=True)
        frame_count = json.loads(counted.stdout)["streams"][0]["nb_read_frames"]
    return {"frame_count": int(frame_count), "audio_stream_count": len(audios),
            "audio_duration": float(audios[0].get("duration") or data["format"]["duration"])}

REPORT_SCHEMA = "graft-recut-report-v1"
# 2026-11-22: generated shots get the source caption timeline drawn new; replaced words rewritten in kept shots
SUBTITLE_POLICY = "source_caption_timeline_drawn_on_generated_conflict_words_rewritten"


def scene_cuts(ffmpeg: str, video: Path, start: float, end: float) -> list[float]:
    done = subprocess.run([ffmpeg, "-hide_banner", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(video),
                           "-vf", "select='gt(scene,0.15)',showinfo", "-f", "null", "-"], capture_output=True, text=True)
    return [start + float(m) for m in re.findall(r"pts_time:([0-9.]+)", done.stderr)]


def snap_to_shots(deletions: list[dict], ffmpeg: str, video: Path, fps: float) -> list[dict]:
    """A shortened replace window only fixes how much picture to drop, not where. Move that cut so it starts
    or ends on a shot change inside the window (keeps whole shots, e.g. drops the whole 'buy 2 get 1' shot)."""
    snapped = []
    for cut in deletions:
        span = cut.get("movable_within_s")
        if cut.get("kind") != "window_shrink" or not span:
            snapped.append(cut); continue
        length, lo, hi = cut["end_s"] - cut["start_s"], span[0], span[1]
        options = []
        for shot in scene_cuts(ffmpeg, video, lo, hi):
            for start in (shot, shot - length):
                if lo <= start and start + length <= hi:
                    options.append(start)
        if not options:
            snapped.append(cut); continue
        centre = (cut["start_s"] + cut["end_s"]) / 2
        start = min(options, key=lambda value: abs(value + length / 2 - centre))
        f0 = round(start * fps)
        snapped.append({**cut, "start_s": f0 / fps, "end_s": f0 / fps + length, "snapped_to_shot_change": True})
    return snapped


def keep_ranges(deletions: list[dict], fps: float, total_frames: int) -> list[tuple[int, int]]:
    cuts = sorted((round(d["start_s"] * fps), round(d["end_s"] * fps)) for d in deletions)
    ranges, cursor = [], 0
    for a, b in cuts:
        a, b = max(cursor, min(a, total_frames)), max(cursor, min(b, total_frames))
        if a > cursor:
            ranges.append((cursor, a))
        cursor = b
    if cursor < total_frames:
        ranges.append((cursor, total_frames))
    return ranges


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visual-master", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--graft-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--watermark-scan", type=Path, help="watermark_stamp.py scan result: stamp white NUTRISECRET over the floating mark")
    parser.add_argument("--edit-plan", type=Path, help="visual edit plan (which spans are generated pictures)")
    parser.add_argument("--lyrics-map", type=Path, help="rewrite conflicting caption words in kept shots (caption_fix.py)")
    parser.add_argument("--fetch-media-tools", action="store_true")
    args = parser.parse_args()
    for path in (args.output, args.report):
        if path.exists():
            raise ValueError(f"Refusing to overwrite: {path}")
    graft = json.loads(args.graft_report.read_text(encoding="utf-8"))
    if graft.get("schema_version") != "suno-graft-report-v1" or graft.get("output_sha256") != file_hash(args.audio):
        raise ValueError("Audio is not the output bound by this graft report")
    ffmpeg, ffprobe = media_tools(args.fetch_media_tools)
    info = probe(args.visual_master, ffprobe)
    fps = info["fps"]
    if abs(fps - float(graft["fps"])) > .01:
        raise ValueError("Graft cuts were snapped to a different fps than the visual master")
    total = int(final_media_details_frames(args.visual_master, ffprobe))
    cuts = snap_to_shots(graft.get("deletions", []), ffmpeg, args.visual_master, fps)
    ranges = keep_ranges(cuts, fps, total)
    expected_frames = sum(b - a for a, b in ranges)
    expected_duration = expected_frames / fps
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".graft-recut-", dir=args.output.parent) as folder:
        work = Path(folder)
        import caption_clean as cc
        W, H, rate = cc.probe(args.visual_master)
        # Everything is prepared first, then the picture is decoded ONCE, each frame is captioned / rewritten / dropped /
        # stamped in turn, and encoded ONCE with the grafted audio (2026-11-22; four full encodes before, 5 min -> ~2).
        drawn = caption = brand = None
        render_prep = fix_prep = plan = None
        if args.lyrics_map and args.edit_plan:
            # generated shots: the source caption timeline drawn new in the source style (user 2026-11-22)
            import caption_render
            render_prep = caption_render.prepare(args.visual_master, graft["source_media"], args.edit_plan, args.lyrics_map,
                                                 work / "render", fps)
        if args.lyrics_map:
            # kept source shots: only the replaced caption words rewritten (user 2026-11-21, option B)
            import caption_fix
            fix_prep = caption_fix.prepare(args.visual_master, args.lyrics_map, args.graft_report, args.edit_plan,
                                           work / "fix", fps, total)
        highlight = tuple(render_prep["style"]["highlight"]) if render_prep and render_prep["style"].get("highlight") else None
        if args.watermark_scan:
            # floating competitor watermark -> white LYMPHLOOP, one box per fixed place, planned per OUTPUT frame
            import watermark_stamp
            plan = watermark_stamp.plan_for(args.watermark_scan, graft["source_media"], ranges, W, H, args.edit_plan,
                                            args.watermark_scan.parent)
        import watermark_brand as wb
        import numpy as np
        stamps = {int(k): v for k, v in (plan or {}).get("stamps", {}).items()}
        keep = np.zeros(total, bool)
        for a, b in ranges:
            keep[a:b] = True
        final = work / "final.mp4"
        dec = subprocess.Popen([ffmpeg, "-v", "error", "-i", str(args.visual_master), "-map", "0:v:0",
                                "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        enc = subprocess.Popen([ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", rate,
                                "-i", "-", "-i", str(args.audio), "-map", "0:v:0", "-map", "1:a:0",
                                *h264_encode_args(crf=12, preset="medium"), "-pix_fmt", "yuv420p",
                                "-af", f"apad,atrim=0:{expected_duration:.6f}", "-c:a", "aac", "-b:a", "192k",
                                "-movflags", "+faststart", str(final)], stdin=subprocess.PIPE)
        size, i, out_i, words = W * H * 3, 0, 0, 0
        while True:
            buf = dec.stdout.read(size)
            if len(buf) < size: break
            if i < total and keep[i]:
                touched = (render_prep and i in render_prep["draw_at"]) or (fix_prep and i in fix_prep["edits"]) or out_i in stamps
                if touched:
                    frame = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
                    if render_prep and i in render_prep["draw_at"]:
                        frame = caption_render.apply(frame, i, render_prep)
                    if fix_prep and i in fix_prep["edits"]:
                        frame, n = caption_fix.apply(np.array(frame), fix_prep["edits"][i], fix_prep["vocab"], highlight)
                        words += n
                    if out_i in stamps:
                        frame = wb.apply_stamps(frame, stamps[out_i])
                    buf = np.ascontiguousarray(frame, dtype=np.uint8).tobytes()
                enc.stdin.write(buf); out_i += 1
            i += 1
        enc.stdin.close(); enc.wait(); dec.wait()
        if enc.returncode or dec.returncode or i != total:
            raise ValueError(f"single-pass recut failed (decoded {i}/{total} frames)")
        details = final_media_details(final, ffprobe)
        tolerance = max(.12, 2 / fps)
        if details["frame_count"] != expected_frames or abs(details["audio_duration"] - expected_duration) > tolerance:
            raise ValueError(f"Graft recut verification failed: {details} vs {expected_frames} frames")
        if render_prep is not None:
            drawn = caption_render.summary(render_prep)
        if fix_prep is not None:
            caption = caption_fix.summary(fix_prep, words)
        if plan is not None:
            check = wb.verify(final, plan) if stamps else {"ok": True, "checked": 0, "note": "no watermark frames"}
            brand = {"stamped_frames": len(stamps), "tracks": plan.get("tracks"), "verification": check}
            if not check["ok"]:
                raise ValueError(f"NUTRISECRET stamp verification failed: {check}")
        final.replace(args.output)
    report = {
        "schema_version": REPORT_SCHEMA, "timeline_mode": "source_timeline_with_deletion_cuts",
        "hybrid_grouping_used": False,
        "source": str(args.visual_master.resolve()), "source_sha256": file_hash(args.visual_master),
        "audio": str(args.audio.resolve()), "audio_sha256": file_hash(args.audio),
        "graft_report": str(args.graft_report.resolve()), "graft_report_sha256": file_hash(args.graft_report),
        "output": str(args.output.resolve()), "output_sha256": file_hash(args.output),
        "video_cuts": cuts, "kept_frame_ranges": ranges, "deleted_frames": total - expected_frames,
        "frames": details["frame_count"], "fps": fps,
        "caption_render": ({k: v for k, v in drawn.items() if k != "output"} if drawn else None),
        "caption_fix": ({k: v for k, v in caption.items() if k != "output"} if caption else None),
        "watermark": ({"scan": str(args.watermark_scan.resolve()), "scan_sha256": file_hash(args.watermark_scan), **brand}
                      if args.watermark_scan else None),
        "subtitle_policy": SUBTITLE_POLICY, "audio_muxed": True, **details,
    }
    atomic_json(args.report, report)
    print(json.dumps({k: report[k] for k in ("output", "frames", "deleted_frames", "audio_duration")}, ensure_ascii=False))


def final_media_details_frames(path: Path, ffprobe: str) -> int:
    result = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
                             "-show_entries", "stream=nb_read_frames", "-of", "json", str(path)],
                            check=True, capture_output=True, text=True)
    return int(json.loads(result.stdout)["streams"][0]["nb_read_frames"])


if __name__ == "__main__":
    main()
