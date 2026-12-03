#!/usr/bin/env python3
"""Prepare the Seedance REFERENCE video for one replacement segment (2026-11-21, aligned with lymphloop-swap-claude).

The current segment's untimecoded clip goes to the model as @视频1 so people, set, camera moves and timing are copied
from the source. Before it goes:
  1. burned-in captions are removed with LaMa (a captioned reference is copied into the generated shot);
     the competitor product is left exactly as it is -- erased patches are copied too (user 2026-11-19);
  2. the clip is padded by holding its last frame to the whole-second generation duration (4..15 s);
  3. audio is dropped (Mini is generated silent; the song is muxed later).
The final film keeps the source captions; only this reference is cleaned.

  reference_video.py CLIP.mp4 --duration N --lyrics-text "sung words" --output RUN/evidence/S001.reference.mp4 --report RUN/evidence/S001.reference.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

from runtime_state import atomic_json, file_sha256
from workflow import media_tools, probe

SCHEMA = "seedance-reference-video-v1"
UPLOAD_LIMIT = 50 * 1024 * 1024


def prepare(clip: Path, duration: int, output: Path, report: Path, work: Path | None = None,
            spoken: str | None = None, accept_leftovers: str | None = None) -> dict:
    import caption_lama
    if not 4 <= duration <= 15:
        raise ValueError("duration must be the whole-second generation length 4..15")
    ffmpeg, ffprobe = media_tools(False)
    info = probe(clip, ffprobe)
    if info["duration"] > duration + .05:
        raise ValueError(f"clip is {info['duration']:.2f}s, longer than the {duration}s generation; split the segment first")
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(work or output.parent / (output.stem + ".work"))
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".reference-") as folder:
        cleaned = Path(folder) / "clean.mp4"
        # Only text that shares words with the sung lyrics of this window is a caption; bottle labels stay
        # (they belong to the competitor product the prompt replaces).
        caption = caption_lama.clean(clip, cleaned, work, keep_audio=False,
                                     policy={"spoken_filter": True} if spoken else None, spoken=[spoken] if spoken else None)
        hold = max(0.0, duration - info["duration"])
        short = min(info["width"], info["height"])
        scale = "scale=-2:720" if info["width"] >= info["height"] else "scale=720:-2"
        filters = ([scale] if short > 720 else []) + ([f"tpad=stop_mode=clone:stop_duration={hold:.6f}"] if hold > 0 else [])
        final = Path(folder) / "reference.mp4"
        ff_threads = os.environ.get("REPLACE_PRODUCT_FFMPEG_THREADS")
        thread_args = ["-threads", str(int(ff_threads))] if ff_threads else []
        # Video generation is locked to 100x (20 MB upload cap; keep 19 MB safety headroom).
        upload_limit = 19 * 1024 * 1024
        for crf in (18, 22, 26, 30):
            subprocess.run([ffmpeg, "-v", "error", "-y", *thread_args, "-i", str(cleaned), "-an",
                            *(["-vf", ",".join(filters)] if filters else []), "-t", f"{duration:.6f}",
                            "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(final)], check=True)
            if final.stat().st_size <= upload_limit:
                break
        else:
            raise ValueError(f"reference video stays above the {upload_limit // (1024 * 1024)} MB upload limit")
        got = probe(final, ffprobe)
        if abs(got["duration"] - duration) > .1:
            raise ValueError(f"reference is {got['duration']:.2f}s, expected {duration}s")
        final.replace(output)
    left = caption["frames_left_caption"]
    status = "ready" if left == 0 or accept_leftovers else "captions_left"
    result = {"schema_version": SCHEMA, "status": status, "leftovers_accepted": accept_leftovers if left else None,
              "target_clip": str(clip.resolve()), "target_clip_sha256": file_sha256(clip),
              "output": str(output.resolve()), "output_sha256": file_sha256(output), "duration": duration,
              "source_seconds": round(info["duration"], 3), "held_last_frame_seconds": round(hold, 3),
              "captions": {k: caption[k] for k in ("frames", "frames_cleaned", "frames_with_ocr_captions",
                                                    "caption_texts", "frames_left_caption", "texts_left_caption")},
              "competitor_left_in_reference": True, "audio": "removed"}
    atomic_json(report, result)
    return result


def validate(receipt: Path, reference: Path, target_clip: Path, duration: int) -> dict:
    data = json.loads(Path(receipt).read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA:
        raise ValueError("reference video receipt schema is invalid")
    if data.get("status") != "ready":
        raise ValueError("reference video still shows captions; check its frames and rerun reference_video.py")
    if data.get("output_sha256") != file_sha256(reference):
        raise ValueError("reference video changed after preparation")
    if data.get("target_clip_sha256") != file_sha256(target_clip):
        raise ValueError("reference video was not prepared from this segment's target clip")
    if int(data.get("duration", 0)) != int(duration):
        raise ValueError("reference video length differs from the generation duration")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--duration", type=int, help="Defaults to max(4, ceil(clip seconds))")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--lyrics-text", dest="lyrics", help="Sung words of this window (source ASR text); only matching text is erased")
    parser.add_argument("--accept-leftovers", metavar="WHAT_YOU_SAW",
                        help="After looking at the frames: leftover OCR hits are package print, not captions")
    args = parser.parse_args()
    for path in (args.output, args.report):
        if path.exists():
            raise SystemExit(f"Refusing to overwrite {path}")
    duration = args.duration
    if duration is None:
        _, ffprobe = media_tools(False)
        duration = max(4, math.ceil(probe(args.clip, ffprobe)["duration"] - 1e-3))
    print(json.dumps(prepare(args.clip, duration, args.output, args.report, spoken=args.lyrics,
                             accept_leftovers=args.accept_leftovers), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
