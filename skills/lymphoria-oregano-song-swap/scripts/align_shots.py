#!/usr/bin/env python3
"""Retime a generated clip shot by shot onto the source segment's own cuts (2026-11-21).

Seedance follows the reference's shots but not their lengths: 2799042573824154 7:35 came back 2.71 / 3.33 / 1.0 s for
source shots of 1.87 / 2.47 / 2.10 s, so a plain trim left the last shot 0.4 s long. When both clips have the same number
of shots, each generated shot is sped up or slowed to its source shot's length and the result has exactly the source
segment's frame count at the source frame rate. Otherwise nothing is guessed: the clip is reported and left to a
uniform trim. Run before the candidate QA; the aligned file is the candidate that is reviewed and rendered.

  align_shots.py GENERATED.mp4 --source SOURCE.mp4 --source-start 455.7 --source-end 462.133 --output ALIGNED.mp4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

from runtime_state import atomic_json, file_sha256
from workflow import media_tools, probe


def cuts(ffmpeg, video, start=None, duration=None, threshold=0.25):
    window = (['-ss', f'{start:.6f}', '-t', f'{duration:.6f}'] if start is not None else [])
    done = subprocess.run([ffmpeg, '-hide_banner', *window, '-i', str(video), '-an', '-vf',
                           f"scale=180:-2,select='gt(scene,{threshold})',showinfo", '-f', 'null', '-'], capture_output=True, text=True)
    return sorted(float(t) for t in re.findall(r'pts_time:([0-9.]+)', done.stderr))


def align(generated, source, source_start, source_end, output, report, held=0.0):
    ffmpeg, ffprobe = media_tools(False)
    src, gen = probe(source, ffprobe), probe(generated, ffprobe)
    fps = src['fps']
    first, last = round(source_start * fps), round(source_end * fps)
    total = last - first
    src_cuts = [round(t * fps) for t in cuts(ffmpeg, source, source_start, source_end - source_start)]
    src_bounds = [0, *[c for c in src_cuts if 0 < c < total], total]
    # The reference ended on a held last frame (padding to whole seconds); what the model made over that hold is not
    # in the source. Drop it instead of squeezing it in (2799042573824154 S005-1: a hand appeared and lifted the carton).
    gen_dur = max(gen['duration'] * 0.5, gen['duration'] - float(held or 0))
    gen_bounds_s = [0.0, *[t for t in cuts(ffmpeg, generated) if 0.1 < t < gen_dur - 0.1], gen_dur]
    result = {'schema_version': 'shot-alignment-v1', 'generated': str(Path(generated).resolve()), 'held_dropped_seconds': round(gen['duration'] - gen_dur, 3),
              'generated_sha256': file_sha256(generated), 'source_start': source_start, 'source_end': source_end,
              'source_shots_frames': [b - a for a, b in zip(src_bounds, src_bounds[1:])],
              'generated_shots_seconds': [round(b - a, 3) for a, b in zip(gen_bounds_s, gen_bounds_s[1:])]}
    if len(src_bounds) != len(gen_bounds_s):
        result.update(status='shot_count_differs', output=None)
        atomic_json(report, result)
        return result
    with tempfile.TemporaryDirectory(dir=Path(output).parent, prefix='.align-') as folder:
        parts = []
        for i, ((a, b), (ga, gb)) in enumerate(zip(zip(src_bounds, src_bounds[1:]), zip(gen_bounds_s, gen_bounds_s[1:]))):
            frames = b - a
            part = Path(folder) / f'{i:02d}.mp4'
            factor = (frames / fps) / (gb - ga)
            subprocess.run([ffmpeg, '-v', 'error', '-y', '-ss', f'{ga:.6f}', '-t', f'{gb - ga:.6f}', '-i', str(generated), '-an',
                            '-vf', f'setpts={factor:.9f}*(PTS-STARTPTS),fps={fps:.9f},scale={src["width"]}:{src["height"]}:flags=lanczos,setsar=1',
                            '-frames:v', str(frames), '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '16', '-pix_fmt', 'yuv420p',
                            str(part)], check=True)
            got = probe(part, ffprobe)['frames']
            if got < frames:      # pad by holding the shot's own last frame for the rounding remainder
                fixed = part.with_suffix('.pad.mp4')
                subprocess.run([ffmpeg, '-v', 'error', '-y', '-i', str(part), '-vf', f'tpad=stop_mode=clone:stop={frames - got}',
                                '-frames:v', str(frames), '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '16', '-pix_fmt', 'yuv420p',
                                str(fixed)], check=True)
                fixed.replace(part)
            parts.append(part)
        listing = Path(folder) / 'list.txt'
        listing.write_text(''.join(f"file '{p}'\n" for p in parts))
        subprocess.run([ffmpeg, '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(listing), '-c', 'copy', str(output)], check=True)
    frames = probe(output, ffprobe)['frames']
    if frames != total:
        raise SystemExit(f'aligned clip has {frames} frames, source segment {total}')
    result.update(status='aligned', output=str(Path(output).resolve()), output_sha256=file_sha256(output), frames=frames,
                  speed_factors=[round((b - a) / fps / (gb - ga), 3) for (a, b), (ga, gb) in
                                 zip(zip(src_bounds, src_bounds[1:]), zip(gen_bounds_s, gen_bounds_s[1:]))])
    slow = [i + 1 for i, f in enumerate(result['speed_factors']) if not 0.6 <= f <= 1.6]
    if slow:
        result['check_shots'] = slow     # visibly slowed/sped: look at these shots in the candidate QA
    atomic_json(report, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('generated', type=Path)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--source-start', type=float, required=True)
    p.add_argument('--source-end', type=float, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--report', type=Path)
    p.add_argument('--reference-receipt', type=Path, help='reference_video.py receipt: its held_last_frame_seconds is dropped')
    a = p.parse_args()
    held = json.loads(a.reference_receipt.read_text()).get('held_last_frame_seconds', 0) if a.reference_receipt else 0
    print(json.dumps(align(a.generated, a.source, a.source_start, a.source_end, a.output,
                           a.report or a.output.with_suffix('.json'), held), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
