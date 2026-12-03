#!/usr/bin/env python3
"""Rewrite a competitor brand word printed on a prop in a GENERATED clip (text-class fix, as lymphloop-swap-claude :ink).

The phone shop page of 2799042573824154 came back with our product but the reference's header "(leaf) LYMPHORIA" copied
from the source page. Only text is touched: every frame where OCR reads the old word, its line (plus the logo to its
left with --icon-left) is erased with LaMa and the new word is drawn in the same place, dark text on the page colour.
No pictures are pasted, nothing else is repainted.

  brand_text_fix.py CLIP.mp4 --old LYMPHORIA --new "Yesnap Health" --icon-left --output FIXED.mp4 --report FIXED.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image, ImageDraw

import caption_clean as cc
import caption_lama
from caption_fix import font
from runtime_state import atomic_json, file_sha256


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('clip', type=Path)
    p.add_argument('--old', required=True)
    p.add_argument('--new', required=True)
    p.add_argument('--icon-left', action='store_true', help='also erase a square logo left of the word')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    a = p.parse_args()
    work = a.output.parent / (a.output.stem + '.work'); work.mkdir(parents=True, exist_ok=True)
    scan = cc._scan(a.clip, work)
    letters = re.sub(r'[^A-Z]', '', a.old.upper())
    hits = {}
    for d in scan['detections']:
        if letters[2:7] in re.sub(r'[^A-Z]', '', d['text'].upper()):
            x, y, w, h = d['bbox']
            if a.icon_left:
                x, w = max(0, x - int(h * 1.6)), w + int(h * 1.6)
            hits.setdefault(d['frame'], []).append([x, y, w, h])
    # hold each box through short OCR gaps (+-3 frames)
    held = {}
    for f, boxes in hits.items():
        for g in range(f - 3, f + 4):
            held.setdefault(g, boxes)
    W, H, rate = cc.probe(a.clip)
    dec = subprocess.Popen([cc.FFMPEG, '-v', 'error', '-i', str(a.clip), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    enc = subprocess.Popen([cc.FFMPEG, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', rate, '-i', '-',
                            '-an', '-c:v', 'libx264', '-crf', '14', '-pix_fmt', 'yuv420p', str(a.output)], stdin=subprocess.PIPE)
    i, fixed = 0, 0
    while True:
        buf = dec.stdout.read(W * H * 3)
        if len(buf) < W * H * 3: break
        if i in held:
            frame = np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
            mask = caption_lama.line_mask(frame.shape, held[i])
            frame = np.ascontiguousarray(caption_lama.inpaint(np.ascontiguousarray(frame[:, :, ::-1]), mask)[:, :, ::-1])
            img = Image.fromarray(frame); draw = ImageDraw.Draw(img)
            for x, y, w, h in held[i]:
                f = font(max(8, int(h * 0.75)))
                tw = draw.textlength(a.new, font=f)
                draw.text((x + w / 2 - tw / 2, y + h * 0.1), a.new, font=f, fill=(40, 40, 40))
            buf = np.asarray(img).tobytes(); fixed += 1
        enc.stdin.write(buf); i += 1
    enc.stdin.close(); enc.wait(); dec.wait()
    atomic_json(a.report, {'schema_version': 'brand-text-fix-v1', 'rule': 'text-class fix on a generated clip: old brand word on a prop rewritten, nothing else repainted',
                           'input': str(a.clip.resolve()), 'input_sha256': file_sha256(a.clip), 'old': a.old, 'new': a.new,
                           'frames_with_ocr_hits': len(hits), 'frames_fixed': fixed, 'output': str(a.output.resolve()),
                           'output_sha256': file_sha256(a.output)})
    print(json.dumps({'frames_with_ocr_hits': len(hits), 'frames_fixed': fixed, 'frames': i}))


if __name__ == '__main__':
    main()
