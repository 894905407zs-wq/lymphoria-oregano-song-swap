#!/usr/bin/env python3
"""Which OCR text in a source span is the song's caption (shared by caption_render.py).

History: 2026-11-21 this module copied the source caption pixels onto the generated shots (source minus a LaMa-cleaned
copy). The user found it slow and poor (2026-11-22: "又慢效果又差") -- it carried page print and backgrounds along and
left letters see-through -- and chose drawing the captions new on the source caption timeline (caption_render.py).
What stays here is the caption-line test: caption band, centred, repeating sung words, not product print.
"""
from __future__ import annotations

import difflib
import json
from pathlib import Path
import re

import numpy as np

import caption_clean as cc

BAND = 0.07                   # a caption line sits within this share of the height of the film's caption band

def toks(text):
    return re.findall(r"[a-z0-9áéíóúüñ']+", text.lower())


def sung_words(lyrics_map, t0, t1, pad=1.0):
    """Every word sung (or, for a changed line, sung before and after the change) around [t0, t1] seconds."""
    out = set()
    for row in lyrics_map.get('lines', []):
        if row['end'] < t0 - pad or row['start'] > t1 + pad:
            continue
        for key in ('original_text', 'lyric_original', 'revised_text'):
            out.update(toks(row.get(key) or ''))
    return out


def says(text, sung):
    """The line repeats sung words: a 3+ letter word in common, or (a line of short words) every word sung."""
    words = toks(text)
    long = {w for w in words if len(w) >= 3}
    return bool(long & sung) if long else (bool(words) and set(words) <= sung)   # a lone sung "a" is a caption too


def product_print(text, sung):
    """Bottle or carton print ("lymphatic drainage", OCR fragments of it) unless the song sings those words here."""
    banned = {t for w in cc.PRODUCT_WORDS for t in toks(w)} - sung
    for t in toks(text):
        if t in banned:
            return True
        if len(t) >= 4 and any(len(b) >= 5 and (b.startswith(t[:4]) or difflib.SequenceMatcher(None, t, b).ratio() >= .75)
                               for b in banned if t not in sung):
            return True
    return False


def watermark_word(text):
    letters = re.sub(r'[^A-Za-z]', '', text)
    return letters.isupper() and len(re.findall(r'[A-Za-z]{2,}', text)) == 1 and len(letters) >= 6


def caption_box(d, W, H):
    """cc.is_caption, except that a short word ("it", "go") may be narrower than 1.2x its height."""
    x, y, w, h = d['bbox']
    if len(re.sub(r'[^A-Za-z0-9]', '', d['text'])) <= 3 and w >= .5 * h:
        return cc.is_caption([x, y, max(w, int(h * 1.2) + 1), h], W, H)
    return cc.is_caption(d['bbox'], W, H)


def caption_lines(scan, sung):
    """{frame: [bbox]} of the caption lines of one span; frames OCR missed inside a line keep the nearest boxes."""
    W, H = scan['width'], scan['height']
    cy = lambda b: (b[1] + b[3] / 2) / H
    cand = [d for d in scan['detections'] if d.get('confidence', 1) >= .5 and caption_box(d, W, H)
            and not watermark_word(d['text']) and says(d['text'], sung) and not product_print(d['text'], sung)]
    if not cand:
        return {}, None
    band = sorted(cy(d['bbox']) for d in cand)[len(cand) // 2]
    per = {}
    for d in cand:
        if abs(cy(d['bbox']) - band) <= BAND:
            per.setdefault(d['frame'], []).append(d['bbox'])
    frames = sorted(per)
    for a, b in zip(frames, frames[1:]):          # bridge OCR misses of up to 3 frames inside a line
        if 1 < b - a <= 4:
            for f in range(a + 1, b):
                per[f] = per[a if f - a <= b - f else b]
    return per, band


def highlight_samples(clip, lines):
    """Saturated colours inside this span's caption boxes (the sung-word box). One span can be dominated by skin or a
    lamp (2799042573824154 S002-2 measured brown and its green boxes were copied hollow), so the film's highlight is
    the median over every span's samples."""
    import cv2
    from caption_fix import box_colour
    cap = cv2.VideoCapture(str(clip)); seen, f = [], 0
    want = set(sorted(lines)[::max(1, len(lines) // 12)])
    while want:
        ok, frame = cap.read()
        if not ok: break
        if f in want:
            rgb = frame[:, :, ::-1]
            for x, y, w, h in lines[f]:
                c = box_colour(rgb, (int(x), int(y), int(w), int(h)))
                if c is not None: seen.append(c)
            want.discard(f)
        f += 1
    cap.release()
    return seen
