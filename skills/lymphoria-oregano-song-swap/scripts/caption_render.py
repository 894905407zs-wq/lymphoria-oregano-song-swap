#!/usr/bin/env python3
"""Captions on the generated shots, drawn new on the source's caption timeline.

Supports BOTH major ad-subtitle styles automatically from the source video pixels:
  1. Black-outlined centered captions (e.g. Resilia / CapCut / TikTok style):
     auto-matches the closest system font & weight (e.g. Helvetica Neue Medium / Arial),
     exact font size from source cap-height & string width, crisp black outer outline
     (stroke_width) + subtle drop shadow, and locks the film-wide exact baseline & center
     so transitions between kept shots and generated shots are visually seamless.
     Also verifies black-outline rings around white strokes so real captions over bright
     pouches/tables/coins are NEVER dropped, and rescues lines missed by Whisper ASR.
  2. Karaoke highlight-box captions (e.g. LymphLoop / colored rounded pill behind sung word):
     preserves original highlight color, box height, padding, and word-by-word build-up.
"""
from __future__ import annotations

import difflib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import caption_clean as cc
import caption_fix as cf
from caption_copy import caption_lines, highlight_samples, sung_words
from runtime_state import atomic_json, file_sha256

SCHEMA = 'caption-render-v1'
MIN_EVENT = 2          # frames: a shorter OCR blip is merged into its neighbour
FLICKER = 10           # frames: a different reading this short between two identical ones is OCR flicker

# Candidate sans-serif fonts for auto-matching outlined subtitles (tested against source white+outline pixels)
OUTLINE_FONT_CANDIDATES = [
    ('/System/Library/Fonts/Helvetica.ttc', 1),              # Helvetica Bold (exact match for 3D Pixar / CapCut bold)
    ('/System/Library/Fonts/HelveticaNeue.ttc', 10),         # Helvetica Neue Medium (matches Resilia thin/medium style)
    ('/System/Library/Fonts/HelveticaNeue.ttc', 1),          # Helvetica Neue Bold
    ('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 0),
    ('/System/Library/Fonts/HelveticaNeue.ttc', 0),          # Helvetica Neue Regular
    ('/System/Library/Fonts/Supplemental/Arial.ttf', 0),     # Arial Regular
    ('/System/Library/Fonts/Helvetica.ttc', 0),
    ('C:/Windows/Fonts/arialbd.ttf', 0),
    ('C:/Windows/Fonts/arial.ttf', 0),
    ('C:/Windows/Fonts/segoeui.ttf', 0),
    (str(Path(__file__).resolve().parents[1] / 'assets/fonts/LiberationSans-Bold.ttf'), 0),
]

COMMON_SHORT_WORDS = {
    'a', 'i', 'in', 'on', 'of', 'to', 'no', 'so', 'go', 'do', 'my', 'me', 'we', 'he', 'up', 'at', 'by', 'or', 'if', 'it', 'is', 'as', 'be',
    'the', 'and', 'for', 'but', 'not', 'you', 'all', 'can', 'had', 'her', 'was', 'one', 'our', 'out', 'day', 'get', 'has', 'him', 'his',
    'how', 'man', 'new', 'now', 'old', 'see', 'two', 'way', 'who', 'boy', 'did', 'its', 'let', 'put', 'say', 'she', 'too', 'use', 'off',
    'stop', 'week', 'same', 'good', 'back', 'long', 'take', 'took', 'held', 'came', 'went', 'said', 'made', 'more', 'most', 'only', 'over',
    'such', 'than', 'that', 'them', 'then', 'this', 'time', 'very', 'when', 'will', 'with', 'your', 'from', 'have', 'been', 'into', 'just',
    'like', 'look', 'make', 'much', 'must', 'name', 'need', 'next', 'open', 'part', 'real', 'rest', 'room', 'side', 'some', 'tell', 'they',
    'want', 'well', 'were', 'what', 'work', 'year', 'gold', 'wine', 'body', 'life', 'home', 'love', 'face', 'hand', 'head', 'mind', 'felt',
    'fixes', 'years', 'first', 'still', 'stock', 'night', 'porch', 'pouch', 'house', 'woman', 'women', 'crime', 'scene', 'after', 'about',
    'every', 'never', 'other', 'right', 'there', 'their', 'these', 'thing', 'think', 'three', 'under', 'where', 'which', 'while', 'world',
    'would', 'could', 'going', 'being', 'doing', 'taken', 'given', 'found', 'heard', 'built', 'clean', 'clear', 'quiet', 'sleep', 'slept',
}


def load_font(style, size=None):
    sz = max(6, int(round(size if size is not None else style.get('font_size', 24))))
    fp = style.get('font_path')
    idx = int(style.get('font_index', 0))
    if fp and Path(fp).is_file():
        return ImageFont.truetype(fp, sz, index=idx)
    return cf.font(sz)


def lyric_words(lyrics_map, t0, t1, pad=1.5):
    """Sung words around [t0, t1] with their lyric spelling: original line words and the revised ones."""
    out = []
    for row in lyrics_map.get('lines', []):
        if row['end'] < t0 - pad or row['start'] > t1 + pad:
            continue
        for key in ('lyric_original', 'original_text', 'revised_text'):
            out += cf.tokens(row.get(key) or '')
    return list(dict.fromkeys(out))


def _preserve_punct_case(raw_tok, target_word):
    """Keep leading/trailing punctuation (quotes, ¿¡, commas, periods, ?, !) around a corrected word."""
    m = re.match(r'^([^A-Za-z0-9áéíóúñüÁÉÍÓÚÑÜ%]*)(.*?)([^A-Za-z0-9áéíóúñüÁÉÍÓÚÑÜ%]*)$', raw_tok)
    if not m:
        return target_word
    lead, core, trail = m.groups()
    if not core:
        return raw_tok
    if core.isupper() and len(core) > 1:
        fixed = target_word.upper()
    elif core[:1].isupper() and core[1:].islower():
        fixed = target_word[:1].upper() + target_word[1:]
    elif core[:1].lower() == target_word[:1].lower():
        fixed = cf.match_case(core, target_word)
    else:
        fixed = target_word
    return f'{lead}{fixed}{trail}'


def _looks_like_clean_word(core):
    """General English/Spanish word filter for ASR-missed outlined captions (rejects OCR pouch gibberish)."""
    if not core or len(core) > 20:
        return False
    if re.fullmatch(r'\d+(?:%|-[A-Za-zÁÉÍÓÚÑÜáéíóúñü]+)?', core):
        return True
    if not re.fullmatch(r"[A-Za-zÁÉÍÓÚÑÜáéíóúñü][a-z'áéíóúñü]+|[A-ZÁÉÍÓÚÑÜ]{2,}", core):
        return False
    low = core.lower()
    # Must contain at least one vowel (y counts) unless short acronym
    if len(low) >= 3 and not re.search(r'[aeiouyáéíóúü]', low):
        return False
    # Reject unlikely 4+ identical/consonant-cluster OCR artifacts
    if re.search(r'([a-z])\1\1', low):
        return False
    return True


def clean_line(text, words, outlined=False):
    """OCR line -> clean caption text preserving quotes, hyphens (30-day), % (70%), and punctuation.

    When `outlined=True`, the line has already been verified geometrically & pixel-wise as a true
    black-outlined subtitle in the locked subtitle band, so valid English/numeric tokens missed by
    Whisper ASR (like 'stop', '30-day', '70%', 'Week', 'one.', 'supplement') are preserved instead
    of deleted, while OCR packaging artifacts ('oregano@s', 'aftervas', 'guta') are stripped/repaired.
    """
    lower = {w.lower(): w for w in words}
    # Common OCR letter-gluing fixes inside outlined captions
    raw_text = re.sub(r'\s*[•·]\s*$', '', text.strip())
    out = []
    toks = raw_text.split()
    for idx, tok in enumerate(toks):
        if tok in ('|', 'l', '1') and 'i' in lower and len(toks) >= 2:
            out.append('I')
            continue
        m = re.match(r'^([^A-Za-z0-9áéíóúñüÁÉÍÓÚÑÜ%]*)(.*?)([^A-Za-z0-9áéíóúñüÁÉÍÓÚÑÜ%]*)$', tok)
        lead, core, trail = m.groups() if m else ('', tok, '')
        lead = re.sub(r'^[-–—•·]+', '', lead)
        trail = re.sub(r'([,.!?])\1+$', r'\1', trail)
        if core.endswith("'s") and trail == "'":
            trail = ''
        if not core:
            continue
        # Strip trailing OCR pouch-print bleed attached to a valid sung word (e.g. 'oregano@s', 'oreganoas', 'aftervas', 'guta')
        key = core.lower()
        # Preserve hyphenated compounds (30-day) and percentages (70%) verbatim when outlined
        if outlined and (re.fullmatch(r'\d+%', core) or re.fullmatch(r'\d+-[A-Za-z]+', core)):
            out.append(f'{lead}{core}{trail}')
            continue
        if key in lower:
            # Avoid mid-sentence OCR capital 'It' when lyric is lowercase 'it' (keep 'I' and sentence starts)
            if idx > 0 and core == 'It' and lower[key] == 'it':
                out.append(f'{lead}it{trail}')
            else:
                out.append(f'{lead}{core}{trail}')
            continue
        # Check if core is two glued real words (e.g. 'crimelscene', 'astranger')
        glued = None
        if len(key) >= 6:
            for split_i in range(1, len(key) - 2):
                a_part, b_part = key[:split_i], key[split_i:]
                if a_part in ('a', 'in', 'to', 'of', 'on', 'my', 'no') and b_part in lower:
                    glued = (a_part, lower[b_part]); break
                if split_i >= 3 and a_part in lower and b_part in lower:
                    glued = (lower[a_part], lower[b_part]); break
            if not glued and 'l' in key[2:-2]:
                parts = key.split('l', 1)
                if len(parts[0]) >= 3 and len(parts[1]) >= 3 and (parts[0] in lower or parts[1] in lower):
                    glued = (lower.get(parts[0], parts[0]), lower.get(parts[1], parts[1]))
        if glued:
            out.append(f'{lead}{glued[0]}')
            out.append(f'{glued[1]}{trail}')
            continue
        # Check if OCR glued background noise onto the end of a sung word ('oregano@s', 'aftervas', 'gutss', 'guta')
        prefix_hit = next(
            (w for w in sorted(lower, key=len, reverse=True)
             if len(w) >= 3 and key.startswith(w) and len(key) - len(w) <= 5
             and (not key[len(w):].isalpha() or key[len(w):] in ('s', 'ss', 'as', 'a', 'vas', 'ivos', 'ivas', 'es'))),
            None,
        )
        if prefix_hit and key != prefix_hit + 's':
            out.append(_preserve_punct_case(f'{lead}{core[:len(prefix_hit)]}{trail}', lower[prefix_hit]))
            continue
        # Fuzzy match against sung lyric words (fixes 'faot'->'fact', 'buflding'->'building', 'arter'->'after', 'trom'->'from', 'DEdittle'->'little')
        best = max(lower, key=lambda w: difflib.SequenceMatcher(None, key, w).ratio(), default=None)
        ratio = difflib.SequenceMatcher(None, key, best).ratio() if best else 0.0
        if best and ratio >= 0.70 and abs(len(key) - len(best)) <= 2:
            # Don't corrupt valid distinct short English words (like 'stop', 'one', 'no', 'fixes') into a different lyric word
            if outlined and ratio < 0.85 and key in COMMON_SHORT_WORDS:
                out.append(f'{lead}{core}{trail}')
            else:
                out.append(_preserve_punct_case(f'{lead}{core}{trail}', lower[best]))
            continue
        # Glued fading prefix ('DEdittle', 'alittle')
        suffix_hit = next((w for w in sorted(lower, key=len, reverse=True) if len(w) >= 4 and key.endswith(w)), None)
        if suffix_hit:
            out.append(lower[suffix_hit] + trail)
            continue
        # For verified black-outlined captions inside the locked band, keep clean English/Spanish words missed by ASR
        # (e.g. 'stop', 'Week one.', 'Same softgels', 'guarantee', quiet verses where Whisper returned no words)
        if outlined:
            if key == 'cupplement':
                out.append(f'{lead}supplement{trail}'); continue
            if key == 'crimelscene':
                out.extend([f'{lead}crime', f'scene{trail}']); continue
            if key in COMMON_SHORT_WORDS or _looks_like_clean_word(core):
                out.append(f'{lead}{core}{trail}')
    return ' '.join(out)


def strokes(white):
    """White pixels that are letter strokes: solid white areas wider than a stroke taken out."""
    import cv2
    m = white.astype(np.uint8)
    solid = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    return white & ~cv2.dilate(solid, np.ones((3, 3), np.uint8)).astype(bool)


def measure_outline(crop, white):
    """Detect whether white letter strokes are surrounded by a crisp dark outline (stroke_width ~2px)."""
    import cv2
    if white.sum() < 12:
        return False, 0.0
    m = white.astype(np.uint8)
    outer = cv2.dilate(m, np.ones((5, 5), np.uint8)).astype(bool)
    inner = cv2.dilate(m, np.ones((3, 3), np.uint8)).astype(bool)
    ring = outer & ~white
    if ring.sum() < 12:
        return False, 0.0
    luma = crop.max(axis=2)
    dark_ratio = float((luma[ring] <= 75).mean())
    tight_ring = inner & ~white
    tight_dark = float((luma[tight_ring] <= 90).mean()) if tight_ring.any() else dark_ratio
    return (dark_ratio >= 0.38 or tight_dark >= 0.48), max(dark_ratio, tight_dark)


def line_state(frame, box, highlight, text, film_outlined=False):
    """Measure pixel state of one OCR caption piece in the source frame, or None when not caption lettering."""
    H, W = frame.shape[:2]
    x, y, w, h = [int(round(v)) for v in box]
    X0, Y0, X1, Y1 = max(0, x - 8), max(0, y - 10), min(W, x + w + 8), min(H, y + h + 10)
    crop = frame[Y0:Y1, X0:X1].astype(np.int16)
    if crop.size == 0:
        return None
    spread = crop.max(axis=2) - crop.min(axis=2)
    # Use 185 threshold (captures full anti-aliased letter height without 30% stroke-edge shrinkage)
    white_full = (crop.min(axis=2) >= 185) & (spread <= 36)
    white_strict = (crop.min(axis=2) >= 210) & (spread <= 32)
    white_full[:max(0, y - Y0 - 2)] = False; white_full[y - Y0 + h + 2:] = False
    white_strict[:max(0, y - Y0 - 2)] = False; white_strict[y - Y0 + h + 2:] = False
    white = strokes(white_full)
    white_s = strokes(white_strict)
    has_outline, dark_ratio = measure_outline(crop, white)

    page = (crop.min(axis=2) >= 225) & (spread <= 15)
    green = (np.abs(crop - np.array(highlight, np.int16)).max(axis=2) <= 40) if (highlight and not film_outlined and not has_outline) else np.zeros(white.shape, bool)
    runs = cf.word_runs(white_s, green, h, (x - X0, x - X0 + w))
    lit = bool(runs and runs[-1][2]) and not has_outline and not film_outlined

    inner_white = white[y - Y0:y - Y0 + h, x - X0:x - X0 + w].mean() if h and w else 0
    inner_green = green[y - Y0:y - Y0 + h, x - X0:x - X0 + w].mean() if h and w else 0
    ring = np.ones(white.shape, bool); ring[y - Y0:y - Y0 + h, x - X0:x - X0 + w] = False
    bright = page[ring].mean() if ring.any() else 0

    # A black-outlined white caption is valid EVEN OVER a bright white pouch/table/window!
    if has_outline and inner_white >= 0.025:
        printed = False
    else:
        printed = inner_white > .6 or (inner_white < .05 and inner_green < .3) or (not lit and bright > .5)

    only_last, out_box = False, list(box)
    if printed:
        if not lit or len(text.split()) < 2:
            return None
        a, b, _ = runs[-1]
        only_last, out_box = True, [X0 + a, y, b - a, h]

    ys_w, xs_w = np.nonzero(white)
    if len(ys_w):
        w_top = int(Y0 + ys_w.min())
        w_bot = int(Y0 + ys_w.max())
        w_left = int(X0 + xs_w.min())
        w_right = int(X0 + xs_w.max())
        letter = None if only_last else int(w_bot - w_top + 1)
        w_width = int(w_right - w_left + 1)
        w_cx = (w_left + w_right) / 2.0
    else:
        w_top = w_bot = w_width = w_cx = letter = None

    bh = pad = None
    if lit:
        a, b, _ = runs[-1]
        grow = np.flatnonzero(green[:, a:b].mean(axis=1) >= .4)
        bh = int(grow[-1] - grow[0] + 1) if len(grow) else None
        pad = cf.box_pad(white_s, runs[-1])

    return {
        'lit': lit, 'letter': letter, 'box_h': bh, 'pad': pad,
        'only_last': only_last, 'bbox': out_box,
        'outlined': has_outline, 'dark_ratio': dark_ratio,
        'w_top': w_top, 'w_bot': w_bot, 'w_width': w_width, 'w_cx': w_cx,
    }


def frames_of(video):
    import cv2
    cap = cv2.VideoCapture(str(video))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f[:, :, ::-1]
    cap.release()


def segment_source(sid, a, b, fps, source, run_dir, lyrics_map, work):
    """(source clip, OCR scan, caption lines) of one generated span."""
    clip = scan = None
    try:
        data = json.loads((Path(run_dir) / 'evidence' / f'{sid}.reference.json').read_text())
        clip = Path(data['target_clip'])
        if clip.is_file():
            scan = cc._scan(clip, Path(run_dir) / 'evidence' / f'{sid}.reference.work')
    except (OSError, KeyError, ValueError):
        clip = None
    if scan is None or abs(scan.get('frame_count', 0) - (b - a)) > 1:
        Path(work).mkdir(parents=True, exist_ok=True)
        clip = Path(work) / f'{sid}.src.mp4'
        subprocess.run([cc.FFMPEG, '-v', 'error', '-y', '-ss', f'{a / fps:.6f}', '-i', str(source), '-frames:v', str(b - a),
                        '-an', '-c:v', 'libx264', '-crf', '8', '-pix_fmt', 'yuv420p', str(clip)], check=True)
        scan = cc._scan(clip, Path(work) / sid)
    lines, band = caption_lines(scan, sung_words(lyrics_map, a / fps, b / fps))
    return clip, scan, lines, band


def locked_band_detections(scan, film_band_y, W, H, max_dy=18, max_dx_frac=0.12):
    """Extract all caption-band OCR detections within the film-wide locked subtitle band (even when Whisper ASR missed a verse)."""
    per = {}
    for d in scan.get('detections', []):
        if d.get('confidence', 1.0) < 0.75:
            continue
        x, y, w, h = d['bbox']
        cy = y + h / 2.0
        cx = x + w / 2.0
        if abs(cy - film_band_y) > max_dy:
            continue
        if abs(cx - W / 2.0) > max_dx_frac * W:
            continue
        if h < 14 or h > max(48, int(H * 0.055)):
            continue
        # Reject single-token ALL-CAPS packaging noise like OREGANO / RESILIA alone (allow multi-word lines like "It's called RESILIA")
        txt = d.get('text', '').strip()
        if not txt:
            continue
        if len(txt.split()) == 1 and txt.isupper() and len(re.sub(r'[^A-Za-z]', '', txt)) >= 5:
            continue
        if re.fullmatch(r'\d+', txt):
            continue
        per.setdefault(d['frame'], []).append(d)
    # Bridge 1-3 frame OCR gaps inside the same caption
    frames = sorted(per)
    for f0, f1 in zip(frames, frames[1:]):
        if 1 < f1 - f0 <= 4:
            for fm in range(f0 + 1, f1):
                per[fm] = per[f0 if fm - f0 <= f1 - fm else f1]
    return per


def rows_of(dets):
    rows = []
    for d in sorted(dets, key=lambda d: d['bbox'][0]):
        x, y, w, h = d['bbox']
        for r in rows:
            rx, ry, rw, rh = r['bbox']
            if min(y + h, ry + rh) - max(y, ry) >= .5 * min(h, rh):
                nx, ny = min(x, rx), min(y, ry)
                r['bbox'] = [nx, ny, max(x + w, rx + rw) - nx, max(y + h, ry + rh) - ny]
                r['text'] += ' ' + d['text']; r['lit'] = d.get('lit', False)
                break
        else:
            rows.append({'text': d['text'], 'bbox': list(d['bbox']), 'lit': d.get('lit', False)})
    return rows


def segment_timeline(a, b, fps, clip, scan, lines, lyrics_map, highlight, film_outlined=False, film_band_y=None):
    """[{frame (master), lines: [{text, cx, cy, lit}]}] for one generated span, plus style samples."""
    words = lyric_words(lyrics_map, a / fps, b / fps)
    W, H = scan['width'], scan['height']
    if film_outlined and film_band_y is not None:
        by_frame = locked_band_detections(scan, film_band_y, W, H)
    else:
        by_frame = {}
        for d in scan['detections']:
            if d['frame'] in lines and list(d['bbox']) in [list(bb) for bb in lines[d['frame']]]:
                by_frame.setdefault(d['frame'], []).append(d)
    samples, timeline = [], []
    for k, frame in enumerate(frames_of(clip)):
        if k >= b - a:
            break
        kept = []
        for d in by_frame.get(k, []):
            text = clean_line(d['text'], words, outlined=film_outlined)
            if not text:
                continue
            st = line_state(frame, d['bbox'], highlight, text, film_outlined=film_outlined)
            if st is None:
                continue
            # For outlined films, require actual dark outline around white letters (blocks stray pouch print!)
            if film_outlined and not st['outlined']:
                continue
            if st['only_last']:
                text = text.split()[-1]
            kept.append({'text': text, 'bbox': st['bbox'], 'lit': st['lit']})
            if st['letter']:
                samples.append({
                    'text': text, 'letter': st['letter'], 'box_h': st['box_h'], 'pad': st['pad'],
                    'outlined': st['outlined'], 'w_top': st['w_top'], 'w_bot': st['w_bot'],
                    'w_width': st['w_width'], 'w_cx': st['w_cx'],
                })
        rows = []
        for r in rows_of(kept):
            x, y, w, h = r['bbox']
            rows.append({'text': r['text'], 'cx': x + w / 2, 'cy': y + h / 2, 'lit': r['lit']})
        timeline.append({'frame': a + k, 'lines': sorted(rows, key=lambda r: r['cy'])})
    return timeline, samples


def _join(evs):
    out = []
    for e in evs:
        if out and out[-1]['key'] == e['key'] and out[-1]['end'] == e['start']:
            out[-1]['end'] = e['end']; out[-1]['rows'] += e['rows']
        else:
            out.append(e)
    return out


def build_up(evs, window=60):
    for i, e in enumerate(evs):
        if i == 0 or len(e['key']) != 1 or len(evs[i - 1]['key']) != 1 or evs[i - 1]['end'] != e['start']:
            continue
        prev, (cur, lit) = evs[i - 1]['key'][0][0], e['key'][0]
        joined = prev + ' ' + cur
        later = [x['key'][0][0] for x in evs[i + 1:] if len(x['key']) == 1 and x['start'] - e['end'] <= window]
        if any(l.lower().startswith(joined.lower()) for l in later):
            e['key'] = ((joined, lit),)
            e['rows'] = [[{**r[0], 'text': joined}] for r in e['rows']]


def events(timeline, outlined=False):
    """Consecutive frames showing the same lines -> one event; merges brief OCR flickers."""
    out = []
    for t in timeline:
        key = tuple((r['text'], r['lit']) for r in t['lines'])
        if out and out[-1]['key'] == key and t['frame'] == out[-1]['end']:
            out[-1]['end'] += 1; out[-1]['rows'].append(t['lines'])
        else:
            out.append({'key': key, 'start': t['frame'], 'end': t['frame'] + 1, 'rows': [t['lines']]})
    # 1. Bridge brief empty OCR gaps inside a continuous caption (up to 10 frames)
    for i in range(1, len(out) - 1):
        p, e, n = out[i - 1], out[i], out[i + 1]
        if not e['key'] and p['key'] and n['key'] and e['end'] - e['start'] <= FLICKER:
            if (not outlined) or p['key'] == n['key'] or e['end'] - e['start'] <= 4:
                e['key'], e['rows'] = p['key'], p['rows']
    out = _join(out)
    # 2. Merge short OCR flicker between identical captions OR near-identical case/1-word flickers
    changed = True
    while changed:
        changed = False
        for i in range(1, len(out) - 1):
            p, e, n = out[i - 1], out[i], out[i + 1]
            if p['key'] and p['key'] == n['key'] and e['end'] - e['start'] <= FLICKER and p['end'] == e['start'] and e['end'] == n['start']:
                p['end'] = n['end']; p['rows'] += e['rows'] + n['rows']; del out[i:i + 2]; changed = True; break
    # 3. For outlined single-line captions, merge adjacent case/missing-word/short-typo variants
    if outlined:
        collapsed = []
        for e in out:
            if (collapsed and e['key'] and collapsed[-1]['key'] and collapsed[-1]['end'] == e['start']
                    and len(e['key']) == 1 and len(collapsed[-1]['key']) == 1):
                t1 = collapsed[-1]['key'][0][0]
                t2 = e['key'][0][0]
                n1 = re.sub(r'[^a-z0-9]', '', t1.lower())
                n2 = re.sub(r'[^a-z0-9]', '', t2.lower())
                d1 = collapsed[-1]['end'] - collapsed[-1]['start']
                d2 = e['end'] - e['start']
                sim = difflib.SequenceMatcher(None, n1, n2).ratio() if (n1 and n2) else 0.0
                is_sub = bool(n1 and n2) and (n1 in n2 or n2 in n1)
                if n1 == n2 or sim >= 0.85 or (min(d1, d2) <= 4 and (sim >= 0.65 or is_sub)):
                    winner = t1 if (d1, len(t1)) >= (d2, len(t2)) else t2
                    collapsed[-1]['key'] = ((winner, False),)
                    collapsed[-1]['end'] = e['end']
                    collapsed[-1]['rows'] += e['rows']
                    continue
            collapsed.append(e)
        out = collapsed

    merged = []
    for e in out:
        if merged and merged[-1]['key'] == e['key'] and merged[-1]['end'] == e['start']:
            merged[-1]['end'] = e['end']; merged[-1]['rows'] += e['rows']; continue
        if merged and e['end'] - e['start'] < MIN_EVENT and merged[-1]['end'] == e['start'] and merged[-1]['key']:
            merged[-1]['end'] = e['end']; continue
        merged.append(e)
    if not outlined:
        build_up(merged)
    for e in merged:
        e['lines'] = [{'text': text, 'lit': lit,
                       'cx': float(np.median([rs[i]['cx'] for rs in e['rows'] if len(rs) > i])),
                       'cy': float(np.median([rs[i]['cy'] for rs in e['rows'] if len(rs) > i]))}
                      for i, (text, lit) in enumerate(e['key'])]
    return [e for e in merged if e['key']]


def style_from(samples, highlight, W=720, H=1280, force_outlined=False):
    """Auto-match exact font family, size, stroke width, shadow, and locked baseline from source pixels."""
    outlined_hits = sum(1 for s in samples if s.get('outlined'))
    outlined = force_outlined or (len(samples) > 0 and outlined_hits >= max(1, len(samples) * 0.45))

    if outlined:
        # Filter clean multi-word samples with reliable width & height
        clean = [s for s in samples if s.get('outlined') and s.get('w_width') and len(s['text']) >= 8]
        if not clean:
            clean = [s for s in samples if s.get('w_width')]
        # Deduplicate by text using median dimensions so one long caption doesn't dominate
        by_txt = {}
        for s in clean:
            by_txt.setdefault(s['text'], []).append(s)
        agg = []
        for txt, grp in by_txt.items():
            agg.append({
                'text': txt,
                'w_width': float(np.median([g['w_width'] for g in grp])),
                'letter': float(np.median([g['letter'] for g in grp])),
                'w_top': float(np.median([g['w_top'] for g in grp])),
                'w_bot': float(np.median([g['w_bot'] for g in grp])),
                'w_cx': float(np.median([g['w_cx'] for g in grp])),
            })

        avail = [(fp, idx) for fp, idx in OUTLINE_FONT_CANDIDATES if Path(fp).is_file()]
        best_fit = None
        dummy = ImageDraw.Draw(Image.new('L', (10, 10)))
        # Match actual width/height across ALL available bold & medium sans candidates (tiny rank tie-breaker only)
        for rank, (fp, idx) in enumerate(avail):
            for sz in range(18, 44):
                try:
                    f = ImageFont.truetype(fp, sz, index=idx)
                except Exception:
                    break
                w_errs, h_errs = [], []
                for g in agg[:25]:
                    l, t, r, b = dummy.textbbox((0, 0), g['text'], font=f, anchor='ls')
                    w_errs.append(abs((r - l) - g['w_width']) / max(40.0, g['w_width']))
                    h_errs.append(abs((b - t) - g['letter']) / max(12.0, g['letter']))
                if not w_errs:
                    continue
                score = float(np.median(w_errs)) + 1.2 * float(np.median(h_errs)) + rank * 0.001
                if best_fit is None or score < best_fit[0]:
                    best_fit = (score, fp, idx, sz)

        if best_fit:
            _, fp, idx, sz = best_fit
        else:
            fp, idx, sz = (avail[0][0], avail[0][1], 24) if avail else (None, 0, 24)

        f = ImageFont.truetype(fp, sz, index=idx) if fp else cf.font(sz)
        # Compute exact film-wide baseline y from white_top - bbox_top across all clean lines
        # Note: anti-aliased top of white stroke sits ~1px higher than crisp threshold>=185 white_top, so subtract 1.0px
        base_ys, cxs = [], []
        for g in agg:
            l, t, r, b = dummy.textbbox((0, 0), g['text'], font=f, anchor='ls')
            base_ys.append(g['w_top'] - t - 1.0)
            cxs.append(g['w_cx'])
        fixed_base_y = round(float(np.median(base_ys)), 1) if base_ys else round(H * 0.608, 1)
        med_cx = float(np.median(cxs)) if cxs else W / 2.0
        fixed_cx = round(W / 2.0, 1) if abs(med_cx - W / 2.0) <= 22.0 else round(med_cx, 1)
        sw = max(2, int(round(sz * 0.11))) if sz >= 30 else max(1, int(round(sz * 0.083)))   # 2px at 24px, 4px at 35px

        return {
            'outlined': True,
            'font_path': fp,
            'font_index': idx,
            'font_size': float(sz),
            'stroke_width': sw,
            'shadow_alpha': 90,
            'fixed_cx': fixed_cx,
            'fixed_base_y': fixed_base_y,
            'box_height': round(sz * 1.25, 1),
            'box_pad': round(sz * 0.25, 1),
            'highlight': None,
        }

    # Classic karaoke-box style
    ref = cf.font(100)
    sizes, boxes, pads = [], [], []
    for s in samples:
        l, t, r, b = ref.getbbox(s['text'], anchor='ls')
        if b - t > 0:
            sizes.append(100 * s['letter'] / (b - t))
        if s.get('box_h'):
            boxes.append(s['box_h'])
        if s.get('pad'):
            pads.append(s['pad'])
    size = float(np.median(sizes)) if sizes else 30.0
    return {
        'outlined': False,
        'font_size': round(size, 1),
        'box_height': round(float(np.median(boxes)), 1) if boxes else round(size * 1.25, 1),
        'box_pad': round(float(np.median(pads)), 1) if pads else round(size * .25, 1),
        'highlight': highlight,
    }


def line_mappings(lyrics_map):
    global_map = cf.word_map(lyrics_map)
    rows = []
    for row in lyrics_map.get('lines', []):
        if row.get('changed') and not row.get('deleted'):
            local = cf.word_map({'lines': [row]})
            merged = dict(global_map)
            merged.update(local)
            rows.append((row['start'], row['end'], merged))
    return rows


def mapping_at(mappings, t, pad=1.5):
    hits = [m for a, b, m in mappings if a - pad <= t <= b + pad]
    return hits[0] if hits else {}


def _norm(tok):
    return re.sub(r"[^a-z0-9áéíóúñü']", '', tok.lower())


def karaoke_remap(text, mapping):
    if not mapping:
        return text
    toks = text.split()
    for _ in range(4):
        low = [_norm(t) for t in toks]
        best = None
        for k, v in mapping.items():
            kt, vt = k.split(), v.split()
            for i in range(len(kt)):
                for p in range(len(low)):
                    n = 0
                    while i + n < len(kt) and p + n < len(low) and kt[i + n] == low[p + n]:
                        n += 1
                    if n and any(len(w) >= 3 and w not in cf.STOP for w in kt[i:i + n]) and (best is None or n > best[0]):
                        best = (n, p, i, kt, vt)
        if not best:
            break
        n, p, i, kt, vt = best
        a = round(i * len(vt) / len(kt)); b = max(a + 1, round((i + n) * len(vt) / len(kt)))
        new = vt[a:b] or vt[-1:]
        old = toks[p:p + n]
        lead = re.match(r'^([^A-Za-z0-9áéíóúñüÁÉÍÓÚÑÜ]*)', old[0]).group(1)
        tail = old[-1][len(old[-1].rstrip(',.!?"\'')):]
        if all(o.isupper() and len(_norm(o)) > 1 for o in old):
            new = [w.upper() for w in new]
        elif all(o[:1].isupper() for o in old if _norm(o)):
            new = ['NutriSecret' if w.lower() == 'nutrisecret' else w[:1].upper() + w[1:] for w in new]
        elif old[0][:1].isupper():
            new = [('NutriSecret' if new[0].lower() == 'nutrisecret' else new[0][:1].upper() + new[0][1:])] + [
                'NutriSecret' if w.lower() == 'nutrisecret' else w.lower() for w in new[1:]
            ]
        else:
            new = [w.lower() if w.lower() != 'nutrisecret' else 'NutriSecret' for w in new]
        new[0] = lead + new[0]
        new[-1] += tail
        toks = toks[:p] + new + toks[p + n:]
    return ' '.join(toks)


def draw_lines(img, lines, style, mapping):
    """Render captions matching source font, size, outline/shadow, and locked baseline."""
    f = load_font(style)
    if style.get('outlined'):
        sw = int(style.get('stroke_width', 2))
        sh_alpha = int(style.get('shadow_alpha', 90))
        fixed_cx = style.get('fixed_cx', img.size[0] / 2.0)
        fixed_base = style.get('fixed_base_y')
        cap = f.getbbox('H', anchor='ls')
        half = (cap[3] - cap[1]) / 2.0
        line_gap = style['font_size'] * 1.25
        rendered = []
        for idx, ln in enumerate(lines):
            txt = karaoke_remap(ln['text'], mapping).strip()
            if not txt:
                continue
            tw = f.getlength(txt)
            cx = fixed_cx if len(lines) == 1 else ln['cx']
            x = cx - tw / 2.0
            if fixed_base is not None and len(lines) == 1:
                base = fixed_base
            elif fixed_base is not None:
                base = fixed_base + (idx - (len(lines) - 1) / 2.0) * line_gap
            else:
                base = ln['cy'] + half
            rendered.append((txt, x, base))
        if not rendered:
            return img
        if sh_alpha > 0:
            shadow = Image.new('L', img.size, 0)
            sd = ImageDraw.Draw(shadow)
            for txt, x, base in rendered:
                sd.text((x, base + 1), txt, font=f, fill=sh_alpha, anchor='ls', stroke_width=sw, stroke_fill=sh_alpha)
            img.paste(Image.new('RGB', img.size, (0, 0, 0)), (0, 0), shadow.filter(ImageFilter.GaussianBlur(1.2)))
        draw = ImageDraw.Draw(img)
        for txt, x, base in rendered:
            draw.text((x, base), txt, font=f, fill=(255, 255, 255), anchor='ls', stroke_width=sw, stroke_fill=(0, 0, 0))
        return img

    # Classic karaoke-box rendering
    cap = f.getbbox('H', anchor='ls')
    half = (cap[3] - cap[1]) / 2
    shadow = Image.new('L', img.size, 0); sd = ImageDraw.Draw(shadow)
    plan = []
    for ln in lines:
        words = karaoke_remap(ln['text'], mapping).split()
        if not words:
            continue
        space = f.getlength(' ')
        widths = [f.getlength(w) for w in words]
        total = sum(widths) + space * (len(words) - 1)
        x = ln['cx'] - total / 2
        base = ln['cy'] + half
        xs = []
        for w in widths:
            xs.append(x); x += w + space
        plan.append((words, widths, xs, base, ln['lit']))
        for i, (wd, x0) in enumerate(zip(words, xs)):
            if not (ln['lit'] and i == len(words) - 1):
                sd.text((x0, base + 1), wd, font=f, fill=170, anchor='ls')
    img.paste(Image.new('RGB', img.size, (0, 0, 0)), (0, 0), shadow.filter(ImageFilter.GaussianBlur(1.5)))
    draw = ImageDraw.Draw(img)
    for words, widths, xs, base, lit in plan:
        if lit and style.get('highlight'):
            bh, pad = style['box_height'], style['box_pad']
            top = base - half - bh / 2
            draw.rounded_rectangle([xs[-1] - pad, top, xs[-1] + widths[-1] + pad, top + bh], radius=max(2, int(bh * .22)),
                                   fill=tuple(int(c) for c in style['highlight']))
        for wd, x0 in zip(words, xs):
            draw.text((x0, base), wd, font=f, fill=(255, 255, 255), anchor='ls')
    return img


def probe_film_caption_mode(found):
    """Detect film-wide whether captions are fixed-band black-outlined or karaoke-box style."""
    outline_votes, band_ys, sizes_wh = [], [], []
    for a, b, sid, clip, scan, lines, band in found:
        W, H = scan['width'], scan['height']
        sizes_wh.append((W, H))
        if not lines:
            continue
        if band is not None:
            band_ys.append(band * H)
        by_f = {}
        for d in scan['detections']:
            if d['frame'] in lines and list(d['bbox']) in [list(bb) for bb in lines[d['frame']]]:
                by_f.setdefault(d['frame'], []).append(d)
        want = set(sorted(by_f)[::max(1, len(by_f) // 6)])
        for k, frame in enumerate(frames_of(clip)):
            if k not in want:
                continue
            for d in by_f[k]:
                x, y, w, h = [int(round(v)) for v in d['bbox']]
                X0, Y0, X1, Y1 = max(0, x - 6), max(0, y - 6), min(W, x + w + 6), min(H, y + h + 6)
                crop = frame[Y0:Y1, X0:X1].astype(np.int16)
                if crop.size == 0:
                    continue
                spread = crop.max(2) - crop.min(2)
                white = strokes((crop.min(2) >= 185) & (spread <= 36))
                has_ol, _ = measure_outline(crop, white)
                outline_votes.append(has_ol)
                if has_ol:
                    band_ys.append(y + h / 2.0)
    film_outlined = len(outline_votes) >= 3 and sum(outline_votes) >= len(outline_votes) * 0.5
    film_band_y = float(np.median(band_ys)) if band_ys else None
    W, H = sizes_wh[0] if sizes_wh else (720, 1280)
    return film_outlined, film_band_y, W, H


def prepare(master, source, edit_plan_path, lyrics_map_path, work, fps):
    """The caption events of every generated span and the film's exact matched caption style."""
    plan = json.loads(Path(edit_plan_path).read_text(encoding='utf-8'))
    lyrics_map = json.loads(Path(lyrics_map_path).read_text(encoding='utf-8'))
    run_dir = Path(edit_plan_path).parent
    spans = sorted((round(float(r['source_start']) * fps), round(float(r['source_end']) * fps), r['id'])
                   for r in plan.get('replacements', []))
    found, colour_samples = [], []
    for a, b, sid in spans:
        clip, scan, lines, band = segment_source(sid, a, b, fps, source, run_dir, lyrics_map, work)
        found.append((a, b, sid, clip, scan, lines, band))
        if lines:
            colour_samples += highlight_samples(clip, lines)

    film_outlined, film_band_y, W, H = probe_film_caption_mode(found)
    hi = None if film_outlined else (tuple(int(v) for v in np.median(colour_samples, axis=0)) if colour_samples else None)

    draw_at, all_samples, rows = {}, [], []
    mappings = line_mappings(lyrics_map)
    for a, b, sid, clip, scan, lines, band in found:
        if not film_outlined and not lines:
            rows.append({'id': sid, 'frames': [a, b], 'events': 0}); continue
        tl, samples = segment_timeline(a, b, fps, clip, scan, lines, lyrics_map, hi,
                                       film_outlined=film_outlined, film_band_y=film_band_y)
        all_samples += samples
        evs = events(tl, outlined=film_outlined)
        for e in evs:
            for fno in range(e['start'], e['end']):
                draw_at[fno] = e['lines']
        rows.append({
            'id': sid, 'frames': [a, b], 'events': len(evs),
            'lines': [
                {
                    't': round(e['start'] / fps, 2),
                    'text': ' / '.join(karaoke_remap(l['text'], mapping_at(mappings, e['start'] / fps)) for l in e['lines']),
                    'lit': [l['lit'] for l in e['lines']],
                }
                for e in evs
            ][:60],
        })
    style = style_from(all_samples, hi, W=W, H=H, force_outlined=film_outlined)
    return {'draw_at': draw_at, 'style': style, 'mappings': mappings, 'segments': rows, 'fps': fps}


def apply(frame, i, prep):
    """frame: HxWx3 RGB uint8 of master frame i; draws the matched caption when i is in a generated span."""
    if i not in prep['draw_at']:
        return frame
    img = draw_lines(Image.fromarray(frame), prep['draw_at'][i], prep['style'], mapping_at(prep['mappings'], i / prep['fps']))
    return np.asarray(img)


def summary(prep):
    return {
        'schema_version': SCHEMA,
        'status': 'drawn' if prep['draw_at'] else 'no_captions_in_generated_spans',
        'frames_with_captions': len(prep['draw_at']),
        'style': prep['style'],
        'segments': prep['segments'],
    }


def render(master, source, edit_plan_path, lyrics_map_path, output, report, fps):
    with tempfile.TemporaryDirectory(prefix='.caption-render-', dir=Path(output).parent) as folder:
        prep = prepare(master, source, edit_plan_path, lyrics_map_path, Path(folder), fps)
    result = summary(prep)
    if not prep['draw_at']:
        atomic_json(report, {**result, 'output': None}); return {**result, 'output': None}
    W, H, rate = cc.probe(master)
    dec = subprocess.Popen([cc.FFMPEG, '-v', 'error', '-i', str(master), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    enc = subprocess.Popen([cc.FFMPEG, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', rate, '-i', '-',
                            '-i', str(master), '-map', '0:v:0', '-map', '1:a:0?', '-c:v', 'libx264', '-preset', 'medium', '-crf', '12',
                            '-pix_fmt', 'yuv420p', '-c:a', 'copy', str(output)], stdin=subprocess.PIPE)
    size, i = W * H * 3, 0
    while True:
        buf = dec.stdout.read(size)
        if len(buf) < size:
            break
        if i in prep['draw_at']:
            buf = apply(np.frombuffer(buf, np.uint8).reshape(H, W, 3), i, prep).tobytes()
        enc.stdin.write(buf); i += 1
    enc.stdin.close(); enc.wait(); dec.wait()
    if enc.returncode or dec.returncode:
        raise SystemExit('caption render encode failed')
    result = {**result, 'output': str(Path(output).resolve()), 'output_sha256': file_sha256(output)}
    atomic_json(report, result)
    return result
