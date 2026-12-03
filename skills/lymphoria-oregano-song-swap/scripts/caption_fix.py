#!/usr/bin/env python3
"""Rewrite only the conflicting caption WORDS (2026-11-21, user picked option B).

The grafted song sings LymphLoop's words, but a kept source shot can still show the old caption ("Prickly" over the
cleavers animation of 2799042573824154 at 3:36:26). Only the replaced word is touched: it is found in the caption
line's own pixels (one column run of white letters or highlight box per word), erased with LaMa (vendored from
lymphloop-swap-claude), and the new word is drawn at the same letter height and baseline -- white bold, on the
highlight box when the old word was the one being sung. The rest of the line keeps its source pixels. Since 2026-11-21 (user: "把生成段的字幕补上") caption_copy.py first copies the source captions
onto the generated shots; with include_generated=True those copied lines are rewritten here the same way.

Word map: from the locked lyrics map, the replaced tokens of each changed line (Stillingia -> Dandelion,
Prickly Ash -> Burdock Root, Lymphoria -> LymphLoop ...). Frames looked at: each changed line's sung time
(+-0.5 s), minus the generated spans of the edit plan unless their captions were copied in.
"""
from __future__ import annotations

import difflib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import caption_clean as cc
import caption_lama
from runtime_state import atomic_json, file_sha256

# bold sans closest to karaoke captions (geometric bold); outlined sans closest to CapCut/TikTok/Resilia captions
FONTS = [
    ('/System/Library/Fonts/Avenir Next.ttc', 0),
    ('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 0),
    ('C:/Windows/Fonts/arialbd.ttf', 0),
    ('C:/Windows/Fonts/segoeuib.ttf', 0),
    (str(Path(__file__).resolve().parents[1] / 'assets/fonts/LiberationSans-Bold.ttf'), 0),
]

OUTLINE_FONTS = [
    ('/System/Library/Fonts/HelveticaNeue.ttc', 10),         # Helvetica Neue Medium
    ('/System/Library/Fonts/HelveticaNeue.ttc', 0),          # Helvetica Neue Regular
    ('/System/Library/Fonts/Supplemental/Arial.ttf', 0),
    ('C:/Windows/Fonts/arial.ttf', 0),
    ('C:/Windows/Fonts/segoeui.ttf', 0),
    (str(Path(__file__).resolve().parents[1] / 'assets/fonts/LiberationSans-Bold.ttf'), 0),
]


def tokens(text):
    return re.findall(r"[A-Za-z0-9áéíóúñüÁÉÍÓÚÑÜ']+", text)


# common words never rewritten on their own (a two-word swap "bottle and" -> "box from" must not turn every "and" into "from")
STOP = {
    'and', 'the', 'for', 'from', 'her', 'his', 'you', 'your', 'with', 'out', 'off', 'one', 'are', 'was', 'but', 'not',
    'root', 'leaf', 'bark',
    'de', 'la', 'el', 'en', 'un', 'una', 'con', 'por', 'para', 'del', 'los', 'las', 'al', 'que', 'tus', 'sus', 'mis',
    'este', 'esta', 'eso', 'esa', 'como', 'más', 'mas', 'pero', 'sin', 'solo', 'sólo', 'son', 'fue', 'era', 'hay',
    'raíz', 'raiz', 'hoja', 'corteza',
}


def word_map(lyrics_map):
    """{old lower word: new word} from the replace operations of every changed, non-deleted line."""
    out = {}
    for row in lyrics_map.get('lines', []):
        if not row.get('changed') or row.get('deleted'):
            continue
        # lyric_original is the real lyric; original_text may be the ASR hearing ("quickly ash", "for her still
        # injure") which mapped "ash" -> "root" and "a" -> "her" on film 2799042573824154
        a, b = tokens(row.get('lyric_original') or row['original_text']), tokens(row['revised_text'])
        for tag, i0, i1, j0, j1 in difflib.SequenceMatcher(None, [t.lower() for t in a], [t.lower() for t in b], autojunk=False).get_opcodes():
            if tag != 'replace':
                continue
            old, new = a[i0:i1], b[j0:j1]
            # single words map alone; anything longer maps only as the whole phrase ("half a dropper" word by word
            # turned every caption "a" into "stick", and "your body" into "pack body")
            out[' '.join(old).lower()] = ' '.join(new)
            if len(old) == len(new) == 2 and all(len(o) >= 3 for o in old):
                out.update({o.lower(): n for o, n in zip(old, new)})   # "Prickly Ash" captions arrive one word at a time
    # a lone short word ("a", "and") is never rewritten: it appears in unrelated captions
    return {k: v for k, v in out.items() if k and v and k != v.lower()
            and (' ' in k or (len(k) >= 3 and k not in STOP))}


def match_case(old, new):
    """Prickly -> Burdock, PRICKLY -> BURDOCK, prickly -> burdock."""
    if old.isupper() and len(old) > 1: return new.upper()
    if old[:1].isupper(): return ' '.join(w[:1].upper() + w[1:] for w in new.split())
    return new.lower() if old.islower() else new


def spans_to_check(windows, fps, frame_count, generated, pad=0.5):
    """windows: the graft report's replace windows (ASR-refined sung times; Gemini's line times drift)."""
    spans = []
    for row in windows:
        pieces = [(max(0, round((row['start_s'] - pad) * fps)), min(frame_count, round((row['end_s'] + pad) * fps)))]
        for g0, g1 in sorted(generated):          # kept source picture only: subtract every generated span
            pieces = [p for a, b in pieces for p in ((a, min(b, g0)), (max(a, g1), b)) if p[1] > p[0]]
        spans.extend(pieces)
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], b)
        else: merged.append([a, b])
    return merged


def font(size, outlined=False):
    table = OUTLINE_FONTS if outlined else FONTS
    path, index = next(((f, i) for f, i in table if Path(f).is_file()), (None, 0))
    return ImageFont.truetype(path, max(6, int(round(size))), index=index) if path else ImageFont.load_default()


def line_highlight(frame, box):
    """Highlight colour of this caption box when the film-wide one is not known: its saturated pixels, padded."""
    x, y, w, h = box
    return box_colour(frame, (max(0, x - 6), max(0, y - 8), w + 12, h + 16))


def box_colour(frame, box):
    """Median colour of the caption box if it is a saturated highlight box, else None (plain white caption)."""
    x, y, w, h = box
    patch = frame[y:y + h, x:x + w].reshape(-1, 3).astype(int)
    if not len(patch): return None
    sat = patch.max(1) - patch.min(1)
    coloured = patch[sat > 60]
    return np.median(coloured, axis=0) if len(coloured) > patch.shape[0] * 0.3 else None


# ---- word-level replacement (2026-11-21): only the replaced word is erased and drawn again; the rest of the line keeps
# the source pixels. Redrawing whole OCR lines drew OCR misreads ("DEdittle box", "BUR LymphLoop"), lost the sung-word
# highlight box, shrank the text and erased the neighbouring caption line ("It's called") on 2799042573824154.

def word_edits(text, mapping):
    """[(start, end, new)] character spans of `text` to replace, longest keys first, never overlapping."""
    spans = []
    for k in sorted(mapping, key=len, reverse=True):
        for m in re.finditer(r'(?i)\b' + re.escape(k) + r'\b', text):
            if all(m.end() <= a or m.start() >= b for a, b, _ in spans):
                spans.append((m.start(), m.end(), match_case(m.group(0), mapping[k])))
    return sorted(spans)


def _runs(cols, gap):
    """Column runs of True, gaps shorter than `gap` bridged."""
    idx = np.flatnonzero(cols)
    if not len(idx): return []
    runs, a, p = [], idx[0], idx[0]
    for c in idx[1:]:
        if c - p > gap: runs.append((a, p + 1)); a = c
        p = c
    runs.append((a, p + 1))
    return runs


def word_runs(white, green, h, span=None):
    """[(x0, x1, lit)] one per word, left to right. Words are split on the white letters alone (letters inside a word
    are 1-3 px apart, words about a fifth of the letter height). Karaoke captions highlight the word being sung, the
    newest one -- the last of the line -- so only that word can sit on the highlight box, and its box is measured to
    the RIGHT of its letters: a green dress behind "little" in "little bottle" (2799042573824154, 3:30) matched the
    box colour and turned the whole line into one highlighted word."""
    runs = [[a, b, False] for a, b in _runs(white.sum(axis=0) >= 2, max(3, int(.18 * h)))]
    if span is not None:                         # light things beside the line (a bright packet edge) are not words
        runs = [r for r in runs if min(r[1], span[1]) - max(r[0], span[0]) >= .5 * (r[1] - r[0])]
    if runs and green.any():
        gcols = green.mean(axis=0) >= .45
        a, b, _ = runs[-1]
        skip = 0                                 # an anti-aliased letter edge may sit between the letters and the box
        while skip < 3 and b + skip < len(gcols) and not gcols[b + skip]: skip += 1
        pad = 0
        while b + skip + pad < len(gcols) and gcols[b + skip + pad]: pad += 1
        pad += skip
        inside = green[:, a:b].mean() >= .2
        if pad - skip >= 3 and inside:
            runs[-1] = [max(0, a - pad), min(len(gcols), b + pad), True]
    return [tuple(r) for r in runs]


def sung_word(token, vocab):
    t = re.sub(r"[^a-z0-9áéíóúñü']", '', token.lower())
    return bool(t) and (t in vocab or any(difflib.SequenceMatcher(None, t, v).ratio() >= .75 for v in vocab if abs(len(v) - len(t)) <= 3))


def lyric_vocab(lyrics_map):
    return {t.lower() for row in lyrics_map.get('lines', []) for key in ('original_text', 'lyric_original', 'revised_text')
            for t in tokens(row.get(key) or '')}


def box_pad(white, run):
    """Space between the highlight box edge and its letters: box width minus the letters' extent, halved."""
    cols = np.flatnonzero(white[:, run[0]:run[1]].any(axis=0))
    return ((run[1] - run[0]) - (cols[-1] - cols[0] + 1)) / 2 if len(cols) else 4


def locate(frame, box, text, spans, highlight, vocab=None):
    """Per replaced span: the source pixels of the old word(s) -- columns, letter rows, which word sits on the
    highlight box."""
    H, W = frame.shape[:2]
    x, y, w, h = box
    X0, Y0, X1, Y1 = max(0, x - 8), max(0, y - 10), min(W, x + w + 8), min(H, y + h + 10)
    crop = frame[Y0:Y1, X0:X1].astype(np.int16)
    spread = crop.max(axis=2) - crop.min(axis=2)
    white = (crop.min(axis=2) >= 215) & (spread <= 30)          # caption white, not skin or a lamp
    soft = (crop.min(axis=2) >= 170) & (spread <= 45)            # letter edges, used only on the highlight box
    for m in (white, soft):
        m[:max(0, y - Y0 - 2)] = False; m[y - Y0 + h + 2:] = False                # letters live inside the OCR line box
    green = (np.abs(crop - np.array(highlight, np.int16)).max(axis=2) <= 40) if highlight is not None else np.zeros(white.shape, bool)
    import cv2
    on_box = cv2.dilate(green.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    letters = white | (soft & on_box)        # off-white letter edges count only on the box ("Ly|mphoria" split apart)
    # Detect whether this source caption line has a crisp black outer outline (e.g. Resilia / CapCut / TikTok style)
    ring_ol = cv2.dilate(white.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~white
    has_outline = bool(ring_ol.sum() >= 12 and (crop.max(axis=2)[ring_ol] <= 75).mean() >= 0.40)
    if has_outline:
        green[:] = False
        letters = (crop.min(axis=2) >= 185) & (spread <= 36)
        letters[:max(0, y - Y0 - 2)] = False; letters[y - Y0 + h + 2:] = False
    runs = word_runs(letters, green, h, (x - X0, x - X0 + w))
    # OCR words that are not sung (print behind the caption read into the line: "BUR Lymphoria") own no caption ink
    words = [(m.start(), m.end()) for m in re.finditer(r'\S+', text)
             if vocab is None or sung_word(m.group(0), vocab) or any(m.start() < b and m.end() > a for a, b, _ in spans)]
    out = []
    for a, b, new in spans:
        if len(runs) == len(words):
            hit = [r for r, (s0, s1) in zip(runs, words) if s0 < b and s1 > a]
        elif runs:                               # proportional position of the characters along the OCR box
            c0, c1 = x - X0 + w * a / max(1, len(text)), x - X0 + w * b / max(1, len(text))
            hit = [r for r in runs if min(r[1], c1) - max(r[0], c0) > .3 * (r[1] - r[0])] or \
                  [min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - (c0 + c1) / 2))]
        else:
            hit = []
        if not hit: continue
        cx0, cx1 = min(r[0] for r in hit), max(r[1] for r in hit)
        lit_runs = [r for r in hit if r[2]]
        if lit_runs:
            la, lb, _ = lit_runs[0]
            grow = np.flatnonzero(green[:, la:lb].mean(axis=1) >= .4)
            rows = np.flatnonzero(soft[:, la:lb].sum(axis=1) >= 2)
            if len(grow): rows = rows[(rows >= grow[0]) & (rows <= grow[-1])]
        else:
            grow = []
            rows = np.flatnonzero((letters if has_outline else white)[:, cx0:cx1].sum(axis=1) >= 2)
        if not len(rows): continue
        cols = np.flatnonzero(letters[:, cx0:cx1].any(axis=0))
        old_words = text[a:b].split()
        lit_index = (len(old_words) - 1 if hit[-1][2] else None) if lit_runs else None
        out.append({'x0': X0 + cx0, 'x1': X0 + cx1, 'top': Y0 + rows[0], 'bottom': Y0 + rows[-1],
                    'box_top': Y0 + (grow[0] if len(grow) else rows[0]), 'box_bottom': Y0 + (grow[-1] if len(grow) else rows[-1]),
                    'box_pad': box_pad(letters, lit_runs[0]) if lit_runs else 0,
                    'lit_index': lit_index, 'n_old': len(old_words), 'old': text[a:b], 'new': new,
                    'outlined': has_outline,
                    'left_neighbour': any(r[1] <= cx0 for r in runs), 'right_neighbour': any(r[0] >= cx1 for r in runs),
                    'white_x0': X0 + cx0 + (int(cols[0]) if len(cols) else 0), 'white_x1': X0 + cx0 + (int(cols[-1]) + 1 if len(cols) else cx1 - cx0)})
    return out


def draw_word(img, w, highlight):
    """Draw `w['new']` where `w['old']` was: same letter height, baseline, and outline/highlight style."""
    from PIL import ImageFilter
    outlined = bool(w.get('outlined'))
    ref = font(100, outlined=outlined)
    old_lit = w['old'].split()[w['lit_index']] if w['lit_index'] is not None and w['lit_index'] < w['n_old'] else w['old']
    l, t, r, b = ref.getbbox(old_lit, anchor='ls')
    size = 100 * (w['bottom'] - w['top'] + 1) / max(1, b - t)
    f = font(size, outlined=outlined)
    baseline = w['top'] - t * size / 100 - (1.0 if outlined else 0.0)
    new_words = w['new'].split()
    space = f.getlength(' ')
    widths = [f.getlength(x) for x in new_words]
    pad = max(3, w['box_pad']) if (w['lit_index'] is not None and not outlined) else 0
    tw = sum(widths) + space * (len(new_words) - 1)
    if w['left_neighbour'] and not w['right_neighbour']: left = w['white_x0']
    elif w['right_neighbour'] and not w['left_neighbour']: left = w['white_x1'] - tw
    else: left = (w['white_x0'] + w['white_x1']) / 2 - tw / 2
    lit_new = None
    if w['lit_index'] is not None and not outlined:
        lit_new = len(new_words) - 1 if w['n_old'] <= 1 else round(w['lit_index'] * (len(new_words) - 1) / (w['n_old'] - 1))
        if w['n_old'] == 1: lit_new = None
    xs, cur = [], left
    for wd in widths:
        xs.append(cur); cur += wd + space
    draw = ImageDraw.Draw(img)
    if w['lit_index'] is not None and highlight is not None and not outlined:
        i0, i1 = (0, len(new_words) - 1) if lit_new is None else (lit_new, lit_new)
        bx0, bx1 = xs[i0] - pad, xs[i1] + widths[i1] + pad
        bh = w['box_bottom'] - w['box_top'] + 1
        draw.rounded_rectangle([bx0, w['box_top'], bx1, w['box_bottom']], radius=max(2, int(bh * .22)), fill=tuple(int(c) for c in highlight))
    sw = max(1, int(round(size * 0.083))) if outlined else 0
    shadow = Image.new('L', img.size, 0)
    sd = ImageDraw.Draw(shadow)
    for i, (wd, x0) in enumerate(zip(new_words, xs)):
        on_box = (not outlined) and w['lit_index'] is not None and (lit_new is None or i == lit_new)
        if not on_box:
            if outlined:
                sd.text((x0, baseline + 1), wd, font=f, fill=90, anchor='ls', stroke_width=sw, stroke_fill=90)
            else:
                sd.text((x0, baseline + 1), wd, font=f, fill=170, anchor='ls')
    img.paste(Image.new('RGB', img.size, (0, 0, 0)), (0, 0), shadow.filter(ImageFilter.GaussianBlur(1.2 if outlined else 1.5)))
    draw = ImageDraw.Draw(img)
    for wd, x0 in zip(new_words, xs):
        if outlined:
            draw.text((x0, baseline), wd, font=f, fill=(255, 255, 255), anchor='ls', stroke_width=sw, stroke_fill=(0, 0, 0))
        else:
            draw.text((x0, baseline), wd, font=f, fill=(255, 255, 255), anchor='ls')
    return img


def word_mask(shape, words):
    m = np.zeros(shape[:2], np.uint8)
    for w in words:
        side = 7 if w.get('lit_index') is not None else 3      # a box's rounded left edge is wider than its right pad
        m[max(0, w['box_top'] - 3):w['box_bottom'] + 4, max(0, w['x0'] - side):w['x1'] + side] = 255
    return m


def prepare(master, lyrics_map_path, graft_report_path, edit_plan_path, work, fps, frame_count, include_generated=False):
    """OCR the kept-shot frames of each changed line's sung window and list the caption lines holding a replaced word.
    Returns {'edits': {frame: [...]}, 'found', 'mapping', 'vocab', 'spans'}; apply() then redraws them frame by frame."""
    lyrics_map = json.loads(Path(lyrics_map_path).read_text(encoding='utf-8'))
    windows = json.loads(Path(graft_report_path).read_text(encoding='utf-8')).get('windows', [])
    mapping = word_map(lyrics_map)
    vocab = lyric_vocab(lyrics_map)
    plan = json.loads(Path(edit_plan_path).read_text(encoding='utf-8')) if edit_plan_path else {}
    generated = [(round(float(r['source_start']) * fps), round(float(r['source_end']) * fps)) for r in plan.get('replacements', [])]
    spans = spans_to_check(windows, fps, frame_count, [] if include_generated else generated)
    edits, found = {}, []
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    for a, b in spans:
        clip = work / f'span-{a}.mp4'
        subprocess.run([cc.FFMPEG, '-v', 'error', '-y', '-ss', f'{a / fps:.6f}', '-i', str(master), '-frames:v', str(b - a),
                        '-an', '-c:v', 'libx264', '-crf', '4', str(clip)], check=True)
        scan = cc._scan(clip, work)
        W, H = scan['width'], scan['height']
        for d in scan['detections']:
            if not cc.is_caption(d['bbox'], W, H) or d.get('confidence', 1) < 0.5:
                continue
            text = d['text']
            letters = re.sub(r'[^A-Za-z]', '', text)
            if letters.isupper() and len(re.findall(r'[A-Za-z]{2,}', text)) == 1 and len(letters) >= 6:
                continue        # an all-caps lone brand word is the floating watermark: watermark_stamp covers it
            lowered = text.lower()
            hit = [k for k in sorted(mapping, key=len, reverse=True) if re.search(r'\b' + re.escape(k) + r'\b', lowered)]
            if not hit:
                continue
            new = text
            for k in hit:
                new = re.sub(r'(?i)\b' + re.escape(k) + r'\b', lambda m, k=k: match_case(m.group(0), mapping[k]), new)
            frame = a + d['frame']
            edits.setdefault(frame, []).append({'box': d['bbox'], 'old': text, 'new': new, 'spans': word_edits(text, mapping)})
            found.append({'frame': frame, 'old': text, 'new': new})
    return {'edits': edits, 'found': found, 'mapping': mapping, 'vocab': vocab, 'spans': spans}


def apply(frame, frame_edits, vocab, highlight=None):
    """frame: HxWx3 RGB uint8. Erase and redraw the replaced words of this frame's caption lines; (frame, words drawn)."""
    words = []
    for e in frame_edits:
        hl = highlight if highlight is not None else line_highlight(frame, e['box'])
        words += [{**wd, 'highlight': hl} for wd in locate(frame, e['box'], e['old'], e['spans'], hl, vocab)]
    if not words:
        return frame, 0
    bgr = caption_lama.inpaint(np.ascontiguousarray(frame[:, :, ::-1]), word_mask(frame.shape, words))
    img = Image.fromarray(np.ascontiguousarray(bgr[:, :, ::-1]))
    for wd in words:
        img = draw_word(img, wd, wd['highlight'])
    return np.asarray(img), len(words)


def summary(prep, drawn):
    """Report fields of a caption fix (render_graft_recut.py applies it inside its single encode)."""
    if not prep['edits']:
        return {'schema_version': 'caption-fix-v2', 'status': 'nothing_to_fix', 'word_map': prep['mapping'], 'spans': prep['spans']}
    return {'schema_version': 'caption-fix-v2', 'status': 'fixed', 'word_map': prep['mapping'], 'spans': prep['spans'],
            'frames_fixed': len(prep['edits']), 'words_redrawn': drawn, 'examples': prep['found'][:20]}
