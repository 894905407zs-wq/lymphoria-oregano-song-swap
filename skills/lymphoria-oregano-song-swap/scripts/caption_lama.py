#!/usr/bin/env python3
"""Vendored 2026-11-21 from lymphloop-swap-claude. Remove burned-in captions from a REFERENCE clip with the LaMa inpainting model, before the clip goes to the generator.

User, 2026-11-11: "送给模型的视频不要带字幕，处理好了再送模型". The official Seedance 2.5 prompt guide says the same:
a reference video that carries captions can defeat "不要字幕". The 2026-11-10 box inpaint (OpenCV TELEA over the whole
OCR box) left smears that the generator amplified; this one masks each caption line (padded over outline and
shadow) and lets LaMa rebuild the texture behind it.

Model: Carve/LaMa-ONNX `lama_fp32.onnx` (208 MB, fixed 512x512 input), cached once per machine in
~/.cache/lymphloop-models and shared by both skill copies; downloaded on first use and checked by sha256.
"""
from __future__ import annotations
import hashlib, json, os, re, subprocess, sys, threading, urllib.request
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import caption_clean as cc  # noqa: E402

MODEL_URL = 'https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx'
MODEL_SHA256 = '1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6'
MODEL_DIR = Path(os.environ.get('LYMPHLOOP_MODEL_DIR', Path.home()/'.cache'/'lymphloop-models'))
SIDE = 512
HOLD = 3            # frames around an OCR hit that may still carry the caption while it fades
_ENV_CAP = int(os.environ.get('REPLACE_PRODUCT_FFMPEG_THREADS') or os.environ.get('OMP_NUM_THREADS') or '0')
WORKERS = int(os.environ.get('REPLACE_PRODUCT_LAMA_WORKERS') or ('1' if 0 < _ENV_CAP <= 2 else ('2' if 0 < _ENV_CAP <= 6 else '3')))
THREADS = int(os.environ.get('REPLACE_PRODUCT_LAMA_THREADS') or (str(max(1, _ENV_CAP // WORKERS)) if _ENV_CAP > 0 else '4'))
CONTEXT = 64         # px of untouched picture a window keeps beside its masked area along the frame's long side
_session = None
_session_lock = threading.Lock()


def model_path():
    """The cached model; downloaded (208 MB) the first time and verified."""
    p = MODEL_DIR/'lama_fp32.onnx'
    if p.is_file(): return p
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    part = p.with_suffix('.part')
    print(f'downloading LaMa model to {p} (208 MB) ...', file=sys.stderr)
    urllib.request.urlretrieve(MODEL_URL, part)
    got = hashlib.sha256(part.read_bytes()).hexdigest()
    if got != MODEL_SHA256:
        part.unlink(); raise SystemExit(f'LaMa model checksum mismatch: {got}')
    part.rename(p)
    return p


def session():
    global _session
    if _session is None:
        # Several clips and their frame workers reach the first call together.
        # ONNX releases the GIL while loading: without a lock each worker loads
        # another 208 MB graph and starts its own CPU pool before any can finish.
        with _session_lock:
            if _session is None:
                import onnxruntime as ort
                opts = ort.SessionOptions(); opts.log_severity_level = 3; opts.intra_op_num_threads = THREADS; opts.inter_op_num_threads = 1
                _session = ort.InferenceSession(str(model_path()), opts, providers=['CPUExecutionProvider'])
    return _session


def line_mask(shape, boxes):
    """The whole text line of every caption box, padded over the outline and drop shadow. A mask that hugs the glyphs
    leaves a halo of outline pixels that LaMa repeats as scribbles (measured 2026-11-11 on Lymphoria G03: glyph mask
    left text-shaped noise, the padded line box came back as clean cloth texture)."""
    H, W = shape[:2]
    k = max(1.0, W / 720)                                   # paddings were tuned on a 720-wide reference
    m = np.zeros((H, W), np.uint8)
    for x, y, w, h in boxes:
        m[max(0, y - int(12 * k)):min(H, y + h + int(14 * k)), max(0, x - int(14 * k)):min(W, x + w + int(14 * k))] = 255
    return m


def window(mask):
    """A square crop around the masked area with context, inside the frame: (x, y, side)."""
    H, W = mask.shape
    ys, xs = np.where(mask > 0)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = int(min(min(W, H), max(SIDE, (x1 - x0) + 128, (y1 - y0) + 128)))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    x = int(min(max(0, cx - side // 2), W - side)); y = int(min(max(0, cy - side // 2), H - side))
    return x, y, side


def groups(mask):
    """Masked areas that one window cannot hold together get a window each. A window is at most the frame's short side:
    with a caption low in the frame and the vertical watermark in a top corner in the same mask, the single window used
    until 2026-11-11 sat between the two and the caption below it stayed (Lymphoria G06: captions on 80 frames of the
    reference, found on the upload sheet). Returns sub-masks, each one inside what its own window covers."""
    H, W = mask.shape; short = min(W, H)
    lim_w = short if W == short else short - CONTEXT           # the short side itself may be masked edge to edge
    lim_h = short if H == short else short - CONTEXT
    n, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    parts = []
    for x, y, w, h in sorted((tuple(int(v) for v in stats[i][:4]) for i in range(1, n)), key=lambda b: (b[1], b[0])):
        for yy in range(y, y + h, lim_h):                       # an area longer than a window is tiled
            for xx in range(x, x + w, lim_w):
                parts.append([xx, yy, min(x + w, xx + lim_w), min(y + h, yy + lim_h)])
    boxes = []
    for p in parts:
        for b in boxes:
            if max(b[2], p[2]) - min(b[0], p[0]) <= lim_w and max(b[3], p[3]) - min(b[1], p[1]) <= lim_h:
                b[:] = [min(b[0], p[0]), min(b[1], p[1]), max(b[2], p[2]), max(b[3], p[3])]; break
        else:
            boxes.append(list(p))
    out = []
    for x0, y0, x1, y1 in boxes:
        sub = np.zeros_like(mask); sub[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
        if sub.any(): out.append(sub)
    return out


def inpaint(frame, mask):
    """One frame, every masked area: one LaMa pass per group of areas (see groups)."""
    for sub in groups(mask): frame = inpaint_batch([frame], [sub])[0]
    return frame


def inpaint_batch(frames, masks):
    """LaMa on the square window of each frame; only masked pixels (with a 2 px feather) are replaced."""
    wins = [window(m) for m in masks]
    img = np.zeros((len(frames), 3, SIDE, SIDE), np.float32); msk = np.zeros((len(frames), 1, SIDE, SIDE), np.float32)
    for i, (f, m, (x, y, s)) in enumerate(zip(frames, masks, wins)):
        crop = cv2.resize(f[y:y + s, x:x + s], (SIDE, SIDE), interpolation=cv2.INTER_AREA if s > SIDE else cv2.INTER_LINEAR)
        cm = cv2.resize(m[y:y + s, x:x + s], (SIDE, SIDE), interpolation=cv2.INTER_NEAREST)
        img[i] = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).transpose(2, 0, 1) / 255.0
        msk[i, 0] = (cm > 0).astype(np.float32)
    s_ = session(); names = [i.name for i in s_.get_inputs()]
    out = s_.run(None, {names[0]: img, names[1]: msk})[0]
    done = []
    for f, m, (x, y, s), o in zip(frames, masks, wins, out):
        rgb = np.clip(o.transpose(1, 2, 0), 0, 255).astype(np.uint8)
        patch = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (s, s), interpolation=cv2.INTER_CUBIC if s > SIDE else cv2.INTER_AREA)
        alpha = cv2.GaussianBlur((m[y:y + s, x:x + s] > 0).astype(np.float32), (0, 0), 2.0)
        alpha = np.maximum(alpha, (m[y:y + s, x:x + s] > 0).astype(np.float32))[..., None]      # 1 inside the mask, soft just outside
        res = f.copy()
        res[y:y + s, x:x + s] = (patch * alpha + f[y:y + s, x:x + s] * (1 - alpha)).astype(np.uint8)
        done.append(res)
    return done


def shot_starts(clip):
    """First frames of the shots inside the clip (ffmpeg scene score, as swap.hard_cuts)."""
    import re
    from fractions import Fraction
    r = subprocess.run([cc.FFMPEG, '-v', 'error', '-i', str(clip), '-an', '-vf', "select='gt(scene,0.2)',metadata=print:file=-", '-f', 'null', '-'],
                       capture_output=True, text=True)
    fps = float(Fraction(cc.probe(clip)[2]))
    return sorted({int(round(float(m) * fps)) for m in re.findall(r'pts_time:([0-9.]+)', r.stdout)})


def reference_caption(d, width, height, policy=None, spoken=None):
    """Optional reviewed source-caption policy protects readable package print."""
    if d.get('confidence', 1) < 0.5:
        return False
    if policy:
        title = policy.get('title_pattern')
        if title and re.fullmatch(title, d.get('text', '').strip()):
            return True
    if not cc.is_caption(d['bbox'], width, height):
        return False
    if not policy:
        return True
    if d['bbox'][3] < policy.get('min_text_height_px', 0):
        return False
    if policy.get('spoken_filter'):
        source_tokens = re.findall(r"[a-z0-9']+", ' '.join(spoken or []).lower().replace('’', "'"))
        words = set(source_tokens)
        words.update(a + b for a, b in zip(source_tokens, source_tokens[1:]) if len(a + b) >= 4)
        numbers = dict(zip(('one two three four five six seven eight nine ten twenty thirty forty fifty sixty seventy eighty ninety hundred').split(),
                           ('1 2 3 4 5 6 7 8 9 10 20 30 40 50 60 70 80 90 100').split()))
        words.update(numbers[w] for w in source_tokens if w in numbers)
        tokens = set(re.findall(r"[a-z0-9']+", d.get('text', '').lower().replace('’', "'")))
        return bool(tokens & words or any(len(w) >= 4 and w in t for w in words for t in tokens))
    return True


def held_boxes(scan, cuts=(), policy=None, spoken=None):
    """Caption boxes per frame, each held HOLD frames before and after its OCR hit, inside its own shot only: held across
    a hard cut, the label lines of a bottle close-up were inpainted over the arm in the first frames of the next shot
    (Lymphoria G09, 2026-11-11)."""
    W, H, n = scan['width'], scan['height'], scan['frame_count']
    per = {}
    for d in scan['detections']:
        # Low-confidence prop print can resemble a caption-sized line: e.g.
        # a soda cup logo read as "40 092)" at confidence .3 erased the logo and
        # softened the driver's thumb. Reliable adjacent subtitle reads still
        # cover fades through HOLD; weak OCR by itself cannot erase the prop.
        if reference_caption(d, W, H, policy, spoken):
            per.setdefault(d['frame'], []).append(d['bbox'])
    held = {}
    for f, boxes in per.items():
        lo = max((c for c in cuts if c <= f), default=0); hi = min((c for c in cuts if c > f), default=n)
        for g in range(max(lo, f - HOLD), min(hi, f + HOLD + 1)): held.setdefault(g, []).extend(boxes)
    return held, per


def survivors(video, held, work):
    """Readable text still sitting inside an area that was masked: {frame: [texts]}. The cleaned clip is read again by
    OCR, so a caption the inpaint missed is reported instead of being sent to the generator."""
    video = Path(video); scan_path = Path(work)/(video.stem + '.after.text.json')
    cc.run_text_scan(video, scan_path, work)
    scan = json.loads(scan_path.read_text(encoding='utf-8')); W, H = scan['width'], scan['height']; masks = {}; left = {}
    for d in scan['detections']:
        f = d['frame']; x, y, w, h = d['bbox']
        if f not in held or d.get('confidence', 1) < 0.5 or sum(c.isalnum() for c in d['text']) < 4: continue
        if f not in masks: masks[f] = line_mask((H, W), held[f])
        if masks[f][min(H - 1, y + h // 2), min(W - 1, x + w // 2)]: left.setdefault(f, []).append(d['text'])
    return left


def clean(clip, out, work=None, keep_audio=True, pixels=None, extra=None, policy=None, spoken=None):
    """OCR `clip` for caption boxes and inpaint the caption lines with LaMa. With `pixels` ({path, ss, t, vf, size, crf,
    maxrate, bufsize, audio_copy, pad_s}) the frames are decoded from that source window instead of from `clip`
    (the same window already scaled to `size`), so the cleaned reference is still one encode from the source.
    `extra` ({frame: [boxes]} in this clip's frames and pixels) adds more regions, e.g. the floating watermark."""
    clip, out = Path(clip).resolve(), Path(out).resolve()
    work = Path(work or out.parent/'caption_work').resolve(); work.mkdir(parents=True, exist_ok=True)
    scan_path = work/(clip.stem + '.text.json')
    # watermark_boxes has already OCR'd this exact, immutable reference into
    # this folder. Reuse the completed native scan through the standard cache.
    scan = cc._scan(clip, work)
    if Path(scan['source']).resolve() != clip or scan.get('frame_count', 0) <= 0:
        raise RuntimeError('Caption OCR cache does not describe the actual reference')
    policy = (pixels or {}).get('caption_policy', policy)
    spoken = (pixels or {}).get('source_spoken', spoken)
    held, raw = held_boxes(scan, shot_starts(clip), policy, spoken)
    for f, boxes in (extra or {}).items(): held.setdefault(int(f), []).extend(boxes)
    W, H, rate = cc.probe(clip)
    if pixels:
        src = str(Path(pixels['path']).resolve()); win = ['-ss', f"{pixels['ss']:.6f}", '-t', f"{pixels['t']:.6f}", '-i', src]
        if tuple(pixels['size']) != (W, H): raise SystemExit(f"pixel source size {pixels['size']} does not match OCR clip {W}x{H}")
        dec_cmd = [cc.FFMPEG, '-v', 'error', *win, '-map', '0:v:0', *(['-vf', pixels['vf']] if pixels.get('vf') else []), '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
        audio = (['-ss', f"{pixels['ss']:.6f}", '-t', f"{pixels['t']:.6f}", '-i', src, '-map', '0:v:0', '-map', '1:a:0?',
                  *(['-c:a', 'copy'] if pixels.get('audio_copy') else ['-c:a', 'aac', '-b:a', '256k']),
                  *(['-af', f"apad=pad_dur={pixels['pad_s']:.6f}"] if pixels.get('pad_s') else [])] if keep_audio else ['-an'])
        crf, rate_ctl = str(pixels.get('crf', 12)), (['-maxrate', pixels['maxrate'], '-bufsize', pixels.get('bufsize', pixels['maxrate'])] if pixels.get('maxrate') else [])
        rate_ctl += list(pixels.get('out_t') or [])
    else:
        dec_cmd = [cc.FFMPEG, '-v', 'error', '-i', str(clip), '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
        audio = ['-i', str(clip), '-map', '0:v:0', '-map', '1:a:0?', '-c:a', 'copy'] if keep_audio else ['-an']
        crf, rate_ctl = '12', []
    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc = subprocess.Popen([cc.FFMPEG, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', rate, '-i', '-', *audio,
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', crf, *rate_ctl, '-profile:v', 'high', '-pix_fmt', 'yuv420p',
                            '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)
    size = W * H * 3; i = 0; touched = 0; pending = []

    def flush():
        nonlocal touched
        from concurrent.futures import ThreadPoolExecutor
        todo = [k for k, (_, m) in enumerate(pending) if m is not None]
        with ThreadPoolExecutor(WORKERS) as pool:
            fixed = dict(zip(todo, pool.map(lambda k: inpaint(pending[k][0], pending[k][1]), todo)))
        touched += len(fixed)
        for k, (f, _) in enumerate(pending): enc.stdin.write(fixed.get(k, f).tobytes())
        pending.clear()

    while True:
        buf = dec.stdout.read(size)
        if len(buf) < size: break
        frame = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        mask = line_mask(frame.shape, held[i]) if i in held else None
        pending.append((frame.copy(), mask if mask is not None and mask.any() else None)); i += 1
        if len(pending) >= WORKERS * 8: flush()
    flush(); enc.stdin.close(); enc.wait(); dec.wait()
    if enc.returncode or dec.returncode: raise SystemExit('caption clean encode failed')
    if i != scan['frame_count']:
        raise SystemExit(f'caption OCR/pixel frame mismatch: OCR {scan["frame_count"]}, pixels {i}')
    texts = sorted({d['text'] for d in scan['detections'] if reference_caption(d, scan['width'], scan['height'], policy, spoken)})
    left = survivors(out, held, work)
    # leftover text that is the caption itself, not a label or sign that sat inside the caption band (2026-11-20 film
    # 1753 G23: five bottles at caption height; their smeared labels read as "Dronage", "bmplinta" on 14 frames and
    # stopped the whole batch although every caption was gone)
    left_caption = {k: v for k, v in left.items() if any(caption_word(t, texts) for t in v)}
    report = {'type': 'lymphloop_caption_clean', 'method': 'lama_line_mask', 'source': str(clip), 'output': str(out), 'frames': i,
              'frames_cleaned': touched, 'frames_with_ocr_captions': len(raw), 'watermark_frames': len(extra or {}), 'caption_texts': texts[:40],
              'frames_left': len(left), 'texts_left': sorted({t for v in left.values() for t in v})[:20],
              'frames_left_caption': len(left_caption), 'texts_left_caption': sorted({t for v in left_caption.values() for t in v})[:20],
              'audio': 'kept' if keep_audio else 'removed', 'pixels_from': pixels['path'] if pixels else str(clip)}
    out.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    return report


def _fold_words(text):
    import unicodedata
    t = unicodedata.normalize('NFKD', str(text or '').lower())
    return [w for w in re.sub(r'[^a-z0-9 ]', ' ', ''.join(c for c in t if not unicodedata.combining(c))).split() if len(w) >= 4]


def caption_word(text, caption_texts):
    """True when a leftover OCR text shares a word (4+ letters, fuzzy) with the captions this clip had."""
    import difflib
    cap = {w for t in caption_texts for w in _fold_words(t)}
    return any(w in cap or any(difflib.SequenceMatcher(None, w, c).ratio() >= 0.8 for c in cap) for w in _fold_words(text))


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('clip'); p.add_argument('out'); p.add_argument('--work'); p.add_argument('--no-audio', action='store_true')
    a = p.parse_args()
    print(json.dumps(clean(a.clip, a.out, a.work, keep_audio=not a.no_audio), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()


