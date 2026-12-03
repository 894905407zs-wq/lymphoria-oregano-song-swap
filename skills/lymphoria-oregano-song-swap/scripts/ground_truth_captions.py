#!/usr/bin/env python3
"""Pixel-calibrated ground-truth subtitle pipeline (mandatory for multi-word / cross-category lyric rewrites).

Eliminates three failure modes seen in legacy fuzzy word-map substitution:
1. Thin/wrong font or jittering baseline: calibrates font family, exact font_size, stroke_width, drop shadow,
   and cap_top_y directly against original source caption pixels (IoU + width match) and writes a visual
   side-by-side calibration-proof.png for mandatory read_file inspection.
2. Mangled fuzzy captions ("the cbuildups down", "is that body"): bypasses fuzzy word_map completely and
   renders an exact ground-truth single-line cue table timed to the final grafted audio's Whisper medium words.
3. Leftover old captions on retained frames inside changed windows ("like honey", "the swelling"): runs
   multi-process parallel LaMa erasure with per-frame disk caching on ONLY those exact retained frames so
   re-rendering after any subtitle timing tweak takes <30s instead of 10+ minutes.

Usage:
  ground_truth_captions.py calibrate --source SOURCE.mp4 --sample "200.0:That's waste" --sample "259.5:to that wedding" \
      --out-style RUN/v2_sub_calib/style.json --out-proof RUN/v2_sub_calib/calibration-proof.png

  ground_truth_captions.py render --visual-master RUN/visual-master.mp4 --audio RUN/audio/final-song.wav \
      --style-json RUN/v2_sub_calib/style.json --cues-json RUN/v2_sub_calib/cues.json \
      --lama-spans-json RUN/v2_sub_calib/lama-spans.json --cache-dir RUN/v2_sub_calib/lama_cache \
      --output RUN/recut/strict-recut.mp4 --report RUN/recut/strict-recut-report.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import caption_render as cr  # noqa: E402
from runtime_state import atomic_json, file_sha256  # noqa: E402

SCHEMA = "ground-truth-captions-v1"


def ffmpeg_bin() -> str:
    return shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"


def _candidate_fonts() -> list[tuple[str, str, int]]:
    out = []
    seen = set()
    for fp, idx in cr.OUTLINE_FONT_CANDIDATES:
        if Path(fp).is_file() and (fp, idx) not in seen:
            seen.add((fp, idx))
            try:
                f = ImageFont.truetype(fp, 32, index=idx)
                name = " ".join(x for x in f.getname() if x)
            except Exception:
                name = f"{Path(fp).name}[{idx}]"
            out.append((name, fp, idx))
    return out


def _measure_white_box(frame_rgb: np.ndarray, band_y0: int, band_y1: int) -> dict | None:
    roi = frame_rgb[band_y0:band_y1, 40:-40]
    white = (roi.min(axis=2) > 225)
    ys, xs = np.where(white)
    if len(xs) < 60:
        return None
    x0, x1 = int(xs.min()) + 40, int(xs.max()) + 40
    y0, y1 = int(ys.min()) + band_y0, int(ys.max()) + band_y0
    return {"x0": x0, "x1": x1, "y0": y0, "y1": y1, "w": x1 - x0 + 1, "h": y1 - y0 + 1, "cx": (x0 + x1) / 2.0}


def _white_iou(font: ImageFont.FreeTypeFont, text: str, target_mask: np.ndarray) -> float:
    mh, mw = target_mask.shape
    tmp = Image.new("L", (mw, mh), 0)
    d = ImageDraw.Draw(tmp)
    tb = d.textbbox((0, 0), text, font=font)
    bx = (mw - (tb[2] - tb[0])) // 2 - tb[0]
    by = (mh - (tb[3] - tb[1])) // 2 - tb[1]
    best = 0.0
    for dx in range(-4, 5, 2):
        for dy in range(-4, 5, 2):
            m = Image.new("L", (mw, mh), 0)
            ImageDraw.Draw(m).text((bx + dx, by + dy), text, font=font, fill=255)
            ma = np.asarray(m) > 128
            union = int(np.logical_or(target_mask, ma).sum())
            if union:
                iou = float(np.logical_and(target_mask, ma).sum()) / union
                if iou > best:
                    best = iou
    return best


def calibrate_style(source_video: Path, samples: list[tuple[float, str]], out_style: Path, out_proof: Path, band_y: tuple[int, int] = (720, 920)) -> dict:
    """Measure exact original caption geometry & sweep sans-serif fonts for highest pixel-IoU + width match."""
    cap = cv2.VideoCapture(str(source_video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    measured = []
    for t_s, text in samples:
        fi = int(round(t_s * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read frame {fi} (t={t_s}s) from {source_video}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        box = _measure_white_box(rgb, band_y[0], band_y[1])
        if not box:
            raise RuntimeError(f"No white caption pixels found at t={t_s}s in y={band_y}")
        pad_x, pad_y = 14, 10
        crop = rgb[max(0, box["y0"] - pad_y):min(H, box["y1"] + pad_y), max(0, box["x0"] - pad_x):min(W, box["x1"] + pad_x)]
        mask = crop.min(axis=2) > 215
        measured.append({"t": t_s, "text": text, "rgb": rgb, "box": box, "mask": mask})
    cap.release()

    cap_top_y = int(round(float(np.median([m["box"]["y0"] for m in measured]))))
    med_cx = float(np.median([m["box"]["cx"] for m in measured]))
    fixed_cx = round(W / 2.0, 1) if abs(med_cx - W / 2.0) <= 18.0 else round(med_cx, 1)

    dummy = ImageDraw.Draw(Image.new("L", (10, 10)))
    best = None
    for name, fp, idx in _candidate_fonts():
        for sz in range(22, 43):
            try:
                f = ImageFont.truetype(fp, sz, index=idx)
            except Exception:
                break
            w_errs, ious = [], []
            for m in measured:
                tb = dummy.textbbox((0, 0), m["text"], font=f)
                tw = tb[2] - tb[0]
                w_errs.append(abs(tw - m["box"]["w"]) / max(40.0, m["box"]["w"]))
                ious.append(_white_iou(f, m["text"], m["mask"]))
            # Joint objective: high white-mask IoU + tight width match
            score = float(np.mean(ious)) - 0.8 * float(np.mean(w_errs))
            if best is None or score > best[0]:
                best = (score, float(np.mean(ious)), float(np.mean(w_errs)), name, fp, idx, sz)

    assert best is not None, "No candidate fonts available"
    _, mean_iou, mean_werr, font_name, fp, idx, sz = best
    sw = max(2, int(round(sz * 0.11))) if sz >= 30 else max(2, int(round(sz * 0.085)))
    style = {
        "schema_version": SCHEMA,
        "font_name": font_name,
        "font_path": fp,
        "font_index": idx,
        "font_size": int(sz),
        "stroke_width": int(sw),
        "shadow_dy": 2,
        "shadow_alpha": 100,
        "fixed_cx": fixed_cx,
        "cap_top_y": cap_top_y,
        "video_width": W,
        "video_height": H,
        "mean_iou": round(mean_iou, 4),
        "mean_width_err": round(mean_werr, 4),
    }
    atomic_json(out_style, style)

    # Render 1:1 stacked visual calibration proof PNG
    f = ImageFont.truetype(fp, sz, index=idx)
    cap_off = dummy.textbbox((0, 0), "T", font=f)[1]
    y0_crop, y1_crop = max(0, cap_top_y - 32), min(H, cap_top_y + 62)
    row_h = y1_crop - y0_crop
    rows = []
    for m in measured:
        orig_row = Image.fromarray(m["rgb"][y0_crop:y1_crop, :])
        ImageDraw.Draw(orig_row).text((8, 4), f"ORIG t={m['t']:.2f}s: {m['text']}", fill=(0, 255, 0))
        rows.append(orig_row)
        # Render matched font right below on adjacent clean background strip
        bg_y0 = min(H - row_h, y1_crop)
        ren_row = Image.fromarray(m["rgb"][bg_y0:bg_y0 + row_h, :]).convert("RGBA")
        d = ImageDraw.Draw(ren_row)
        tb = d.textbbox((0, 0), m["text"], font=f)
        tw = tb[2] - tb[0]
        tx = fixed_cx - tw / 2.0 - tb[0]
        ty = (cap_top_y - y0_crop) - cap_off
        d.text((tx, ty + 2), m["text"], font=f, fill=(0, 0, 0, 100), stroke_width=sw + 1, stroke_fill=(0, 0, 0, 100))
        d.text((tx, ty), m["text"], font=f, fill=(255, 255, 255, 255), stroke_width=sw, stroke_fill=(0, 0, 0, 255))
        d.text((8, 4), f"MATCH {font_name} sz={sz} sw={sw} (w={tw} vs {m['box']['w']}, IoU={mean_iou:.3f})", fill=(255, 255, 0, 255))
        rows.append(ren_row.convert("RGB"))
    canvas = Image.new("RGB", (W, row_h * len(rows)))
    for i, r in enumerate(rows):
        canvas.paste(r, (0, i * row_h))
    out_proof.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_proof)
    return style


def build_caption_mask(frame_bgr: np.ndarray, y0: int, y1: int) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    roi = frame_bgr[y0:y1, 40:w - 40]
    white = (roi.min(axis=2) > 210).astype(np.uint8) * 255
    if white.sum() == 0:
        return mask
    dil = cv2.dilate(white, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
    dil = cv2.morphologyEx(dil, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 11)))
    mask[y0:y1, 40:w - 40] = dil
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 7)))


def _lama_worker(args_tuple):
    vm_path, frame_list, cache_dir, y0, y1 = args_tuple
    os.environ["REPLACE_PRODUCT_LAMA_THREADS"] = "2"
    sys.path.insert(0, str(HERE))
    import caption_lama
    cap = cv2.VideoCapture(str(vm_path))
    done = 0
    for fi in frame_list:
        out_p = Path(cache_dir) / f"{fi:05d}.png"
        if out_p.exists():
            done += 1
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            raise RuntimeError(f"Cannot read frame {fi}")
        mk = build_caption_mask(fr, y0, y1)
        if mk.any():
            fr = caption_lama.inpaint(fr, mk)
        cv2.imwrite(str(out_p), fr)
        done += 1
    cap.release()
    return done


def render_ground_truth(
    visual_master: Path,
    audio_path: Path,
    style: dict,
    cues: list[dict],
    lama_spans: list[tuple[int, int]],
    cache_dir: Path,
    output_mp4: Path,
    report_path: Path | None = None,
    workers: int = 4,
) -> dict:
    """Erase old captions on retained spans via cached parallel LaMa, overlay pixel-exact cues, and mux in one pass."""
    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(visual_master))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    cap_top_y = int(style["cap_top_y"])
    mask_y0 = max(0, cap_top_y - 14)
    mask_y1 = min(H, cap_top_y + int(style["font_size"] * 1.45))

    all_lama: list[int] = []
    for a, b in lama_spans:
        all_lama.extend(range(int(a), int(b) + 1))
    all_lama = sorted(set(fi for fi in all_lama if 0 <= fi < total_frames))
    todo = [fi for fi in all_lama if not (cache_dir / f"{fi:05d}.png").exists()]
    if todo:
        n_w = max(1, min(workers, len(todo)))
        chunks = [(str(visual_master), todo[i::n_w], str(cache_dir), mask_y0, mask_y1) for i in range(n_w)]
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            list(ex.map(_lama_worker, chunks))
    lama_sec = round(time.time() - t0, 1)

    cleaned_frames = {fi: cv2.imread(str(cache_dir / f"{fi:05d}.png")) for fi in all_lama}

    # Build frame -> text cue lookup
    frame_cue: dict[int, str] = {}
    for c in cues:
        s, e, txt = float(c["start_s"]), float(c["end_s"]), str(c["text"])
        for fi in range(max(0, int(round(s * fps))), min(total_frames, int(round(e * fps)))):
            frame_cue[fi] = txt

    font = ImageFont.truetype(style["font_path"], int(style["font_size"]), index=int(style.get("font_index", 0)))
    sw = int(style["stroke_width"])
    sh_dy = int(style.get("shadow_dy", 2))
    sh_alpha = int(style.get("shadow_alpha", 100))
    fixed_cx = float(style["fixed_cx"])
    cap_off = ImageDraw.Draw(Image.new("RGBA", (W, H))).textbbox((0, 0), "T", font=font)[1]
    band_y0 = max(0, cap_top_y - 32)
    band_y1 = min(H, cap_top_y + int(style["font_size"] * 2.2))

    overlays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for txt in set(frame_cue.values()):
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        tb = d.textbbox((0, 0), txt, font=font)
        tw = tb[2] - tb[0]
        tx = fixed_cx - tw / 2.0 - tb[0]
        ty = cap_top_y - cap_off
        if sh_alpha > 0:
            d.text((tx, ty + sh_dy), txt, font=font, fill=(0, 0, 0, sh_alpha), stroke_width=sw + 1, stroke_fill=(0, 0, 0, sh_alpha))
        d.text((tx, ty), txt, font=font, fill=(255, 255, 255, 255), stroke_width=sw, stroke_fill=(0, 0, 0, 255))
        band = np.asarray(ov)[band_y0:band_y1, :, :]
        alpha = band[:, :, 3:4].astype(np.float32) / 255.0
        bgr = band[:, :, [2, 1, 0]].astype(np.float32)
        overlays[txt] = (bgr, alpha)

    t1 = time.time()
    cmd = [
        ffmpeg_bin(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", f"{fps:g}", "-i", "-",
        "-i", str(audio_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-crf", "12", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-shortest", "-movflags", "+faststart",
        str(output_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    cap = cv2.VideoCapture(str(visual_master))
    drawn = 0
    for fi in range(total_frames):
        ok, fr = cap.read()
        if not ok:
            raise RuntimeError(f"Short read at frame {fi}")
        if fi in cleaned_frames:
            fr = cleaned_frames[fi].copy()
        txt = frame_cue.get(fi)
        if txt is not None:
            bgr, alpha = overlays[txt]
            roi = fr[band_y0:band_y1, :, :].astype(np.float32)
            fr[band_y0:band_y1, :, :] = np.clip(bgr * alpha + roi * (1.0 - alpha), 0, 255).astype(np.uint8)
            drawn += 1
        proc.stdin.write(fr.tobytes())
    cap.release()
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc}")

    rep = {
        "schema_version": SCHEMA,
        "visual_master": str(visual_master.resolve()),
        "audio": str(audio_path.resolve()),
        "output": str(output_mp4.resolve()),
        "output_sha256": file_sha256(output_mp4),
        "frames": total_frames,
        "fps": fps,
        "lama_cleaned_frames": len(all_lama),
        "lama_new_frames": len(todo),
        "lama_seconds": lama_sec,
        "captioned_frames": drawn,
        "encode_seconds": round(time.time() - t1, 1),
        "style": style,
        "cue_count": len(cues),
    }
    if report_path:
        atomic_json(report_path, rep)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="Pixel-IoU calibrate subtitle font/size/stroke/cap_top_y from source frames")
    c.add_argument("--source", type=Path, required=True)
    c.add_argument("--sample", action="append", required=True, metavar="TIME_S:EXACT_TEXT")
    c.add_argument("--out-style", type=Path, required=True)
    c.add_argument("--out-proof", type=Path, required=True)
    c.add_argument("--band-y0", type=int, default=720)
    c.add_argument("--band-y1", type=int, default=920)

    r = sub.add_parser("render", help="Cached parallel LaMa + ground-truth subtitle render + audio mux")
    r.add_argument("--visual-master", type=Path, required=True)
    r.add_argument("--audio", type=Path, required=True)
    r.add_argument("--style-json", type=Path, required=True)
    r.add_argument("--cues-json", type=Path, required=True)
    r.add_argument("--lama-spans-json", type=Path)
    r.add_argument("--cache-dir", type=Path, required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--report", type=Path)
    r.add_argument("--workers", type=int, default=4)

    args = ap.parse_args()
    if args.cmd == "calibrate":
        samples = []
        for s in args.sample:
            t_str, txt = s.split(":", 1)
            samples.append((float(t_str), txt))
        res = calibrate_style(args.source, samples, args.out_style, args.out_proof, (args.band_y0, args.band_y1))
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        style = json.loads(args.style_json.read_text(encoding="utf-8"))
        cues = json.loads(args.cues_json.read_text(encoding="utf-8"))
        if isinstance(cues, dict):
            cues = cues.get("cues", [])
        spans = []
        if args.lama_spans_json and args.lama_spans_json.is_file():
            raw_sp = json.loads(args.lama_spans_json.read_text(encoding="utf-8"))
            spans = [(int(a), int(b)) for a, b in (raw_sp.get("spans", raw_sp) if isinstance(raw_sp, dict) else raw_sp)]
        res = render_ground_truth(
            args.visual_master, args.audio, style, cues, spans,
            args.cache_dir, args.output, args.report, workers=args.workers,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
