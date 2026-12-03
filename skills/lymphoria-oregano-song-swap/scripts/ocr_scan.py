#!/usr/bin/env python3
"""Cross-platform video frame OCR backend (Windows / Linux / macOS fallback) using RapidOCR ONNX.

Produces the exact same JSON schema as scan_text.swift and scan_watermark.swift so
caption_clean.py, caption_lama.py, caption_render.py, caption_fix.py, brand_text_fix.py,
watermark_stamp.py, and watermark_brand.py run identically on Windows without Swift/Vision.

CLI:
  ocr_scan.py text SOURCE OUTPUT_JSON
  ocr_scan.py watermark SOURCE OUTPUT_JSON SOURCE_SHA256 [PATTERN TARGET [STEP RANGES]]
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

import av
import numpy as np


_OCR_ENGINE = None


def _get_ocr():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:
            raise RuntimeError(
                "rapidocr-onnxruntime is required for cross-platform OCR on Windows/Linux; "
                "install via `pip install rapidocr-onnxruntime` or run `scripts/bootstrap.py`"
            ) from exc
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _atomic_write_json(path: Path, payload: dict, *, indent: int | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=indent)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _poly_to_bbox(poly, width: int, height: int, pad: int = 0) -> list[int]:
    xs = [float(pt[0]) for pt in poly]
    ys = [float(pt[1]) for pt in poly]
    x = max(0, int(math.floor(min(xs))) - pad)
    y = max(0, int(math.floor(min(ys))) - pad)
    right = min(width, int(math.ceil(max(xs))) + pad)
    bottom = min(height, int(math.ceil(max(ys))) + pad)
    return [x, y, max(1, right - x), max(1, bottom - y)]


def _parse_ranges(spec: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if not spec:
        return out
    for part in spec.split(","):
        pieces = part.split("-")
        if len(pieces) == 2 and pieces[0].isdigit() and pieces[1].isdigit():
            out.append((int(pieces[0]), int(pieces[1])))
    return out


def _wanted(frame: int, step: int, ranges: list[tuple[int, int]]) -> bool:
    if ranges:
        match = next((r for r in ranges if r[0] <= frame < r[1]), None)
        if match is None:
            return False
        base = match[0]
    else:
        base = 0
    return (frame - base) % step == 0


def scan_text(source: Path, output_json: Path, *, ocr_fn=None) -> dict:
    """Scan every decoded frame of `source` and write the scan_text.swift-compatible JSON."""
    source = Path(source).resolve()
    ocr = ocr_fn or _get_ocr()
    detections: list[dict] = []
    frame_idx = 0
    width = 0
    height = 0
    prev_bgr = None
    prev_items: list[tuple[list[int], str, float]] = []

    with av.open(str(source)) as container:
        video_streams = [s for s in container.streams if s.type == "video"]
        if not video_streams:
            raise RuntimeError(f"No video track: {source}")
        stream = video_streams[0]
        for frame in container.decode(stream):
            bgr = frame.to_ndarray(format="bgr24")
            height, width = int(bgr.shape[0]), int(bgr.shape[1])
            if prev_bgr is not None and bgr.shape == prev_bgr.shape and np.array_equal(bgr, prev_bgr):
                items = prev_items
            else:
                result, _ = ocr(bgr)
                items = []
                for row in result or []:
                    if not row or len(row) < 3:
                        continue
                    poly, text, conf = row[0], str(row[1]), float(row[2])
                    if not text.strip():
                        continue
                    bbox = _poly_to_bbox(poly, width, height, pad=0)
                    if bbox[3] < max(1, int(height * 0.01)):
                        continue
                    items.append((bbox, text, conf))
                prev_bgr = bgr
                prev_items = items
            for bbox, text, conf in items:
                detections.append({
                    "frame": frame_idx,
                    "text": text,
                    "confidence": conf,
                    "bbox": list(bbox),
                })
            frame_idx += 1

    record = {
        "cpu_fallback_frames": 0,
        "type": "lymphloop_text_scan",
        "source": str(source),
        "frame_count": frame_idx,
        "width": width,
        "height": height,
        "detections": detections,
        "engine": "RapidOCR ONNX cross-platform OCR, every frame",
    }
    _atomic_write_json(Path(output_json), record)
    return record


def scan_watermark(
    source: Path,
    output_json: Path,
    source_sha256: str,
    pattern: str = r"(PHOR|HORI|RHOR|MPHO(?!O))",
    target: str = "LYMPHORIA",
    step: int = 1,
    ranges_spec: str = "",
    *,
    ocr_fn=None,
) -> dict:
    """Scan frames of `source` for fuzzy watermark matches (scan_watermark.swift-compatible JSON)."""
    source = Path(source).resolve()
    ocr = ocr_fn or _get_ocr()
    step = max(1, int(step))
    ranges = _parse_ranges(ranges_spec)
    pat_re = re.compile(pattern)
    cursive_re = re.compile(r"L[yу]")

    detections: list[dict] = []
    last_frame = -1
    scanned = 0
    decoded = 0

    with av.open(str(source)) as container:
        video_streams = [s for s in container.streams if s.type == "video"]
        if not video_streams:
            raise RuntimeError(f"No video track: {source}")
        stream = video_streams[0]
        fps = float(stream.average_rate or stream.guessed_rate or 30.0)
        if fps <= 0:
            fps = 30.0
        max_frame = max((r[1] for r in ranges), default=None)
        for idx, frame in enumerate(container.decode(stream)):
            if frame.time is not None:
                fnum = int(round(float(frame.time) * fps))
            else:
                fnum = idx
            last_frame = max(last_frame, fnum)
            decoded += 1
            if max_frame is not None and fnum >= max_frame:
                break
            if not _wanted(fnum, step, ranges):
                continue
            scanned += 1
            bgr = frame.to_ndarray(format="bgr24")
            height, width = int(bgr.shape[0]), int(bgr.shape[1])
            result, _ = ocr(bgr)
            for row in result or []:
                if not row or len(row) < 3:
                    continue
                poly, text, conf = row[0], str(row[1]), float(row[2])
                letters = "".join(c for c in text.upper() if c.isalpha())
                if not pat_re.search(letters):
                    continue
                if cursive_re.search(text):
                    continue
                bbox = _poly_to_bbox(poly, width, height, pad=2)
                detections.append({
                    "frame": fnum,
                    "text": text,
                    "confidence": conf,
                    "bbox": bbox,
                    "classification": "unreviewed",
                })

    record = {
        "cpu_fallback_frames": 0,
        "type": "lymphloop_watermark_scan",
        "target": target,
        "source": {"path": str(source), "sha256": source_sha256},
        "frame_count": last_frame + 1,
        "scanned_frames": scanned,
        "decoded_frames": decoded,
        "step": step,
        "coverage": "every_frame" if (step == 1 and not ranges) else "partial",
        "detections": detections,
        "overlay_classification_reviewed": False,
        "engine": f"RapidOCR ONNX cross-platform OCR, fuzzy {target} match {pattern}, whole-line boxes; detections are candidates, not proof of semantic absence",
    }
    _atomic_write_json(Path(output_json), record, indent=2)
    return record


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("Usage: ocr_scan.py text|watermark ...", file=sys.stderr)
        return 2
    mode, rest = args[0], args[1:]
    if mode == "text":
        if len(rest) != 2:
            print("Usage: ocr_scan.py text SOURCE OUTPUT_JSON", file=sys.stderr)
            return 2
        scan_text(Path(rest[0]), Path(rest[1]))
        return 0
    if mode == "watermark":
        if len(rest) not in (3, 5, 7):
            print("Usage: ocr_scan.py watermark SOURCE OUTPUT_JSON SOURCE_SHA256 [PATTERN TARGET [STEP RANGES]]", file=sys.stderr)
            return 2
        source, out_json, sha = Path(rest[0]), Path(rest[1]), rest[2]
        pattern = rest[3] if len(rest) >= 5 else r"(PHOR|HORI|RHOR|MPHO(?!O))"
        target = rest[4] if len(rest) >= 5 else "LYMPHORIA"
        step = int(rest[5]) if len(rest) == 7 else 1
        ranges_spec = rest[6] if len(rest) == 7 else ""
        scan_watermark(source, out_json, sha, pattern, target, step, ranges_spec)
        return 0
    print(f"Unknown ocr_scan mode: {mode}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
