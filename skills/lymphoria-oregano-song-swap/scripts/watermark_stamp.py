#!/usr/bin/env python3
"""Floating competitor watermark -> white LYMPHLOOP in the delivered film (2026-11-21, ported from lymphloop-swap-claude).

The music-video skill keeps source pixels, so the floating droplet + LYMPHORIA mark stayed in every kept shot. The
swap skill's rule applies unchanged (user 2026-10-25 / 11-20): the same place, the same size and direction, opaque white
LYMPHLOOP over the icon and word, ONE box per fixed place for the whole film, product labels are not watermarks.

  watermark_stamp.py scan --source SOURCE.mp4 --output-dir RUN/watermark            # stored template first (no OCR);
                                                                                     # else OCR places + Flash place check
  watermark_stamp.py stamp --scan RUN/watermark/scan.json --source SOURCE.mp4 --video RUN/recut/strict-recut.mp4 \
      --recut-report RUN/recut/strict-recut-report.json --edit-plan RUN/visual/edit-plan.json \
      --output RUN/recut/branded.mp4 --receipt RUN/recut/branded.json
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import re
import subprocess
import sys

import media_pipeline as media
import watermark_brand as wb
from runtime_state import atomic_json, file_sha256

HERE = Path(__file__).resolve().parent
FADE_PAD, FADE_PAD_S, FADE_GROW = 10, 0.8, 4


def fade_pad_frames(fps):
    return max(FADE_PAD, int(round(FADE_PAD_S * float(Fraction(str(fps))))))


def hard_cuts(video, threshold=0.2):
    info = media.probe(str(video)); fps = float(Fraction(str(info['fps'])))
    r = subprocess.run([media.binary('ffmpeg'), '-v', 'error', '-i', str(video), '-an', '-vf',
                        f"select='gt(scene,{threshold})',metadata=print:file=-", '-f', 'null', '-'], capture_output=True, text=True)
    return sorted({int(round(float(m) * fps)) for m in re.findall(r'pts_time:([0-9.]+)', r.stdout)})


def pad_overlay_fades(detections, frame_count, width, height, pad, target, grow=FADE_GROW, cuts=()):
    """Copied from lymphloop-swap-claude swap.pad_overlay_fades: OCR cannot read the fade-in/out, so every mark is held
    `pad` frames earlier and later (back/forward to a hard cut nearby) and short gaps are bridged."""
    def grown(b):
        x, y = max(0, b[0] - grow), max(0, b[1] - grow)
        return [x, y, min(width, b[0] + b[2] + grow) - x, min(height, b[1] + b[3] + grow) - y]
    def iou(a, b):
        ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
        inter = ix * iy; return inter / max(1, a[2] * a[3] + b[2] * b[3] - inter)
    tracks = []
    for d in sorted((d for d in detections if d.get('classification') == 'floating_overlay' and not d.get('synthetic')
                     and not wb.caption_line(d.get('text', ''))), key=lambda d: d['frame']):
        f, b = d['frame'], d['bbox']
        best = max((t for t in tracks if 0 <= f - max(t) <= pad + 1), key=lambda t: iou(b, t[max(t)][0]), default=None)
        if best is None or iou(grown(b), grown(best[max(best)][0])) <= 0.1:
            best = {}; tracks.append(best)
        best.setdefault(f, []).append(b)
    taken = {}
    for d in detections:
        if d.get('classification') == 'floating_overlay':
            taken.setdefault(d['frame'], []).append(d['bbox'])
    n = 0
    for t in tracks:
        hits = sorted(t); add = {}
        for f, nxt in zip(hits, hits[1:]):
            for g in range(f + 1, nxt): add[g] = ('gap_fill', t[f][0])
        start = max(0, hits[0] - pad); end = min(frame_count, hits[-1] + pad + 1)
        back = [c for c in cuts if hits[0] - 2 * pad <= c < start]
        if back: start = max(back)
        ahead = [c for c in cuts if end < c <= hits[-1] + 2 * pad + 1]
        if ahead: end = min(ahead)
        for g in range(start, hits[0]): add.setdefault(g, ('fade_pad', t[hits[0]][0]))
        for g in range(hits[-1] + 1, end): add.setdefault(g, ('fade_pad', t[hits[-1]][0]))
        for g, (kind, b) in sorted(add.items()):
            bb = grown(b)
            if any(iou(bb, o) > 0.5 for o in taken.get(g, [])): continue
            detections.append({'frame': g, 'text': target, 'confidence': 0.0, 'bbox': bb, 'classification': 'floating_overlay', 'synthetic': kind})
            taken.setdefault(g, []).append(bb); n += 1
    return n


def template_scan(source, out_dir, target, info, pattern):
    """The stored template of this watermark (assets/watermarks, ported from lymphloop-swap-claude 2026-11-21): the six
    fixed places of every LYMPHORIA.CO film matched frame by frame against the mark's strokes, no OCR (10 min film ~25 s
    instead of the OCR passes' tens of minutes). None when no template exists or this film does not carry the mark."""
    import watermark_template as wtpl
    data = wtpl.scan(source, target, out_dir / 'template')
    if data is None:
        if wtpl.available(target):
            print(f'watermark scan: the stored {target} template does not match this film; OCR scan', file=sys.stderr)
        return None
    if data['scanned_frames'] != int(info['frame_count']):
        print(f"watermark scan: template pass decoded {data['scanned_frames']} frames, probe says {info['frame_count']}; OCR scan",
              file=sys.stderr)
        return None
    data.update(type='watermark_scan', target=target, fuzzy_pattern=pattern, source=str(source), source_sha256=file_sha256(source),
                frame_count=int(info['frame_count']))
    atomic_json(out_dir / 'scan.json', data)
    frames = sorted({d['frame'] for d in data['detections']})
    return {'scan': str(out_dir / 'scan.json'), 'method': 'template', 'overlay_frames': len(frames),
            'places': [{'box': p['box'], 'orient': p['orient'], 'frames': p['frames'], 'bursts': p['bursts'],
                        'offset_px': p['offset_px']} for p in data['positions']],
            'scores': data['template']['places']}


def watermark_scanner_cmd(out_dir: Path) -> list[str]:
    """Return command prefix for watermark OCR (macOS Vision binary or cross-platform ocr_scan.py)."""
    import os
    import tempfile
    import caption_clean as cc
    from portable_lock import exclusive_file_lock

    if not cc.use_vision_ocr():
        return [sys.executable, str(HERE / 'ocr_scan.py'), 'watermark']
    binary = out_dir / 'scan_watermark'
    swift = HERE / 'scan_watermark.swift'
    if not binary.is_file() or binary.stat().st_mtime < swift.stat().st_mtime:
        out_dir.mkdir(parents=True, exist_ok=True)
        with exclusive_file_lock(out_dir / '.scan_watermark.lock'):
            if not binary.is_file() or binary.stat().st_mtime < swift.stat().st_mtime:
                fd, tmp_name = tempfile.mkstemp(dir=out_dir, prefix='.scan_watermark.')
                os.close(fd)
                tmp = Path(tmp_name)
                try:
                    subprocess.run(['swiftc', '-O', str(swift), '-o', str(tmp)], check=True)
                    os.replace(tmp, binary)
                finally:
                    if tmp.exists():
                        try:
                            tmp.unlink()
                        except OSError:
                            pass
    return [str(binary)]


def scan(source, out_dir, target='RESILIA', ocr=False):
    source, out_dir = Path(source).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = wb.set_target(target)
    info = media.probe(str(source), include_frames=True)
    if not ocr and (done := template_scan(source, out_dir, target, info, pattern)):
        return done
    W, H = int(info['video']['width']), int(info['video']['height'])
    scanner_cmd = watermark_scanner_cmd(out_dir)
    data = wb.fast_scan(scanner_cmd, source, out_dir / 'scan_parts', file_sha256(source), pattern, target, int(info['frame_count']))
    for d in data.get('detections', []):
        if d.get('classification') in (None, '', 'unreviewed'):
            d['classification'] = 'floating_overlay' if wb.is_watermark_text(d.get('text', '')) else 'printed_label_keep'
        if d['classification'] == 'floating_overlay' and not d.get('icon_box'):
            d['bbox'] = wb.with_icon(d); d['icon_box'] = True
    edge = wb.edge_scan(source, out_dir / 'edge_scan.json', out_dir / 'edge_work')
    data['detections'] += [{**d, 'classification': 'floating_overlay', 'icon_box': True} for d in edge['detections']]
    for d in data['detections']:
        x, y, w, h = d['bbox']; x, y = max(0, min(W - 1, x)), max(0, min(H - 1, y))
        d['bbox'] = [x, y, max(1, min(W - x, w)), max(1, min(H - y, h))]
    places = wb.find_places(data['detections'], source, W, H)
    if places:
        wb.classify_places(places, source, data['detections'], out_dir)
        everything = places
        places, relabelled = wb.drop_print_places(data['detections'], places)
        data['place_check'] = {'places': [{k: p.get(k) for k in ('id', 'box', 'vertical', 'frames', 'kind', 'kind_reason')} for p in everything],
                               'watermark_places': len(places), 'reads_relabelled_as_print': relabelled}
    data['positions'] = places
    if places:
        pos = wb.position_scan(source, places, out_dir / 'position_scan')
        have = {(d['frame'], tuple(d['bbox'])) for d in data['detections']}
        data['detections'] += [{**d, 'classification': 'floating_overlay', 'icon_box': True}
                               for d in pos['detections'] if (d['frame'], tuple(d['bbox'])) not in have]
    pad = fade_pad_frames(info['fps'])
    added = pad_overlay_fades(data['detections'], int(info['frame_count']), W, H, pad, target, cuts=hard_cuts(source))
    data.update(type='watermark_scan', target=target, fuzzy_pattern=pattern, source=str(source), source_sha256=file_sha256(source),
                frame_count=int(info['frame_count']), fade_pad={'frames': pad, 'added_boxes': added}, method='ocr')
    atomic_json(out_dir / 'scan.json', data)
    frames = sorted({d['frame'] for d in data['detections'] if d['classification'] == 'floating_overlay'})
    return {'scan': str(out_dir / 'scan.json'), 'method': 'ocr', 'overlay_frames': len(frames),
            'places': [{'box': p['box'], 'vertical': p['vertical'], 'kind': p.get('kind'), 'frames': p['frames']} for p in places],
            'printed_places_dropped': data.get('place_check', {}).get('reads_relabelled_as_print')}


def timeline(source_info, video_info, recut_report, edit_plan, fps):
    """Source -> delivered-film frame map: the graft recut keeps the source timeline minus deletion cuts
    (kept_frame_ranges); replaced spans of the visual master are generated pictures."""
    replaced = [(round(float(r['source_start']) * fps), round(float(r['source_end']) * fps))
                for r in (edit_plan or {}).get('replacements', [])]
    ranges = recut_report.get('kept_frame_ranges') or [[0, int(video_info['frame_count'])]]
    segments, out = [], 0
    for a, b in ranges:
        cuts = sorted({a, b, *[x for r in replaced for x in r if a < x < b]})
        for lo, hi in zip(cuts, cuts[1:]):
            generated = any(r0 <= lo and hi <= r1 for r0, r1 in replaced)
            segments.append({'source_in': lo, 'source_out': hi, 'out_in': out, 'out_out': out + hi - lo,
                             'picture_id': 'generated' if generated else None})
            out += hi - lo
    if out != int(video_info['frame_count']):
        raise SystemExit(f'timeline maps {out} frames but the film has {video_info["frame_count"]}')
    return {'segments': segments, 'width': int(video_info['video']['width']), 'height': int(video_info['video']['height'])}


def plan_for(scan_path, source, kept_frame_ranges, width, height, edit_plan=None, work=None):
    """Per OUTPUT frame stamp plan for a film cut from the source by `kept_frame_ranges` (no video needed: the single
    encode of render_graft_recut.py applies it with watermark_brand.apply_stamps)."""
    data = json.loads(Path(scan_path).read_text(encoding='utf-8'))
    wb.set_target(data.get('target') or 'RESILIA')
    if data.get('source_sha256') != file_sha256(source):
        raise SystemExit('scan belongs to another source')
    src_info = media.probe(str(source), include_frames=True)
    fps = float(Fraction(src_info['fps']))
    out_frames = sum(b - a for a, b in kept_frame_ranges)
    vid_info = {'frame_count': out_frames, 'video': {'width': width, 'height': height}}
    tl = timeline(src_info, vid_info, {'kept_frame_ranges': kept_frame_ranges},
                  json.loads(Path(edit_plan).read_text(encoding='utf-8')) if edit_plan else None, fps)
    source_plan = wb.plan(data, width, height)
    if source_plan['frames']:
        wb.orient_tracks(source_plan, source, Path(work or Path(scan_path).parent))
    plan = wb.plan({'detections': wb.remap_source_stamps(source_plan, tl)}, width, height, smooth=0)
    wb.fix_stamps(plan, data.get('positions') or [])
    return plan


def stamp(scan_path, source, video, recut_report, edit_plan, output, receipt):
    """Stand-alone: stamp an already cut film (its own encode)."""
    vid_info = media.probe(str(video), include_frames=True)
    W, H = int(vid_info['video']['width']), int(vid_info['video']['height'])
    ranges = json.loads(Path(recut_report).read_text()).get('kept_frame_ranges') or [[0, int(vid_info['frame_count'])]]
    plan = plan_for(scan_path, source, ranges, W, H, edit_plan, Path(scan_path).parent)
    atomic_json(Path(output).with_suffix('.plan.json'), plan)
    if not plan['frames']:
        rec = {'skipped': 'no floating watermark', 'output': None}
        atomic_json(receipt, rec); return rec
    rec = wb.stamp(video, plan, output, receipt)
    rec.update(scan_sha256=file_sha256(scan_path), recut_report_sha256=file_sha256(recut_report))
    atomic_json(receipt, rec)
    return {k: rec[k] for k in ('stamped_frames', 'tracks', 'verification')}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='cmd', required=True)
    a = s.add_parser('scan'); a.add_argument('--source', type=Path, required=True); a.add_argument('--output-dir', type=Path, required=True)
    a.add_argument('--target', default='RESILIA')
    a.add_argument('--ocr-scan', action='store_true', help='OCR the film even when a stored template of this watermark exists')
    b = s.add_parser('stamp')
    for name in ('--scan', '--source', '--video', '--recut-report', '--output', '--receipt'):
        b.add_argument(name, type=Path, required=True)
    b.add_argument('--edit-plan', type=Path)
    x = p.parse_args()
    if x.cmd == 'scan':
        result = scan(x.source, x.output_dir, x.target, x.ocr_scan)
    else:
        result = stamp(x.scan, x.source, x.video, x.recut_report, x.edit_plan, x.output, x.receipt)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
