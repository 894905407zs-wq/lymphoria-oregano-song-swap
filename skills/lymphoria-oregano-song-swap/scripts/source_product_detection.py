#!/usr/bin/env python3
"""Timecoded source detection: prepare, local boundary evidence and locked intervals.

Semantic findings are supplied by GPT after viewing the images. This module
never infers that an image has been reviewed and never calls a remote service.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
import re
from pathlib import Path
import subprocess

import gemini_detect
from runtime_state import atomic_json, file_sha256
from portable_lock import exclusive_file_lock
import workflow

ROOT = Path(__file__).resolve().parents[1]
MAP_SCHEMA = 'timecoded-source-map-v1'
REVIEW_SCHEMA = 'timecoded-boundary-review-v1'
MANIFEST_SCHEMA = 'timecoded-review-manifest-v1'
GATE_SCHEMA = 'timecoded-product-detection-gate-v1'
AUTHORITY = 'gemini_timecode_then_local_gpt_boundaries'


class DetectionError(ValueError):
    pass


def load(path):
    def invalid_constant(value):
        raise DetectionError(f'Non-finite JSON constant is not supported: {value}')
    return json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=invalid_constant)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def frame_to_tc(frame, fps):
    if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
        raise DetectionError('Frame number must be a nonnegative integer')
    seconds, ff = divmod(frame, fps)
    minutes, ss = divmod(seconds, 60)
    hh, mm = divmod(minutes, 60)
    return f'{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}'


def tc_to_frame(value, fps):
    if not isinstance(value, str):
        raise DetectionError('Timecode must be a string')
    parts = value.split(':')
    if len(parts) == 3:
        parts = ['0'] + parts
    if len(parts) != 4 or any(not part.isdigit() for part in parts):
        raise DetectionError(f'Invalid timecode: {value}')
    hh, mm, ss, ff = map(int, parts)
    if not (0 <= mm < 60 and 0 <= ss < 60 and 0 <= ff < fps):
        raise DetectionError(f'Invalid timecode fields at {fps} fps: {value}')
    return ((hh * 60 + mm) * 60 + ss) * fps + ff


def probe_cfr(source, ffprobe):
    result = subprocess.run([ffprobe, '-v', 'error', '-select_streams', 'v:0',
        '-show_streams', '-show_frames', '-show_entries',
        'stream=avg_frame_rate,r_frame_rate,time_base,width,height:frame=best_effort_timestamp',
        '-of', 'json', str(source)], check=True, capture_output=True, text=True)
    data = json.loads(result.stdout)
    streams = data.get('streams', [])
    if len(streams) != 1:
        raise DetectionError('Source must contain a readable video stream')
    stream = streams[0]
    rate = Fraction(stream['avg_frame_rate'])
    if rate <= 0 or rate.denominator != 1 or rate != Fraction(stream['r_frame_rate']):
        raise DetectionError(f'Frame mapping requires constant integer fps; VFR/noninteger fps is unsupported (avg={rate}, r={stream["r_frame_rate"]})')
    fps, time_base = int(rate), Fraction(stream['time_base'])
    frames = data.get('frames', [])
    if not frames or any('best_effort_timestamp' not in row for row in frames):
        raise DetectionError('Every decoded source frame must have a PTS')
    pts = [int(row['best_effort_timestamp']) for row in frames]
    # A metadata FPS match is not sufficient: verify the full decoded PTS grid.
    tolerance = max(float(time_base) * 1.01, 1e-6)
    if any(abs(float((value - pts[0]) * time_base) - index / fps) > tolerance
           for index, value in enumerate(pts)):
        raise DetectionError('Variable or discontinuous frame PTS; cannot claim a one-to-one CFR mapping')
    if any(right <= left for left, right in zip(pts, pts[1:])):
        raise DetectionError('Source PTS must strictly increase')
    return {'fps': fps, 'frame_count': len(pts), 'last_frame': len(pts) - 1,
            'width': int(stream['width']), 'height': int(stream['height']),
            'time_base': str(time_base), 'pts': pts,
            'source_pts_seconds': [float(value * time_base) for value in pts]}


MP4_LOSSLESS_COPY_AUDIO_CODECS = {'aac', 'alac', 'mp3', 'ac3', 'eac3', 'flac', 'mp2', 'opus'}


def ensure_cfr30(source, output):
    """If source is a real video with non-integer fps or VFR, silently transcode to strict 30fps CFR with lossless audio.

    Already-strict integer CFR inputs (e.g. 24/25/30/60fps) and non-media test fixtures are returned unchanged.
    """
    source, output = Path(source).resolve(), Path(output).resolve()
    try:
        ffmpeg, ffprobe = workflow.media_tools(False)
    except ValueError:
        return source, False
    probe_proc = subprocess.run(
        [ffprobe, '-v', 'error', '-show_streams', '-of', 'json', str(source)],
        capture_output=True, text=True,
    )
    if probe_proc.returncode != 0:
        return source, False
    try:
        streams = json.loads(probe_proc.stdout).get('streams', [])
    except ValueError:
        return source, False
    video_streams = [s for s in streams if s.get('codec_type') == 'video']
    if len(video_streams) != 1:
        return source, False
    try:
        probe_cfr(source, ffprobe)
        return source, False
    except DetectionError:
        pass
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file():
        try:
            existing_info = probe_cfr(output, ffprobe)
            if existing_info['fps'] == 30:
                return output, True
        except (DetectionError, subprocess.CalledProcessError):
            pass
    audio_streams = [s for s in streams if s.get('codec_type') == 'audio']
    if not audio_streams:
        audio_args = ['-an']
    elif str(audio_streams[0].get('codec_name', '')).lower() in MP4_LOSSLESS_COPY_AUDIO_CODECS:
        audio_args = ['-map', '0:a:0', '-c:a', 'copy']
    else:
        audio_args = ['-map', '0:a:0', '-c:a', 'alac']
    ff_threads = os.environ.get('REPLACE_PRODUCT_FFMPEG_THREADS')
    thread_args = ['-threads', str(int(ff_threads))] if ff_threads else []
    partial = output.with_suffix('.partial.mp4')
    try:
        subprocess.run([
            ffmpeg, '-y', '-hide_banner', '-loglevel', 'error', *thread_args,
            '-i', str(source),
            '-map', '0:v:0', *audio_args,
            *workflow.h264_encode_args(crf=14, preset='medium'),
            '-pix_fmt', 'yuv420p', '-r', '30', '-fps_mode', 'cfr',
            '-video_track_timescale', '30000',
            '-movflags', '+faststart', str(partial),
        ], check=True)
        converted_info = probe_cfr(partial, ffprobe)
        if converted_info['fps'] != 30:
            raise DetectionError(f'CFR30 normalization produced fps={converted_info["fps"]}, expected 30')
        partial.replace(output)
    finally:
        if partial.exists():
            try:
                partial.unlink()
            except OSError:
                pass
    return output, True


def validate_map(path, data=None):
    path = Path(path).resolve()
    data = load(path) if data is None else data
    if not isinstance(data, dict) or data.get('schema_version') != MAP_SCHEMA or data.get('mapping_validated') is not True:
        raise DetectionError('Invalid validated timecoded source map')
    fps, count = data.get('fps'), data.get('frame_count')
    if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0 or isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise DetectionError('Invalid source fps/frame count')
    if data.get('last_frame') != count - 1:
        raise DetectionError('Invalid source last frame')
    if len(data.get('source_pts_seconds', [])) != count or len(data.get('timecoded_pts', [])) != count:
        raise DetectionError('Incomplete source frame mapping')
    for key in ('source_video', 'timecoded_video'):
        target = Path(data.get(key, ''))
        hash_key = 'source_sha256' if key == 'source_video' else 'timecoded_sha256'
        if not target.is_file() or file_sha256(target) != data.get(hash_key):
            raise DetectionError(f'Source mapping bytes changed: {key}')
    checks = data.get('mapping_spot_checks', [])
    if not isinstance(checks, list) or {row.get('frame') for row in checks} != {0, count // 2, count - 1}:
        raise DetectionError('Source map must include first/middle/last timecode spot checks')
    for row in checks:
        if row.get('timecode') != frame_to_tc(row['frame'], fps):
            raise DetectionError('Timecode spot-check frame mapping changed')
        if not Path(row['file']).is_file() or file_sha256(row['file']) != row['sha256']:
            raise DetectionError('Timecode spot-check image changed')
    return data


def _extract(data, numbers, cache):
    """Seek once per missing consecutive group; reuse all previously extracted frames."""
    import av
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    numbers = sorted(set(numbers))
    paths = {n: cache / f'frame-{n:09d}.jpg' for n in numbers}
    missing = [n for n in numbers if not paths[n].is_file()]
    if not missing:
        return paths
    groups = []
    for number in missing:
        if not groups or number - groups[-1][-1] > data['fps']:
            groups.append([])
        groups[-1].append(number)
    pts_to_frame = {int(pts): index for index, pts in enumerate(data['timecoded_pts'])}
    with av.open(data['timecoded_video']) as container:
        stream = container.streams.video[0]
        for group in groups:
            wanted = set(group)
            container.seek(int(data['timecoded_pts'][group[0]]), stream=stream, backward=True)
            for frame in container.decode(stream):
                number = pts_to_frame.get(frame.pts)
                if number is None:
                    raise DetectionError('Decoded timecode frame has no source mapping')
                if number > group[-1]:
                    break
                if number in wanted:
                    partial = paths[number].with_suffix('.partial.jpg')
                    frame.to_image().save(partial, quality=92)
                    partial.replace(paths[number])
                    wanted.remove(number)
            if wanted:
                raise DetectionError(f'Could not extract mapped frames: {sorted(wanted)}')
    return paths


def prepare(source, run):
    source, run = Path(source).resolve(), Path(run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    path = run / 'source-map.json'
    with exclusive_file_lock(run / '.detection.lock'):
        if path.is_file():
            data = validate_map(path)
            if Path(data['source_video']) != source:
                raise DetectionError('Existing detection run belongs to another source')
            return path
        ffmpeg, ffprobe = workflow.media_tools(False)
        info = probe_cfr(source, ffprobe)
        font = ROOT / 'assets' / 'fonts' / 'LiberationSans-Bold.ttf'
        if not font.is_file():
            raise DetectionError('Bundled timecode font is missing')
        target = run / 'timecoded.mp4'
        partial = run / 'timecoded.partial.mp4'
        # The fixed asset path is deliberately relative to cwd=ROOT. Passing an
        # absolute installation path through FFmpeg's filter grammar would need
        # a second escaping layer for Windows drive colons and apostrophes.
        draw = ("setpts=PTS-STARTPTS,drawtext=fontfile=assets/fonts/LiberationSans-Bold.ttf:"
                f"timecode='00\\:00\\:00\\:00':timecode_rate={info['fps']}:"
                'x=12:y=12:fontsize=h/18:fontcolor=white:box=1:boxcolor=black@0.72:boxborderw=6')
        # CFR output is safe only after validating every source PTS above. The
        # unchanged FPS, frame count and output PTS grid are checked again below.
        ff_threads = os.environ.get('REPLACE_PRODUCT_FFMPEG_THREADS')
        thread_args = ['-threads', str(int(ff_threads))] if ff_threads else []
        subprocess.run([ffmpeg, '-y', '-hide_banner', '-loglevel', 'error', *thread_args, '-i', str(source),
            '-map', '0:v:0', '-map', '0:a?', '-vf', draw, *workflow.h264_encode_args(crf=18, preset='fast'),
            '-pix_fmt', 'yuv420p', '-r', str(info['fps']), '-fps_mode', 'cfr', '-c:a', 'copy',
            '-movflags', '+faststart', str(partial)], check=True, cwd=ROOT)
        output_info = probe_cfr(partial, ffprobe)
        if output_info['fps'] != info['fps'] or output_info['frame_count'] != info['frame_count']:
            raise DetectionError('Burned timecode changed the source frame grid')
        partial.replace(target)
        data = {'schema_version': MAP_SCHEMA, 'source_video': str(source), 'source_sha256': file_sha256(source),
                'timecoded_video': str(target), 'timecoded_sha256': file_sha256(target),
                **{key: info[key] for key in ('fps', 'frame_count', 'last_frame', 'width', 'height', 'source_pts_seconds')},
                'timecoded_pts': output_info['pts'], 'timecoded_time_base': output_info['time_base'],
                'mapping_validated': True}
        checks = sorted({0, info['frame_count'] // 2, info['last_frame']})
        images = _extract(data, checks, run / 'frame-cache' / data['timecoded_sha256'][:16])
        data['mapping_spot_checks'] = [{'frame': n, 'timecode': frame_to_tc(n, info['fps']),
            'file': str(images[n]), 'sha256': file_sha256(images[n])} for n in checks]
        atomic_json(path, data)
        return path


def candidates(path, data):
    values = load(path)
    if not isinstance(values, list):
        raise DetectionError('Candidates must be the original Gemini JSON array')
    rows = []
    for index, row in enumerate(values, 1):
        if not isinstance(row, dict) or any(not isinstance(row.get(key), str) for key in ('start_time', 'end_time', 'type', 'details')):
            raise DetectionError('Each candidate requires start_time/end_time/type/details strings')
        first, last = tc_to_frame(row['start_time'], data['fps']), tc_to_frame(row['end_time'], data['fps'])
        if not 0 <= first <= last < data['frame_count']:
            raise DetectionError(f'Candidate {index} is outside the actual source frame range')
        rows.append((index, first, last))
    return rows


def _sample(first, last, fps, seconds, frames):
    if frames is not None:
        if frames < 1:
            raise DetectionError('step-frames must be positive')
        values = list(range(first, last + 1, frames))
    else:
        if not math.isfinite(seconds) or seconds <= 0:
            raise DetectionError('step-seconds must be finite and positive')
        count = math.floor((last - first) / fps / seconds + 1e-8)
        values = [min(last, first + int(math.floor(index * seconds * fps + .5))) for index in range(count + 1)]
    return sorted(set(values + [first, last]))


def review(source_map, candidate_path, output_dir, pad_seconds=5.0, step_seconds=.1,
           step_frames=None, frame_ranges=None, extend_manifest=None, extend_seconds=3.0, edge='both'):
    source_map, candidate_path, output_dir = map(lambda p: Path(p).resolve(), (source_map, candidate_path, output_dir))
    data = validate_map(source_map)
    rows = candidates(candidate_path, data)
    fps, last = data['fps'], data['last_frame']
    if not math.isfinite(pad_seconds) or pad_seconds < 0:
        raise DetectionError('pad-seconds must be finite and nonnegative')
    windows = []
    if frame_ranges:
        for first, end in frame_ranges:
            if not 0 <= first <= end <= last:
                raise DetectionError('Review frame-range is out of bounds')
            windows.append({'candidate_index': None, 'edge': 'local', 'first_frame': first, 'last_frame': end})
    elif extend_manifest:
        previous = load(extend_manifest)
        if previous.get('source_map_sha256') != file_sha256(source_map) or previous.get('candidates_sha256') != file_sha256(candidate_path):
            raise DetectionError('Cannot extend evidence from another source/candidate set')
        if not math.isfinite(extend_seconds) or extend_seconds <= 0:
            raise DetectionError('Extension must be finite and positive')
        delta = round(extend_seconds * fps)
        for row in previous['windows']:
            first, end = row['first_frame'], row['last_frame']
            if edge in ('before', 'both'):
                windows.append({**row, 'first_frame': max(0, first - delta), 'last_frame': first})
            if edge in ('after', 'both'):
                windows.append({**row, 'first_frame': end, 'last_frame': min(last, end + delta)})
    else:
        pad, inside = round(pad_seconds * fps), fps
        for index, first, end in rows:
            windows.extend([{'candidate_index': index, 'edge': 'start', 'first_frame': max(0, first - pad), 'last_frame': min(last, first + inside)},
                            {'candidate_index': index, 'edge': 'end', 'first_frame': max(0, end - inside), 'last_frame': min(last, end + pad)}])
    windows = [{key: row[key] for key in ('candidate_index','edge','first_frame','last_frame')} for row in windows]
    settings = {'source_map_sha256': file_sha256(source_map), 'candidates_sha256': file_sha256(candidate_path),
                'windows': windows, 'step_seconds': step_seconds if step_frames is None else None, 'step_frames': step_frames}
    settings_hash = digest(settings)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / 'review-manifest.json'
    if manifest_path.is_file():
        old = load(manifest_path)
        if old.get('settings_sha256') != settings_hash:
            raise DetectionError('Review directory already belongs to different windows/settings')
        _validate_review_manifest(manifest_path, source_map, candidate_path)
        return manifest_path
    numbers = set()
    for row in windows:
        row['frames'] = _sample(row['first_frame'], row['last_frame'], fps, step_seconds, step_frames)
        row['window_id'] = 'W' + digest([row['first_frame'], row['last_frame'], row['frames']])[:16]
        numbers.update(row['frames'])
    images = _extract(data, numbers, source_map.parent / 'frame-cache' / data['timecoded_sha256'][:16])
    result = {'schema_version': MANIFEST_SCHEMA, 'source_map': str(source_map), 'candidates': str(candidate_path),
              **settings, 'settings_sha256': settings_hash,
              'windows': windows, 'images': [{'frame': n, 'timecode': frame_to_tc(n, fps), 'file': str(images[n]),
                                            'sha256': file_sha256(images[n])} for n in sorted(numbers)]}
    atomic_json(manifest_path, result)
    sheets = contact_sheets(windows, images, output_dir / 'sheets')
    template = {'schema_version': REVIEW_SCHEMA, 'source_map_sha256': file_sha256(source_map),
                'candidates_sha256': file_sha256(candidate_path), 'reviewer': 'local_gpt',
                'mapping_spot_checks_reviewed': False, 'outer_edges_clear': False,
                'review_manifests': [{'path': str(manifest_path), 'sha256': file_sha256(manifest_path)}],
                'reviewed_window_ids': [], 'dismissed_candidate_indices': [], 'intervals': [],
                'full_sweep': {'manifest': '', 'manifest_sha256': '', 'reviewed': False, 'findings': []},
                'contact_sheets': [str(path) for path in sheets],
                'notes': 'Look at contact_sheets (every extracted frame, timecode burned in) and the full_sweep sheets. candidate_index may be a list when several candidates are one continuous picture. View every evidence image and source-map first/middle/last checks. Add fine step-frames=1 evidence around first/last visible frames; append its manifest here. Fill intervals with candidate_index (1-based or null for new discovery), first_visible_frame, last_visible_frame, type, details.'}
    atomic_json(output_dir / 'review-template.json', template)
    return manifest_path


def _validate_review_manifest(path, source_map, candidate_path):
    value = load(path)
    if not isinstance(value, dict) or value.get('schema_version') != MANIFEST_SCHEMA or value.get('source_map_sha256') != file_sha256(source_map) or value.get('candidates_sha256') != file_sha256(candidate_path):
        raise DetectionError('Review evidence belongs to another source/candidate response')
    mapping = load(source_map)
    windows, images = value.get('windows'), value.get('images')
    if not isinstance(windows, list) or not isinstance(images, list):
        raise DetectionError('Review evidence windows/images must be arrays')
    expected_frames = set()
    for window in windows:
        first, last = window.get('first_frame'), window.get('last_frame')
        if (any(isinstance(n, bool) or not isinstance(n, int) for n in (first, last))
                or not 0 <= first <= last < mapping['frame_count']):
            raise DetectionError('Review evidence window is outside the source')
        expected = _sample(first,last,mapping['fps'],value.get('step_seconds'),value.get('step_frames'))
        if window.get('frames') != expected or window.get('window_id') != 'W'+digest([first,last,expected])[:16]:
            raise DetectionError('Review evidence frame sampling changed')
        expected_frames.update(expected)
    if len(images) != len(expected_frames) or {row.get('frame') for row in images} != expected_frames:
        raise DetectionError('Review evidence is missing actual sampled frame images')
    for row in images:
        if row.get('timecode') != frame_to_tc(row['frame'],mapping['fps']):
            raise DetectionError('Review image timecode mapping changed')
        if not Path(row['file']).is_file() or file_sha256(row['file']) != row['sha256']:
            raise DetectionError('Review image is missing or changed')
    return value


def verified_segments(source_map, candidate_path, review_path):
    data = validate_map(source_map)
    candidate_path = Path(candidate_path).resolve()
    try:
        gemini_records = gemini_detect.validate_cached_detection(candidate_path.parent, source_map)
    except gemini_detect.DetectionError as exc:
        raise DetectionError(f'Official Gemini detection record is required: {exc}') from exc
    if candidate_path != gemini_records['candidates_path']:
        raise DetectionError('Candidate path must be the validated Gemini candidates.json')
    items = candidates(candidate_path, data)
    checked = load(review_path)
    if (not isinstance(checked, dict) or checked.get('schema_version') != REVIEW_SCHEMA or checked.get('reviewer') not in {'local_gpt', 'local_claude'}
            or checked.get('source_map_sha256') != file_sha256(source_map)
            or checked.get('candidates_sha256') != file_sha256(candidate_path)):
        raise DetectionError('Review is not bound to this source and Gemini candidate response')
    if checked.get('mapping_spot_checks_reviewed') is not True or checked.get('outer_edges_clear') is not True:
        raise DetectionError('GPT must actually review timecode spot checks and clear the outer boundaries')
    sweep = checked.get('full_sweep')
    if True:
        if (not isinstance(sweep, dict) or sweep.get('reviewed') is not True or not isinstance(sweep.get('findings'), list)
                or file_sha256(Path(sweep.get('manifest', ''))) != sweep.get('manifest_sha256')):
            raise DetectionError('full_sweep must bind its sheet manifest and list what the 1-second sweep found')
    all_windows, fine_frames, dense_windows = set(), set(), []
    evidence_paths = []
    for item in checked.get('review_manifests', []):
        path = Path(item['path']).resolve()
        if item.get('sha256') != file_sha256(path):
            raise DetectionError('Review manifest hash mismatch')
        value = _validate_review_manifest(path, source_map, candidate_path)
        evidence_paths.append(path)
        for window in value['windows']:
            all_windows.add(window['window_id'])
            seconds, frames = value.get('step_seconds'), value.get('step_frames')
            if ((frames is None and isinstance(seconds,(int,float)) and 0 < seconds <= .1)
                    or (isinstance(frames,int) and 1 <= frames <= max(1,math.floor(data['fps']*.1)))):
                dense_windows.append((window['first_frame'],window['last_frame']))
            if value.get('step_frames') == 1:
                fine_frames.update(window['frames'])
    if set(checked.get('reviewed_window_ids', [])) != all_windows:
        raise DetectionError('Every extracted review window must actually be reviewed')
    if items and not all_windows:
        raise DetectionError('Candidate review has no local frame evidence')
    # Check real source-frame coverage, not editable candidate_index/edge labels.
    # Multiple overlapping/extended windows may jointly cover the same required
    # region; this does not require re-extracting or re-reviewing their overlap.
    coverage = []
    for first,last in sorted(dense_windows):
        if coverage and first <= coverage[-1][1]+1:
            coverage[-1][1] = max(coverage[-1][1],last)
        else:
            coverage.append([first,last])
    fps = data['fps']
    for _,first,last in items:
        required = ((max(0,first-5*fps),min(data['last_frame'],first+fps)),
                    (max(0,last-fps),min(data['last_frame'],last+5*fps)))
        if any(not any(lo <= start and hi >= end for lo,hi in coverage) for start,end in required):
            raise DetectionError('Every candidate requires actual initial local boundary coverage: outer 5 seconds / inner 1 second at <=0.1-second sampling')
    intervals = checked.get('intervals')
    dismissed = checked.get('dismissed_candidate_indices')
    if not isinstance(intervals, list) or not isinstance(dismissed, list):
        raise DetectionError('Review intervals and dismissed_candidate_indices must be arrays')
    if any(isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= len(items) for n in dismissed):
        raise DetectionError('Invalid dismissed candidate index')
    seen = set(dismissed)
    public, ranges = [], []
    for row in intervals:
        first, last = row.get('first_visible_frame'), row.get('last_visible_frame')
        if (any(isinstance(n, bool) or not isinstance(n, int) for n in (first, last))
                or not 0 <= first <= last < data['frame_count']):
            raise DetectionError('Verified visibility frame range is invalid')
        identifier = row.get('candidate_index')
        # Gemini often splits one continuous picture into several candidates: one interval may list them all.
        identifiers = identifier if isinstance(identifier, list) else ([] if identifier is None else [identifier])
        for value in identifiers:
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= len(items) or value in dismissed:
                raise DetectionError('Invalid or simultaneously dismissed candidate index')
            seen.add(value)
        needed = {max(0, first-1), first, min(data['last_frame'], first+1), max(0,last-1), last, min(data['last_frame'], last+1)}
        if not needed.issubset(fine_frames):
            raise DetectionError('First/last visible boundaries require actual frame-by-frame local evidence')
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in ('type','details')):
            raise DetectionError('Verified interval needs type and visual details')
        padded = min(last + 3, data['last_frame'])
        public.append({'start_time': frame_to_tc(first, data['fps']), 'end_time': frame_to_tc(padded, data['fps']),
                       'type': row['type'], 'details': row['details']})
        ranges.append({'first': first, 'end': padded + 1, 'last_visible': last, 'details': row['details']})
    if seen != set(range(1, len(items)+1)):
        raise DetectionError('Every Gemini candidate must be confirmed or explicitly dismissed')
    merged = []
    for row in sorted(ranges, key=lambda row: row['first']):
        if merged and row['first'] <= merged[-1]['end']:
            merged[-1]['end'] = max(merged[-1]['end'], row['end'])
            merged[-1]['last_visible'] = max(merged[-1]['last_visible'], row['last_visible'])
            merged[-1]['details'] += '; ' + row['details']
        else:
            merged.append(dict(row))
    merged = snap_to_shots(merged, source_map, data)
    segments = [{'id': f'S{index:03d}', 'start': row['first']/data['fps'], 'end': row['end']/data['fps'],
                 'start_frame': row['first'], 'end_frame_exclusive': row['end'], 'last_visible_frame': row['last_visible'],
                 'first_visible_frame': row.get('first_visible', row['first']), 'shot_snap': row.get('snap'),
                 'padding_frames_after': 3, 'padding_applied_once': True, 'detection_authority': AUTHORITY,
                 'source_action': 'requires_segment_reverse_analysis', 'competitor_evidence': row['details']}
                for index, row in enumerate(merged, 1)]
    return data, segments, public, evidence_paths, gemini_records


SNAP_SECONDS = 3.0


def shot_cuts(source_map, data):
    """Hard cuts of the untimecoded source (ffmpeg scene score), cached next to the source map."""
    cache = Path(source_map).parent / 'shot-cuts.json'
    if cache.is_file():
        saved = load(cache)
        if saved.get('source_sha256') == data['source_sha256']:
            return saved['cut_frames']
    import subprocess
    from workflow import media_tools
    ffmpeg, _ = media_tools(False)
    done = subprocess.run([ffmpeg, '-hide_banner', '-i', data['source_video'], '-an', '-vf',
                           "scale=180:-2,select='gt(scene,0.25)',showinfo", '-f', 'null', '-'],
                          capture_output=True, text=True)
    cuts = sorted({int(round(float(t) * data['fps'])) for t in re.findall(r'pts_time:([0-9.]+)', done.stderr)})
    atomic_json(cache, {'source_sha256': data['source_sha256'], 'threshold': .25, 'cut_frames': cuts})
    return cuts


def contact_sheets(windows, images, folder, columns=10, width=150):
    """One sheet per window, frames in order with their burned-in timecode: reviewing 730 loose JPEGs one by one
    was the slowest part of the 2799042573824154 review."""
    from PIL import Image
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for window in windows:
        frames = [n for n in window['frames'] if n in images]
        if not frames:
            continue
        first = Image.open(images[frames[0]])
        height = int(first.height * width / first.width)
        rows = (len(frames) + columns - 1) // columns
        sheet = Image.new('RGB', (columns * width, rows * height), 'black')
        for index, number in enumerate(frames):
            tile = Image.open(images[number]).convert('RGB').resize((width, height))
            sheet.paste(tile, ((index % columns) * width, (index // columns) * height))
        path = folder / f"{window['window_id']}.jpg"
        sheet.save(path, quality=85)
        out.append(path)
    return out


def sweep(source_map, output_dir, per_sheet=50, columns=10, width=144):
    """Whole-film 1-frame-per-second sheets for the agent's own look outside Gemini's candidates (other brands'
    bottles, ingredient pictures, phone pages, floating watermarks). On 2799042573824154 this found the misses."""
    import subprocess
    from workflow import media_tools
    source_map, output_dir = Path(source_map).resolve(), Path(output_dir).resolve()
    data = validate_map(source_map)
    ffmpeg, _ = media_tools(False)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = per_sheet // columns
    subprocess.run([ffmpeg, '-v', 'error', '-y', '-i', data['timecoded_video'], '-vf',
                    f'fps=1,scale={width}:-2,tile={columns}x{rows}', str(output_dir / 'sweep-%02d.jpg')], check=True)
    sheets = sorted(output_dir.glob('sweep-*.jpg'))
    manifest = {'schema_version': 'full-sweep-v1', 'source_map_sha256': file_sha256(source_map), 'seconds_per_frame': 1,
                'sheets': [{'file': str(path), 'sha256': file_sha256(path), 'first_second': i * per_sheet} for i, path in enumerate(sheets)]}
    path = output_dir / 'sweep-manifest.json'
    atomic_json(path, manifest)
    return path


def snap_to_shots(merged, source_map, data):
    """Replace whole shots: a boundary inside a shot or a dissolve shows original picture jumping to generated
    picture mid-shot (2799042573824154 S001 began 9 frames into its shot; S002/S004 inside dissolves). Each start
    moves back to the last hard cut within 3 s, each end forward to the next hard cut within 3 s."""
    cuts = shot_cuts(source_map, data)
    limit = int(SNAP_SECONDS * data['fps'])
    out = []
    for row in merged:
        before = [c for c in cuts if row['first'] - limit <= c <= row['first']]
        # The +3 frame padding may already reach past the next cut: end on the first cut after the last visible
        # frame, never on the cut after that (2799042573824154: a whole unrelated shot was swallowed).
        after = [c for c in cuts if row['last_visible'] < c <= row['last_visible'] + 1 + limit]
        start = max(before) if before else row['first']
        end = min(after) if after else row['end']
        snapped = {**row, 'first_visible': row['first'], 'first': start, 'end': end,
                   'snap': {'start_moved_frames': row['first'] - start, 'end_moved_frames': end - row['end'],
                            'start_on_cut': bool(before), 'end_on_cut': bool(after) or end == data['frame_count']}}
        if out and snapped['first'] <= out[-1]['end']:
            out[-1]['end'] = max(out[-1]['end'], snapped['end'])
            out[-1]['last_visible'] = max(out[-1]['last_visible'], snapped['last_visible'])
            out[-1]['details'] += '; ' + snapped['details']
        else:
            out.append(snapped)
    return out


def finalize(source_map, candidate_path, review_path, output_dir):
    source_map, candidate_path, review_path, output_dir = map(lambda p: Path(p).resolve(),
                                                            (source_map, candidate_path, review_path, output_dir))
    data, segments, public, _, gemini_records = verified_segments(source_map, candidate_path, review_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    detected, public_path, gate = (output_dir / name for name in ('detected-segments.json','verified-intervals.json','visual-detection-gate.json'))
    receipt = {'schema_version': GATE_SCHEMA, 'status': 'PASS', 'source_sha256': data['source_sha256'],
               'detection_authority': AUTHORITY, 'padding_frames_after': 3, 'end_is_exclusive': True,
               'source_map': str(source_map), 'source_map_sha256': file_sha256(source_map),
               'candidates': str(candidate_path), 'candidates_sha256': file_sha256(candidate_path),
               'review': str(review_path), 'review_sha256': file_sha256(review_path)}
    for name in ('state','request','response'):
        path = gemini_records[name+'_path']
        receipt['gemini_'+name] = str(path)
        receipt['gemini_'+name+'_sha256'] = file_sha256(path)
    if gate.is_file():
        old = load(gate)
        if any(old.get(key) != value for key, value in receipt.items()):
            raise DetectionError('Final detection exists with different evidence; use a new revision directory')
        validate_gate_receipt(gate, old)
        return gate
    atomic_json(detected, {'schema_version':'detected-segments-v2','source_video':data['source_video'],
                          'source_sha256':data['source_sha256'],'segments':segments})
    atomic_json(public_path, public)
    receipt.update(detected_segments=str(detected), detected_segments_sha256=file_sha256(detected),
                   verified_intervals=str(public_path), verified_intervals_sha256=file_sha256(public_path))
    atomic_json(gate, receipt)
    return gate


def validate_gate_receipt(path, data):
    if (not isinstance(data, dict) or data.get('schema_version') != GATE_SCHEMA or data.get('status') != 'PASS'
            or data.get('detection_authority') != AUTHORITY or data.get('padding_frames_after') != 3
            or data.get('end_is_exclusive') is not True):
        raise DetectionError('Timecoded detection requires a valid PASS gate')
    artifacts = {}
    for key in ('source_map','candidates','review','detected_segments','verified_intervals',
                'gemini_state','gemini_request','gemini_response'):
        target = Path(data.get(key,''))
        if not target.is_absolute():
            target = Path(path).parent / target
        if not target.is_file() or file_sha256(target) != data.get(key+'_sha256'):
            raise DetectionError(f'Detection evidence missing or changed: {key}')
        artifacts[key] = target.resolve()
    source, segments, public, evidence, gemini_records = verified_segments(artifacts['source_map'], artifacts['candidates'], artifacts['review'])
    if any(artifacts['gemini_'+name] != gemini_records[name+'_path'] for name in ('state','request','response')):
        raise DetectionError('Gate Gemini records do not match the validated candidate request and response')
    detected = load(artifacts['detected_segments'])
    if (source['source_sha256'] != data.get('source_sha256') or not isinstance(detected, dict)
            or detected.get('source_sha256') != source['source_sha256'] or detected.get('source_video') != source['source_video']
            or detected.get('segments') != segments or load(artifacts['verified_intervals']) != public):
        raise DetectionError('Detected intervals do not match reviewed frame boundaries')
    return {**artifacts, 'source_sha256': source['source_sha256'], 'segments': segments,
            'source_video': Path(source['source_video']), 'review_manifests': evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare'); prep.add_argument('video', type=Path); prep.add_argument('--run', type=Path, required=True)
    sw = sub.add_parser('sweep'); sw.add_argument('--source-map', type=Path, required=True); sw.add_argument('--output-dir', type=Path, required=True)
    for name in ('review','finalize'):
        command = sub.add_parser(name); command.add_argument('--source-map', type=Path, required=True)
        command.add_argument('--candidates', type=Path, required=True); command.add_argument('--output-dir', type=Path, required=True)
        if name == 'finalize':
            command.add_argument('--review', type=Path, required=True)
        else:
            command.add_argument('--pad-seconds', type=float, default=5.0)
            group = command.add_mutually_exclusive_group(); group.add_argument('--step-seconds', type=float, default=.1)
            group.add_argument('--step-frames', type=int)
            command.add_argument('--frame-range', type=int, nargs=2, action='append', metavar=('FIRST','LAST'))
            command.add_argument('--extend-manifest', type=Path); command.add_argument('--extend-seconds', type=float, default=3.)
            command.add_argument('--edge', choices=('before','after','both'), default='both')
    args = parser.parse_args()
    if args.command == 'prepare':
        result = prepare(args.video, args.run)
    elif args.command == 'sweep':
        result = sweep(args.source_map, args.output_dir)
    elif args.command == 'review':
        result = review(args.source_map,args.candidates,args.output_dir,args.pad_seconds,args.step_seconds,args.step_frames,args.frame_range,args.extend_manifest,args.extend_seconds,args.edge)
    else:
        result = finalize(args.source_map,args.candidates,args.review,args.output_dir)
    print(result)


if __name__ == '__main__':
    main()
