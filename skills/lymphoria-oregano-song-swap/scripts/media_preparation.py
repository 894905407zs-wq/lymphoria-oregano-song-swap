"""Hash-bound resumable evidence preparation with batched source-frame decode."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
import bisect

from runtime_state import atomic_json, file_sha256, record_event

REVISION = 'evidence-v5.1-1'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def cached(marker, key):
    if not marker.is_file():
        return False
    try:
        saved = json.loads(marker.read_text(encoding='utf-8'))
        return saved['key'] == key and all(Path(p).is_file() and file_sha256(p) == h for p, h in saved['outputs'].items())
    except (KeyError, OSError, ValueError):
        return False


def seal(marker, key, outputs):
    if not all(path.is_file() and path.stat().st_size for path in outputs):
        raise RuntimeError('Evidence extraction did not produce all expected non-empty files')
    atomic_json(marker, {'key': key, 'outputs': {str(path): file_sha256(path) for path in outputs}})


def save_manifest(path, manifest):
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        if old == manifest:
            return
        atomic_json(path.parent / 'manifest-history' / (path.stem + '-' + digest(old)[:16] + '.json'), old)
    atomic_json(path, manifest)


def extract_frames(source, samples, ffmpeg):
    """Independent timestamps, one source decode per <=64 outputs, no lower FPS.

    Split/trim retains the same seek-to-first-frame semantics as individual
    -ss extractions, including VFR; no keyframe-only shortcuts are used.
    """
    ordered = sorted(samples, key=lambda item: item[0])
    for offset in range(0, len(ordered), 64):
        batch = ordered[offset:offset + 64]
        start = batch[0][0]
        for _, target in batch:
            target.parent.mkdir(parents=True, exist_ok=True)
        filters = []
        if len(batch) > 1:
            filters.append('[0:v]split=' + str(len(batch)) + ''.join(f'[f{i}]' for i in range(len(batch))))
        else:
            filters.append('[0:v]null[f0]')
        for i, (at, _) in enumerate(batch):
            filters.append(f'[f{i}]trim=start={max(0, at-start):.9f},setpts=PTS-STARTPTS[o{i}]')
        command = [ffmpeg, '-y', '-hide_banner', '-loglevel', 'error', '-threads', '1', '-ss', f'{start:.9f}', '-i', str(source),
                   '-filter_complex_threads', '1', '-filter_complex', ';'.join(filters)]
        for i, (_, target) in enumerate(batch):
            command += ['-map', f'[o{i}]', '-frames:v', '1', '-fps_mode', 'passthrough', '-q:v', '2', '-threads', '1', str(target)]
        subprocess.run(command, check=True)


def snap_reference_times(source, times, start, end, ffprobe):
    """Use actual source PTS and half-open shot bounds, including VFR/endpoints."""
    # Allow delayed decoder frames to flush; filter below still enforces exact shot bounds.
    command = [ffprobe, '-v', 'error', '-select_streams', 'v:0', '-read_intervals', f'{start:.9f}%{end+1.0:.9f}',
               '-show_frames', '-show_entries', 'frame=best_effort_timestamp_time', '-of', 'json', str(source)]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    pts = sorted({float(row['best_effort_timestamp_time']) for row in json.loads(result.stdout).get('frames', [])
                  if 'best_effort_timestamp_time' in row and start <= float(row['best_effort_timestamp_time']) < end})
    if not pts:
        raise ValueError('Segment contains no decodable source frame inside its half-open interval')
    # Seek on the last in-shot frame rather than the first frame of the next shot.
    return [pts[min(bisect.bisect_left(pts, at-1e-7), len(pts)-1)] for at in times]


def _workers(args):
    count = int(getattr(args, 'prep_workers', 2))
    if not 1 <= count <= 4:
        raise ValueError('prep-workers must be between 1 and 4')
    return count


def _transcode(source, target, start, duration, crf, ffmpeg):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.partial.mp4')
    subprocess.run([ffmpeg, '-y', '-hide_banner', '-loglevel', 'error', '-ss', f'{start:.9f}', '-i', str(source),
                    '-t', f'{duration:.9f}', '-an', '-vf', "scale='min(720,iw)':-2", '-c:v', 'libx264',
                    '-threads', '2', '-preset', 'fast', '-crf', str(crf), '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary)], check=True)
    if not temporary.is_file() or not temporary.stat().st_size:
        raise RuntimeError('Empty analysis clip')
    temporary.replace(target)


def _crop_values(crop, width, height):
    if crop is None:
        return None
    if (len(crop) != 4 or any(isinstance(value, bool) or not isinstance(value, int) for value in crop)):
        raise ValueError('crop must contain four integer pixels: x y width height')
    x, y, w, h = crop
    if x < 0 or y < 0 or w < 16 or h < 16 or x + w > width or y + h > height:
        raise ValueError('crop must be at least 16x16 pixels and fit inside the source frame')
    return list(crop)


def validate_registered_reference(row, segment, manifest):
    """Validate an explicitly extracted crop/nearby frame, including its bytes."""
    registration = row.get('registration')
    if registration is None:
        return  # Existing in-segment evidence remains readable.
    if registration.get('schema_version') != 'registered-source-reference-v1':
        raise ValueError('Unsupported registered reference provenance')
    if registration.get('source_sha256') != manifest.get('source_sha256'):
        raise ValueError('Registered reference belongs to a different source video')
    if str(registration.get('segment_id')) != str(segment['id']):
        raise ValueError('Registered reference belongs to another segment')
    if registration.get('role') not in {'person', 'scene'}:
        raise ValueError('Registered reference role must be person or scene')
    info = manifest.get('source', {})
    duration = float(info.get('duration', -1))
    at = float(registration.get('source_time', -1))
    requested = float(registration.get('requested_source_time', -1))
    if not (math.isfinite(at) and math.isfinite(requested) and 0 <= at < duration and 0 <= requested < duration):
        raise ValueError('Registered reference time must lie within the source video')
    if not float(segment['start']) <= at < float(segment['end']) and not str(registration.get('same_scene_reason', '')).strip():
        raise ValueError('A nearby reference requires same_scene_reason')
    _crop_values(registration.get('crop'), int(info.get('width', 0)), int(info.get('height', 0)))
    if abs(float(row.get('source_time', -1)) - at) > 1e-6:
        raise ValueError('Registered reference time differs from its provenance')
    path = Path(row['file'])
    if not path.is_file() or row.get('sha256') != file_sha256(path):
        raise ValueError('Registered reference bytes changed or are missing')


def register_reference(args, helpers):
    """Add a real source frame/crop to an existing segment's evidence bundle."""
    from portable_lock import exclusive_file_lock
    with exclusive_file_lock(args.run.expanduser().resolve() / '.evidence.lock'):
        return _register_reference(args, helpers)


def _register_reference(args, helpers):
    source, run = args.video.expanduser().resolve(), args.run.expanduser().resolve()
    segment_path, review_path, bundle_path = (run / name for name in (
        'segment-manifest.json', 'prompt-review-manifest.json', 'evidence-bundle.json'))
    segment_manifest = json.loads(segment_path.read_text(encoding='utf-8'))
    review_manifest = json.loads(review_path.read_text(encoding='utf-8'))
    bundle = json.loads(bundle_path.read_text(encoding='utf-8'))
    source_hash = file_sha256(source)
    if any(value.get('source_sha256') != source_hash for value in (segment_manifest, review_manifest, bundle)):
        raise ValueError('Reference video must be the same source as the existing evidence bundle')
    if (bundle.get('segment_manifest_sha256') != file_sha256(segment_path)
            or bundle.get('prompt_review_manifest_sha256') != file_sha256(review_path)):
        raise ValueError('Evidence bundle bindings changed; restore the matching manifests before registration')
    matches = [row for row in segment_manifest['segments'] if str(row['id']) == str(args.segment_id)]
    if len(matches) != 1:
        raise ValueError('Reference registration requires one existing segment ID')
    segment = matches[0]
    if args.role not in {'person', 'scene'}:
        raise ValueError('Reference role must be person or scene')
    ffmpeg, ffprobe = helpers.media_tools(args.fetch_media_tools)
    info = helpers.probe(source, ffprobe)
    requested = float(args.source_time)
    if not math.isfinite(requested) or not 0 <= requested < info['duration']:
        raise ValueError('Reference time must lie within the source video')
    crop = _crop_values(getattr(args, 'crop', None), info['width'], info['height'])
    reason = str(getattr(args, 'same_scene_reason', '') or '').strip()
    at = snap_reference_times(source, [requested], max(0, requested - .5),
                              min(info['duration'], requested + .5), ffprobe)[0]
    if not float(segment['start']) <= at < float(segment['end']) and not reason:
        raise ValueError('A nearby reference requires --same-scene-reason')
    registration = {'schema_version': 'registered-source-reference-v1',
                    'source_video': str(source), 'source_sha256': source_hash,
                    'segment_id': str(segment['id']), 'role': args.role,
                    'requested_source_time': requested, 'source_time': at,
                    'crop': crop, 'same_scene_reason': reason,
                    'minimum_output_dimension': 300}
    key = digest(registration)
    output = run / 'registered-references' / f'{key[:24]}.png'
    existing = next((row for row in segment.get(args.role + '_candidates', [])
                     if row.get('registration') == registration), None)
    if existing is not None:
        validate_registered_reference(existing, segment, segment_manifest)
        helpers.emit('reference_registered', file=existing['file'], segment_id=segment['id'], reused=True)
        return Path(existing['file'])
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError('An unregistered output already exists; preserve it and use a different reference')
    command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-ss', f'{at:.9f}',
               '-noautorotate', '-i', str(source)]
    filters = []
    if crop:
        x, y, width, height = crop
        filters.append(f'crop={width}:{height}:{x}:{y}:exact=1')
        if min(width, height) < 300:
            filters.append("scale='if(lt(iw,ih),300,-2)':'if(lt(iw,ih),-2,300)'")
    if filters:
        command += ['-vf', ','.join(filters)]
    command += ['-frames:v', '1', '-threads', '1', str(output)]
    subprocess.run(command, check=True)
    row = {'file': str(output), 'source_time': at, 'sha256': file_sha256(output),
           'registration': registration}
    validate_registered_reference(row, segment, segment_manifest)
    segment.setdefault(args.role + '_candidates', []).append(row)
    save_manifest(segment_path, segment_manifest)
    bundle['segment_manifest_sha256'] = file_sha256(segment_path)
    bundle['prompt_review_manifest_sha256'] = file_sha256(review_path)
    save_manifest(bundle_path, bundle)
    record_event(run, 'register_reference', 'completed', segment_id=segment['id'],
                 role=args.role, source_time=at, file=str(output), sha256=row['sha256'])
    helpers.emit('reference_registered', file=str(output), segment_id=segment['id'],
                 role=args.role, source_time=at, crop=crop, reused=False)
    return output


def prepare_evidence_bundle(args, helpers):
    """Create target clips, person candidates and independent review frames in one pass.

    This is the only supported evidence path, so each source segment is decoded
    once for target clips, person/scene candidates and review frames.
    """
    from portable_lock import exclusive_file_lock
    with exclusive_file_lock(args.run.expanduser().resolve() / '.evidence.lock'):
        return _prepare_evidence_bundle(args, helpers)


def _prepare_evidence_bundle(args, helpers):
    started = time.monotonic()
    source, run = args.video.resolve(), args.run.resolve()
    ffmpeg, ffprobe = helpers.media_tools(args.fetch_media_tools)
    info, source_hash = helpers.probe(source, ffprobe), file_sha256(source)
    segments = helpers.load_segments(args.segments, source, info['duration'])
    prior_path = run / 'segment-manifest.json'
    prior = json.loads(prior_path.read_text(encoding='utf-8')) if prior_path.is_file() else {}
    prior_segments = {str(row['id']): row for row in prior.get('segments', [])}
    record_event(run, 'prepare_evidence_bundle', 'started', source_sha256=source_hash)

    def one(item):
        sid, start, end = item['id'], item['start'], item['end']
        if not sid or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in sid):
            raise ValueError('Segment id must be a simple filename identifier')
        requested = item.get('person_reference_times') or []
        person_requested = ([float(at) for at in requested] if requested else
                            [start+(end-start)*i/(args.candidate_count+1)
                             for i in range(1, args.candidate_count+1)])
        if any(not math.isfinite(at) or not start <= at <= end for at in person_requested):
            raise ValueError(f'{sid}: reference time outside current segment')
        person_times = snap_reference_times(source, person_requested, start, end, ffprobe)
        duration = end-start
        review_times = []
        for second in range(math.ceil(duration)):
            local_end = min(second+1, duration)
            for number in range(args.samples_per_second):
                relative = second + (local_end-second)*(number+0.5)/args.samples_per_second
                absolute = start + relative
                # Container duration may extend a fraction beyond the final
                # decodable video frame. Keep end-of-file evidence on the last
                # real frame instead of asking ffmpeg for a nonexistent image.
                if end >= info['duration'] - 1e-6:
                    absolute = min(absolute, max(start, info['duration'] - 0.1))
                    relative = absolute - start
                review_times.append((second, number+1, relative, absolute))
        key = digest([REVISION, 'evidence-bundle-v1', source_hash, sid, start, end,
                      person_times, args.samples_per_second, 24])
        folder = run / 'evidence-bundles' / key[:16]
        clip = folder / f'{sid}-target.mp4'
        person_rows = [{'file': str(folder / f'{sid}-person-{index}.jpg'),
                        'source_time': round(at, 6),
                        'requested_source_time': round(person_requested[index-1], 6)}
                       for index, at in enumerate(person_times, 1)]
        review_rows = [{'file': str(folder / f'{sid}-review-s{second:03d}-{number}.jpg'),
                        'second_index': second, 'relative_time': round(relative, 6),
                        'source_time': round(at, 6)}
                       for second, number, relative, at in review_times]
        samples = [(row['source_time'], Path(row['file'])) for row in person_rows + review_rows]
        marker = run / 'cache' / f'evidence-bundle-{key}.json'
        hit = cached(marker, key)
        if not hit:
            _transcode(source, clip, start, duration, 24, ffmpeg)
            extract_frames(source, samples, ffmpeg)
            seal(marker, key, [clip, *[path for _, path in samples]])
        segment = {**item, 'target_clip': str(clip),
                   'person_reference_selection': ('gemini_selected_times' if requested else
                                                  'fallback_even_candidates_requires_review'),
                   'person_candidates': person_rows, 'scene_candidates': list(person_rows)}
        previous = prior_segments.get(str(sid), {})
        if (prior.get('source_sha256') == source_hash and previous.get('start') == start
                and previous.get('end') == end):
            for role in ('person', 'scene'):
                for row in previous.get(role + '_candidates', []):
                    if row.get('registration'):
                        validate_registered_reference(row, segment, prior)
                        segment[role + '_candidates'].append(row)
        review = {'id': sid, 'start': start, 'end': end, 'target_clip': str(clip),
                  'review_frames': review_rows}
        return segment, review, hit, key

    with ThreadPoolExecutor(max_workers=_workers(args)) as pool:
        results = list(pool.map(one, segments))
    segment_manifest = {'schema_version': 1, 'source_video': str(source),
                        'source_sha256': source_hash, 'source': info,
                        'segments': [row[0] for row in results]}
    segment_path = run / 'segment-manifest.json'
    save_manifest(segment_path, segment_manifest)
    review_manifest = {'schema_version': 1, 'source_video': str(source),
                       'source_sha256': source_hash, 'segment_manifest': str(segment_path),
                       'samples_per_second': args.samples_per_second,
                       'segments': [row[1] for row in results]}
    review_path = run / 'prompt-review-manifest.json'
    save_manifest(review_path, review_manifest)
    bundle = {'schema_version': 'evidence-bundle-v1', 'source_video': str(source),
              'source_sha256': source_hash, 'segment_manifest': str(segment_path),
              'segment_manifest_sha256': file_sha256(segment_path),
              'prompt_review_manifest': str(review_path),
              'prompt_review_manifest_sha256': file_sha256(review_path),
              'decode_policy': 'one_combined_frame_extraction_per_segment',
              'segment_keys': {row[0]['id']: row[3] for row in results}}
    bundle_path = run / 'evidence-bundle.json'
    save_manifest(bundle_path, bundle)
    record_event(run, 'prepare_evidence_bundle', 'completed',
                 duration_s=time.monotonic()-started,
                 cache_hits=sum(row[2] for row in results), items=len(results))
    helpers.emit('evidence_bundle_prepared', run=str(run), segments=len(results),
                 review_frames=sum(len(row[1]['review_frames']) for row in results),
                 manifest=str(bundle_path))
