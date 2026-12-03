#!/usr/bin/env python3
"""Fixed Google Files API detector; one source, one durable request, no fallback."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import agent_native
import credentials
from portable_lock import exclusive_file_lock
from runtime_state import atomic_json, file_sha256, record_event

ROOT = Path(__file__).resolve().parents[1]
ANCHOR = ROOT / 'assets/detection/lymphoria-anchor.png'
PROMPT = ROOT / 'assets/detection/gemini-prompt.txt'
API = 'https://generativelanguage.googleapis.com'
MODEL = 'gemini-3.1-pro-preview'
GENERATION_CONFIG = {'temperature': 0.0, 'maxOutputTokens': 8192, 'responseMimeType': 'application/json'}
REVISION = 'fixed-timecode-detector-v1'


class DetectionError(RuntimeError):
    pass


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise DetectionError(f'Cannot parse {path.name}; preserve it for recovery, do not resubmit') from exc


def validate_source_map(path: Path, video: Path) -> dict:
    data = read_json(path)
    required = {'source_video', 'source_sha256', 'timecoded_video', 'timecoded_sha256', 'fps', 'frame_count'}
    if not isinstance(data, dict) or not required.issubset(data):
        raise DetectionError('source-map is missing source/timecoded paths, hashes, fps or frame_count')
    try:
        fps, frames = float(data['fps']), int(data['frame_count'])
    except (TypeError, ValueError) as exc:
        raise DetectionError('source-map requires integer fps and frame_count') from exc
    if (isinstance(data['fps'], bool) or isinstance(data['frame_count'], bool) or not fps.is_integer()
            or not 1 <= fps <= 120 or frames <= 0 or frames != data['frame_count']):
        raise DetectionError('Validated integer-frame mapping is required; do not assume 30fps')
    for key, hash_key in [('source_video', 'source_sha256'), ('timecoded_video', 'timecoded_sha256')]:
        target = Path(data[key]).expanduser()
        target = target.resolve() if target.is_absolute() else (path.parent / target).resolve()
        if not target.is_file() or file_sha256(target) != data[hash_key]:
            raise DetectionError(f'source-map {key} file/hash binding failed')
        if key == 'timecoded_video' and target != video.resolve():
            raise DetectionError('CLI video differs from the timecoded video in source-map')
    return {**data, 'fps': int(fps), 'frame_count': frames}


def timecode_frame(value: str, fps: int) -> int:
    if not isinstance(value, str) or not re.fullmatch(r'(?:\d{2,}:)?\d{2}:\d{2}:\d{2,3}', value):
        raise DetectionError('Timecode must be HH:MM:SS:FF or MM:SS:FF')
    fields = list(map(int, value.split(':')))
    if len(fields) == 3:
        hours, minutes, seconds, frame = 0, *fields
    else:
        hours, minutes, seconds, frame = fields
    if minutes >= 60 or seconds >= 60 or frame >= fps:
        raise DetectionError(f'Illegal timecode field: {value}')
    return ((hours * 60 + minutes) * 60 + seconds) * fps + frame


def parse_response(raw: dict, mapping: dict) -> list[dict]:
    candidates = raw.get('candidates') if isinstance(raw, dict) else None
    if not isinstance(candidates, list) or not candidates:
        raise DetectionError('Response has no candidate; no automatic paid resubmission')
    candidate = candidates[0]
    if not isinstance(candidate, dict) or candidate.get('finishReason') != 'STOP':
        raise DetectionError('Response did not finish with STOP; retained for recovery, no paid retry')
    parts = candidate.get('content', {}).get('parts', [])
    if not isinstance(parts, list) or any(not isinstance(part, dict) for part in parts):
        raise DetectionError('Response content parts are malformed')
    text = '\n'.join(part['text'] for part in parts if part.get('text') and not part.get('thought')).strip()
    try:
        rows = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise DetectionError('Response is not a complete plain JSON array; no paid retry') from exc
    if not isinstance(rows, list):
        raise DetectionError('Response must be a JSON array')
    for row in rows:
        if not isinstance(row, dict) or any(not isinstance(row.get(key), str) or not row[key].strip()
                                          for key in ('start_time', 'end_time', 'type', 'details')):
            raise DetectionError('Candidate requires non-empty start_time/end_time/type/details strings')
        start, end = (timecode_frame(row[key], mapping['fps']) for key in ('start_time', 'end_time'))
        last = mapping['frame_count'] - 1
        # Gemini samples about one frame per second and rounds; a tail candidate may end a few frames past the last
        # frame (2799042573824154: 08:07:14 vs last 08:07:02). Clamp up to 2 s instead of discarding the whole paid
        # response; boundary review locks the real edge afterwards.
        if last < end <= last + 2 * mapping['fps'] and start <= last:
            row['end_time_reported'] = row['end_time']
            fps = mapping['fps']
            row['end_time'] = f"{last // (3600 * fps):02d}:{last // (60 * fps) % 60:02d}:{last // fps % 60:02d}:{last % fps:02d}"
            end = last
        if not 0 <= start <= end < mapping['frame_count']:
            raise DetectionError('Candidate interval is reversed or exceeds the actual last frame')
    return rows


def request_payload(file_uri: str) -> dict:
    return {'contents': [{'role': 'user', 'parts': [
        {'inlineData': {'mimeType': 'image/png', 'data': base64.b64encode(ANCHOR.read_bytes()).decode('ascii')}},
        {'fileData': {'mimeType': 'video/mp4', 'fileUri': file_uri}},
        {'text': PROMPT.read_bytes().decode('utf-8')},
    ]}], 'generationConfig': dict(GENERATION_CONFIG)}


def request_identity(source_map: Path, mapping: dict) -> dict:
    return {'revision': REVISION, 'model': MODEL, 'generation_config': GENERATION_CONFIG,
            'source_map_sha256': file_sha256(source_map), 'source_sha256': mapping['source_sha256'],
            'timecoded_sha256': mapping['timecoded_sha256'],
            'anchor_sha256': file_sha256(ANCHOR), 'prompt_sha256': file_sha256(PROMPT)}


def validate_saved_request(saved: dict, identity: dict) -> str:
    if saved.get('identity') != identity:
        raise DetectionError('Raw response request binding does not match this input')
    if saved.get('mode') == agent_native.NATIVE_MODE:
        uri = saved.get('uri')
        if uri != agent_native.native_uri(identity['timecoded_sha256']):
            raise DetectionError('Saved native detection request URI does not match this timecoded video')
        return uri
    try:
        file_uri = saved['payload']['contents'][0]['parts'][1]['fileData']['fileUri']
    except (TypeError, KeyError, IndexError) as exc:
        raise DetectionError('Saved request lacks its fixed three-part payload') from exc
    if (saved.get('payload') != request_payload(file_uri) or
            saved.get('endpoint') != API+'/v1beta/models/'+MODEL+':generateContent'):
        raise DetectionError('Saved request payload differs from the fixed detector contract')
    return file_uri


def validate_cached_detection(output_dir: Path, source_map: Path) -> dict:
    """Read-only production gate: prove a completed fixed request, never recover/pay.

    Missing artifacts must first be restored by execute's existing raw-response
    recovery path. This validator does not create files, read keys or use network.
    """
    output, source_map = Path(output_dir).resolve(), Path(source_map).resolve()
    source = read_json(source_map)
    try:
        video = Path(source['timecoded_video']).expanduser()
        video = video.resolve() if video.is_absolute() else (source_map.parent/video).resolve()
    except (TypeError, KeyError) as exc:
        raise DetectionError('source-map has no timecoded video path') from exc
    mapping = validate_source_map(source_map, video)
    identity = request_identity(source_map, mapping)
    paths = {name: output/filename for name, filename in {
        'state_path':'state.json', 'request_path':'request.json',
        'response_path':'response.json', 'candidates_path':'candidates.json'}.items()}
    if any(not path.is_file() for path in paths.values()):
        raise DetectionError('Completed detection records are missing; restore existing raw records first, do not issue another paid request')
    state = read_json(paths['state_path'])
    if state.get('status') != 'completed' or state.get('identity') != identity:
        raise DetectionError('Detection is not completed or its source identity differs')
    file_uri = validate_saved_request(read_json(paths['request_path']), identity)
    if state.get('upload', {}).get('uri') != file_uri:
        raise DetectionError('Saved detection request is not bound to its uploaded video URI')
    if state.get('response_sha256') != file_sha256(paths['response_path']):
        raise DetectionError('Completed raw response hash is missing or changed')
    rows = parse_response(read_json(paths['response_path']), mapping)
    if (state.get('candidates_sha256') != file_sha256(paths['candidates_path']) or
            read_json(paths['candidates_path']) != rows or state.get('candidate_count') != len(rows)):
        raise DetectionError('Completed candidate array differs from the validated raw response')
    return {'rows': rows, 'source_map_path': source_map, **paths}


def exchange(url, key, *, payload=None, body=None, headers=None, timeout=120, opener=None):
    opener = opener or urllib.request.urlopen
    request_headers = {'x-goog-api-key': key, **(headers or {})}
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        request_headers.setdefault('Content-Type', 'application/json; charset=UTF-8')
    request = urllib.request.Request(url, data=body, headers=request_headers,
                                     method='POST' if body is not None else 'GET')
    try:
        with opener(request, timeout=timeout) as response:
            return response.read(), response.headers
    except urllib.error.HTTPError as exc:
        # Error bodies may contain request echoes; never persist or print them.
        raise DetectionError(f'Google HTTP {exc.code}; existing task state retained') from None
    except (OSError, ValueError) as exc:
        raise DetectionError(f'Google request interrupted ({type(exc).__name__}); state retained') from None


def parse_file(data: bytes) -> dict:
    try:
        value = json.loads(data)
        value = value.get('file', value)
        if not re.fullmatch(r'files/[A-Za-z0-9_-]+', value['name']):
            raise ValueError('invalid name')
        return value
    except (TypeError, ValueError, KeyError) as exc:
        raise DetectionError('Files API returned invalid metadata; retained state needs recovery') from exc


def ensure_upload(video: Path, key: str, state: dict, save, *, opener=None, sleep=time.sleep) -> dict:
    upload = state.setdefault('upload', {})
    if not upload.get('name'):
        if not upload.get('session_url'):
            if upload.get('status') in {'starting', 'start_unknown'}:
                raise DetectionError('Upload session creation outcome unknown; reconcile upload state before continuing')
            upload['status'] = 'starting'; save()
            try:
                _, headers = exchange(API + '/upload/v1beta/files', key,
                    payload={'file': {'display_name': video.name}}, opener=opener,
                    headers={'X-Goog-Upload-Protocol': 'resumable', 'X-Goog-Upload-Command': 'start',
                             'X-Goog-Upload-Header-Content-Length': str(video.stat().st_size),
                             'X-Goog-Upload-Header-Content-Type': 'video/mp4'})
                url = headers.get('X-Goog-Upload-URL')
                parsed = urllib.parse.urlparse(url or '')
                if parsed.scheme != 'https' or not (parsed.hostname or '').endswith('.googleapis.com'):
                    raise DetectionError('Files API returned an invalid resumable URL')
                upload.update(session_url=url, status='session_ready'); save()
            except Exception:
                upload['status'] = 'start_unknown'; save(); raise
        # Resumable query is read-only. It avoids uploading accepted bytes twice.
        offset = 0
        if upload.get('status') in {'uploading', 'upload_unknown'}:
            body, headers = exchange(upload['session_url'], key, body=b'', opener=opener,
                                     headers={'X-Goog-Upload-Command': 'query'})
            remote_state = str(headers.get('X-Goog-Upload-Status', '')).lower()
            if remote_state == 'final':
                if not body:
                    raise DetectionError('Upload finalized but file metadata was lost; recover its file name before analysis')
                current = parse_file(body)
                upload.update(current, status='processing'); save()
            elif remote_state == 'active':
                offset = int(headers.get('X-Goog-Upload-Size-Received', '0'))
            else:
                raise DetectionError('Cannot establish resumable upload offset; no analysis request sent')
        if not upload.get('name'):
            size = video.stat().st_size
            if not 0 <= offset <= size:
                raise DetectionError('Files API upload offset exceeds video length')
            with video.open('rb') as stream:
                stream.seek(offset); content = stream.read()
            upload['status'] = 'uploading'; save()
            try:
                body, _ = exchange(upload['session_url'], key, body=content, opener=opener, timeout=1800,
                    headers={'X-Goog-Upload-Offset': str(offset), 'X-Goog-Upload-Command': 'upload, finalize',
                             'Content-Length': str(len(content))})
                current = parse_file(body)
                upload.update(current, status='processing'); save()
            except Exception:
                upload['status'] = 'upload_unknown'; save(); raise
    for _ in range(180):
        body, _ = exchange(API + '/v1beta/' + upload['name'], key, opener=opener)
        current = parse_file(body)
        upload.update(current); save()
        if current.get('state') == 'ACTIVE':
            if not current.get('uri'):
                raise DetectionError('Active file has no URI')
            return current
        if current.get('state') == 'FAILED':
            raise DetectionError('Google file processing failed; no analysis request sent')
        sleep(5)
    raise DetectionError('File processing still pending; resume this same output directory')


def execute(args, *, opener=None, key_reader=None, sleep=time.sleep) -> dict:
    video, output = args.video.resolve(), args.output_dir.resolve()
    source_map = args.source_map.resolve()
    mapping = validate_source_map(source_map, video)
    identity = request_identity(source_map, mapping)
    output.mkdir(parents=True, exist_ok=True)
    state_path, raw_path = output/'state.json', output/'response.json'
    request_path, candidate_path = output/'request.json', output/'candidates.json'
    with exclusive_file_lock(output/'.gemini-detect.lock'):
        state = read_json(state_path) if state_path.exists() else {'identity': identity, 'status': 'new'}
        if state.get('identity') != identity:
            raise DetectionError('Input/assets/config changed; this directory belongs to a different request')
        def save():
            atomic_json(state_path, state)
        if raw_path.exists():
            if not request_path.exists():
                raise DetectionError('Raw response lacks its bound request metadata; do not resubmit')
            validate_saved_request(read_json(request_path), identity)
            rows = parse_response(read_json(raw_path), mapping)
            if state.get('response_sha256') and state['response_sha256'] != file_sha256(raw_path):
                raise DetectionError('Saved raw response changed after completion')
            if candidate_path.exists() and read_json(candidate_path) != rows:
                raise DetectionError('Saved candidates differ from the completed raw response')
            atomic_json(candidate_path, rows)
            state.update(status='completed', response_sha256=file_sha256(raw_path),
                         candidates_sha256=file_sha256(candidate_path), candidate_count=len(rows)); save()
            return {'status':'completed','cache_hit':True,'candidates':str(candidate_path),'count':len(rows)}
        if candidate_path.exists():
            raise DetectionError('Candidates have no completed raw response; do not trust or resubmit them')
        import_candidates = getattr(args, 'import_candidates', None)
        use_native = bool(import_candidates) or (agent_native.is_native() and opener is None and key_reader is None)
        if use_native:
            if not import_candidates:
                sweep_dir = source_map.parent / 'sweep'
                sheets = agent_native.ensure_sweep_sheets(source_map, sweep_dir)
                return {
                    'status': 'agent_inspection_required',
                    'mode': agent_native.NATIVE_MODE,
                    'timecoded_video': str(video),
                    'anchor_image': str(ANCHOR),
                    'detection_prompt': str(PROMPT),
                    'sweep_sheets': sheets,
                    'fps': mapping['fps'],
                    'frame_count': mapping['frame_count'],
                    'next': (
                        '用 read_file 查看 anchor_image、sweep_sheets（及可疑片段的 timecoded_video），'
                        '按 detection_prompt 规则写出候选 JSON 数组 [{start_time, end_time, type, details}]，'
                        f'再运行 gemini_detect.py {video} --source-map {source_map} --output-dir {output} --import-candidates FILE.json'
                    ),
                }
            src_json = read_json(Path(import_candidates).expanduser().resolve())
            raw_rows = src_json.get('candidates') if isinstance(src_json, dict) and isinstance(src_json.get('candidates'), list) else src_json
            if not isinstance(raw_rows, list):
                raise DetectionError('--import-candidates must be a JSON array of {start_time, end_time, type, details}')
            raw_payload = agent_native.wrap_candidates_response(raw_rows)
            rows = parse_response(raw_payload, mapping)
            uri = agent_native.native_uri(mapping['timecoded_sha256'])
            atomic_json(request_path, {'identity': identity, 'mode': agent_native.NATIVE_MODE, 'uri': uri})
            atomic_json(raw_path, raw_payload)
            atomic_json(candidate_path, rows)
            state.update(
                status='completed',
                mode=agent_native.NATIVE_MODE,
                upload={'name': 'agent/antigravity-native', 'uri': uri, 'state': 'ACTIVE'},
                response_sha256=file_sha256(raw_path),
                candidates_sha256=file_sha256(candidate_path),
                candidate_count=len(rows),
            )
            save()
            record_event(output, 'gemini_detection', 'completed', model=agent_native.NATIVE_MODE, candidate_count=len(rows))
            return {'status': 'completed', 'mode': agent_native.NATIVE_MODE, 'cache_hit': False,
                    'candidates': str(candidate_path), 'count': len(rows)}
        if request_path.exists() or state.get('status') not in {'new', 'uploading'}:
            raise DetectionError('Previous analysis request is unresolved or incomplete; recover its raw response, never resubmit blindly')
        if not args.allow_upload:
            raise DetectionError('Upload requires existing user authorization and --allow-upload')
        key = (key_reader or credentials.read_saved)('gemini')
        if not key:
            raise DetectionError('Official Gemini credential unavailable; configure it securely, no provider fallback')
        save()
        state['status'] = 'uploading'; save()
        uploaded = ensure_upload(video, key, state, save, opener=opener, sleep=sleep)
        payload = request_payload(uploaded['uri'])
        atomic_json(request_path, {'identity': identity, 'endpoint': API+'/v1beta/models/'+MODEL+':generateContent',
                                 'payload':payload})
        state['status'] = 'request_pending'; save()
        record_event(output, 'gemini_detection', 'request_pending', model=MODEL)
        try:
            body, _ = exchange(API+'/v1beta/models/'+MODEL+':generateContent', key,
                               payload=payload, opener=opener, timeout=1800)
            # Preserve even a partial/non-JSON response; its existence prevents a
            # duplicate bill and lets a later exact valid response recover locally.
            raw_path.write_bytes(body)
            state['status'] = 'response_received'; save()
            rows = parse_response(read_json(raw_path), mapping)
        except Exception:
            state['status'] = 'response_incomplete' if raw_path.exists() else 'request_unknown'; save()
            raise
        atomic_json(candidate_path, rows)
        state.update(status='completed', response_sha256=file_sha256(raw_path),
                     candidates_sha256=file_sha256(candidate_path), candidate_count=len(rows)); save()
        record_event(output,'gemini_detection','completed',candidate_count=len(rows))
        return {'status':'completed','cache_hit':False,'candidates':str(candidate_path),'count':len(rows)}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--source-map',type=Path,required=True)
    parser.add_argument('--allow-upload',action='store_true')
    parser.add_argument('--import-candidates',type=Path,help='Antigravity native mode: import agent-reviewed JSON array of {start_time, end_time, type, details}')
    args=parser.parse_args(argv)
    try:
        print(json.dumps(execute(args),ensure_ascii=False))
    except (DetectionError, OSError, ValueError) as exc:
        print(str(exc),file=sys.stderr)
        return 2
    return 0


if __name__=='__main__':
    raise SystemExit(main())
