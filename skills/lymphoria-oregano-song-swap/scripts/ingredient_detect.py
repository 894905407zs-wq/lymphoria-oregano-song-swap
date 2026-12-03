#!/usr/bin/env python3
"""Find INGREDIENT pictures that conflict with LymphLoop (2026-11-21, film 2799042573824154).

The fixed bottle detector only looks for the competitor container. Ingredient shots (a stillingia plant, prickly-ash
berries, an animated herb in a vessel) are missed, while the grafted song now sings LymphLoop's own herbs over them.
This runs one more official Gemini request on the SAME uploaded timecoded video (the bottle detector's Files API
upload is reused while it is active) and lists every shot that shows an ingredient as a picture. Each finding is
matched to the product profile: ingredients LymphLoop has are kept; the others become candidates for the boundary
review, recorded as new intervals (candidate_index null, type "成分画面").

  ingredient_detect.py --source-map RUN/visual-detection/source-map.json \
      --bottle-detection RUN/visual-detection/gemini --output-dir RUN/visual-detection/ingredients --allow-upload
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import agent_native
import credentials
import gemini_detect as gd
from asset_registry import profile
from portable_lock import exclusive_file_lock
from runtime_state import atomic_json, file_sha256

PROMPT = """你是严谨的视频画面标注员。视频画面左上角烧录了时间码（时:分:秒:帧）。
找出视频里所有把"成分"当作画面元素来展示的镜头：植物、花、叶、浆果、根、种子、提取物、草药动画（例如在血管或身体里出现的植物）、成分名称做成的画面图形。人物吃的普通食物、背景里的盆栽装饰不算。
每一处输出一项：start_time、end_time（抄画面上的时间码）、ingredient（画面表现的是哪种成分，英文常用名，看不出时写 unknown）、visual（看到了什么：植物形态、颜色、在哪）、caption_text（画面里写着的成分名字幕，没有写空字符串）。
只输出 JSON 数组，不要其他文字。"""
MODEL = gd.MODEL
CONFIG = {'temperature': 0.0, 'maxOutputTokens': 8192, 'responseMimeType': 'application/json'}


def our_ingredients() -> set[str]:
    names = set()
    for item in profile().get('ingredients_as_printed', []):
        names.add(item['name'].lower())
        names.update(alias.lower() for alias in item.get('aliases', []))
    return names


def is_ours(name: str, caption: str, ours: set[str]) -> bool:
    text = f"{name} {caption}".lower()
    return any(re.search(r'\b' + re.escape(alias) + r'\b', text) for alias in ours)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source-map', type=Path, required=True)
    parser.add_argument('--bottle-detection', type=Path, help='gemini_detect.py output dir (optional in native mode)')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--allow-upload', action='store_true')
    parser.add_argument('--import-findings', type=Path, help='Antigravity native mode: import agent-reviewed ingredient JSON array [{start_time, end_time, ingredient, visual, caption_text}]')
    args = parser.parse_args(argv)
    mapping = gd.read_json(args.source_map)
    video = Path(mapping['timecoded_video'])
    gd.validate_source_map(args.source_map, video)
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    raw_path, state_path, cand_path = out / 'response.json', out / 'state.json', out / 'ingredient-candidates.json'
    with exclusive_file_lock(out / '.ingredients.lock'):
        state = gd.read_json(state_path) if state_path.exists() else {'status': 'new', 'source_map_sha256': file_sha256(args.source_map)}
        if state.get('source_map_sha256') != file_sha256(args.source_map):
            raise SystemExit('This directory belongs to another source map')
        use_native = bool(args.import_findings) or agent_native.is_native()
        model_used = agent_native.NATIVE_MODE if use_native else MODEL
        if not raw_path.exists():
            if use_native:
                if not args.import_findings:
                    sheets = agent_native.ensure_sweep_sheets(args.source_map.resolve(), args.source_map.resolve().parent / 'sweep')
                    print(json.dumps({
                        'status': 'agent_inspection_required',
                        'mode': agent_native.NATIVE_MODE,
                        'timecoded_video': str(video),
                        'sweep_sheets': sheets,
                        'our_ingredients': sorted(our_ingredients()),
                        'prompt': PROMPT,
                        'next': (
                            '用 read_file 看 sweep_sheets（必要时直接看 timecoded_video），'
                            '把所有把成分当作画面元素展示的镜头写成 JSON 数组 '
                            '[{start_time, end_time, ingredient, visual, caption_text}]，'
                            f'再运行 ingredient_detect.py --source-map {args.source_map} --output-dir {out} --import-findings FILE.json'
                        ),
                    }, ensure_ascii=False, indent=1))
                    return 0
                raw_in = gd.read_json(args.import_findings.expanduser().resolve())
                rows_in = raw_in.get('findings') if isinstance(raw_in, dict) and isinstance(raw_in.get('findings'), list) else raw_in
                if not isinstance(rows_in, list):
                    raise SystemExit('--import-findings must be a JSON array')
                atomic_json(raw_path, agent_native.wrap_candidates_response(rows_in))
                state.update(status='response_received', mode=agent_native.NATIVE_MODE)
                atomic_json(state_path, state)
            else:
                if state.get('status') not in {'new', 'uploading'}:
                    raise SystemExit('Earlier request outcome unknown; recover it, never resubmit blindly')
                if not args.allow_upload:
                    raise SystemExit('Needs --allow-upload (user-authorised paid analysis)')
                if not args.bottle_detection:
                    raise SystemExit('--bottle-detection is required in external Gemini mode')
                key = credentials.read_saved('gemini')
                if not key:
                    raise SystemExit('Official Gemini credential unavailable')
                bottle_state = gd.read_json(args.bottle_detection / 'state.json')
                state.setdefault('upload', dict(bottle_state.get('upload') or {}))
                save = lambda: atomic_json(state_path, state)
                state['status'] = 'uploading'; save()
                try:
                    uploaded = gd.ensure_upload(video, key, state, save)
                except gd.DetectionError:
                    state['upload'] = {}; save()          # the reused upload expired: upload once more
                    uploaded = gd.ensure_upload(video, key, state, save)
                payload = {'contents': [{'role': 'user', 'parts': [
                    {'fileData': {'mimeType': 'video/mp4', 'fileUri': uploaded['uri']}}, {'text': PROMPT}]}],
                    'generationConfig': dict(CONFIG)}
                state['status'] = 'request_pending'; save()
                try:
                    body, _ = gd.exchange(gd.API + '/v1beta/models/' + MODEL + ':generateContent', key, payload=payload, timeout=1800)
                    raw_path.write_bytes(body)
                except Exception:
                    state['status'] = 'request_unknown'; save(); raise
                state['status'] = 'response_received'; save()
        raw = gd.read_json(raw_path)
        candidate = raw['candidates'][0]
        if candidate.get('finishReason') != 'STOP':
            raise SystemExit('Response did not finish; retained, no paid retry')
        rows = json.loads(''.join(p.get('text', '') for p in candidate['content']['parts'] if not p.get('thought')))
        ours, fps, last = our_ingredients(), mapping['fps'], mapping['frame_count'] - 1
        found = []
        for row in rows:
            start = min(gd.timecode_frame(row['start_time'], fps), last)
            end = min(gd.timecode_frame(row['end_time'], fps), last)
            mine = is_ours(str(row.get('ingredient', '')), str(row.get('caption_text', '')), ours)
            found.append({**row, 'start_frame': start, 'end_frame': max(start, end),
                          'in_nutrisecret': mine, 'action': 'keep' if mine else 'review_and_replace'})
        result = {'schema_version': 'ingredient-detection-v1', 'model': raw.get('mode') or model_used, 'source_map_sha256': file_sha256(args.source_map),
                  'response_sha256': file_sha256(raw_path), 'our_ingredients': sorted(ours), 'findings': found,
                  'to_review': [f for f in found if not f['in_nutrisecret']]}
        atomic_json(cand_path, result)
        state.update(status='completed', candidates_sha256=file_sha256(cand_path)); atomic_json(state_path, state)
    print(json.dumps({'mode': result['model'], 'findings': len(found), 'to_review': [(f['start_time'], f['end_time'], f.get('ingredient')) for f in result['to_review']]},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
