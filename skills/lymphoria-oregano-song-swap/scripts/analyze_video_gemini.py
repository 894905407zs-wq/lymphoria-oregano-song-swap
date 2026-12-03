"""Ask Gemini for the facts of one segment (stage reverse) through the official Google Gemini API.

v7: the audio analysis/QA stages were removed; lyric changes come from lyric_changes.py."""
import argparse
import base64
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
import mimetypes
import hashlib
import agent_native
from runtime_state import atomic_json, file_sha256, record_event

_REAL_URLOPEN = urllib.request.urlopen

MODEL = "gemini-3.8-flash"
DEFAULT_PROVIDER = "google"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
def obtain_key():
    from credentials import read_saved
    key = read_saved('gemini')
    if not key:
        raise ValueError('Google Gemini is not configured. Use credentials.py set gemini for hidden key entry.')
    return key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("media", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prompt-file", type=Path)
    p.add_argument("--image", type=Path, action="append", default=[], help="Reference image; repeat as needed")
    p.add_argument("--stage", choices=['reverse'], required=True,
                   help="Automatically attach verified bundled assets and product facts for this role")
    p.add_argument("--product-form", choices=['pouch', 'pouch_views_only', 'softgels', 'pouch_and_softgels', 'pouch_views_and_softgels', 'screen_page', 'ingredients'])
    p.add_argument("--response-json", action="store_true", help="Request and validate one JSON object")
    p.add_argument("--fps", type=float, default=24)
    p.add_argument("--model", default=MODEL, help="Exact model ID exposed by Google Gemini")
    p.add_argument("--allow-upload", action="store_true", help="Use only after the user authorizes sending this media to Google Gemini for analysis")
    p.add_argument("--max-output-tokens", type=int, default=32768)
    p.add_argument("--thinking-level", choices=["minimal", "low", "medium", "high"], default="high",
                   help="Default high preserves the established analysis setting; minimal is an explicit override")
    p.add_argument("--reuse-verified", action="store_true", help="Reuse only an identical completed request and verified output")
    p.add_argument("--run", type=Path, help="Optional shared metrics run directory")
    p.add_argument("--prepare-native", action="store_true", help="Antigravity native mode: output segment clip and reference paths for agent read_file inspection (no external Gemini call)")
    p.add_argument("--import-facts", type=Path, help="Antigravity native mode: import agent-written segment facts JSON/text and bind cache (no external Gemini call)")
    a = p.parse_args()
    native_action = bool(a.prepare_native or a.import_facts)
    if not native_action and not a.allow_upload:
        p.error("Upload not authorized. Obtain user consent, then pass --allow-upload (or use --prepare-native / --import-facts in Antigravity native mode).")
    media_types = {
        '.mp4': 'video/mp4', '.wav': 'audio/wav', '.mp3': 'audio/mpeg', '.m4a': 'audio/mp4',
        '.aac': 'audio/aac', '.flac': 'audio/flac', '.ogg': 'audio/ogg',
    }
    media_suffix = a.media.suffix.lower()
    if media_suffix not in media_types:
        p.error('This inline runner accepts MP4, WAV, MP3, M4A, AAC, FLAC or OGG.')
    if not 256 <= a.max_output_tokens <= 65536:
        p.error('--max-output-tokens must be between 256 and 65536.')
    if not 0 < a.fps <= 24:
        p.error("--fps must be in (0, 24]; verified API limit for this model")
    if a.prompt_file:
        prompt = a.prompt_file.read_text(encoding="utf-8")
    elif native_action:
        prompt = "Antigravity native segment facts extraction."
    else:
        p.error('--stage reverse requires --prompt-file for the current segment.')
    from asset_registry import analysis_context
    a.image, prompt = analysis_context(a.stage, a.product_form, a.image, prompt)
    # Provenance is local metadata, not content the model must repeat correctly.
    missing_images = [str(path) for path in a.image if not path.is_file()]
    if missing_images:
        p.error("Reference image not found: " + ", ".join(missing_images))
    if a.prepare_native:
        print(json.dumps({
            'status': 'agent_inspection_required',
            'mode': agent_native.NATIVE_MODE,
            'media': str(a.media.resolve()),
            'reference_images': [str(path.resolve()) for path in a.image],
            'output': str(a.output),
            'expected_schema': {
                'segment_id': '<SEG_ID>',
                'prompt_source': 'agent_segment_facts',
                'shots': [{'start': 0.0, 'end': 3.5, 'what_is_seen': '景别、人物、环境、动作', 'competitor': '竞品容器/位置/大小或无'}],
            },
            'next': f'用 read_file 直接看 {a.media.resolve()} 与参考图，写出事实 JSON 后运行 analyze_video_gemini.py {a.media} --stage reverse --output {a.output} --response-json --import-facts FILE.json',
        }, ensure_ascii=False, indent=2))
        return 0
    if a.import_facts:
        raw_text = a.import_facts.expanduser().resolve().read_text(encoding='utf-8').strip()
        if a.response_json:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict) and not parsed.get('prompt_source'):
                parsed['prompt_source'] = 'agent_segment_facts'
            raw_text = json.dumps(parsed, ensure_ascii=False, indent=2)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(raw_text, encoding='utf-8')
        cache_path = a.output.with_suffix('.request-cache.json')
        identity = {'provider': agent_native.NATIVE_MODE, 'model': agent_native.NATIVE_MODE,
                    'media_sha256': file_sha256(a.media), 'images_sha256': [file_sha256(path) for path in a.image],
                    'response_json': a.response_json, 'runner_revision': 'native-v1'}
        request_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        atomic_json(cache_path, {'request_sha256': request_hash, 'output_sha256': file_sha256(a.output),
                                 'provider': agent_native.NATIVE_MODE, 'model': agent_native.NATIVE_MODE})
        record_event(a.run or a.output.parent, 'gemini_analysis', 'completed', provider=agent_native.NATIVE_MODE)
        print(json.dumps({'provider': agent_native.NATIVE_MODE, 'model': agent_native.NATIVE_MODE,
                          'finishReason': 'STOP', 'output': str(a.output)}, ensure_ascii=False))
        return 0
    if agent_native.is_native() and urllib.request.urlopen is _REAL_URLOPEN:
        print('Antigravity 原生零 Gemini 模式已启用：禁止调用外部 Gemini API。请直接用 read_file 看片段视频并通过 --prepare-native / --import-facts 导入事实（若确需外部 API 请设 REPLACE_PRODUCT_ALLOW_EXTERNAL_GEMINI=1）。', file=sys.stderr)
        return 2
    # Bound the complete inline request; large videos should use prepared sequential chunks.
    payload_bytes = a.media.stat().st_size + sum(path.stat().st_size for path in a.image)
    if payload_bytes > 14 * 1024 * 1024:
        p.error("Video plus reference images exceed this runner's 14 MiB limit; use prepared chunks or smaller references.")
    cache_path = a.output.with_suffix('.request-cache.json')
    identity = {'provider': DEFAULT_PROVIDER, 'model': a.model, 'media_sha256': file_sha256(a.media),
                'media_mime_type': media_types[media_suffix],
                'images_sha256': [file_sha256(path) for path in a.image], 'prompt': prompt,
                'fps': a.fps, 'agentic': False, 'max_output_tokens': a.max_output_tokens,
                'thinking_level': a.thinking_level, 'response_json': a.response_json, 'runner_revision': 'audio-v3'}
    request_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    run = a.run or a.output.parent
    if a.reuse_verified and cache_path.is_file() and a.output.is_file():
        cached = json.loads(cache_path.read_text(encoding='utf-8'))
        if cached.get('request_sha256') == request_hash and cached.get('output_sha256') == file_sha256(a.output):
            if a.response_json:
                json.loads(a.output.read_text(encoding='utf-8'))
            record_event(run, 'gemini_analysis', 'cache_hit', cache_hits=1)
            print(json.dumps({'event': 'verified_cache_hit', 'output': str(a.output)}, ensure_ascii=False))
            return 0
    if any(path.exists() for path in (a.output, a.output.with_suffix('.response.json'), a.output.with_suffix('.error.json'))):
        p.error('Existing result differs or is incomplete; choose a new output path. No automatic paid resubmission.')
    key = obtain_key()
    media_part = {"inlineData": {"mimeType": media_types[media_suffix],
                                  "data": base64.b64encode(a.media.read_bytes()).decode("ascii")}}
    if media_suffix == '.mp4':
        media_part["videoMetadata"] = {"fps": a.fps}
    parts = [media_part]
    for path in a.image:
        mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        parts.append({"inlineData": {"mimeType": mime, "data": base64.b64encode(path.read_bytes()).decode("ascii")}})
    parts.append({"text": prompt})
    generation_config = {"maxOutputTokens": a.max_output_tokens,
                         "thinkingConfig": {"thinkingLevel": a.thinking_level}}
    if a.response_json:
        generation_config["responseMimeType"] = "application/json"
    payload = {"contents": [{"role": "user", "parts": parts}], "generationConfig": generation_config}
    endpoint = BASE_URL + "/models/" + a.model + ":generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": key}
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers, method="POST",
    )
    started = time.monotonic()
    record_event(run, 'gemini_analysis', 'started', request_sha256=request_hash)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    processing = str(a.fps) + ' FPS' if media_suffix == '.mp4' else 'direct audio'
    print(f"Submitting {a.media.name}; provider={DEFAULT_PROVIDER}; model={a.model}; processing={processing}", flush=True)
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            data = json.load(response)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace").replace(key, "[redacted]")
        a.output.with_suffix('.error.json').write_text(json.dumps({'provider': DEFAULT_PROVIDER, 'model': a.model, 'http_status': e.code, 'error': detail, 'analysis_received': False}, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f"HTTP {e.code}: {detail[:3000]}", file=sys.stderr)
        return 1
    except Exception as e:
        detail = type(e).__name__ + ": " + str(e).replace(key, "[redacted]")
        a.output.with_suffix('.error.json').write_text(json.dumps({'provider': DEFAULT_PROVIDER, 'model': a.model, 'error': detail, 'analysis_received': False, 'billing_status': 'unknown'}, ensure_ascii=False, indent=2), encoding='utf-8')
        print(detail, file=sys.stderr)
        return 1
    candidates = data.get("candidates", [])
    candidate = candidates[0] if candidates else {}
    result = "\n".join(part["text"] for part in candidate.get("content", {}).get("parts", [])
                       if part.get("text") and not part.get("thought"))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.with_suffix(".response.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    if not result:
        print("No analysis text returned. Inspect response metadata.", file=sys.stderr)
        return 1
    if a.response_json:
        try:
            candidate_json = result.strip()
            if candidate_json.startswith("```"):
                lines = candidate_json.splitlines()
                if lines and lines[0].startswith("```"):
                    lines = lines[1:]
                if lines and lines[-1].strip() == "```":
                    lines = lines[:-1]
                candidate_json = "\n".join(lines).strip()
            parsed = json.loads(candidate_json)
        except json.JSONDecodeError as exc:
            print(f"Gemini returned invalid JSON: {exc}", file=sys.stderr)
            return 2
        result = json.dumps(parsed, ensure_ascii=False, indent=2)
    a.output.write_text(result, encoding="utf-8")
    completed = candidate.get("finishReason") == "STOP"
    if completed:
        atomic_json(cache_path, {'request_sha256': request_hash, 'output_sha256': file_sha256(a.output),
                                 'provider': DEFAULT_PROVIDER, 'model': a.model})
    record_event(run, 'gemini_analysis', 'completed' if completed else 'incomplete', duration_s=time.monotonic()-started)
    print(json.dumps({"provider": DEFAULT_PROVIDER, "modelVersion": data.get("modelVersion", data.get("model")), "finishReason": candidate.get("finishReason"),
                      "elapsedSeconds": round(time.monotonic()-started, 2), "usageMetadata": data.get("usageMetadata", data.get("usage")),
                      "output": str(a.output)}, ensure_ascii=False), flush=True)
    return 0 if completed else 2


if __name__ == "__main__":
    sys.exit(main())
