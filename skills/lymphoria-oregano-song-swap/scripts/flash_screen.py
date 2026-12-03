"""call_flash for the vendored watermark code: official Gemini Flash on text + image parts, cached per request."""
from __future__ import annotations
import base64
import hashlib
import json
import mimetypes
from pathlib import Path
import urllib.request

import agent_native
import credentials

MODEL = 'gemini-3-flash-preview'
API = 'https://generativelanguage.googleapis.com/v1beta/models/'


def call_flash(parts, schema, run_dir, **_):
    if agent_native.is_native():
        raise RuntimeError('External Gemini Flash is disabled in Antigravity native mode (set REPLACE_PRODUCT_ALLOW_EXTERNAL_GEMINI=1 to override)')
    built, identity = [], [MODEL, json.dumps(schema, sort_keys=True)]
    for kind, value in parts:
        if kind == 'text':
            built.append({'text': value}); identity.append(value)
        else:
            data = Path(value).read_bytes()
            built.append({'inlineData': {'mimeType': mimetypes.guess_type(value)[0] or 'image/png',
                                         'data': base64.b64encode(data).decode('ascii')}})
            identity.append(hashlib.sha256(data).hexdigest())
    key_id = hashlib.sha256('\n'.join(identity).encode()).hexdigest()
    cache = Path(run_dir) / 'flash' / f'{key_id}.json'
    if cache.is_file():
        return {**json.loads(cache.read_text()), 'cache_hit': True}
    key = credentials.read_saved('gemini')
    if not key:
        raise RuntimeError('Official Gemini credential unavailable')
    payload = {'contents': [{'role': 'user', 'parts': built}],
               'generationConfig': {'temperature': 0, 'responseMimeType': 'application/json', 'responseSchema': schema}}
    request = urllib.request.Request(API + MODEL + ':generateContent', data=json.dumps(payload).encode(), method='POST',
                                     headers={'Content-Type': 'application/json', 'x-goog-api-key': key})
    with urllib.request.urlopen(request, timeout=300) as response:
        raw = json.load(response)
    text = ''.join(p.get('text', '') for p in raw['candidates'][0]['content']['parts'] if not p.get('thought'))
    result = {'status': 'completed', 'model': MODEL, 'result': json.loads(text)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result, ensure_ascii=False))
    return result
