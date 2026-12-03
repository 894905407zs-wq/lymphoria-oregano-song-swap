#!/usr/bin/env python3
"""Antigravity native multimodal (see + hear) helpers for replace-product-prompts-timecode.

By default in this Antigravity plugin, EVERY step that previously called external Google
Gemini APIs (timecode product detection, ingredient visual detection, per-segment reverse
facts, and watermark Flash checks) is performed directly by the executing Antigravity agent
using its native video/image/audio understanding via `read_file`.

Set `REPLACE_PRODUCT_ALLOW_EXTERNAL_GEMINI=1` only if you explicitly want to opt back into
external Google Gemini API calls.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

NATIVE_MODE = 'antigravity_native'


def is_native() -> bool:
    """True when running in Antigravity native see+hear mode (zero external Gemini API)."""
    if os.environ.get('REPLACE_PRODUCT_ALLOW_EXTERNAL_GEMINI', '').strip().lower() in ('1', 'true', 'yes'):
        return False
    if os.environ.get('REPLACE_PRODUCT_NO_EXTERNAL_GEMINI', '').strip().lower() in ('0', 'false', 'no'):
        return False
    return True


def native_uri(timecoded_sha256: str) -> str:
    return f'agent://{NATIVE_MODE}/{timecoded_sha256}'


def wrap_candidates_response(rows: list[dict]) -> dict:
    """Wrap agent-authored candidate rows in the canonical response schema expected by parse_response."""
    return {
        'mode': NATIVE_MODE,
        'candidates': [{
            'finishReason': 'STOP',
            'content': {
                'parts': [{'text': json.dumps(rows, ensure_ascii=False)}],
            },
        }],
    }


def ensure_sweep_sheets(source_map: Path, sweep_dir: Path) -> list[str]:
    """Ensure 1fps timecoded contact sheets exist for Antigravity visual inspection."""
    manifest = sweep_dir / 'sweep-manifest.json'
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding='utf-8'))
            sheets = [str(s['path']) for s in data.get('sheets', []) if Path(s['path']).is_file()]
            if sheets:
                return sheets
        except (OSError, ValueError, KeyError):
            pass
    try:
        import source_product_detection as spd
        sweep_dir.mkdir(parents=True, exist_ok=True)
        res = spd.sweep(source_map, sweep_dir)
        sheets = res.get('sheets') if isinstance(res, dict) else None
        if sheets:
            return [str(s['path'] if isinstance(s, dict) else s) for s in sheets]
    except Exception:
        pass
    return sorted(str(p) for p in sweep_dir.glob('*.jpg')) if sweep_dir.is_dir() else []
