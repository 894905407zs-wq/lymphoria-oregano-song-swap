"""Local durable state and metrics; never store API keys."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from datetime import datetime, timezone


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def record_event(run, stage, event, **fields):
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    value = {**fields, 'stage': stage, 'event': event, 'epoch': time.time(),
             'time_utc': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid()}
    encoded = (json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    descriptor = os.open(run / 'runtime-events.jsonl', os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(descriptor, encoded)
    finally:
        os.close(descriptor)

