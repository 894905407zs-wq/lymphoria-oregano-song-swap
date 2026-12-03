#!/usr/bin/env python3
"""Graft only the changed lyric lines onto the ORIGINAL song (no full re-sing).

plan      lyrics-map + source-audio word ASR -> graft-plan.json (one replace window per changed line group,
          whole-line promo deletions as local cuts snapped to video frames)
run       upload the source audio once (APIMART /uploads/audios), create one Suno uploadTask, then one
          /music/generations/replaceMusic per window (parallel). Each candidate is checked by local ASR
          against the revised words; a window is retried only when no candidate sang the new words
          (first + up to 3 retries). Paid POSTs are journaled and never blindly repeated.
assemble  align each selected candidate to the source (lag search on the returned context), pick entry/exit
          crossfade points inside the context where candidate and source sound most alike, splice the FULL
          MIX (no stem separation), apply deletion cuts, write final-song.wav + graft-report.json.

Everything outside the replace windows (and deletion cuts) is the source audio sample-for-sample, so the
final audio keeps the source timeline; hard recut then only removes the deleted spans from the picture.
Validated 2026-11-21 on LYMPHORIA 2799042573824154: replaceMusic keeps beat grid and window length,
returns window + ~2 s context each side, two candidates, about USD 0.045 per call.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import difflib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

import numpy as np

from credentials import read_saved
from runtime_state import atomic_json, file_sha256

API = "https://api.apimart.ai/v1"
SR = 48000
PLAN_SCHEMA = "suno-graft-plan-v1"
REPORT_SCHEMA = "suno-graft-report-v1"
MAX_ATTEMPTS = 4
UPLOAD_LIMIT = 15 * 1024 * 1024
MAX_UPLOAD_SECONDS = 460.0
CHUNK_MAX_SECONDS = 360.0
CHUNK_PAD_SECONDS = 90.0
MAX_SUNO_WINDOW_S = 14.0  # >14-16s Suno replaceMusic windows truncate/drift; auto-split on phrase boundaries
CROSSFADE = 0.12
DELETE_CROSSFADE = 0.06
TERMINAL = {"completed", "failed", "submit_failed", "cancelled", "canceled", "error"}
SCRIPTS = Path(__file__).resolve().parent


class GraftError(RuntimeError):
    pass


# ---------------------------------------------------------------- helpers

def ffmpeg_bin() -> str:
    return os.environ.get("REPLACE_PRODUCT_FFMPEG") or os.environ.get("FFMPEG") or "ffmpeg"


def decode(path: Path) -> np.ndarray:
    out = subprocess.run([ffmpeg_bin(), "-v", "error", "-i", str(path), "-vn", "-f", "f32le", "-ac", "2",
                          "-ar", str(SR), "-"], check=True, capture_output=True).stdout
    data = np.frombuffer(out, np.float32).reshape(-1, 2).copy()
    if not len(data):
        raise GraftError(f"No audio decoded from {path}")
    return data


def write_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    subprocess.run([ffmpeg_bin(), "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
                    "-c:a", "pcm_s24le", str(tmp)], input=np.ascontiguousarray(audio, np.float32).tobytes(), check=True)
    tmp.replace(path)


def letters(text: str) -> str:
    return re.sub(r"[^a-z0-9áéíóúñü]", "", text.casefold())


def tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:['’][^\W_]+)?", text.casefold())


def similarity(a: str, b: str) -> float:
    a, b = letters(a), letters(b)
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def load(path: Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise GraftError(f"Expected one JSON object: {path}")
    return value


# ---------------------------------------------------------------- plan

def refine_units(lines: list[dict], words: list[dict]) -> list[dict]:
    """Map every lyric unit onto actual source ASR word times (Gemini times are only approximate)."""
    unit_tokens, owner = [], []
    for index, line in enumerate(lines):
        for token in tokens(line["original_text"]):
            unit_tokens.append(token); owner.append(index)
    asr_tokens = [(tokens(w["word"]) or [""])[0] for w in words]
    matched: dict[int, list[int]] = {}
    token_word: dict[int, int] = {}
    for tag, a0, a1, b0, b1 in difflib.SequenceMatcher(None, unit_tokens, asr_tokens, autojunk=False).get_opcodes():
        if tag == "equal":
            for k in range(a1 - a0):
                matched.setdefault(owner[a0 + k], []).append(b0 + k)
                token_word[a0 + k] = b0 + k
    first_token = {}
    for t, o in enumerate(owner):
        first_token.setdefault(o, t)
    refined = []
    for index, line in enumerate(lines):
        hits = matched.get(index, [])
        near = [i for i in hits if abs(words[i]["start"] - line["start"]) < 6 or abs(words[i]["end"] - line["end"]) < 6]
        if len(near) >= max(1, len(tokens(line["original_text"])) // 3):
            start, end, basis = words[min(near)]["start"], words[max(near)]["end"], "source_asr_words"
        else:
            start, end, basis = float(line["start"]), float(line["end"]), "gemini_unit_time"
        base = first_token.get(index, 0)
        times = [(words[token_word[base + j]]["start"], words[token_word[base + j]]["end"]) if base + j in token_word else None
                 for j in range(len(tokens(line["original_text"])))]
        refined.append({**line, "t0": float(start), "t1": float(end), "time_basis": basis, "token_times": times})
    for a, b in zip(refined, refined[1:]):
        if b["t0"] < a["t1"]:
            b["t0"] = a["t1"]
    return refined


def build_plan(args) -> dict:
    lyrics_map = load(args.lyrics_map)
    if lyrics_map.get("schema_version") != "locked-lyrics-map-v3":
        raise GraftError("Graft needs the locked-lyrics-map-v3 built by lyric_changes.py build")
    asr = load(args.source_asr)
    words = asr.get("words") or []
    if asr.get("status") != "asr_complete_unreviewed" or not words:
        raise GraftError("Source-audio ASR words are required (transcribe_audio.py on the source audio)")
    duration = len(decode(args.source_media)) / SR
    units = refine_units(lyrics_map["lines"], words)
    windows, deletions, group = [], [], []

    def close(group):
        first, last = group[0], group[-1]
        i0, i1 = units.index(first), units.index(last)
        prev_end = units[i0 - 1]["t1"] if i0 > 0 else 0.0
        next_start = units[i1 + 1]["t0"] if i1 + 1 < len(units) else duration
        # ASR word edges often abut (prev end == this start); allow cutting into the previous word's
        # tail rather than starting after this line's first onset. Suno regenerates the window anyway.
        start = max(first["t0"] - .2, prev_end - .15, 0.0)
        end = min(last["t1"] + .3, next_start - .05, duration - .05)
        end = max(end, last["t1"] - .1)
        # Pre/post context lines MUST use original_text (what the uploaded source audio actually sings
        # outside [start_s, end_s]); using revised_text from a neighbour sub-window causes Suno beat/lyric hallucination.
        context = [u["original_text"] for u in units[max(0, i0 - 1):i0] if not u["deleted"]]
        context += [u["revised_text"] for u in group]
        context += [u["original_text"] for u in units[i1 + 1:i1 + 2] if not u["deleted"]]
        removed = []
        for u in group:
            before, after = tokens(u["original_text"]), tokens(u["revised_text"])
            for tag, a0, a1, _, _ in difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
                if tag in ("delete", "replace"):
                    removed += [t for t in u["token_times"][a0:a1] if t]
        centre = round((min(t[0] for t in removed) + max(t[1] for t in removed)) / 2, 3) if removed else None
        windows.append({"id": f"W{len(windows) + 1:02d}", "unit_ids": [u["id"] for u in group],
                        "removed_words_center_s": centre,
                        "start_s": round(start, 3), "end_s": round(end, 3),
                        "original_text": "\n".join(u["original_text"] for u in group),
                        "infill_lyrics": "\n".join(u["revised_text"] for u in group),
                        "prompt": "\n".join(context), "time_basis": sorted({u["time_basis"] for u in group})})

    for index, unit in enumerate(units):
        if unit["deleted"]:
            if group:
                close(group); group = []
            nxt = units[index + 1]["t0"] if index + 1 < len(units) else duration
            prev_end = units[index - 1]["t1"] if index > 0 else 0.0
            start = max(prev_end, unit["t0"] - .05)
            end = min(nxt - .03, duration) if index + 1 < len(units) else duration
            frame = 1 / args.fps
            start, end = round(start / frame) * frame, round(end / frame) * frame
            if end > start:
                deletions.append({"unit_id": unit["id"], "start_s": round(start, 6), "end_s": round(end, 6),
                                  "original_text": unit["original_text"]})
        elif unit["changed"]:
            max_win = float(getattr(args, "max_window_s", MAX_SUNO_WINDOW_S))
            gap_split = bool(group and unit["t0"] - group[-1]["t1"] > 1.0)
            len_split = bool(group and (unit["t1"] - group[0]["t0"]) > max_win)
            if gap_split or len_split:
                close(group); group = []
            group.append(unit)
        elif group:
            close(group); group = []
    if group:
        close(group)
    warnings = [f"{w['id']}: window {w['end_s'] - w['start_s']:.1f}s exceeds {MAX_SUNO_WINDOW_S:.0f}s; split on phrase/bar boundary before submitting to avoid Suno truncation/drift" for w in windows
                if w["end_s"] - w["start_s"] > MAX_SUNO_WINDOW_S + 1.0]
    # Gemini's whole-song unit times drift by 10-20 s on long songs (seen 2026-11-21); a window placed on them
    # replaces the wrong words. Fix the unit's original text/times from the source ASR before paying.
    warnings += [f"{w['id']}: placed on Gemini unit time, not source ASR words - correct the unit before run"
                 for w in windows if "gemini_unit_time" in w["time_basis"]]
    plan = {"schema_version": PLAN_SCHEMA, "source_language": lyrics_map.get("source_language"),
            "source_media": str(Path(args.source_media).resolve()), "source_media_sha256": file_sha256(args.source_media),
            "source_duration": round(duration, 6), "fps": args.fps,
            "lyrics_map": str(Path(args.lyrics_map).resolve()), "lyrics_map_sha256": file_sha256(args.lyrics_map),
            "source_asr_sha256": file_sha256(args.source_asr),
            "tags": (args.style_file.read_text(encoding="utf-8").strip() if args.style_file else str(lyrics_map.get("style", "")).strip())
                    or "same singer, melody, tempo and arrangement as the original song",
            "windows": windows, "deletions": deletions, "warnings": warnings}
    atomic_json(args.output, plan)
    return plan


# ---------------------------------------------------------------- APIMART

class Api:
    def __init__(self):
        self.key = os.environ.get("APIMART_API_KEY") or read_saved("apimart")
        if not self.key:
            raise GraftError("APIMART key missing; run bootstrap credential setup in the user's terminal")

    def call(self, path: str, payload=None, upload: Path | None = None, timeout=300):
        headers = {"Authorization": f"Bearer {self.key}", "User-Agent": "Antigravity-NutriSecret-Skill"}
        body = None
        if upload is not None:
            boundary = uuid.uuid4().hex
            body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"source.mp3\"\r\n"
                    "Content-Type: audio/mpeg\r\n\r\n").encode() + upload.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
            headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        elif payload is not None:
            body = json.dumps(payload).encode(); headers["Content-Type"] = "application/json"
        request = urllib.request.Request(API + path, data=body, headers=headers, method="POST" if body else "GET")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def poll(self, task_id: str, max_wait=1800, every=6) -> dict:
        started = time.monotonic()
        while time.monotonic() - started < max_wait:
            try:
                data = self.call(f"/music/tasks/{task_id}", timeout=60).get("data") or {}
            except (urllib.error.URLError, OSError, ValueError):
                time.sleep(every); continue
            if data.get("status") in TERMINAL:
                return data
            time.sleep(every)
        raise GraftError(f"{task_id}: still running after {max_wait}s; rerun 'run' to keep polling (no new POST)")


class Ledger:
    def __init__(self, path: Path):
        self.path, self.lock = path, threading.RLock()
        self.data = load(path) if path.is_file() else {"schema_version": "suno-graft-ledger-v1", "windows": {}}

    def save(self):
        with self.lock:
            atomic_json(self.path, self.data)

    def window(self, wid: str) -> dict:
        with self.lock:
            return self.data["windows"].setdefault(wid, {"attempts": []})


def paid_post(api: Api, ledger: Ledger, record: dict, path: str, payload: dict) -> str:
    """POST once. An interrupted/unknown POST is never resent automatically."""
    if record.get("task_id"):
        return record["task_id"]
    if record.get("status") == "posting":
        raise GraftError(f"{record.get('label')}: earlier POST outcome unknown; check the APIMART console and "
                         "rerun with --attach-task LABEL=TASK_ID, or --forget-unknown LABEL to allow one new POST")
    record.update(status="posting", request=payload, posted_at=time.time()); ledger.save()
    try:
        response = api.call(path, payload)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:2000]
        if 400 <= exc.code < 500 and exc.code not in (408, 429):
            record.update(status="rejected", error=f"HTTP {exc.code}: {detail}"); ledger.save()
            raise GraftError(f"{record.get('label')}: request rejected HTTP {exc.code}: {detail}") from exc
        raise
    try:
        task_id = response["data"][0]["task_id"]
    except (KeyError, IndexError, TypeError) as exc:
        record.update(submit_response=response); ledger.save()
        raise GraftError(f"{record.get('label')}: POST response without task_id") from exc
    record.update(status="submitted", task_id=task_id, submit_response=response); ledger.save()
    return task_id


def plan_upload_chunks(windows: list[dict], duration: float) -> list[dict]:
    """APIMART Suno uploadTask rejects audio over 8 min (480 s). Long tracks are sliced into <=360 s chunks."""
    if duration <= MAX_UPLOAD_SECONDS:
        return [{"key": "source", "offset_s": 0.0, "end_s": duration, "windows": list(windows)}]
    ordered = sorted(windows, key=lambda w: w["start_s"])
    groups: list[list[dict]] = []
    for w in ordered:
        if not groups or (w["end_s"] - groups[-1][0]["start_s"]) > CHUNK_MAX_SECONDS - 40.0:
            groups.append([w])
        else:
            groups[-1].append(w)
    chunks = []
    for idx, grp in enumerate(groups, 1):
        span_start, span_end = grp[0]["start_s"], grp[-1]["end_s"]
        c_start = max(0.0, span_start - CHUNK_PAD_SECONDS)
        c_end = min(duration, span_end + CHUNK_PAD_SECONDS)
        if c_end - c_start > CHUNK_MAX_SECONDS:
            mid = (span_start + span_end) / 2.0
            c_start = max(0.0, mid - CHUNK_MAX_SECONDS / 2.0)
            c_end = min(duration, c_start + CHUNK_MAX_SECONDS)
        elif c_end - c_start < min(duration, 180.0):
            need = min(duration, 180.0) - (c_end - c_start)
            c_start = max(0.0, c_start - need)
            c_end = min(duration, c_start + min(duration, 180.0))
        c_start = round(int(round(c_start * SR)) / SR, 6)
        c_end = round(int(round(c_end * SR)) / SR, 6)
        chunks.append({"key": f"chunk{idx}", "offset_s": c_start, "end_s": c_end, "windows": grp})
    return chunks


def source_task(api: Api, ledger: Ledger, plan: dict, work: Path, chunk: dict | None = None) -> str:
    chunk = chunk or {"key": "source", "offset_s": 0.0, "end_s": plan["source_duration"]}
    key = chunk["key"]
    with ledger.lock:
        if key == "source":
            src = ledger.data.setdefault("source", {"label": "source"})
        else:
            src = ledger.data.setdefault("chunks", {}).setdefault(key, {"label": key})
        if src.get("source_media_sha256") not in (None, plan["source_media_sha256"]):
            raise GraftError("Ledger belongs to a different source; use a new output dir")
        src["source_media_sha256"] = plan["source_media_sha256"]
        src["offset_s"] = chunk["offset_s"]
        src["end_s"] = chunk["end_s"]
    if src.get("upload_task_done"):
        return src["task_id"]
    if not src.get("url"):
        mp3 = work / ("graft-upload.mp3" if key == "source" else f"graft-upload-{key}.mp3")
        chunk_dur = max(1.0, chunk["end_s"] - chunk["offset_s"])
        bitrate = max(96, min(192, int(UPLOAD_LIMIT * 0.95 * 8 / chunk_dur / 1000)))
        if key == "source":
            subprocess.run([ffmpeg_bin(), "-v", "error", "-y", "-i", plan["source_media"], "-vn", "-ac", "2", "-ar", "44100",
                            "-b:a", f"{bitrate}k", str(mp3)], check=True)
        else:
            full = decode(Path(plan["source_media"]))
            s0 = max(0, int(round(chunk["offset_s"] * SR)))
            s1 = min(len(full), int(round(chunk["end_s"] * SR)))
            subprocess.run([ffmpeg_bin(), "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
                            "-ac", "2", "-ar", "44100", "-b:a", f"{bitrate}k", str(mp3)],
                           input=np.ascontiguousarray(full[s0:s1], np.float32).tobytes(), check=True)
        uploaded = api.call("/uploads/audios?retention_days=3", upload=mp3)
        src.update(url=uploaded["url"], upload_expires_at=uploaded.get("expires_at"), upload_mp3_sha256=file_sha256(mp3))
        ledger.save()
    task_id = paid_post(api, ledger, src, "/music/generations/uploadTask", {"audioFilePath": src["url"]})
    data = api.poll(task_id)
    if data.get("status") != "completed":
        raise GraftError(f"uploadTask {task_id} ended {data.get('status')}: {data.get('error')}")
    src.update(upload_task_done=True, upload_cost=data.get("cost")); ledger.save()
    return task_id


_asr_lock = threading.Lock()


_medium = {}


def medium_words(path: Path, language: str) -> list[dict] | None:
    """small/small.en hallucinate ('Thanks for watching!') on short music-heavy clips; use a locally cached
    faster-whisper medium when present (never downloads)."""
    try:
        from faster_whisper import WhisperModel
        with _asr_lock:
            if "model" not in _medium:
                _wt = int(os.environ.get("REPLACE_PRODUCT_FFMPEG_THREADS") or os.environ.get("OMP_NUM_THREADS") or "4")
                _medium["model"] = WhisperModel("medium", device="cpu", compute_type="int8", cpu_threads=_wt, local_files_only=True)
            segments, _ = _medium["model"].transcribe(str(path), language=language, word_timestamps=True, beam_size=5)
            return [{"word": w.word.strip(), "start": w.start, "end": w.end} for seg in segments for w in seg.words or []]
    except Exception:
        _medium["model"] = None
        return None


def candidate_words(path: Path, language: str) -> list[dict]:
    cached = path.with_suffix(".medium.json")
    if cached.is_file():
        return json.loads(cached.read_text(encoding="utf-8"))
    if _medium.get("model", True) is not None:
        found = medium_words(path, language)
        if found is not None:
            cached.write_text(json.dumps(found), encoding="utf-8")
            return found
    """Local ASR of one candidate. A local ASR failure must stop the run: treating it as
    'did not sing the new words' would trigger paid retries for nothing (happened 2026-11-21)."""
    prefix = path.with_suffix("")
    words_file = prefix.with_suffix(".words.json")
    if not words_file.is_file():
        env = dict(os.environ)
        if not env.get("REPLACE_PRODUCT_MODEL_CACHE") and (SCRIPTS.parent / ".runtime" / "models").is_dir():
            env["REPLACE_PRODUCT_MODEL_CACHE"] = str(SCRIPTS.parent / ".runtime" / "models")
        with _asr_lock:
            done = subprocess.run([sys.executable, str(SCRIPTS / "transcribe_audio.py"), str(path), "--language", language,
                                   "--output-prefix", str(prefix)], capture_output=True, text=True, env=env)
        if not words_file.is_file():
            if "No timed spoken/sung words detected" in (done.stderr or "") + (done.stdout or ""):
                return []          # a real result: the candidate has no recognisable singing
            tail = (done.stderr or done.stdout or "").strip().splitlines()[-3:]
            raise GraftError(f"Local ASR failed for {path.name}; fix ASR before any paid retry: {' | '.join(tail)}")
    data = load(words_file)
    if data.get("status") != "asr_complete_unreviewed":
        raise GraftError(f"Local ASR incomplete for {path.name}")
    return data.get("words") or []


def score_candidate(path: Path, window: dict, language: str) -> dict:
    duration = len(decode(path)) / SR
    span = window["end_s"] - window["start_s"]
    pre = (duration - span) / 2 if abs(duration - span - 4.0) < .5 else 2.0   # shortened windows keep ~2 s context
    sung = " ".join(w["word"] for w in candidate_words(path, language)
                    if pre - .3 <= (w["start"] + w["end"]) / 2 <= duration - 2.0 + .3)
    new, old = similarity(window["infill_lyrics"], sung), similarity(window["original_text"], sung)
    # Completeness: share of the intended new words that were actually sung (fuzzy per word, so ASR
    # spellings like "lymph lube" still count). Both candidates of a call get this; the fuller one wins.
    sung_tokens = tokens(sung)
    heard = sung_tokens + [a + b for a, b in zip(sung_tokens, sung_tokens[1:])]   # "lymph loop" -> lymphloop
    found = lambda t: any(difflib.SequenceMatcher(None, t, x).ratio() >= .75 for x in heard)
    wanted = tokens(window["infill_lyrics"])
    before = tokens(window["original_text"])
    changed = [t for tag, _, _, b0, b1 in difflib.SequenceMatcher(None, before, wanted, autojunk=False).get_opcodes()
               if tag in ("replace", "insert") for t in wanted[b0:b1]]
    coverage = sum(map(found, wanted)) / len(wanted) if wanted else 0.0
    changed_coverage = sum(map(found, changed)) / len(changed) if changed else coverage
    # Stricter for the brand: ensure NutriSecret (or "nutri" + "secret") is actually heard.
    brand_missing = "nutrisecret" in wanted and not any(difflib.SequenceMatcher(None, "nutrisecret", x).ratio() >= .85 for x in heard)
    verdict = ("old_words" if old >= .6 and old > new + .05 else          # clearly sang the old lyrics: paid retry
               "unverified" if brand_missing else                         # brand not heard: Gemini listens, no retry
               "new_words" if new >= .6 and new > old + .05 else "unverified")
    return {"file": str(path), "sha256": file_sha256(path), "duration": round(duration, 3), "asr_text": sung,
            "score_revised": round(new, 3), "score_original": round(old, 3), "coverage": round(coverage, 3),
            "changed_coverage": round(changed_coverage, 3), "brand_heard": not brand_missing, "pass": verdict == "new_words", "verdict": verdict}


def run_window(api: Api, ledger: Ledger, plan: dict, window: dict, source_id: str, work: Path, max_attempts: int, offset_s: float = 0.0) -> dict:
    record = ledger.window(window["id"])
    for number in range(1, max_attempts + 1):
        while len(record["attempts"]) < number:
            record["attempts"].append({"label": f"{window['id']}-a{len(record['attempts']) + 1}"})
        attempt = record["attempts"][number - 1]
        if not attempt.get("candidates"):
            payload = {"model": "suno", "task_id": source_id, "audio_index": 1,
                       "start_s": round(window["start_s"] - offset_s, 3),
                       "end_s": round(window["end_s"] - offset_s, 3),
                       "prompt": window["prompt"], "infill_lyrics": window["infill_lyrics"],
                       "tags": plan["tags"][:1000], "title": "NutriSecret", "audio_format": "wav"}
            task_id = paid_post(api, ledger, attempt, "/music/generations/replaceMusic", payload)
            data = api.poll(task_id)
            attempt.update(status=data.get("status"), cost=data.get("cost"))
            if data.get("status") != "completed":
                attempt["error"] = data.get("error"); ledger.save()
                continue
            files = []
            for index, track in enumerate((data.get("result") or {}).get("music") or [], 1):
                if not track.get("audio_url"):
                    continue
                target = work / f"{window['id']}-a{number}-c{index}.wav"
                if not target.is_file():
                    urllib.request.urlretrieve(track["audio_url"], target)
                files.append(str(target))
            attempt["candidates"] = [{"file": f} for f in files]; ledger.save()
        scored = [score_candidate(Path(c["file"]), window, plan["source_language"]) for c in attempt["candidates"]]
        attempt["candidates"] = scored; ledger.save()
        # Suno returns two near-identical takes; pick the one that sang the new lyrics most completely.
        # First the changed words (brand, ingredients, stick pack), then the whole line.
        passing = sorted((c for c in scored if c["pass"]),
                         key=lambda c: (c.get("changed_coverage", 0), c.get("coverage", 0), c["score_revised"]), reverse=True)
        if passing:
            record["selected"] = {**passing[0], "attempt": number, "selection": "PASS"}; ledger.save()
            return record["selected"]
        unverified = [c for c in scored if c["verdict"] == "unverified"]
        if unverified:
            # Local ASR could not tell. Never pay for a retry on that: Gemini listens, then `select`.
            record["needs_listen"] = [c["file"] for c in unverified]; ledger.save()
            return {"selection": "NEEDS_LISTEN", "attempt": number, "asr_text": " / ".join(c["asr_text"] for c in unverified),
                    "score_revised": max(c["score_revised"] for c in unverified)}
    pool = [c for a in record["attempts"] for c in a.get("candidates", []) if "score_revised" in c]
    if not pool:
        raise GraftError(f"{window['id']}: no downloadable candidate after {max_attempts} attempts")
    best = max(pool, key=lambda c: c["score_revised"])
    record["selected"] = {**best, "attempt": max_attempts, "selection": "BEST_AVAILABLE"}; ledger.save()
    return record["selected"]


def run(args) -> dict:
    plan = load(args.plan)
    work = args.output_dir; work.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(work / "graft-ledger.json")
    all_src_recs = [ledger.data.get("source", {})] + list((ledger.data.get("chunks") or {}).values())
    for item in args.attach_task or []:
        label, task = item.split("=", 1)
        for rec in all_src_recs + [a for w in ledger.data["windows"].values() for a in w["attempts"]]:
            if rec.get("label") == label:
                rec.update(task_id=task, status="submitted")
    for label in args.forget_unknown or []:
        for rec in all_src_recs + [a for w in ledger.data["windows"].values() for a in w["attempts"]]:
            if rec.get("label") == label and rec.get("status") == "posting" and not rec.get("task_id"):
                rec["status"] = "forgotten_unknown"; rec.pop("request", None)
    ledger.save()
    if not plan["windows"]:
        return {"status": "no_replace_windows", "ledger": str(ledger.path)}
    if not args.allow_submit:
        raise GraftError("Paid Suno calls need --allow-submit (user-authorized scope)")
    api = Api()
    chunks = plan_upload_chunks(plan["windows"], float(plan["source_duration"]))
    win_jobs = []
    for chunk in chunks:
        cid = source_task(api, ledger, plan, work, chunk)
        for w in chunk["windows"]:
            win_jobs.append((w, cid, chunk["offset_s"]))
    with ThreadPoolExecutor(max_workers=min(4, len(win_jobs))) as pool:
        job_results = list(pool.map(lambda j: run_window(api, ledger, plan, j[0], j[1], work, args.max_attempts, j[2]),
                                    win_jobs))
    by_id = {w["id"]: r for (w, _, _), r in zip(win_jobs, job_results)}
    results = [by_id[w["id"]] for w in plan["windows"]]
    cost = sum(float(a.get("cost") or 0) for w in ledger.data["windows"].values() for a in w["attempts"])
    cost += float(ledger.data.get("source", {}).get("upload_cost") or 0)
    cost += sum(float(c.get("upload_cost") or 0) for c in (ledger.data.get("chunks") or {}).values())
    waiting = [w["id"] for w, r in zip(plan["windows"], results) if r["selection"] == "NEEDS_LISTEN"]
    summary = {"status": "needs_listen" if waiting else "selected", "needs_listen": waiting,
               "next": ("Agent natively listens via read_file to each needs_listen candidate; then `select --window W --candidate FILE --basis ...`"
                        if waiting else "assemble"),
               "ledger": str(ledger.path), "cost_usd": round(cost, 4),
               "windows": {w["id"]: {k: r[k] for k in ("selection", "attempt", "asr_text", "score_revised")}
                           for w, r in zip(plan["windows"], results)}}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


# ---------------------------------------------------------------- assemble

def ncc(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.dot(x, y) / math.sqrt(float(np.dot(x, x)) * float(np.dot(y, y)) + 1e-12))


def find_offset(src_mono: np.ndarray, cand_mono: np.ndarray, nominal: float, context: float) -> tuple[float, float]:
    probe_len = int(max(.6, min(context - .2, 1.8)) * SR)
    head = cand_mono[int(.1 * SR):int(.1 * SR) + probe_len]
    best = (-2.0, nominal)
    for lag in np.arange(-.15, .1501, .0005):
        i = int(round((nominal + lag + .1) * SR))
        if i < 0 or i + len(head) > len(src_mono):
            continue
        best = max(best, (ncc(src_mono[i:i + len(head)], head), nominal + lag))
    return best[1], best[0]


def spectral_distance(a: np.ndarray, b: np.ndarray) -> float:
    win = np.hanning(len(a))
    fa, fb = np.abs(np.fft.rfft(a * win)), np.abs(np.fft.rfft(b * win))
    return float(np.mean(np.abs(np.log1p(fa * 50) - np.log1p(fb * 50))))


def best_cut(src_mono, cand_mono, offset, lo, hi) -> float:
    half = int(CROSSFADE * SR / 2)
    best = (1e9, (lo + hi) / 2)
    for t in np.arange(lo, hi, .01):
        i, j = int(t * SR), int((t - offset) * SR)
        if i - half < 0 or j - half < 0 or j + half > len(cand_mono) or i + half > len(src_mono):
            continue
        best = min(best, (spectral_distance(src_mono[i - half:i + half], cand_mono[j - half:j + half]), t))
    return best[1]


def xcorr_best(src_mono: np.ndarray, probe: np.ndarray, lo_s: float, hi_s: float) -> tuple[float, float, np.ndarray]:
    """Normalized cross-correlation of probe against src start positions in [lo_s, hi_s] (FFT)."""
    i0, i1 = max(0, int(lo_s * SR)), min(len(src_mono) - len(probe), int(hi_s * SR))
    if i1 <= i0:
        return lo_s, -1.0, np.array([])
    seg = src_mono[i0:i1 + len(probe)]
    n = 1 << int(math.ceil(math.log2(len(seg) + len(probe))))
    corr = np.fft.irfft(np.fft.rfft(seg, n) * np.conj(np.fft.rfft(probe, n)), n)[:i1 - i0 + 1]
    energy = np.sqrt(np.maximum(np.convolve(seg ** 2, np.ones(len(probe)), "valid")[:len(corr)], 1e-12))
    score = corr / (energy * math.sqrt(float(np.dot(probe, probe))) + 1e-12)
    k = int(np.argmax(score))
    return (i0 + k) / SR, float(score[k]), score


def align_candidate(mono, cmono, window) -> dict:
    """Head and tail context are aligned separately: a window whose lyrics got shorter (deleted promo
    phrase) comes back shorter, so the tail offset exceeds the head offset by the removed seconds."""
    dur, span = len(cmono) / SR, window["end_s"] - window["start_s"]
    pre = (dur - span) / 2 if abs(dur - span - 4.0) < .5 else 2.0
    head_offset, head_corr = find_offset(mono, cmono, window["start_s"] - pre, pre)
    probe = cmono[len(cmono) - int(1.9 * SR):len(cmono) - int(.1 * SR)]
    probe_at = dur - 1.9
    # Expected shrink comes from the returned length (window + ~2 s context each side). Search only near it:
    # the beat grid repeats every bar, so a wide search locks onto the wrong bar (seen 2026-11-21).
    expected = max(0.0, (span + 4.0) - dur) if dur < span + 3.5 else 0.0
    radius = .5 if expected else .15
    centre = head_offset + expected + probe_at
    pos, tail_corr, _ = xcorr_best(mono, probe, centre - radius, centre + radius)
    tail_offset = pos - probe_at
    if abs(tail_offset - head_offset) < .06:
        tail_offset = head_offset
    return {"head_offset": head_offset, "tail_offset": tail_offset, "head_corr": head_corr, "tail_corr": tail_corr,
            "shrink_s": tail_offset - head_offset, "duration": dur}


def assemble(args) -> dict:
    plan, ledger = load(args.plan), load(args.ledger)
    if file_sha256(plan["source_media"]) != plan["source_media_sha256"]:
        raise GraftError("Source media changed since the plan")
    src = decode(Path(plan["source_media"])); mono = src.mean(1)
    fps, h, k = float(plan["fps"]), int(CROSSFADE * SR / 2), int(CROSSFADE * SR)
    edits, rows, video_cuts = [], [], []
    windows = sorted(plan["windows"], key=lambda w: w["start_s"])
    previous_exit = 0.0
    for index, window in enumerate(windows):
        next_start = windows[index + 1]["start_s"] if index + 1 < len(windows) else math.inf
        selected = ledger["windows"].get(window["id"], {}).get("selected")
        if not selected:
            raise GraftError(f"{window['id']}: no selected candidate; finish 'run' first")
        path = Path(selected["file"])
        if file_sha256(path) != selected["sha256"]:
            raise GraftError(f"{window['id']}: selected candidate changed on disk")
        cand = decode(path); cmono = cand.mean(1)
        al = align_candidate(mono, cmono, window)
        oh, ot = al["head_offset"], al["tail_offset"]
        # neighbouring windows share context: keep crossfades from overlapping
        entry = best_cut(mono, cmono, oh, max(oh + .15, previous_exit + CROSSFADE + .02), window["start_s"] - .03)
        exit_ = best_cut(mono, cmono, ot, window["end_s"] + .03, min(ot + al["duration"] - .15, next_start - .3))
        previous_exit = exit_
        a, b = int(entry * SR), int(exit_ * SR)
        ja, jb = a - int(round(oh * SR)), b - int(round(ot * SR))
        ctx_src = np.concatenate([mono[int((oh + .1) * SR):a], mono[b:int((ot + al["duration"] - .1) * SR)]])
        ctx_cand = np.concatenate([cmono[int(.1 * SR):ja], cmono[jb:len(cmono) - int(.1 * SR)]])
        gain = float(np.clip(np.std(ctx_src) / (np.std(ctx_cand) + 1e-9), 10 ** (-3 / 20), 10 ** (3 / 20))) if len(ctx_cand) > SR // 4 else 1.0
        fade = np.sin(np.linspace(0, np.pi / 2, k))[:, None] ** 2
        piece = np.concatenate([src[a - h:a + h] * (1 - fade) + cand[ja - h:ja + h] * gain * fade,
                                cand[ja + h:jb - h] * gain,
                                cand[jb - h:jb + h] * gain * (1 - fade) + src[b - h:b + h] * fade])
        edits.append((a - h, b + h, piece))
        shrink = al["shrink_s"]
        row = {"id": window["id"], "unit_ids": window["unit_ids"], "start_s": window["start_s"], "end_s": window["end_s"],
               "candidate": str(path), "candidate_sha256": selected["sha256"], "selection": selected["selection"],
               "attempt": selected["attempt"], "asr_text": selected["asr_text"],
               "brand_heard": selected.get("brand_heard"), "selection_basis": selected.get("selection_basis"),
               "candidate_offset_s": round(oh, 4), "tail_offset_s": round(ot, 4),
               "alignment_corr": round(al["head_corr"], 3), "tail_corr": round(al["tail_corr"], 3),
               "shrink_s": round(shrink, 4), "entry_s": round(entry, 3), "exit_s": round(exit_, 3),
               "gain_db": round(20 * math.log10(gain), 2)}
        if shrink > 0:
            # Picture loses the same time: centred on the deleted words if the plan knows them, else mid-window.
            centre = window.get("removed_words_center_s") or (window["start_s"] + window["end_s"]) / 2
            frames = max(1, round(shrink * fps))
            f0 = round((centre - frames / fps / 2) * fps)
            f0 = min(max(f0, round(entry * fps) + 1), round(exit_ * fps) - frames - 1)
            video_cuts.append({"unit_id": window["id"], "kind": "window_shrink", "start_s": round(f0 / fps, 6),
                               "end_s": round((f0 + frames) / fps, 6), "audio_shrink_s": round(shrink, 6),
                               "movable_within_s": [round(entry, 3), round(exit_, 3)]})
            row["video_cut"] = video_cuts[-1]
        elif shrink < 0:
            raise GraftError(f"{window['id']}: candidate came back longer than the window ({-shrink:.2f}s); pick another candidate")
        rows.append(row)
    dk = int(DELETE_CROSSFADE * SR)
    for cut in plan["deletions"]:
        a, b = int(round(cut["start_s"] * SR)), int(round(cut["end_s"] * SR))
        if a - dk < 0 or b > len(src):
            edits.append((a, b, np.zeros((0, 2), np.float32)))
        else:
            w = np.sin(np.linspace(0, np.pi / 2, dk))[:, None] ** 2
            edits.append((a - dk, b, src[a - dk:a] * (1 - w) + src[b - dk:b] * w))
    edits.sort(key=lambda e: e[0])
    for (a0, a1, _), (b0, _, _) in zip(edits, edits[1:]):
        if a1 > b0:
            raise GraftError("Two edits overlap; merge the windows or move the deletion")
    parts, cursor = [], 0
    for a0, a1, piece in edits:
        parts += [src[cursor:a0], piece]; cursor = a1
    out = np.concatenate(parts + [src[cursor:]])
    deletions = plan["deletions"] + video_cuts
    removed = sum(d["end_s"] - d["start_s"] for d in deletions)
    write_wav(args.output, out)
    report = {"schema_version": REPORT_SCHEMA, "mode": "graft_on_original_song", "full_mix_splice": True,
              "source_media": plan["source_media"], "source_media_sha256": plan["source_media_sha256"],
              "plan": str(Path(args.plan).resolve()), "plan_sha256": file_sha256(args.plan),
              "lyrics_map_sha256": plan["lyrics_map_sha256"], "ledger_sha256": file_sha256(args.ledger),
              "source_duration": plan["source_duration"], "fps": plan["fps"],
              "deletions": deletions, "deleted_seconds": round(removed, 6),
              "output": str(Path(args.output).resolve()), "output_sha256": file_sha256(args.output),
              "output_duration": round(len(out) / SR, 6), "windows": rows,
              "untouched_outside_windows_and_cuts": True}
    atomic_json(args.report, report)
    polish_info = None
    audit_dir = getattr(args, "audit_dir", None)
    if getattr(args, "polish_seams", False) and rows:
        import audio_seam_polish as asp
        polished_tmp = Path(args.output).with_suffix(".polished.wav")
        polish_info = asp.polish_graft_seams(
            Path(args.output),
            Path(plan["source_media"]),
            Path(args.report),
            polished_tmp,
            audit_dir=audit_dir or (Path(args.report).parent / "seam_audits"),
        )
        polished_tmp.replace(args.output)
        report["output_sha256"] = file_sha256(args.output)
        report["seam_polish"] = polish_info
        atomic_json(args.report, report)
    elif audit_dir and rows:
        import audio_seam_polish as asp
        for r in rows:
            ex = float(r["exit_s"])
            asp.export_audit_mp3(Path(args.output), max(0.0, ex - 2.5), min(len(out) / SR, ex + 2.5), Path(audit_dir) / f"{r['id']}_exit.mp3")
    print(json.dumps({k: report[k] for k in ("output", "output_duration", "deleted_seconds")} |
                     {"windows": [{k: r[k] for k in ("id", "entry_s", "exit_s", "alignment_corr", "tail_corr", "shrink_s", "gain_db")} for r in rows],
                      **({"seam_polish": polish_info} if polish_info else {})},
                     ensure_ascii=False, indent=2))
    return report


def main() -> int:
    root = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = root.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--lyrics-map", type=Path, required=True)
    p.add_argument("--source-asr", type=Path, required=True, help="words.json from transcribe_audio.py on the source audio")
    p.add_argument("--source-media", type=Path, required=True, help="Untimecoded source video (full-quality audio)")
    p.add_argument("--style-file", type=Path, help="optional Suno tags; default: the style line in the lyrics map")
    p.add_argument("--fps", type=float, required=True)
    p.add_argument("--max-window-s", type=float, default=MAX_SUNO_WINDOW_S, help="Auto-split changed spans longer than this many seconds (default 14.0)")
    p.add_argument("--output", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--plan", type=Path, required=True)
    r.add_argument("--output-dir", type=Path, required=True)
    r.add_argument("--max-attempts", type=int, choices=range(1, MAX_ATTEMPTS + 1), default=MAX_ATTEMPTS)
    r.add_argument("--allow-submit", action="store_true")
    r.add_argument("--attach-task", action="append", metavar="LABEL=TASK_ID")
    r.add_argument("--forget-unknown", action="append", metavar="LABEL")
    c = sub.add_parser("select", help="Record a candidate chosen by Gemini listening for a NEEDS_LISTEN window")
    c.add_argument("--ledger", type=Path, required=True)
    c.add_argument("--window", required=True)
    c.add_argument("--candidate", type=Path, required=True)
    c.add_argument("--basis", required=True, help="What Gemini heard, e.g. 'sings LymphLoop and all herbs clearly'")
    a = sub.add_parser("assemble")
    a.add_argument("--plan", type=Path, required=True)
    a.add_argument("--ledger", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--report", type=Path, required=True)
    a.add_argument("--polish-seams", action="store_true", help="Run Demucs vocal-stem exit-seam anomaly detection, clean gating, and reverb tail polish")
    a.add_argument("--audit-dir", type=Path, help="Export 5s close-up MP3s around every window exit for native listening audit")
    args = root.parse_args()
    if args.command == "plan":
        result = build_plan(args)
        print(json.dumps({"windows": [{k: w[k] for k in ("id", "unit_ids", "start_s", "end_s", "infill_lyrics")} for w in result["windows"]],
                          "deletions": result["deletions"], "warnings": result["warnings"]}, ensure_ascii=False, indent=2))
    elif args.command == "run":
        run(args)
    elif args.command == "select":
        ledger = Ledger(args.ledger)
        record = ledger.window(args.window)
        path = args.candidate.resolve()
        known = {str(Path(c["file"]).resolve()) for a in record["attempts"] for c in a.get("candidates", [])}
        if str(path) not in known:
            raise GraftError(f"{path.name} is not a downloaded candidate of {args.window}")
        attempt = next(i + 1 for i, a in enumerate(record["attempts"]) if str(path) in {str(Path(c["file"]).resolve()) for c in a.get("candidates", [])})
        record["selected"] = {"file": str(path), "sha256": file_sha256(path), "selection": "PASS_GEMINI_LISTEN",
                              "attempt": attempt, "asr_text": "", "selection_basis": args.basis}
        record.pop("needs_listen", None); ledger.save()
        print(json.dumps(record["selected"], ensure_ascii=False, indent=2))
    else:
        assemble(args)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (GraftError, subprocess.CalledProcessError, OSError, ValueError) as exc:
        raise SystemExit(f"graft error: {exc}")
