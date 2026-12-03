#!/usr/bin/env python3
"""Lyric changes for the graft (v7, 2026-11-21): the agent decides, from the source ASR, which sung lines change.

Replaces the old Gemini audio preflight + GPT Styles review + preflight validator. The user only needs the
brand name, the product form and the way of taking it changed (plus ingredients LymphLoop does not have, and
gift promotions removed). Everything else is sung by the original song untouched.

  transcribe  source audio -> numbered ASR words (local faster-whisper medium, never downloads)
  show        print the words as numbered lines so the agent can pick word ranges
  build       changes.json + ASR -> locked lyrics map for suno_graft.py plan; checks that every target line
              lost its competitor words and reports competitor words still heard elsewhere

changes.json (written by the agent after reading `show`):
  {"competitor_brand": "Lymphoria",
   "competitor_words": ["dropper", "drops", "bottle", "Stillingia", "prickly ash"],
   "style": "upbeat electronic pop, female lead vocal ...",            # optional Suno tags
   "changes": [
     {"id": "C3", "w": [528, 576], "lyric": "Then she pulled a little bottle out of her purse ...",
      "revised": "Then she pulled a little box out of her purse ...", "product_ref": "target"},
     {"id": "C5", "w": [1077, 1091], "lyric": "70 percent off right now, buy two get one free, 30 day ...",
      "revised": "70 percent off right now, 30 day money back guarantee", "product_ref": "target"},
     {"id": "C1", "w": [329, 340], "lyric": "a bottle of drainage drops from the health food store",
      "revised": "a bottle of drainage drops from the health food store", "product_ref": "other_product"}]}

`w` is the inclusive ASR word index range of the sung line; `lyric` is the line as actually sung (fix ASR
mishearings such as "still injure" -> "Stillingia"). product_ref: target = the advertised competitor product
(must change); other_product = another product in the story, e.g. the heroine's old drops that did not work
(kept verbatim, listed only so the leftover check stays quiet). A line that only held a promotion is
{"deleted": true, "revised": ""}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

from runtime_state import atomic_json, file_sha256

MAP_SCHEMA = "locked-lyrics-map-v3"
DEFAULT_COMPETITOR_WORDS = [
    "lymphoria", "lymphatic", "stillingia", "cleavers", "prickly ash", "red clover",
    "dropper", "drops", "tincture", "amber bottle", "tastes like honey",
    "gummies", "gummy", "tablet", "tablets", "powder", "scoop",
]
OUR_BRAND = "NutriSecret"


class LyricError(ValueError):
    pass


def letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9áéíóúñü']+", text)


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def transcribe(audio: Path, output: Path, language: str) -> dict:
    import os
    from faster_whisper import WhisperModel
    _wt = int(os.environ.get("REPLACE_PRODUCT_FFMPEG_THREADS") or os.environ.get("OMP_NUM_THREADS") or "4")
    try:
        model = WhisperModel("medium", device="cpu", compute_type="int8", cpu_threads=_wt, local_files_only=True)
    except Exception as exc:  # the medium model is the only one that does not hallucinate on sung audio
        raise LyricError(f"local faster-whisper medium is not cached ({exc}); prepare it once, nothing was uploaded") from exc
    segments, _ = model.transcribe(str(audio), language=language, word_timestamps=True, beam_size=5)
    words = [{"word": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3)}
             for seg in segments for w in (seg.words or []) if w.word.strip()]
    if not words:
        raise LyricError("ASR returned no words")
    result = {"status": "asr_complete_unreviewed", "model": "faster-whisper medium", "language": language,
              "audio": str(Path(audio).resolve()), "audio_sha256": file_sha256(audio), "words": words}
    atomic_json(output, result)
    return result


def lines_of(words: list[dict], gap: float = 0.6, max_words: int = 14) -> list[tuple[int, int]]:
    """Split the word list at pauses so `show` prints readable numbered lines."""
    out, start = [], 0
    for i in range(1, len(words) + 1):
        if i == len(words) or words[i]["start"] - words[i - 1]["end"] > gap or i - start >= max_words:
            out.append((start, i - 1)); start = i
    return out


def show(asr: Path) -> str:
    words = load(asr)["words"]
    rows = []
    for a, b in lines_of(words):
        text = " ".join(f"{i}:{words[i]['word']}" for i in range(a, b + 1))
        rows.append(f"{words[a]['start']:7.2f}-{words[b]['end']:7.2f}  {text}")
    return "\n".join(rows)


def near(word: str, target: str) -> bool:
    """ASR spellings of a sung brand or numeric dosage term (digits must match exactly)."""
    import difflib
    a, b = letters(word), letters(target)
    if not a or not b:
        return False
    if re.search(r"\d", b) and re.findall(r"\d+", a) != re.findall(r"\d+", b):
        return False
    return a == b or (len(b) >= 5 and difflib.SequenceMatcher(None, a, b).ratio() >= .8)


def heard(words: list[str], term: str) -> bool:
    n = len(tokens(term))
    for size in {n, n + 1}:          # ASR may split one sung word into two ("lymph loop")
        for i in range(0, max(0, len(words) - size + 1)):
            if near(" ".join(words[i:i + size]), term):
                return True
    return False


def build(asr_path: Path, changes_path: Path, output: Path) -> dict:
    asr, spec = load(asr_path), load(changes_path)
    words = asr.get("words") or []
    if asr.get("status") != "asr_complete_unreviewed" or not words:
        raise LyricError("source ASR words are required (lyric_changes.py transcribe)")
    brand = str(spec.get("competitor_brand", "")).strip()
    if not brand:
        raise LyricError("changes.json needs competitor_brand (the advertised product's sung name)")
    competitor = list(dict.fromkeys([brand] + spec.get("competitor_words", []) + DEFAULT_COMPETITOR_WORDS))
    changes = sorted(spec.get("changes", []), key=lambda c: c["w"][0])
    errors, taken = [], -1
    for c in changes:
        a, b = c["w"]
        if not (0 <= a <= b < len(words)) or a <= taken:
            errors.append(f"{c['id']}: word range {c['w']} is outside the ASR or overlaps the previous change")
        taken = b
        ref = c.get("product_ref", "target")
        if ref not in {"target", "other_product"}:
            errors.append(f"{c['id']}: product_ref is target or other_product")
        if c.get("deleted"):
            if c.get("revised"):
                errors.append(f"{c['id']}: a deleted line has an empty revised text")
            continue
        if not str(c.get("revised", "")).strip() or not str(c.get("lyric", "")).strip():
            errors.append(f"{c['id']}: lyric and revised are required")
            continue
        if ref == "other_product":
            if c["revised"] != c["lyric"]:
                errors.append(f"{c['id']}: another product's line is never rewritten")
            continue
        left = [t for t in competitor if heard(tokens(c["revised"]), t)]
        if left:
            errors.append(f"{c['id']}: revised line still sings {left}")
        if heard(tokens(c["lyric"]), brand) and OUR_BRAND.lower() not in c["revised"].lower():
            errors.append(f"{c['id']}: the competitor brand is sung here; the revised line must sing {OUR_BRAND}")
    if errors:
        raise LyricError("; ".join(errors))
    # unchanged words become plain lines (split at pauses) so the graft knows each changed line's neighbours
    lines, cursor, u = [], 0, 0

    def plain(a, b):
        nonlocal u
        for x, y in lines_of(words[a:b + 1]):
            x, y = a + x, a + y
            u += 1
            text = " ".join(w["word"] for w in words[x:y + 1])
            lines.append({"id": f"U{u:03d}", "start": words[x]["start"], "end": words[y]["end"], "original_text": text,
                          "revised_text": text, "deleted": False, "changed": False, "w": [x, y]})

    for c in changes:
        a, b = c["w"]
        if a > cursor:
            plain(cursor, a - 1)
        asr_text = " ".join(w["word"] for w in words[a:b + 1])
        changed = bool(c.get("deleted")) or (c.get("product_ref", "target") == "target" and c["revised"] != c["lyric"])
        lines.append({"id": c["id"], "start": words[a]["start"], "end": words[b]["end"], "original_text": asr_text,
                      "lyric_original": c.get("lyric", asr_text), "revised_text": c.get("revised", ""),
                      "deleted": bool(c.get("deleted")), "changed": changed, "product_ref": c.get("product_ref", "target"),
                      "w": [a, b], "asr_text": asr_text})
        cursor = b + 1
    if cursor < len(words):
        plain(cursor, len(words) - 1)
    # competitor words still heard in lines the agent did not list (a missed line would ship the old brand)
    leftovers = []
    for line in lines:
        if line["id"].startswith("U"):
            hits = [t for t in competitor if heard(tokens(line["original_text"]), t)]
            if hits:
                leftovers.append({"line": line["id"], "start": line["start"], "end": line["end"], "words": hits,
                                  "asr_text": line["original_text"]})
    result = {"schema_version": MAP_SCHEMA, "source_language": asr.get("language", "en"),
              "built_by": "lyric_changes.py", "asr_sha256": file_sha256(asr_path),
              "changes_sha256": file_sha256(changes_path), "style": spec.get("style", ""),
              "competitor_brand": brand, "competitor_words": competitor, "unlisted_competitor_words": leftovers, "lines": lines}
    atomic_json(output, result)
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("transcribe"); t.add_argument("audio", type=Path); t.add_argument("--output", type=Path, required=True)
    t.add_argument("--language", default="en", choices=["en", "es"])
    s = sub.add_parser("show"); s.add_argument("--source-asr", type=Path, required=True)
    b = sub.add_parser("build"); b.add_argument("--source-asr", type=Path, required=True)
    b.add_argument("--changes", type=Path, required=True); b.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    try:
        if a.command == "transcribe":
            r = transcribe(a.audio, a.output, a.language)
            print(json.dumps({"words": len(r["words"]), "output": str(a.output)}))
        elif a.command == "show":
            print(show(a.source_asr))
        else:
            r = build(a.source_asr, a.changes, a.output)
            print(json.dumps({"lines": len(r["lines"]), "changed": [l["id"] for l in r["lines"] if l["changed"]],
                              "unlisted_competitor_words": r["unlisted_competitor_words"]}, ensure_ascii=False, indent=1))
    except LyricError as exc:
        print(f"lyric_changes: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
