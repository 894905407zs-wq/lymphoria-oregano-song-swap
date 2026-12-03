#!/usr/bin/env python3
"""Local audio-to-words/SRT using faster-whisper; normal transcription is offline.

First prepare a public model with --prefetch (downloads model weights only).
ASR output is an unreviewed hypothesis, not approval of the sung lyrics.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time

from runtime_state import atomic_json, file_sha256


VERSION = "1.2.0"
DEFAULT_MODELS = {"en": "small.en", "es": "small"}
REQUIRED_MODEL_FILES = ("model.bin", "config.json", "tokenizer.json")


class TranscriptionError(RuntimeError):
    pass


def routed_model(language: str) -> str:
    """Select the local model only from Gemini's locked source-language code."""
    language = str(language or "").lower()
    if language not in DEFAULT_MODELS:
        raise TranscriptionError("Language must be pinned to en or es before transcription")
    key = f"REPLACE_PRODUCT_DEFAULT_ASR_MODEL_{language.upper()}"
    return os.environ.get(key, "").strip() or DEFAULT_MODELS[language]


def selected_model(model: str, language: str) -> str:
    return routed_model(language) if not model or model == "auto" else model


def default_model_cache() -> Path:
    configured = os.environ.get("REPLACE_PRODUCT_MODEL_CACHE")
    return Path(configured).expanduser() if configured else Path.home() / ".cache" / "replace-product-prompts-timecode" / "models"


def model_directory(model: str, cache_dir: Path, revision: str | None = None) -> Path:
    explicit = Path(model).expanduser()
    if explicit.is_dir():
        return explicit.resolve()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*(/[A-Za-z0-9][A-Za-z0-9_.-]*)?", model) or ".." in model:
        raise TranscriptionError("Use a model name, public repository ID, or existing local model directory")
    suffix = "-" + hashlib.sha256(revision.encode()).hexdigest()[:12] if revision else ""
    return Path(cache_dir).expanduser() / (model.replace("/", "--") + suffix)


def verify_model_directory(path: Path) -> dict:
    missing = [name for name in REQUIRED_MODEL_FILES if not (path / name).is_file() or (path / name).stat().st_size == 0]
    if missing:
        raise TranscriptionError("Local model is missing " + ", ".join(missing) + "; run --prefetch first. No automatic network access was attempted")
    # tokenizer.json is required: faster-whisper would otherwise fetch a fallback tokenizer.
    for name in ("config.json", "tokenizer.json"):
        try:
            json.loads((path / name).read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise TranscriptionError(f"Invalid local model file: {name}; prepare the model again") from exc
    files = {name: {"bytes": (path / name).stat().st_size, "sha256": file_sha256(path / name)} for name in REQUIRED_MODEL_FILES}
    for path_extra in sorted(path.glob("vocabulary.*")):
        if path_extra.is_file():
            files[path_extra.name] = {"bytes": path_extra.stat().st_size, "sha256": file_sha256(path_extra)}
    if (path / "preprocessor_config.json").is_file():
        files["preprocessor_config.json"] = {"sha256": file_sha256(path / "preprocessor_config.json")}
    return {"files": files}


def prefetch_model(model: str, cache_dir: Path, revision: str | None = None, *, downloader=None) -> Path:
    """Explicit network operation. Public models require no Hugging Face API key."""
    destination = model_directory(model, cache_dir, revision)
    try:
        identity = verify_model_directory(destination)
        return destination
    except TranscriptionError:
        if Path(model).expanduser().is_dir():
            raise  # Never overwrite an explicitly supplied incomplete local model.
    if downloader is None:
        try:
            from faster_whisper.utils import download_model
        except (ImportError, OSError) as exc:
            raise TranscriptionError("Install the skill's ASR dependencies (faster-whisper) before --prefetch; Windows may also require the Microsoft Visual C++ runtime") from exc
        downloader = download_model
    destination.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"event": "model_download", "model": model, "destination": str(destination), "network": "public Hugging Face model files only; no audio upload", "api_key_required": False}), flush=True)
    downloader(model, output_dir=str(destination), local_files_only=False, revision=revision, use_auth_token=False)
    identity = verify_model_directory(destination)
    atomic_json(destination / "model-receipt.json", {"model": model, "revision": revision, "downloaded_at": time.time(), **identity})
    return destination


def package_versions() -> dict:
    versions = {}
    for name in ("faster-whisper", "ctranslate2", "av"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def plain(value):
    """Keep the engine's original fields, including probabilities and diagnostics."""
    if is_dataclass(value):
        return plain(asdict(value))
    if hasattr(value, "_asdict"):
        return plain(value._asdict())
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "item"):
        return plain(value.item())
    raise TypeError(f"Unsupported transcription diagnostic type: {type(value).__name__}")


def canonical_words(segments: list[dict], duration: float | None = None) -> tuple[list[dict], list[dict]]:
    words, warnings = [], []
    previous_end = 0.0
    for segment_index, segment in enumerate(segments):
        timed = segment.get("words") or []
        if str(segment.get("text", "")).strip() and not timed:
            raise TranscriptionError(f"Segment {segment_index} has text but no actual word timestamps; raw diagnostics retained")
        for word_index, item in enumerate(timed):
            text = str(item.get("word", "")).strip()
            if not any(char.isalnum() for char in text):
                continue
            if len(text.split()) != 1:
                raise TranscriptionError(f"Segment {segment_index}, word {word_index} contains several words sharing one timestamp; rerun/review the audio instead of inventing word boundaries")
            try:
                start, end = float(item["start"]), float(item["end"])
            except (KeyError, ValueError, TypeError) as exc:
                raise TranscriptionError(f"Missing word timestamp in segment {segment_index}") from exc
            if not all(map(math.isfinite, (start, end))) or start < 0 or end < start:
                raise TranscriptionError(f"Invalid word interval in segment {segment_index}; raw diagnostics retained")
            if start == end:
                # Faster-Whisper occasionally emits a zero-duration duplicate
                # token in sung audio while all surrounding timings remain
                # ordered.  Do not invent or shift a boundary: retain the raw
                # diagnostics, omit only that unusable token, and record it.
                warnings.append({"type": "zero_duration_word_omitted", "segment_index": segment_index,
                                 "word_index": word_index, "word": text, "start": start, "end": end})
                continue
            if start < previous_end - 0.02 or (words and start <= words[-1]["start"]):
                raise TranscriptionError("Overlapping or out-of-order ASR words require another recognition pass or audio review; timestamps were not shifted")
            if duration is not None and end > duration + 0.1:
                raise TranscriptionError("ASR word timestamp exceeds decoded audio duration")
            probability = item.get("probability")
            if probability is not None:
                probability = float(probability)
                if not math.isfinite(probability) or not 0 <= probability <= 1:
                    raise TranscriptionError("Invalid ASR word probability")
                if probability < 0.5:
                    warnings.append({"type": "low_word_probability", "index": len(words), "word": text, "probability": probability})
            else:
                warnings.append({"type": "missing_word_probability", "index": len(words), "word": text})
            words.append({"word": text, "start": start, "end": end, "probability": probability, "segment_index": segment_index})
            previous_end = end
    if not words:
        raise TranscriptionError("No timed spoken/sung words detected. No lyrics or artificial timestamps were substituted")
    return words, warnings


def srt_time(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def words_to_srt(words: list[dict], max_seconds: float = 6.0, max_words: int = 12) -> str:
    """Group actual words without inventing their onset/end or changing their text."""
    groups, current = [], []
    for word in words:
        if current:
            previous = current[-1]
            wants_break = (len(current) >= max_words or word["end"] - current[0]["start"] > max_seconds
                           or previous["segment_index"] != word["segment_index"]
                           or word["start"] - previous["end"] > 0.6
                           or re.search(r"[.!?]$", previous["word"]))
            if wants_break and word["start"] >= previous["end"]:
                groups.append(current)
                current = []
        current.append(word)
    if current:
        groups.append(current)
    return "\n\n".join(f"{index}\n{srt_time(group[0]['start'])} --> {srt_time(group[-1]['end'])}\n{' '.join(word['word'] for word in group)}" for index, group in enumerate(groups, 1)) + "\n"


def atomic_text(path: Path, text: str):
    descriptor, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def output_paths(prefix: Path) -> dict[str, Path]:
    return {"words": prefix.with_suffix(".words.json"), "srt": prefix.with_suffix(".srt"),
            "raw": prefix.with_suffix(".raw.json"), "report": prefix.with_suffix(".transcription-report.json")}


def transcribe_audio(args, *, model_factory=None, versions=None, loaded_model=None) -> dict:
    source = args.audio.expanduser().resolve()
    if not source.is_file():
        raise TranscriptionError("Input must be an existing local audio/video file")
    if args.language not in DEFAULT_MODELS:
        raise TranscriptionError("Gemini source_language must be en or es; automatic ASR language guessing is disabled")
    model = selected_model(args.model, args.language)
    model_path = model_directory(model, args.model_cache, args.revision)
    identity = verify_model_directory(model_path)
    versions = versions if versions is not None else package_versions()
    digest = file_sha256(source)
    settings = {"implementation": VERSION, "engine_versions": versions, "audio_sha256": digest,
                "model": model, "model_route": "gemini_source_language", "model_revision": args.revision,
                "model_identity": identity,
                "device": args.device, "compute_type": args.compute_type, "cpu_threads": args.cpu_threads,
                "language": args.language, "beam_size": args.beam_size, "vad_filter": args.vad_filter,
                "condition_on_previous_text": False, "temperature": 0.0, "max_cue_seconds": args.max_cue_seconds,
                "max_cue_words": args.max_cue_words, "word_timestamps": True}
    request_hash = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    paths = output_paths(args.output_prefix)
    paths["report"].parent.mkdir(parents=True, exist_ok=True)
    if paths["report"].exists():
        try:
            cached = json.loads(paths["report"].read_text(encoding="utf-8"))
            valid = cached.get("status") == "asr_complete_unreviewed" and cached.get("request_sha256") == request_hash
            valid = valid and all(path.is_file() and cached.get("output_sha256", {}).get(name) == file_sha256(path) for name, path in paths.items() if name != "report")
            if valid:
                return {**cached, "reused": True}
        except (OSError, ValueError):
            pass
    if any(path.exists() for path in paths.values()) and not args.overwrite:
        raise TranscriptionError("Existing outputs do not match this audio/model/settings; use a new prefix or explicit --overwrite")
    if model_factory is None and loaded_model is None:
        try:
            from faster_whisper import WhisperModel
        except (ImportError, OSError) as exc:
            raise TranscriptionError("faster-whisper runtime is unavailable; run skill setup. CPU mode requires no GPU or third API key") from exc
        model_factory = WhisperModel
    started, raw_segments, info_dict = time.monotonic(), [], {}
    base = {"audio": str(source), "audio_sha256": digest, "request_sha256": request_hash,
            "settings": settings, "semantic_review_required": True, "content_verified": False}
    try:
        engine = loaded_model or model_factory(str(model_path), device=args.device, compute_type=args.compute_type,
                                               cpu_threads=args.cpu_threads, num_workers=1,
                                               local_files_only=True, use_auth_token=False)
        segments, info = engine.transcribe(str(source), language=args.language,
                                         task="transcribe", beam_size=args.beam_size, word_timestamps=True,
                                         vad_filter=args.vad_filter, condition_on_previous_text=False, temperature=0.0)
        info_dict = plain(info)
        for segment in segments:
            raw_segments.append(plain(segment))
        if file_sha256(source) != digest:
            raise TranscriptionError("Input audio changed during recognition; this timeline cannot be published")
        raw = {**base, "status": "raw_recognition_complete", "info": info_dict, "segments": raw_segments}
        atomic_json(paths["raw"], raw)
        duration = info_dict.get("duration")
        duration = float(duration) if duration is not None else None
        if duration is not None and (not math.isfinite(duration) or duration <= 0):
            raise TranscriptionError("Decoded audio duration is invalid")
        words, warnings = canonical_words(raw_segments, duration)
        transcript = {**base, "schema_version": 1, "status": "asr_complete_unreviewed",
                      "timing_source": "faster_whisper_audio_word_alignment", "language": info_dict.get("language"),
                      "duration": duration, "words": words, "warnings": warnings}
        atomic_json(paths["words"], transcript)
        atomic_text(paths["srt"], words_to_srt(words, args.max_cue_seconds, args.max_cue_words))
        report = {**base, "status": "asr_complete_unreviewed", "word_count": len(words),
                  "warnings": warnings, "elapsed_seconds": time.monotonic() - started, "network_used": False,
                  "outputs": {name: str(path.resolve()) for name, path in paths.items()},
                  "output_sha256": {name: file_sha256(path) for name, path in paths.items() if name != "report"}, "reused": False}
        atomic_json(paths["report"], report)
        return report
    except BaseException as exc:
        diagnostic = {**base, "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      "info": info_dict, "segments": raw_segments, "error": f"{type(exc).__name__}: {exc}",
                      "elapsed_seconds": time.monotonic() - started, "network_used": False}
        atomic_json(paths["raw"], diagnostic)
        atomic_json(paths["report"], diagnostic)
        raise


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="?", type=Path, help="Existing local audio/video file; never uploaded")
    parser.add_argument("--output-prefix", type=Path)
    parser.add_argument("--model", default="auto", help="Explicit model override; auto routes en to small.en and es to small")
    parser.add_argument("--model-cache", type=Path, default=default_model_cache())
    parser.add_argument("--revision", help="Optional model repository revision used by --prefetch")
    parser.add_argument("--prefetch", action="store_true", help="Explicitly download public model files; no input audio is uploaded")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--compute-type", default="int8", help="CTranslate2 compute type; portable default is CPU int8")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--language", choices=("en", "es"), help="Gemini-confirmed source language; required for transcription")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--vad-filter", action="store_true", help="Opt-in VAD; default retains all singing/music for recognition")
    parser.add_argument("--max-cue-seconds", type=float, default=6)
    parser.add_argument("--max-cue-words", type=int, default=12)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv=None) -> int:
    parser = argument_parser()
    args = parser.parse_args(argv)
    if min(args.cpu_threads, args.beam_size, args.max_cue_words) < 1 or not math.isfinite(args.max_cue_seconds) or args.max_cue_seconds <= 0:
        parser.error("Threads, beam size and cue limits must be positive")
    if args.prefetch:
        if args.audio is not None:
            parser.error("--prefetch only prepares the model; invoke transcription separately with the local audio")
    elif args.audio is None or args.output_prefix is None or args.language is None:
        parser.error("Transcription requires AUDIO, --output-prefix, and Gemini-confirmed --language en|es; first prepare the models with bootstrap")
    try:
        if args.prefetch:
            if args.model == "auto":
                parser.error("--prefetch requires an explicit --model")
            directory = prefetch_model(args.model, args.model_cache, args.revision)
            print(json.dumps({"event": "model_ready", "model": args.model,
                              "model_directory": str(directory.resolve()), "api_key_required": False}), flush=True)
        else:
            report = transcribe_audio(args)
            print(json.dumps({"event": "transcribed", "status": report["status"], "word_count": report["word_count"],
                              "reused": report["reused"], "report": report["outputs"]["report"], "semantic_review_required": True}), flush=True)
        return 0
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted; raw diagnostics retained. Restart with a new prefix or --overwrite.\n")
    except Exception as exc:
        parser.exit(1, f"ASR unavailable: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
