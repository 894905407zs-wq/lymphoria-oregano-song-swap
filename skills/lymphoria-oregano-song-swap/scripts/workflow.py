"""Portable production helpers for detection prep, segment prep, Seedance Mini, and frame-exact recut."""
import argparse
import hashlib
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


ROOT = Path(__file__).resolve().parents[1]
MODEL = "seedance-2.0-mini"
API_ROOT = "https://api.apimart.ai/v1"


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, ensure_ascii=False), flush=True)


def write_new(path, payload):
    path = Path(path)
    if path.exists():
        raise ValueError(f"Refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def media_tools(fetch=False):
    configured = (os.environ.get('REPLACE_PRODUCT_FFMPEG'), os.environ.get('REPLACE_PRODUCT_FFPROBE'))
    if all(configured):
        if not all(Path(path).is_file() for path in configured):
            raise ValueError('Configured private media runtime is missing; rerun bootstrap')
        return configured
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if ffmpeg and ffprobe:
        return ffmpeg, ffprobe
    try:
        from static_ffmpeg.run import get_or_fetch_platform_executables_else_raise, get_platform_dir
        cached = Path(get_platform_dir())
        suffix = ".exe" if sys.platform == "win32" else ""
        f1, f2 = cached / ("ffmpeg" + suffix), cached / ("ffprobe" + suffix)
        if f1.is_file() and f2.is_file():
            return str(f1), str(f2)
        if fetch:
            return tuple(map(str, get_or_fetch_platform_executables_else_raise()))
    except ImportError:
        pass
    raise ValueError("FFmpeg/FFprobe unavailable. Run doctor --fetch-media-tools only if downloads are allowed.")


def h264_encode_args(crf=14, preset="medium"):
    """Prefer Apple Silicon VideoToolbox hardware H.264 on macOS unless REPLACE_PRODUCT_HW_ENCODE=0."""
    hw = os.environ.get("REPLACE_PRODUCT_HW_ENCODE", "1").strip().lower()
    if sys.platform == "darwin" and hw not in {"0", "false", "no", "off"}:
        q = 76 if crf <= 13 else (72 if crf <= 15 else 68)
        return ["-c:v", "h264_videotoolbox", "-q:v", str(q), "-allow_sw", "1", "-bf", "0"]
    return ["-c:v", "libx264", "-preset", preset, "-crf", str(crf)]


def probe(path, ffprobe):
    result = subprocess.run([ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                            check=True, capture_output=True, text=True)
    data = json.loads(result.stdout)
    video = next((s for s in data["streams"] if s.get("codec_type") == "video"), None)
    if not video:
        raise ValueError(f"No video stream: {path}")
    rate = video.get("avg_frame_rate") or video.get("r_frame_rate")
    numerator, denominator = map(float, rate.split("/"))
    fps = numerator / denominator
    duration = float(video.get("duration") or data["format"]["duration"])
    return {"duration": duration, "fps": fps, "width": int(video["width"]), "height": int(video["height"]),
            "frames": round(duration * fps), "has_audio": any(s.get("codec_type") == "audio" for s in data["streams"])}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_frame_audit(args):
    import frame_audit
    path = frame_audit.prepare(args.video, args.run, args.frames_per_sheet, args.max_tile_width,
                               args.sample_interval_seconds, args.audit_purpose,
                               args.review_batch_size)
    emit("frame_audit_prepared", manifest=str(path))


def load_segments(path, source, duration):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    segments = data.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("segments must be a non-empty array")
    normalized = []
    for index, item in enumerate(segments, 1):
        start, end = float(item["start"]), float(item["end"])
        if not (0 <= start < end <= duration + 1e-3):
            raise ValueError(f"Invalid range at segment {index}: {start}-{end}")
        normalized.append({**item, "id": str(item.get("id") or f"S{index:03d}"), "start": start, "end": end})
    normalized.sort(key=lambda x: x["start"])
    for left, right in zip(normalized, normalized[1:]):
        if right["start"] < left["end"] - 1e-6:
            raise ValueError(f"Overlapping segments: {left['id']} and {right['id']}")
    return normalized


def prepare_evidence_bundle(args):
    from media_preparation import prepare_evidence_bundle as prepare
    return prepare(args, sys.modules[__name__])


def register_reference(args):
    from media_preparation import register_reference as register
    return register(args, sys.modules[__name__])


def apimart_key():
    from credentials import read_saved
    key = read_saved("apimart")
    if not key:
        raise ValueError("APIMART credential unavailable. Configure it in your own terminal.")
    return key


def request_json(request, timeout=180):
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail[:3000]}") from exc


def upload_image(path, key):
    boundary = "----CodexBoundary" + uuid.uuid4().hex
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    body = bytearray()
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'.encode())
    body.extend(f"Content-Type: {mime}\r\n\r\n".encode())
    body.extend(path.read_bytes())
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    request = urllib.request.Request(API_ROOT + "/uploads/images", data=bytes(body), method="POST",
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": f"multipart/form-data; boundary={boundary}"})
    result = request_json(request)
    url = result.get("url") or (result.get("data") or {}).get("url")
    if not url:
        raise RuntimeError(f"Image upload URL missing for {path.name}")
    return url


def upload_video(path, key):
    """Reference video -> APIMART /uploads/videos (3-day retention, free allowance); returns the CDN URL."""
    boundary = "----CodexBoundary" + uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\n"
            "Content-Type: video/mp4\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(API_ROOT + "/uploads/videos?retention_days=3", data=body, method="POST",
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": f"multipart/form-data; boundary={boundary}"})
    result = request_json(request)
    url = result.get("url") or (result.get("data") or {}).get("url")
    if not url:
        raise RuntimeError(f"Video upload URL missing for {path.name}")
    return url


FIVE_SECTIONS = ("【生成目标】", "【参考素材职责】", "【主体与关系】", "【事件脚本】", "【保持一致】")
PROMPT_SOFT_LIMIT = 1000


def check_five_section_prompt(prompt, image_count, label):
    """lymphloop-swap-claude five-section rules (user 2026-11-20/21), compact for seedance-2.0-mini.
    Returns warnings; raises on hard violations."""
    text = str(prompt)
    positions = [text.find(name) for name in FIVE_SECTIONS]
    if any(pos < 0 for pos in positions) or positions != sorted(positions):
        raise ValueError(f"{label}: prompt must have the five sections in order: " + "".join(FIVE_SECTIONS))
    body = {name: text[positions[i] + len(name):(positions[i + 1] if i + 1 < 5 else len(text))]
            for i, name in enumerate(FIVE_SECTIONS)}
    duties = body["【参考素材职责】"]
    if "@视频1" not in duties or "完全移除" not in duties:
        raise ValueError(f"{label}: 【参考素材职责】 needs the @视频1 line with 完全移除原片中的<竞品>")
    for number in range(1, image_count + 1):
        if f"@图片{number}" not in duties:
            raise ValueError(f"{label}: @图片{number} has no duty line in 【参考素材职责】")
    extra = [int(n) for n in re.findall(r"@图片(\d+)", text) if int(n) > image_count]
    if extra:
        raise ValueError(f"{label}: prompt names @图片{extra[0]} but only {image_count} images are uploaded")
    stages = re.findall(r"阶段[一二三四五六七八九十\d]+[：:]", body["【事件脚本】"])
    if not stages or body["【事件脚本】"].count("结束时") < len(stages):
        raise ValueError(f"{label}: 【事件脚本】 needs one 阶段 per shot, each ending with 结束时……")
    forbidden = [(r"9\s*[:：]\s*16|竖版|720[pP]?|480[pP]?|分辨率|帧率|fps", "aspect/resolution/fps are API parameters"),
                 (r"\d+(\.\d+)?\s*(秒|s\b)|\d+\s*[-–]\s*\d+\s*秒", "no seconds or timestamps in the prompt"),
                 (r"厘米|cm\b|与原瓶大小一致|与原袋大小一致", "no centimetres or 'same size as the competitor container'"),
                 (r"撕", "no tearing on screen")]
    for pattern, reason in forbidden:
        if re.search(pattern, text):
            raise ValueError(f"{label}: {reason}: /{pattern}/")
    # The competitor may be named in 生成目标/参考素材职责 (what to remove); what is SHOWN must never contain one.
    shown = body["【主体与关系】"] + body["【事件脚本】"] + body["【保持一致】"]
    if re.search(r"勺|滴管|吸管|滴剂瓶|Resilia|resilia", shown):
        raise ValueError(f"{label}: no spoon/dropper/competitor brand in what is shown (主体与关系/事件脚本/保持一致)")
    if "【写" in text:
        raise ValueError(f"{label}: prompt still has unfilled 【写…】 parts")
    # 每镜大小参照（用户 2026-11-25，和 lymphloop-swap-claude 同一条）
    import prompt_skeleton
    scale = prompt_skeleton.scale_problems(body["【事件脚本】"], duties)
    if any(w in body["【事件脚本】"] for w in prompt_skeleton.PRODUCT_WORDS):
        if "忽大忽小" not in body["【保持一致】"]:
            scale.append("【保持一致】写“" + prompt_skeleton.SCALE_KEEP.rstrip("；") + "”")
        if "不沿用" not in duties:
            scale.append("【参考素材职责】@视频1 那句后面写“" + prompt_skeleton.SCALE_VIDEO + "”")
    if scale:
        raise ValueError(f"{label}: 每镜大小参照（references/product-rules.md）：" + "；".join(scale))
    if re.search(r"不要|不得|禁止|没有|不能|别", body["【事件脚本】"]):
        raise ValueError(f"{label}: 【事件脚本】 is positive only; put 移除/仅/不采用 in the other sections")
    # User 2026-11-21: seedance-2.0-mini 720P, keep the full five-section writing. Length is only reported.
    length = len(re.sub(r"\s", "", text))
    return [f"{label}: prompt has {length} characters (five-section kept in full; check mini kept the details)"] if length > PROMPT_SOFT_LIMIT else []


def task_id(result):
    data = result.get("data") if isinstance(result, dict) else None
    if isinstance(data, list) and data:
        return data[0].get("task_id") or data[0].get("id")
    if isinstance(data, dict):
        return data.get("task_id") or data.get("id")
    return result.get("task_id") or result.get("id")


def video_url(data):
    result = data.get("result", {})
    videos = result.get("videos", []) if isinstance(result, dict) else []
    value = videos[0].get("url") if videos and isinstance(videos[0], dict) else None
    return value[0] if isinstance(value, list) and value else value


def save_ledger(path, ledger):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def resolve_manifest_asset(value, base):
    path = Path(str(value)).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def validate_second_timeline(timeline, duration, label, require_prompt_text):
    if not isinstance(timeline, list) or not timeline:
        raise ValueError(f"{label}: second-level timeline is required")
    cursor = 0.0
    required = {"shot", "characters", "scene", "action", "product_interaction"}
    for index, beat in enumerate(timeline):
        try:
            start, end = float(beat["start"]), float(beat["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{label}: invalid timeline range at beat {index}") from exc
        if abs(start - cursor) > 0.02 or not start < end or end - start > 1.02:
            raise ValueError(f"{label}: timeline must be contiguous and each beat no longer than one second")
        if not required.issubset(beat) or any(beat[key] in (None, "") for key in required):
            raise ValueError(f"{label}: timeline beat {index} lacks shot/character/scene/action/product fields")
        if require_prompt_text and not str(beat.get("prompt_text", "")).strip():
            raise ValueError(f"{label}: timeline beat {index} lacks prompt_text")
        cursor = end
    if abs(cursor - duration) > 0.02:
        raise ValueError(f"{label}: timeline does not cover the complete target segment")


def validate_generation_manifest(manifest, manifest_path, jobs):
    if int(manifest.get("schema_version", 0)) < 3:
        raise ValueError("generation manifest schema_version must be 3; Gemini timeline and GPT frame review are required")
    manifest_base = manifest_path.parent
    segment_manifest_value = manifest.get("segment_manifest")
    if not segment_manifest_value:
        raise ValueError("generation manifest must reference segment_manifest")
    segment_manifest_path = resolve_manifest_asset(segment_manifest_value, manifest_base)
    if not segment_manifest_path.is_file():
        raise ValueError(f"segment manifest missing: {segment_manifest_path}")
    segment_manifest = json.loads(segment_manifest_path.read_text(encoding="utf-8"))
    segments = {str(item["id"]): item for item in segment_manifest.get("segments", [])}
    if not segments:
        raise ValueError("segment manifest has no prepared segments")
    review_manifest_value = manifest.get("prompt_review_manifest")
    if not review_manifest_value:
        raise ValueError("generation manifest must reference prompt_review_manifest")
    review_manifest_path = resolve_manifest_asset(review_manifest_value, manifest_base)
    if not review_manifest_path.is_file():
        raise ValueError(f"prompt review manifest missing: {review_manifest_path}")
    review_manifest = json.loads(review_manifest_path.read_text(encoding="utf-8"))
    review_segments = {str(item["id"]): item for item in review_manifest.get("segments", [])}
    # schema_version 5 (2026-11-21, aligned with lymphloop-swap-claude): the cleaned current segment goes to the model
    # as @视频1, only product photos are uploaded as images, and the prompt is the five-section format.
    video_mode = int(manifest.get("schema_version", 0)) >= 5

    for job in jobs:
        job_id = str(job["id"])
        segment = segments.get(job_id)
        if not segment:
            raise ValueError(f"{job_id}: no matching current segment evidence")
        expected_source = "agent_five_section" if video_mode else "gpt_reviewed_gemini_segment_reverse"
        if job.get("prompt_source") != expected_source:
            raise ValueError(f"{job_id}: prompt_source must be {expected_source}")
        if not str(job.get("prompt", "")).strip():
            raise ValueError(f"{job_id}: prompt is empty")

        target_clip = resolve_manifest_asset(job.get("target_clip", ""), manifest_base)
        prepared_clip = Path(segment.get("target_clip", "")).expanduser().resolve()
        if not target_clip.is_file() or target_clip != prepared_clip:
            raise ValueError(f"{job_id}: target_clip is missing or does not match the current prepared interval")
        try:
            source_start, source_end = float(job["source_start"]), float(job["source_end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{job_id}: source_start/source_end are required") from exc
        if abs(source_start - float(segment["start"])) > 1e-4 or abs(source_end - float(segment["end"])) > 1e-4:
            raise ValueError(f"{job_id}: source interval changed; rerun prepare-evidence-bundle and Gemini reverse prompting")
        source_duration = source_end - source_start

        people_present = job.get("people_present")
        if not isinstance(people_present, bool):
            raise ValueError(f"{job_id}: people_present must be explicitly true or false")
        scene_assets = [resolve_manifest_asset(value, manifest_base) for value in job.get("scene_reference_assets", [])]
        person_assets = [resolve_manifest_asset(value, manifest_base) for value in job.get("person_reference_assets", [])]
        product_assets = [resolve_manifest_asset(value, manifest_base) for value in job.get("product_reference_assets", [])]
        reference_assets = [resolve_manifest_asset(value, manifest_base) for value in job.get("reference_assets", [])]
        review_assets = [resolve_manifest_asset(value, manifest_base) for value in job.get("review_frame_assets", [])]
        prepared_scene_assets = {Path(item["file"]).expanduser().resolve() for item in segment.get("scene_candidates", [])}
        prepared_person_assets = {Path(item["file"]).expanduser().resolve() for item in segment.get("person_candidates", [])}
        if video_mode:
            import reference_video as refvid
            reference_video = resolve_manifest_asset(job.get("reference_video", ""), manifest_base)
            receipt = resolve_manifest_asset(job.get("reference_video_receipt", ""), manifest_base)
            if not reference_video.is_file() or not receipt.is_file():
                raise ValueError(f"{job_id}: reference_video and reference_video_receipt from reference_video.py are required")
            refvid.validate(receipt, reference_video, target_clip, int(job.get("duration", 0)))
            # Video-reference resolution & aspect check: default 100x-minimax-h3 standard 768P (9:16);
            # accept 768p and legacy 720p (X100Backend submits 768P for 100x-minimax-h3).
            x100_model = os.environ.get("REPLACE_PRODUCT_X100_MODEL", "100x-minimax-h3").strip().lower()
            allowed_res = {"768p", "720p", "1080p", "480p", "2k"} if x100_model != "100x-seedance-2.0-mini" else {"720p"}
            if str(job.get("resolution", "768p")).lower() not in allowed_res or job.get("size", "9:16") != "9:16":
                raise ValueError(f"{job_id}: video-reference jobs require resolution in {sorted(allowed_res)} and size 9:16")
            if [str(a) for a in reference_assets] != [str(a) for a in product_assets]:
                raise ValueError(f"{job_id}: with a reference video only the product photos are uploaded (reference_assets == product_reference_assets)")
            if not product_assets and not str(job.get("no_product_reason", "")).strip():
                raise ValueError(f"{job_id}: product_reference_assets or no_product_reason is required")
        if not video_mode and not scene_assets:
            raise ValueError(f"{job_id}: at least one current-segment scene reference is required")
        if not video_mode and not product_assets:
            raise ValueError(f"{job_id}: product_reference_assets are required")
        if not video_mode and people_present and not person_assets:
            raise ValueError(f"{job_id}: current-segment person/hand reference is required")
        if not people_present and not str(job.get("no_person_reason", "")).strip():
            raise ValueError(f"{job_id}: no_person_reason is required when people_present is false")
        if not set(scene_assets).issubset(prepared_scene_assets):
            raise ValueError(f"{job_id}: scene references must come from this segment's prepared candidates")
        if people_present and not set(person_assets).issubset(prepared_person_assets):
            raise ValueError(f"{job_id}: person references must come from this segment's prepared candidates")
        from media_preparation import validate_registered_reference
        for role, selected in (("scene", scene_assets), ("person", person_assets)):
            selected_paths = set(selected)
            for row in segment.get(role + "_candidates", []):
                if Path(row["file"]).expanduser().resolve() in selected_paths:
                    validate_registered_reference(row, segment, segment_manifest)
                    if row.get("registration", {}).get("role", role) != role:
                        raise ValueError(f"{job_id}: registered reference role differs from its selection")
        for asset in scene_assets + person_assets + product_assets + reference_assets + review_assets:
            if not asset.is_file():
                raise ValueError(f"{job_id}: reference asset missing: {asset}")
        from asset_registry import assert_generation_safe
        assert_generation_safe(reference_assets)
        if not video_mode and not set(scene_assets + person_assets + product_assets).issubset(set(reference_assets)):
            raise ValueError(f"{job_id}: reference_assets must include all selected scene, person, and product references")

        review_segment = review_segments.get(job_id)
        if not review_segment:
            raise ValueError(f"{job_id}: no independent GPT review frames were prepared")
        prepared_review_assets = {Path(item["file"]).expanduser().resolve()
                                  for item in review_segment.get("review_frames", [])}
        if not review_assets or not set(review_assets).issubset(prepared_review_assets):
            raise ValueError(f"{job_id}: review_frame_assets must come from this segment's prompt review manifest")

        gemini_file = resolve_manifest_asset(job.get("gemini_prompt_file", ""), manifest_base)
        gpt_file = resolve_manifest_asset(job.get("gpt_review_file", ""), manifest_base)
        if not gemini_file.is_file() or not gpt_file.is_file():
            raise ValueError(f"{job_id}: Gemini prompt file and GPT review file are required")
        gemini_result = json.loads(gemini_file.read_text(encoding="utf-8"))
        gemini_sources = {"agent_segment_facts", "gemini_segment_facts", "gemini_segment_reverse"} if video_mode else {"gemini_segment_reverse"}
        if str(gemini_result.get("segment_id")) != job_id or gemini_result.get("prompt_source") not in gemini_sources:
            raise ValueError(f"{job_id}: invalid segment facts result")
        if video_mode:
            # schema 5: Gemini only reports facts per shot; the agent writes the prompt, so no per-second timeline.
            shots = gemini_result.get("shots")
            if (not isinstance(shots, list) or not shots
                    or any(not str(row.get("what_is_seen", "")).strip() or "competitor" not in row for row in shots)):
                raise ValueError(f"{job_id}: Gemini facts need shots[] with what_is_seen and competitor")
            ends = [float(row["end"]) for row in shots]
            if abs(float(shots[0]["start"])) > .5 or abs(ends[-1] - source_duration) > .8 or ends != sorted(ends):
                raise ValueError(f"{job_id}: Gemini facts shots must cover the whole segment in order")
        else:
            validate_second_timeline(gemini_result.get("source_timeline"), source_duration,
                                     f"{job_id} Gemini source", False)
        if not video_mode:
            validate_second_timeline(gemini_result.get("replacement_timeline"), source_duration,
                                     f"{job_id} Gemini replacement", True)

        gpt_review = json.loads(gpt_file.read_text(encoding="utf-8"))
        # schema 5: gpt_review_file holds the agent's own prompt record (the agent wrote the prompt from the skeleton).
        record_source, record_status = (("agent_prompt_record", {"written"}) if video_mode
                                        else ("gpt_frame_review", {"approved", "optimized"}))
        if str(gpt_review.get("segment_id")) != job_id or gpt_review.get("review_source") != record_source:
            raise ValueError(f"{job_id}: invalid {record_source}")
        if gpt_review.get("status") not in record_status:
            raise ValueError(f"{job_id}: {record_source} status must be {'/'.join(sorted(record_status))}")
        required_checks = ({"source_frames_viewed", "product_rules_followed", "five_section_complete",
                            "skeleton_product_parts_kept"} if video_mode else
                           {"generation_ready", "person_cards_correct", "product_reference_correct",
                            "source_reconstruction_complete", "second_timeline_complete"})
        checks = gpt_review.get("checks", {})
        if any(checks.get(name) is not True for name in required_checks):
            raise ValueError(f"{job_id}: all GPT frame review checks must be true")
        timeline = gpt_review.get("second_timeline")
        final_prompt = str(gpt_review.get("final_seedance_prompt", "")).strip()
        if final_prompt != str(job.get("prompt", "")).strip():
            raise ValueError(f"{job_id}: generation prompt must equal GPT-reviewed final_seedance_prompt")
        if video_mode:
            import prompt_skeleton
            from asset_registry import PRODUCT_FORMS, by_role
            skeleton_path = resolve_manifest_asset(job.get("prompt_skeleton", ""), manifest_base)
            if not skeleton_path.is_file():
                raise ValueError(f"{job_id}: prompt_skeleton from prompt_skeleton.py is required")
            skeleton = skeleton_path.read_text(encoding="utf-8")
            try:
                prompt_skeleton.check_against_skeleton(final_prompt, skeleton)
            except ValueError as exc:
                raise ValueError(f"{job_id}: {exc}") from exc
            form = re.search(r"^# product-form: (\S+)$", skeleton, re.M).group(1)
            expected = [str(path) for role in PRODUCT_FORMS[form] for path in by_role(role)]
            if [str(a) for a in product_assets] != expected:
                raise ValueError(f"{job_id}: product images must be exactly the {form} photos in skeleton order")
            for warning in check_five_section_prompt(final_prompt, len(product_assets), job_id):
                emit("prompt_warning", job=job_id, warning=warning)
        else:
            validate_second_timeline(timeline, source_duration, f"{job_id} GPT final", True)
            for beat in timeline:
                if str(beat["prompt_text"]).strip() not in final_prompt:
                    raise ValueError(f"{job_id}: final prompt omits a reviewed second-level prompt block")
        bindings = gpt_review.get("character_card_bindings", [])
        bound_assets = {resolve_manifest_asset(value, gpt_file.parent)
                        for binding in bindings for value in binding.get("reference_assets", [])}
        if not video_mode and people_present and not set(person_assets).issubset(bound_assets):
            raise ValueError(f"{job_id}: GPT review did not bind every selected person reference to a character card")
        reviewed_product_assets = {resolve_manifest_asset(value, gpt_file.parent)
                                   for value in gpt_review.get("product_reference_assets", [])}
        if not set(product_assets).issubset(reviewed_product_assets):
            raise ValueError(f"{job_id}: GPT review did not verify every product reference")

        job["target_clip"] = str(target_clip)
        job["scene_reference_assets"] = [str(path) for path in scene_assets]
        job["person_reference_assets"] = [str(path) for path in person_assets]
        job["product_reference_assets"] = [str(path) for path in product_assets]
        job["reference_assets"] = [str(path) for path in reference_assets]
        job["review_frame_assets"] = [str(path) for path in review_assets]
        job["gemini_prompt_file"] = str(gemini_file)
        job["gpt_review_file"] = str(gpt_file)
        job["gpt_review"] = {"status": gpt_review["status"], "checks": checks}
        job["second_timeline"] = timeline
        if video_mode:
            job["prompt_skeleton"] = str(skeleton_path)
            job["reference_video"] = str(reference_video)
            job["reference_video_receipt"] = str(receipt)


def generate(args):
    from generation_runtime import generate as run_generation
    return run_generation(args, sys.modules[__name__])


def render(args):
    ffmpeg, ffprobe = media_tools(args.fetch_media_tools)
    plan_path = args.plan.resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    source = Path(plan["source_video"]).resolve()
    info = probe(source, ffprobe)
    fps, frames = info["fps"], info["frames"]
    replacements = sorted(plan.get("replacements", []), key=lambda x: float(x["source_start"]))
    normalized, cursor = [], 0
    for item in replacements:
        start_frame = round(float(item["source_start"]) * fps)
        end_frame = round(float(item["source_end"]) * fps)
        if not (cursor <= start_frame < end_frame <= frames):
            raise ValueError(f"Invalid or overlapping replacement: {item.get('id')}")
        generated = Path(item["generated_file"]).resolve()
        generated_info = probe(generated, ffprobe)
        generated_start = float(item.get("generated_start", 0))
        generated_end = float(item.get("generated_end", generated_info["duration"]))
        if not (0 <= generated_start < generated_end <= generated_info["duration"] + 0.05):
            raise ValueError(f"Invalid generated trim: {item.get('id')}")
        normalized.append({**item, "source_start_frame": start_frame, "source_end_frame": end_frame,
                           "generated_file": str(generated), "generated_start": generated_start, "generated_end": generated_end,
                           "generated_fps": generated_info["fps"]})
        cursor = end_frame
    inputs = [source] + [Path(x["generated_file"]) for x in normalized]
    command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "warning"]
    for path in inputs:
        command += ["-i", str(path)]
    original_spans = 0
    count_cursor = 0
    for item in normalized:
        if item["source_start_frame"] > count_cursor:
            original_spans += 1
        count_cursor = item["source_end_frame"]
    if count_cursor < frames:
        original_spans += 1
    filters, labels, cursor, index, original_index = [], [], 0, 0, 0
    if original_spans == 1:
        filters.append("[0:v]null[orig0]")
    elif original_spans > 1:
        filters.append("[0:v]split=" + str(original_spans) + "".join(f"[orig{x}]" for x in range(original_spans)))
    for generated_index, item in enumerate(normalized, 1):
        if item["source_start_frame"] > cursor:
            label = f"v{index}"; index += 1
            # Source files may be VFR even when ffprobe reports a nominal FPS.
            # Rebuild timestamps from the retained frame sequence so every
            # untouched span contributes exactly its selected frame count.
            filters.append(f"[orig{original_index}]trim=start_frame={cursor}:end_frame={item['source_start_frame']},"
                           f"setpts=N/{fps:.12f}/TB[{label}]")
            labels.append(f"[{label}]")
            original_index += 1
        target_frames = item["source_end_frame"] - item["source_start_frame"]
        start_generated_frame = round(item["generated_start"] * item["generated_fps"])
        end_generated_frame = round(item["generated_end"] * item["generated_fps"])
        source_frames = end_generated_frame - start_generated_frame
        if source_frames < 1 or target_frames < 1 or (target_frames > 1 and source_frames < 2):
            raise ValueError(f"Clip too short: {item.get('id')}")
        label = f"v{index}"; index += 1
        if target_frames == 1:
            # A source conflict may be only the EOF frame. Select one actual
            # generated frame; do not stretch/freeze it into a longer clip.
            filters.append(f"[{generated_index}:v]trim=start_frame={start_generated_frame}:end_frame={start_generated_frame + 1},"
                           f"setpts=N/{fps:.12f}/TB,scale={info['width']}:{info['height']}:flags=lanczos,setsar=1[{label}]")
        else:
            ratio = ((target_frames - 1) / fps) / ((source_frames - 1) / item["generated_fps"])
            filters.append(f"[{generated_index}:v]trim=start_frame={start_generated_frame}:end_frame={end_generated_frame},"
                           f"setpts=(PTS-STARTPTS)*{ratio:.12f},fps={fps:.12f}:round=near,"
                           f"tpad=stop_mode=clone:stop_duration=1,trim=end_frame={target_frames},"
                           f"setpts=N/{fps:.12f}/TB,scale={info['width']}:{info['height']}:flags=lanczos,setsar=1[{label}]")
        labels.append(f"[{label}]")
        cursor = item["source_end_frame"]
    if cursor < frames:
        label = f"v{index}"
        filters.append(f"[orig{original_index}]trim=start_frame={cursor}:end_frame={frames},"
                       f"setpts=N/{fps:.12f}/TB[{label}]")
        labels.append(f"[{label}]")
    # Some source/generated time bases can leave the concat output a few frames
    # short even though every span was selected by exact frame count.  Pad the
    # final sequence and trim it back to the locked source frame count so the
    # visual master remains frame-exact.
    filters.append(
        "".join(labels)
        + f"concat=n={len(labels)}:v=1:a=0,"
          f"tpad=stop_mode=clone:stop_duration=1,trim=end_frame={frames},"
          f"setpts=N/{fps:.12f}/TB[vout]"
    )
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"Refusing to overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    command += ["-filter_complex", ";".join(filters), "-map", "[vout]"]
    if info["has_audio"]:
        command += ["-map", "0:a:0", "-c:a", "copy"]
    ff_threads = os.environ.get("REPLACE_PRODUCT_FFMPEG_THREADS")
    if ff_threads:
        command += ["-threads", str(int(ff_threads))]
    command += ["-frames:v", str(frames), *h264_encode_args(crf=18, preset="medium"),
                "-pix_fmt", "yuv420p", "-r", f"{fps:.12f}", "-movflags", "+faststart", str(output)]
    subprocess.run(command, check=True)
    final = probe(output, ffprobe)
    if abs(final["frames"] - frames) > 1:
        raise RuntimeError(f"Output frame count mismatch: {final['frames']} vs {frames}")
    report = {"schema_version": "visual-master-report-v2", "source_video": str(source),
              "source_sha256": sha256(source), "edit_plan": str(plan_path),
              "edit_plan_sha256": sha256(plan_path), "output": str(output), "output_sha256": sha256(output),
              "source": info, "output_probe": final, "replacement_count": len(normalized), "replacements": normalized,
              "audio_policy": "source_first_audio_stream_copy" if info["has_audio"] else "source_has_no_audio"}
    write_new(output.with_suffix(".report.json"), report)
    emit("rendered", output=str(output), frames=final["frames"], replacements=len(normalized))


def doctor(args):
    ffmpeg, ffprobe = media_tools(args.fetch_media_tools)
    from credentials import read_saved
    from asset_registry import verify_assets
    import agent_native
    fixed_assets = verify_assets()
    result = {"python": sys.version.split()[0], "ffmpeg": ffmpeg, "ffprobe": ffprobe,
              "fixed_assets_verified": len(fixed_assets['files']),
              "native_zero_gemini_mode": agent_native.is_native(),
              "gemini_credential": bool(read_saved("gemini")), "apimart_credential": bool(read_saved("apimart")),
              "video_channel": "x100",
              "video_model": os.environ.get("REPLACE_PRODUCT_X100_MODEL", "100x-minimax-h3"),
              "video_line": os.environ.get("REPLACE_PRODUCT_X100_LINE", "standard"),
              "video_resolution": os.environ.get("REPLACE_PRODUCT_X100_RESOLUTION", "768P"),
              "suno_audio_channel": "apimart",
              "seedance_request_model": MODEL, "network_checked": False}
    if args.check_model:
        key = apimart_key()
        request = urllib.request.Request(API_ROOT + "/models?expand=parameters&category=video", headers={"Authorization": f"Bearer {key}"})
        data = request_json(request, 30)
        ids = {x.get("id") for x in data.get("data", []) if isinstance(x, dict)}
        result.update({"network_checked": True, "seedance_2_0_mini_available": "seedance-2.0-mini" in ids})
    print(json.dumps(result, ensure_ascii=False, indent=2))


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    d = sub.add_parser("doctor"); d.add_argument("--fetch-media-tools", action="store_true"); d.add_argument("--check-model", action="store_true")
    f = sub.add_parser("prepare-frame-audit"); f.add_argument("video", type=Path); f.add_argument("--run", type=Path, required=True)
    f.add_argument("--frames-per-sheet", type=int, default=16, choices=(16,)); f.add_argument("--max-tile-width", type=int, default=360)
    f.add_argument("--sample-interval-seconds", type=float, default=.5)
    f.add_argument("--audit-purpose", choices=("generated_candidate_qa",), default="generated_candidate_qa")
    f.add_argument("--review-batch-size", type=int, default=8, choices=(8,))
    e = sub.add_parser("prepare-evidence-bundle"); e.add_argument("video", type=Path)
    e.add_argument("--segments", type=Path, required=True); e.add_argument("--run", type=Path, required=True)
    e.add_argument("--candidate-count", type=int, default=5, choices=range(3, 10))
    e.add_argument("--samples-per-second", type=int, default=2, choices=range(1, 5))
    e.add_argument("--fetch-media-tools", action="store_true"); e.add_argument("--prep-workers", type=int, default=2)
    ref = sub.add_parser("register-reference", help="Register a source frame or crop for an existing segment")
    ref.add_argument("video", type=Path); ref.add_argument("--run", type=Path, required=True)
    ref.add_argument("--segment-id", required=True); ref.add_argument("--role", choices=("person", "scene"), required=True)
    ref.add_argument("--source-time", type=float, required=True)
    ref.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    ref.add_argument("--same-scene-reason", default="")
    ref.add_argument("--fetch-media-tools", action="store_true")
    g = sub.add_parser("generate"); g.add_argument("manifest", type=Path); g.add_argument("--run", type=Path, required=True)
    g.add_argument("--allow-submit", action="store_true")
    g.add_argument("--channel", choices=("x100",),
                   default=os.environ.get("REPLACE_PRODUCT_GEN_CHANNEL", "x100"))
    g.add_argument("--x100-model", default=os.environ.get("REPLACE_PRODUCT_X100_MODEL", "100x-minimax-h3"))
    g.add_argument("--x100-line", default=os.environ.get("REPLACE_PRODUCT_X100_LINE", "standard"))
    g.add_argument("--x100-resolution", default=os.environ.get("REPLACE_PRODUCT_X100_RESOLUTION", "768P"))
    g.add_argument("--max-active", type=int, default=8,
                   help="Per-run in-flight task limit, 1..600; no cross-run or account-wide local cap")
    g.add_argument("--max-retries", type=int, default=3)
    g.add_argument("--poll-seconds", type=int, default=20); g.add_argument("--max-poll-errors", type=int, default=5)
    g.add_argument("--network-workers", type=int, help="Legacy: set every network lane to the same size")
    g.add_argument("--upload-workers", type=int, default=8)
    g.add_argument("--submit-workers", type=int, default=12)
    g.add_argument("--poll-workers", type=int, default=16)
    g.add_argument("--download-workers", type=int, default=4)
    g.add_argument("--max-transport-retries", type=int, default=5)
    g.add_argument("--ready-jobs", type=Path)
    g.add_argument("--retry-rejected", type=Path)
    g.add_argument("--refresh-uploads", action="store_true")
    g.add_argument("--remote-asset-cache", type=Path,
                   default=Path.home() / ".cache" / "replace-product-prompts-timecode" / "apimart-asset-urls.json")
    g.add_argument("--asset-cache-ttl-seconds", type=float, default=21600)
    g.add_argument("--watch-manifest", action="store_true")
    g.add_argument("--idle-exit-seconds", type=float, default=30)
    g.add_argument("--close-queue", type=Path)
    r = sub.add_parser("render"); r.add_argument("plan", type=Path); r.add_argument("--output", type=Path, required=True)
    r.add_argument("--fetch-media-tools", action="store_true")
    return root


def main():
    args = parser().parse_args()
    if args.command == "doctor": return doctor(args)
    if args.command == "prepare-frame-audit": return prepare_frame_audit(args)
    if args.command == "prepare-evidence-bundle": return prepare_evidence_bundle(args)
    if args.command == "register-reference":
        register_reference(args)
        return 0
    if args.command == "generate": return generate(args)
    if args.command == "render": return render(args)


if __name__ == "__main__":
    try:
        code = main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(str(exc), file=sys.stderr)
        code = 1
    raise SystemExit(code or 0)
