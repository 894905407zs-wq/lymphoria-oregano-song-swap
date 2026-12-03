#!/usr/bin/env python3
"""Prepare and validate generated-candidate visual quality audits.

Candidate QA uses 0.5-second coverage, 16 frames per contact sheet and eight
sheets per GPT batch. One review records defects and reusable clean ranges;
optional refinement examines defect boundaries and uncertain candidate frames.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from runtime_state import atomic_json, file_sha256


MANIFEST_SCHEMA = "local-gpt-frame-audit-manifest-v3"
FINDINGS_SCHEMA = "local-gpt-frame-findings-v3"
REFINEMENT_SCHEMA = "local-gpt-dense-refinement-manifest-v1"
REFINEMENT_FINDINGS_SCHEMA = "local-gpt-dense-refinement-findings-v1"
CANDIDATE_GATE_SCHEMA = "candidate-frame-audit-v1"
AUTHORITY = "local_gpt_half_second_sampling"
SAMPLE_INTERVAL_SECONDS = 0.5
REFINEMENT_INTERVAL_SECONDS = 0.1
FRAMES_PER_SHEET = 16
REVIEW_BATCH_SIZE = 8
CANDIDATE_EVIDENCE = {
    "competitor_residue", "wrong_product_form", "product_scale_error",
    "person_or_scene_drift", "hand_deformation", "physical_action_error",
    "unwanted_overlay", "core_text_error", "obvious_distortion",
    "screen_product_error",
}
AUDIT_PURPOSES = {"generated_candidate_qa"}
REVIEWERS = {"local_gpt", "local_claude"}   # whichever local agent actually looked at the sheets


class FrameAuditError(ValueError):
    pass


def load_object(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FrameAuditError(f"Cannot read JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise FrameAuditError(f"Expected one JSON object: {path}")
    return value


def _timecode(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{milliseconds:03d}"


def _font(root: Path, size: int):
    from PIL import ImageFont

    path = root / "assets" / "fonts" / "LiberationSans-Bold.ttf"
    try:
        return ImageFont.truetype(str(path), size=size)
    except OSError:
        return ImageFont.load_default()


def _annotated_tile(image, frame_index: int, seconds: float, max_width: int, root: Path):
    from PIL import Image, ImageDraw, ImageOps

    if image.width > max_width:
        height = max(2, round(image.height * max_width / image.width))
        image = image.resize((max_width, height), Image.Resampling.LANCZOS)
    image = image.convert("RGB")
    band = max(34, round(image.height * 0.035))
    canvas = Image.new("RGB", (image.width, image.height + band), "black")
    canvas.paste(image, (0, band))
    draw = ImageDraw.Draw(canvas)
    font = _font(root, max(16, round(band * 0.52)))
    draw.text((8, max(2, round(band * 0.16))), f"F{frame_index:08d}  {_timecode(seconds)}", fill="white", font=font)
    return ImageOps.exif_transpose(canvas)


def _save_sheet(items: list[tuple[int, int, float, object]], target: Path, max_width: int, root: Path) -> tuple[list[dict], int, int]:
    from PIL import Image, ImageDraw

    columns = 1 if len(items) == 1 else 2 if len(items) <= 4 else 4
    rows = math.ceil(len(items) / columns)
    tiles = [_annotated_tile(image, frame_index, seconds, max_width, root)
             for _, frame_index, seconds, image in items]
    tile_width = max(tile.width for tile in tiles)
    tile_height = max(tile.height for tile in tiles)
    gap = 8
    sheet = Image.new("RGB", (columns * tile_width + (columns + 1) * gap,
                              rows * tile_height + (rows + 1) * gap), "#222222")
    draw = ImageDraw.Draw(sheet)
    positions = []
    names = ("top_left", "top_right", "bottom_left", "bottom_right")
    for offset, ((sample_index, frame_index, seconds, _), tile) in enumerate(zip(items, tiles)):
        column, row = offset % columns, offset // columns
        x = gap + column * (tile_width + gap)
        y = gap + row * (tile_height + gap)
        sheet.paste(tile, (x, y))
        if tile.width < tile_width or tile.height < tile_height:
            draw.rectangle((x, y, x + tile.width - 1, y + tile.height - 1), outline="#777777", width=1)
        positions.append({
            "sample_index": sample_index,
            "frame_index": frame_index,
            "start_seconds": round(seconds, 9),
            "position": names[offset] if len(items) <= 4 else f"row_{row + 1}_col_{column + 1}",
        })
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target, format="JPEG", quality=90, subsampling=0, optimize=True)
    return positions, sheet.width, sheet.height


def _review_batches(sheets: list[dict], batch_size: int = REVIEW_BATCH_SIZE) -> list[dict]:
    if batch_size != REVIEW_BATCH_SIZE:
        raise FrameAuditError(f"review-batch-size must be exactly {REVIEW_BATCH_SIZE}")
    batches = []
    for offset in range(0, len(sheets), batch_size):
        rows = sheets[offset:offset + batch_size]
        frames = [frame for sheet in rows for frame in sheet.get("frames", [])]
        batches.append({
            "batch_id": f"B{len(batches) + 1:04d}",
            "sheet_ids": [sheet["sheet_id"] for sheet in rows],
            "sample_count": len(frames),
            "start_seconds": frames[0]["start_seconds"],
            "end_seconds": frames[-1]["end_seconds"],
        })
    return batches


def prepare(source: Path, output_dir: Path, frames_per_sheet: int, max_tile_width: int,
            sample_interval_seconds: float = SAMPLE_INTERVAL_SECONDS,
            audit_purpose: str = "generated_candidate_qa",
            review_batch_size: int = REVIEW_BATCH_SIZE) -> Path:
    if frames_per_sheet != FRAMES_PER_SHEET:
        raise FrameAuditError(f"frames-per-sheet must be exactly {FRAMES_PER_SHEET}")
    if abs(sample_interval_seconds - SAMPLE_INTERVAL_SECONDS) > 1e-9:
        raise FrameAuditError(f"sample-interval-seconds must be exactly {SAMPLE_INTERVAL_SECONDS}")
    if audit_purpose not in AUDIT_PURPOSES:
        raise FrameAuditError(f"Unsupported audit purpose: {audit_purpose}")
    if review_batch_size != REVIEW_BATCH_SIZE:
        raise FrameAuditError(f"review-batch-size must be exactly {REVIEW_BATCH_SIZE}")
    if not 320 <= max_tile_width <= 1440:
        raise FrameAuditError("max-tile-width must be between 320 and 1440")
    source = source.expanduser().resolve()
    if not source.is_file():
        raise FrameAuditError("Source video is missing")
    output_dir = output_dir.expanduser().resolve()
    manifest_path = output_dir / "frame-audit-manifest.json"
    if manifest_path.is_file():
        existing = load_object(manifest_path)
        if (existing.get("schema_version") == MANIFEST_SCHEMA
                and existing.get("source_sha256") == file_sha256(source)
                and existing.get("frames_per_sheet") == frames_per_sheet
                and existing.get("max_tile_width") == max_tile_width
                and existing.get("sample_interval_seconds") == sample_interval_seconds
                and existing.get("audit_purpose") == audit_purpose
                and existing.get("review_batch_size") == review_batch_size):
            for sheet in existing.get("sheets", []):
                path = Path(sheet["file"])
                if not path.is_file() or file_sha256(path) != sheet.get("sha256"):
                    raise FrameAuditError("Existing frame audit is incomplete or changed; use a new output directory")
            return manifest_path
        raise FrameAuditError("Existing frame audit belongs to different input/settings; use a new output directory")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FrameAuditError("Output directory is non-empty without a valid manifest; use a new directory")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import av
    except ImportError as exc:
        raise FrameAuditError("PyAV is unavailable; run the skill bootstrap first") from exc

    root = Path(__file__).resolve().parents[1]
    container = av.open(str(source))
    stream = container.streams.video[0]
    nominal_rate = float(stream.average_rate) if stream.average_rate else 0.0
    duration = float(stream.duration * stream.time_base) if stream.duration is not None else 0.0
    pending: list[tuple[int, int, float, object]] = []
    sheets: list[dict] = []
    samples: list[dict] = []
    decoded_frame_count = 0
    next_sample_time = 0.0

    def flush() -> None:
        if not pending:
            return
        sheet_id = f"A{len(sheets) + 1:06d}"
        target = output_dir / "review-sheets" / f"{sheet_id}.jpg"
        positions, width, height = _save_sheet(list(pending), target, max_tile_width, root)
        sheets.append({
            "sheet_id": sheet_id,
            "file": str(target),
            "sha256": file_sha256(target),
            "width": width,
            "height": height,
            "frames": positions,
        })
        pending.clear()

    for frame_index, frame in enumerate(container.decode(stream)):
        decoded_frame_count += 1
        seconds = float(frame.time) if frame.time is not None else (
            frame_index / nominal_rate if nominal_rate > 0 else float(frame_index)
        )
        if seconds + 1e-6 < next_sample_time:
            continue
        sample_index = len(samples)
        samples.append({"sample_index": sample_index, "frame_index": frame_index,
                        "start_seconds": seconds})
        pending.append((sample_index, frame_index, seconds, frame.to_image()))
        while next_sample_time <= seconds + 1e-6:
            next_sample_time += sample_interval_seconds
        if len(pending) == frames_per_sheet:
            flush()
    flush()
    container.close()
    if not samples:
        raise FrameAuditError("Source video contains no decodable frames")
    if duration <= 0:
        fallback_step = 1.0 / nominal_rate if nominal_rate > 0 else 1.0 / 30.0
        duration = samples[-1]["start_seconds"] + fallback_step
    sample_starts = [row["start_seconds"] for row in samples]
    for sheet in sheets:
        for frame in sheet["frames"]:
            index = frame["sample_index"]
            end = sample_starts[index + 1] if index + 1 < len(sample_starts) else duration
            end = max(end, frame["start_seconds"] + min(sample_interval_seconds, max(0.001, duration - frame["start_seconds"])))
            frame["end_seconds"] = round(end, 9)
    duration = max(duration, sheets[-1]["frames"][-1]["end_seconds"])
    batches = _review_batches(sheets, review_batch_size)
    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "detection_authority": AUTHORITY,
        "audit_purpose": audit_purpose,
        "source_video": str(source),
        "source_sha256": file_sha256(source),
        "duration_seconds": round(duration, 9),
        "nominal_fps": nominal_rate,
        "total_source_frames": decoded_frame_count,
        "total_frames": len(samples),
        "audited_sample_count": len(samples),
        "sample_interval_seconds": sample_interval_seconds,
        "frames_per_sheet": frames_per_sheet,
        "review_batch_size": review_batch_size,
        "review_batches": batches,
        "max_tile_width": max_tile_width,
        "all_sampled_frames_present_once": sum(len(s["frames"]) for s in sheets) == len(samples),
        "sheets": sheets,
    }
    atomic_json(manifest_path, manifest)
    template = {
        "schema_version": FINDINGS_SCHEMA,
        "detection_authority": AUTHORITY,
        "source_sha256": manifest["source_sha256"],
        "frame_audit_manifest_sha256": file_sha256(manifest_path),
        "reviewer": "local_gpt",
        "audit_purpose": audit_purpose,
        "review_batches": [{
            "batch_id": batch["batch_id"], "status": "pending",
            "sheet_ids": batch["sheet_ids"], "notes": "",
        } for batch in batches],
        "sheets": [{
            "sheet_id": sheet["sheet_id"], "status": "pending",
            "positive_frames": [], "uncertain_frames": [], "notes": "",
        } for sheet in sheets],
    }
    atomic_json(output_dir / "frame-findings.template.json", template)
    return manifest_path


def _frames(manifest: dict) -> list[dict]:
    frames = []
    seen = set()
    for sheet in manifest.get("sheets", []):
        for frame in sheet.get("frames", []):
            sample_index = int(frame["sample_index"])
            frame_index = int(frame["frame_index"])
            if sample_index in seen:
                raise FrameAuditError(f"Sample {sample_index} appears more than once in the audit manifest")
            seen.add(sample_index)
            frames.append({
                "sample_index": sample_index,
                "frame_index": frame_index,
                "start_seconds": float(frame["start_seconds"]),
                "end_seconds": float(frame["end_seconds"]),
            })
    frames.sort(key=lambda row: row["sample_index"])
    expected = list(range(int(manifest.get("total_frames", -1))))
    if [row["sample_index"] for row in frames] != expected:
        raise FrameAuditError("Frame audit manifest does not cover every half-second sample exactly once")
    if len({row["frame_index"] for row in frames}) != len(frames):
        raise FrameAuditError("Frame audit manifest contains a duplicated source frame")
    if any(row["end_seconds"] <= row["start_seconds"] for row in frames):
        raise FrameAuditError("Frame audit manifest contains an invalid frame interval")
    return frames


def validate_findings(manifest_path: Path, findings_path: Path) -> tuple[dict, dict, list[dict], set[int]]:
    manifest = load_object(manifest_path)
    findings = load_object(findings_path)
    if manifest.get("schema_version") != MANIFEST_SCHEMA or manifest.get("detection_authority") != AUTHORITY:
        raise FrameAuditError("Unsupported frame audit manifest")
    if findings.get("schema_version") != FINDINGS_SCHEMA or findings.get("detection_authority") != AUTHORITY:
        raise FrameAuditError("Unsupported local-GPT findings")
    if findings.get("reviewer") not in REVIEWERS:
        raise FrameAuditError("Frame findings must be signed by local_gpt")
    purpose = manifest.get("audit_purpose")
    if purpose not in AUDIT_PURPOSES or findings.get("audit_purpose") != purpose:
        raise FrameAuditError("Frame findings audit purpose does not match the manifest")
    if findings.get("source_sha256") != manifest.get("source_sha256"):
        raise FrameAuditError("Frame findings belong to another source video")
    if findings.get("frame_audit_manifest_sha256") != file_sha256(manifest_path):
        raise FrameAuditError("Frame findings are not bound to this audit manifest")
    expected_sheets = {row["sheet_id"]: row for row in manifest.get("sheets", [])}
    if (manifest.get("review_batch_size") != REVIEW_BATCH_SIZE
            or manifest.get("review_batches") != _review_batches(manifest.get("sheets", []), REVIEW_BATCH_SIZE)):
        raise FrameAuditError("Frame audit review batches are incomplete or not deterministic")
    expected_batches = {row["batch_id"]: row for row in manifest.get("review_batches", [])}
    batch_rows = findings.get("review_batches")
    if not isinstance(batch_rows, list):
        raise FrameAuditError("Frame findings review_batches must be an array")
    actual_batches = {str(row.get("batch_id")): row for row in batch_rows if isinstance(row, dict)}
    if len(actual_batches) != len(batch_rows) or set(actual_batches) != set(expected_batches):
        raise FrameAuditError("Every GPT review batch must appear exactly once in findings")
    for batch_id, expected in expected_batches.items():
        row = actual_batches[batch_id]
        if row.get("status") != "reviewed" or row.get("sheet_ids") != expected.get("sheet_ids"):
            raise FrameAuditError(f"Review batch {batch_id} was not completely reviewed")
    finding_rows = findings.get("sheets")
    if not isinstance(finding_rows, list):
        raise FrameAuditError("Frame findings sheets must be an array")
    actual_ids = [str(row.get("sheet_id")) for row in finding_rows if isinstance(row, dict)]
    if len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != set(expected_sheets):
        raise FrameAuditError("Every audit sheet must appear exactly once in local-GPT findings")
    hits: set[int] = set()
    for row in finding_rows:
        sheet_id = str(row["sheet_id"])
        if row.get("status") != "reviewed":
            raise FrameAuditError(f"Audit sheet {sheet_id} was not reviewed")
        allowed_frames = {int(frame["frame_index"]) for frame in expected_sheets[sheet_id].get("frames", [])}
        for key in ("positive_frames", "uncertain_frames"):
            values = row.get(key)
            if not isinstance(values, list):
                raise FrameAuditError(f"{sheet_id}: {key} must be an array")
            for item in values:
                if not isinstance(item, dict) or "frame_index" not in item:
                    raise FrameAuditError(f"{sheet_id}: each {key} entry must contain frame_index")
                index = int(item["frame_index"])
                if index not in allowed_frames:
                    raise FrameAuditError(f"{sheet_id}: frame {index} does not belong to this sheet")
                evidence = item.get("evidence")
                if not isinstance(evidence, list) or not evidence:
                    raise FrameAuditError(f"{sheet_id}: frame {index} requires visual evidence labels")
                unknown = set(map(str, evidence)) - CANDIDATE_EVIDENCE
                if unknown:
                    raise FrameAuditError(f"{sheet_id}: unsupported evidence labels {sorted(unknown)}")
                hits.add(index)
    return manifest, findings, _frames(manifest), hits


def _candidate_windows(frames: list[dict], hits: set[int], duration: float,
                       radius_seconds: float = SAMPLE_INTERVAL_SECONDS) -> list[dict]:
    if not hits:
        return []
    frame_to_position = {row["frame_index"]: position for position, row in enumerate(frames)}
    positions = {frame_to_position[index] for index in hits}
    windows = []
    for first, end_exclusive in _raw_groups(positions):
        start = max(0.0, frames[first]["start_seconds"] - radius_seconds)
        end = min(duration, frames[end_exclusive - 1]["end_seconds"] + radius_seconds)
        if windows and start <= windows[-1]["end"] + 1e-9:
            windows[-1]["end"] = max(windows[-1]["end"], end)
        else:
            windows.append({"start": start, "end": end})
    return [{"id": f"R{index:03d}", "start": round(row["start"], 9),
             "end": round(row["end"], 9)} for index, row in enumerate(windows, 1)]


def _finding_indices(findings: dict, field: str) -> set[int]:
    return {int(item["frame_index"]) for row in findings.get("sheets", [])
            for item in row.get(field, [])}


def _refinement_focus(frames: list[dict], hits: set[int], findings: dict) -> set[int]:
    """Do not resample the already certain interior of a long product shot."""
    focus = _finding_indices(findings, "uncertain_frames")
    positions = {index for index, row in enumerate(frames) if row["frame_index"] in hits}
    for first, end in _raw_groups(positions):
        focus.update((frames[first]["frame_index"], frames[end - 1]["frame_index"]))
    return focus


def _apply_refinement(coarse_frames: list[dict], coarse_hits: set[int],
                      refinement: dict, dense_frames: list[dict], dense_hits: set[int]
                      ) -> tuple[list[dict], set[int]]:
    # Existing receipts sampled all positive interiors and retain their original
    # derivation. New receipts replace evidence only inside the refined windows.
    if refinement.get("sampling_scope") != "boundaries_and_uncertain":
        return dense_frames, dense_hits
    windows = refinement.get("windows", [])
    retained = [dict(row) for row in coarse_frames if not any(
        float(window["start"]) - 1e-6 <= row["start_seconds"] < float(window["end"]) - 1e-6
        for window in windows)]
    retained_hits = coarse_hits & {row["frame_index"] for row in retained}
    combined = {row["frame_index"]: dict(row) for row in retained + dense_frames}
    frames = sorted(combined.values(), key=lambda row: row["start_seconds"])
    for index, row in enumerate(frames):
        row["sample_index"] = index
        if index + 1 < len(frames):
            row["end_seconds"] = min(row["end_seconds"], frames[index + 1]["start_seconds"])
    return frames, retained_hits | dense_hits


def _interval_gap(refinement: dict | None) -> float:
    if refinement is not None and refinement.get("sampling_scope") != "boundaries_and_uncertain":
        return REFINEMENT_INTERVAL_SECONDS * 1.5
    return SAMPLE_INTERVAL_SECONDS * 1.5


def prepare_refinement(manifest_path: Path, findings_path: Path, output_dir: Path,
                       interval_seconds: float = REFINEMENT_INTERVAL_SECONDS,
                       frames_per_sheet: int = FRAMES_PER_SHEET,
                       max_tile_width: int = 520,
                       review_batch_size: int = REVIEW_BATCH_SIZE) -> Path:
    if abs(interval_seconds - REFINEMENT_INTERVAL_SECONDS) > 1e-9:
        raise FrameAuditError(f"refinement-interval-seconds must be exactly {REFINEMENT_INTERVAL_SECONDS}")
    if frames_per_sheet != FRAMES_PER_SHEET or review_batch_size != REVIEW_BATCH_SIZE:
        raise FrameAuditError("Dense refinement must use 16-frame sheets and eight-sheet GPT batches")
    if not 320 <= max_tile_width <= 1440:
        raise FrameAuditError("max-tile-width must be between 320 and 1440")
    manifest_path = manifest_path.expanduser().resolve()
    findings_path = findings_path.expanduser().resolve()
    manifest, coarse_findings, coarse_frames, coarse_hits = validate_findings(manifest_path, findings_path)
    output_dir = output_dir.expanduser().resolve()
    refinement_path = output_dir / "dense-refinement-manifest.json"
    if refinement_path.is_file():
        existing = load_object(refinement_path)
        if (existing.get("schema_version") == REFINEMENT_SCHEMA
                and existing.get("coarse_manifest_sha256") == file_sha256(manifest_path)
                and existing.get("coarse_findings_sha256") == file_sha256(findings_path)):
            return refinement_path
        raise FrameAuditError("Existing dense refinement belongs to different coarse findings")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FrameAuditError("Dense-refinement directory must be empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    duration = float(manifest["duration_seconds"])
    windows = _candidate_windows(
        coarse_frames, _refinement_focus(coarse_frames, coarse_hits, coarse_findings), duration)
    samples: list[dict] = []
    sheets: list[dict] = []
    pending: list[tuple[int, int, float, object]] = []
    root = Path(__file__).resolve().parents[1]

    def flush() -> None:
        if not pending:
            return
        sheet_id = f"D{len(sheets) + 1:06d}"
        target = output_dir / "review-sheets" / f"{sheet_id}.jpg"
        positions, width, height = _save_sheet(list(pending), target, max_tile_width, root)
        sheets.append({"sheet_id": sheet_id, "file": str(target), "sha256": file_sha256(target),
                       "width": width, "height": height, "frames": positions})
        pending.clear()

    if windows:
        try:
            import av
        except ImportError as exc:
            raise FrameAuditError("PyAV is unavailable; run the skill bootstrap first") from exc
        source = Path(manifest["source_video"])
        container = av.open(str(source))
        stream = container.streams.video[0]
        targets = []
        for window in windows:
            value = float(window["start"])
            while value < float(window["end"]) - 1e-9:
                targets.append((value, window["id"]))
                value += interval_seconds
        target_index = 0
        used_frames = set()
        for frame_index, frame in enumerate(container.decode(stream)):
            if target_index >= len(targets):
                break
            seconds = float(frame.time) if frame.time is not None else 0.0
            while target_index < len(targets) and seconds + 1e-6 >= targets[target_index][0]:
                target_seconds, window_id = targets[target_index]
                target_index += 1
                if frame_index in used_frames:
                    continue
                used_frames.add(frame_index)
                sample_index = len(samples)
                samples.append({"sample_index": sample_index, "frame_index": frame_index,
                                "start_seconds": seconds, "window_id": window_id,
                                "target_seconds": round(target_seconds, 9)})
                pending.append((sample_index, frame_index, seconds, frame.to_image()))
                if len(pending) == frames_per_sheet:
                    flush()
        flush()
        container.close()
        if not samples:
            raise FrameAuditError("Suspicious windows produced no dense refinement frames")
        starts = [row["start_seconds"] for row in samples]
        flat_frames = [frame for sheet in sheets for frame in sheet["frames"]]
        window_ends = {row["id"]: float(row["end"]) for row in windows}
        for frame in flat_frames:
            index = frame["sample_index"]
            end = starts[index + 1] if index + 1 < len(starts) else min(duration, frame["start_seconds"] + interval_seconds)
            end = min(end, window_ends[samples[index]["window_id"]])
            frame["end_seconds"] = round(max(frame["start_seconds"] + 0.001, end), 9)
            frame["window_id"] = samples[index]["window_id"]

    batches = _review_batches(sheets, review_batch_size) if sheets else []
    refinement = {
        "schema_version": REFINEMENT_SCHEMA,
        "status": "required" if windows else "not_required",
        "detection_authority": AUTHORITY,
        "audit_purpose": manifest["audit_purpose"],
        "source_video": manifest["source_video"], "source_sha256": manifest["source_sha256"],
        "duration_seconds": duration,
        "coarse_manifest": str(manifest_path), "coarse_manifest_sha256": file_sha256(manifest_path),
        "coarse_findings": str(findings_path), "coarse_findings_sha256": file_sha256(findings_path),
        "coarse_hit_count": len(coarse_hits), "windows": windows,
        "sampling_scope": "boundaries_and_uncertain",
        "sample_interval_seconds": interval_seconds, "frames_per_sheet": frames_per_sheet,
        "review_batch_size": review_batch_size, "review_batches": batches,
        "total_frames": len(samples), "all_sampled_frames_present_once": sum(len(s["frames"]) for s in sheets) == len(samples),
        "sheets": sheets,
    }
    atomic_json(refinement_path, refinement)
    template = {
        "schema_version": REFINEMENT_FINDINGS_SCHEMA,
        "detection_authority": AUTHORITY, "reviewer": "local_gpt",
        "audit_purpose": manifest["audit_purpose"], "source_sha256": manifest["source_sha256"],
        "refinement_manifest_sha256": file_sha256(refinement_path),
        "review_batches": [{"batch_id": batch["batch_id"], "status": "pending",
                            "sheet_ids": batch["sheet_ids"], "notes": ""} for batch in batches],
        "sheets": [{"sheet_id": sheet["sheet_id"], "status": "pending",
                    "positive_frames": [], "uncertain_frames": [], "notes": ""} for sheet in sheets],
    }
    atomic_json(output_dir / "dense-findings.template.json", template)
    return refinement_path


def validate_refinement(refinement_path: Path, findings_path: Path,
                        coarse_manifest_path: Path, coarse_findings_path: Path) -> tuple[dict, list[dict], set[int]]:
    refinement = load_object(refinement_path)
    findings = load_object(findings_path)
    if refinement.get("schema_version") != REFINEMENT_SCHEMA or findings.get("schema_version") != REFINEMENT_FINDINGS_SCHEMA:
        raise FrameAuditError("Unsupported dense-refinement artifact")
    if (refinement.get("coarse_manifest_sha256") != file_sha256(coarse_manifest_path)
            or refinement.get("coarse_findings_sha256") != file_sha256(coarse_findings_path)):
        raise FrameAuditError("Dense refinement is not bound to the reviewed coarse audit")
    if findings.get("refinement_manifest_sha256") != file_sha256(refinement_path):
        raise FrameAuditError("Dense findings are not bound to this refinement manifest")
    if findings.get("reviewer") not in REVIEWERS or findings.get("audit_purpose") != refinement.get("audit_purpose"):
        raise FrameAuditError("Dense findings reviewer or purpose is invalid")
    coarse_manifest, coarse_findings, _, _ = validate_findings(
        coarse_manifest_path, coarse_findings_path)
    if (refinement.get("source_sha256") != coarse_manifest.get("source_sha256")
            or refinement.get("audit_purpose") != coarse_manifest.get("audit_purpose")):
        raise FrameAuditError("Dense refinement belongs to another source or audit purpose")
    if refinement.get("status") == "not_required":
        if refinement.get("sheets") or findings.get("sheets") or findings.get("review_batches"):
            raise FrameAuditError("No-hit coarse audit cannot contain dense findings")
        if _finding_indices(coarse_findings, "uncertain_frames"):
            raise FrameAuditError("Uncertain frames cannot use an empty dense refinement")
        return refinement, [], set()
    expected_sheets = {row["sheet_id"]: row for row in refinement.get("sheets", [])}
    if (refinement.get("review_batch_size") != REVIEW_BATCH_SIZE
            or refinement.get("review_batches") != _review_batches(refinement.get("sheets", []), REVIEW_BATCH_SIZE)):
        raise FrameAuditError("Dense refinement review batches are incomplete or not deterministic")
    expected_batches = {row["batch_id"]: row for row in refinement.get("review_batches", [])}
    actual_batches = {str(row.get("batch_id")): row for row in findings.get("review_batches", []) if isinstance(row, dict)}
    if set(actual_batches) != set(expected_batches) or len(actual_batches) != len(findings.get("review_batches", [])):
        raise FrameAuditError("Every dense GPT review batch must appear exactly once")
    for batch_id, expected in expected_batches.items():
        row = actual_batches[batch_id]
        if row.get("status") != "reviewed" or row.get("sheet_ids") != expected.get("sheet_ids"):
            raise FrameAuditError(f"Dense review batch {batch_id} was not completely reviewed")
    rows = findings.get("sheets")
    if not isinstance(rows, list):
        raise FrameAuditError("Dense findings sheets must be an array")
    actual_ids = [str(row.get("sheet_id")) for row in rows if isinstance(row, dict)]
    if len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != set(expected_sheets):
        raise FrameAuditError("Every dense audit sheet must appear exactly once")
    hits = set()
    for row in rows:
        sheet_id = str(row["sheet_id"])
        if row.get("status") != "reviewed":
            raise FrameAuditError(f"Dense audit sheet {sheet_id} was not reviewed")
        allowed_frames = {int(frame["frame_index"]) for frame in expected_sheets[sheet_id].get("frames", [])}
        for key in ("positive_frames", "uncertain_frames"):
            values = row.get(key)
            if not isinstance(values, list):
                raise FrameAuditError(f"{sheet_id}: {key} must be an array")
            for item in values:
                index = int(item.get("frame_index", -1)) if isinstance(item, dict) else -1
                evidence = item.get("evidence") if isinstance(item, dict) else None
                if index not in allowed_frames or not isinstance(evidence, list) or not evidence:
                    raise FrameAuditError(f"{sheet_id}: invalid dense finding")
                unknown = set(map(str, evidence)) - CANDIDATE_EVIDENCE
                if unknown:
                    raise FrameAuditError(f"{sheet_id}: unsupported dense evidence labels {sorted(unknown)}")
                hits.add(index)
    frames = _frames({**refinement, "audited_sample_count": refinement.get("total_frames")})
    # A fully reviewed window can legitimately clear a coarse false positive.
    for window in refinement.get("windows", []):
        if not any(float(window["start"]) - 1e-6 <= row["start_seconds"] < float(window["end"])
                   for row in frames):
            raise FrameAuditError("Every dense window must contain reviewed sampled frames")
    return refinement, frames, hits


def _raw_groups(hits: set[int]) -> list[tuple[int, int]]:
    if not hits:
        return []
    ordered = sorted(hits)
    groups = []
    start = previous = ordered[0]
    for index in ordered[1:]:
        if index != previous + 1:
            groups.append((start, previous + 1))
            start = index
        previous = index
    groups.append((start, previous + 1))
    return groups


def build_intervals(frames: list[dict], hits: set[int], duration: float, padding_seconds: float,
                    max_sample_gap_seconds: float = SAMPLE_INTERVAL_SECONDS * 1.5,
                    nominal_fps: float | None = None) -> tuple[list[dict], list[dict]]:
    """Derive candidate defect ranges for conservative clean-range salvage."""
    if abs(padding_seconds - 1.0) > 1e-9:
        raise FrameAuditError("Candidate defect intervals must be expanded by exactly 1.0 second")
    frame_to_position = {row["frame_index"]: position for position, row in enumerate(frames)}
    missing_hits = hits - set(frame_to_position)
    if missing_hits:
        raise FrameAuditError(f"Findings reference unknown sampled frames: {sorted(missing_hits)[:8]}")
    hit_positions = {frame_to_position[index] for index in hits}
    raw = []
    expanded_ranges: list[list[float]] = []
    groups = []
    ordered_positions = sorted(hit_positions)
    if ordered_positions:
        first = previous = ordered_positions[0]
        for position in ordered_positions[1:]:
            gap = frames[position]["start_seconds"] - frames[previous]["end_seconds"]
            if position != previous + 1 or gap > max_sample_gap_seconds:
                groups.append((first, previous + 1))
                first = position
            previous = position
        groups.append((first, previous + 1))
    for first, end_exclusive in groups:
        raw_start = frames[first]["start_seconds"]
        raw_end = frames[end_exclusive - 1]["end_seconds"]
        raw.append({
            "start_frame": frames[first]["frame_index"],
            "end_frame_exclusive": frames[end_exclusive - 1]["frame_index"] + 1,
            "start_sample_index": first, "end_sample_index_exclusive": end_exclusive,
            "start": round(raw_start, 9), "end": round(raw_end, 9),
        })
        expanded_ranges.append([max(0.0, raw_start - padding_seconds),
                                min(duration, raw_end + padding_seconds)])
    merged: list[list[float]] = []
    for start, end in expanded_ranges:
        if merged and start <= merged[-1][1] + 1e-9:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    if not nominal_fps or nominal_fps <= 0:
        estimates = []
        for left, right in zip(frames, frames[1:]):
            delta_time = right["start_seconds"] - left["start_seconds"]
            delta_frame = right["frame_index"] - left["frame_index"]
            if delta_time > 1e-6 and delta_frame > 0:
                estimates.append(delta_frame / delta_time)
        nominal_fps = sorted(estimates)[len(estimates) // 2] if estimates else 30.0
    expanded = []
    for number, (start, end) in enumerate(merged, 1):
        expanded.append({
            "id": f"S{number:03d}",
            "start_frame": max(0, int(math.floor(start * nominal_fps + 1e-6))),
            "end_frame_exclusive": max(1, int(math.ceil(end * nominal_fps - 1e-6))),
            "start": round(start, 9),
            "end": round(end, 9),
            "source_action": "requires_segment_reverse_analysis",
            "competitor_evidence": "local GPT按0.5秒抽帧确认竞品滴剂瓶/滴管或不确定高风险形态；区间前后各扩展1秒",
            "detection_authority": AUTHORITY,
            "padding_seconds": padding_seconds,
        })
    return raw, expanded


def _complement_ranges(ranges: list[dict], duration: float) -> list[dict]:
    clean = []
    cursor = 0.0
    for row in ranges:
        start, end = float(row["start"]), float(row["end"])
        if start > cursor + 1e-6:
            clean.append({"start": round(cursor, 9), "end": round(start, 9)})
        cursor = max(cursor, end)
    if cursor < duration - 1e-6:
        clean.append({"start": round(cursor, 9), "end": round(duration, 9)})
    return clean


def finalize_candidate(manifest_path: Path, findings_path: Path, output_path: Path,
                       refinement_manifest_path: Path | None = None,
                       refinement_findings_path: Path | None = None,
                       padding_seconds: float = 1.0) -> Path:
    manifest_path = manifest_path.expanduser().resolve()
    findings_path = findings_path.expanduser().resolve()
    manifest, findings, coarse_frames, coarse_hits = validate_findings(manifest_path, findings_path)
    if manifest.get("audit_purpose") != "generated_candidate_qa":
        raise FrameAuditError("Candidate finalization requires generated_candidate_qa purpose")
    frames, hits = coarse_frames, coarse_hits
    refinement_status = "not_required"
    refinement = None
    if (refinement_manifest_path is None) != (refinement_findings_path is None):
        raise FrameAuditError("Dense refinement requires both manifest and findings")
    if refinement_manifest_path is not None:
        refinement_manifest_path = refinement_manifest_path.expanduser().resolve()
        refinement_findings_path = refinement_findings_path.expanduser().resolve()
        refinement, dense_frames, dense_hits = validate_refinement(
            refinement_manifest_path, refinement_findings_path, manifest_path, findings_path)
        frames, hits = _apply_refinement(coarse_frames, coarse_hits, refinement, dense_frames, dense_hits)
        refinement_status = "reviewed"
    raw, defects = build_intervals(
        frames, hits, float(manifest["duration_seconds"]), padding_seconds,
        _interval_gap(refinement),
        float(manifest.get("nominal_fps") or 0))
    output_path = output_path.expanduser().resolve()
    if output_path.exists():
        raise FrameAuditError("Refusing to overwrite candidate frame audit")
    payload = {
        "schema_version": CANDIDATE_GATE_SCHEMA, "status": "PASS",
        "candidate_video": manifest["source_video"], "candidate_sha256": manifest["source_sha256"],
        "reviewer": findings.get("reviewer", "local_gpt"), "audit_purpose": "generated_candidate_qa",
        "sample_interval_seconds": SAMPLE_INTERVAL_SECONDS, "frames_per_sheet": FRAMES_PER_SHEET,
        "review_batch_size": REVIEW_BATCH_SIZE, "review_batch_count": len(manifest["review_batches"]),
        "dense_refinement_status": refinement_status,
        "dense_sample_interval_seconds": REFINEMENT_INTERVAL_SECONDS if refinement_status == "reviewed" else None,
        "padding_seconds": padding_seconds,
        "frame_audit_manifest": str(manifest_path), "frame_audit_manifest_sha256": file_sha256(manifest_path),
        "frame_findings": str(findings_path), "frame_findings_sha256": file_sha256(findings_path),
        "raw_defect_ranges": raw, "defect_ranges": defects,
        "clean_ranges": _complement_ranges(defects, float(manifest["duration_seconds"])),
        "microprint_drift_nonblocking": True,
    }
    if refinement_status == "reviewed":
        payload.update({
            "dense_refinement_manifest": str(refinement_manifest_path),
            "dense_refinement_manifest_sha256": file_sha256(refinement_manifest_path),
            "dense_refinement_findings": str(refinement_findings_path),
            "dense_refinement_findings_sha256": file_sha256(refinement_findings_path),
        })
    atomic_json(output_path, payload)
    return output_path


def validate_candidate_gate_receipt(receipt_path: Path, data: dict) -> dict:
    receipt_path = receipt_path.expanduser().resolve()
    if data.get("schema_version") != CANDIDATE_GATE_SCHEMA or data.get("status") != "PASS":
        raise FrameAuditError("Generated candidate requires a PASS candidate-frame-audit-v1 receipt")
    if (data.get("reviewer") not in REVIEWERS
            or data.get("audit_purpose") != "generated_candidate_qa"):
        raise FrameAuditError("Generated candidate audit must be performed by local GPT")
    if (abs(float(data.get("sample_interval_seconds", -1)) - SAMPLE_INTERVAL_SECONDS) > 1e-9
            or int(data.get("frames_per_sheet", -1)) != FRAMES_PER_SHEET
            or int(data.get("review_batch_size", -1)) != REVIEW_BATCH_SIZE):
        raise FrameAuditError("Generated candidate audit must use 0.5-second samples, 16-frame sheets and eight-sheet batches")
    if abs(float(data.get("padding_seconds", -1)) - 1.0) > 1e-9:
        raise FrameAuditError("Generated candidate defect ranges must be expanded by exactly one second")
    artifacts = {}
    for key in ("frame_audit_manifest", "frame_findings"):
        path = _resolve(data.get(key, ""), receipt_path)
        if data.get(key + "_sha256") != file_sha256(path):
            raise FrameAuditError(f"Generated candidate audit hash binding failed: {key}")
        artifacts[key] = path
    manifest, _, coarse_frames, coarse_hits = validate_findings(
        artifacts["frame_audit_manifest"], artifacts["frame_findings"])
    if (manifest.get("audit_purpose") != "generated_candidate_qa"
            or manifest.get("source_sha256") != data.get("candidate_sha256")):
        raise FrameAuditError("Generated candidate audit belongs to another candidate")
    frames, hits = coarse_frames, coarse_hits
    refinement = None
    if data.get("dense_refinement_status") == "reviewed":
        for key in ("dense_refinement_manifest", "dense_refinement_findings"):
            path = _resolve(data.get(key, ""), receipt_path)
            if data.get(key + "_sha256") != file_sha256(path):
                raise FrameAuditError(f"Generated candidate dense hash binding failed: {key}")
            artifacts[key] = path
        refinement, dense_frames, dense_hits = validate_refinement(
            artifacts["dense_refinement_manifest"], artifacts["dense_refinement_findings"],
            artifacts["frame_audit_manifest"], artifacts["frame_findings"])
        frames, hits = _apply_refinement(coarse_frames, coarse_hits, refinement, dense_frames, dense_hits)
    elif data.get("dense_refinement_status") != "not_required":
        raise FrameAuditError("Candidate audit must mark optional dense refinement reviewed or not_required")
    raw, defects = build_intervals(
        frames, hits, float(manifest["duration_seconds"]), 1.0,
        _interval_gap(refinement),
        float(manifest.get("nominal_fps") or 0))
    clean = _complement_ranges(defects, float(manifest["duration_seconds"]))
    if data.get("raw_defect_ranges") != raw or data.get("defect_ranges") != defects or data.get("clean_ranges") != clean:
        raise FrameAuditError("Generated candidate clean/defect ranges were not deterministically derived")
    if data.get("microprint_drift_nonblocking") is not True:
        raise FrameAuditError("Generated candidate audit did not apply the microprint nonblocking policy")
    return {**artifacts, "clean_ranges": clean, "defect_ranges": defects,
            "candidate_sha256": data["candidate_sha256"]}


def _resolve(path_value: str, receipt_path: Path) -> Path:
    path = Path(str(path_value)).expanduser()
    path = path.resolve() if path.is_absolute() else (receipt_path.parent / path).resolve()
    if not path.is_file():
        raise FrameAuditError(f"Frame-audit artifact is missing: {path}")
    return path


