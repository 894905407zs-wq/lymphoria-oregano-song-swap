#!/usr/bin/env python3
"""Fail-closed production state machine for the complete product-replacement delivery.

The agent does the judging between gates (v7, 2026-11-21: one review file per stage, no
GPT/Gemini paperwork); the gates only check that each artifact is bound to the source and to
the step before it: detection -> visual master -> lyric graft -> recut -> final seam check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from asset_registry import verify_assets
from runtime_state import atomic_json, file_sha256
from portable_lock import exclusive_file_lock
import workflow
import source_product_detection
import gemini_detect


SCHEMA = "replace-product-timecode-production-run-v2"
FINAL_AUDIT_SCHEMA = "final-check-v3"
VISUAL_GATE_SCHEMA = "visual-gate-v2"
VISUAL_REVIEW_SCHEMA = "visual-review-v1"
AUDIO_GATE_SCHEMA = "audio-gate-v5"
GRAFT_RECUT_SCHEMA = "hard-recut-gate-v2"
SUBTITLE_POLICY = "source_caption_timeline_drawn_on_generated_conflict_words_rewritten"
STATE_FILE = "production-run.json"
STAGES = ("visual_detection", "visual", "audio", "hard_recut", "final_audit")
STAGE_DEPENDENCIES = {stage: STAGES[:index] for index, stage in enumerate(STAGES)}
ROOT = Path(__file__).resolve().parents[1]
RENDER_OUTPUTS = {
    "visual": (("visual_master", "visual-master.mp4"), ("visual_master_report", "visual-master.report.json")),
    "hard_recut": (("strict_recut", "recut/strict-recut.mp4"), ("strict_recut_report", "recut/strict-recut-report.json")),
}


class ProductionGateError(ValueError):
    pass


def load_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProductionGateError(f"Cannot read JSON artifact: {path}") from exc
    if not isinstance(value, dict):
        raise ProductionGateError(f"JSON artifact must contain one object: {path}")
    return value


def resolve(value: str, base: Path) -> Path:
    path = Path(str(value)).expanduser()
    path = path.resolve() if path.is_absolute() else (base / path).resolve()
    if not path.is_file():
        raise ProductionGateError(f"Required artifact is missing: {path}")
    return path


def receipt_path(data: dict, key: str, receipt: Path) -> Path:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ProductionGateError(f"{receipt.name}: missing path field {key}")
    return resolve(value, receipt.parent)


def validate_receipt_owner(receipt: Path, run: Path) -> None:
    for parent in receipt.resolve().parents:
        if (parent / STATE_FILE).is_file():
            if parent != run.resolve():
                raise ProductionGateError("Cannot bind a receipt owned by another video run; keep each run's receipts isolated")
            break


def skill_version() -> str:
    text = (Path(__file__).resolve().parents[1] / "SKILL.md").read_text(encoding="utf-8")
    match = re.search(r'^\s*version:\s*["\']([^"\']+)', text, re.MULTILINE)
    if not match:
        raise ProductionGateError("SKILL.md has no version")
    return match.group(1)


def media_duration(path: Path) -> float:
    _, ffprobe = workflow.media_tools(False)
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    duration = float(json.loads(result.stdout)["format"]["duration"])
    if duration <= 0:
        raise ProductionGateError(f"Invalid media duration: {path}")
    return duration


def init_run(source: Path, run: Path) -> dict:
    source = source.expanduser().resolve()
    if not source.is_file():
        raise ProductionGateError("Source video is missing")
    verify_assets()
    run = run.expanduser().resolve()
    run.mkdir(parents=True, exist_ok=True)
    state_path = run / STATE_FILE
    if state_path.exists():
        existing = load_json(state_path)
        if existing.get("schema_version") != SCHEMA:
            raise ProductionGateError("Production run schema mismatch; this independent timecode skill cannot reuse an older skill's run")
        source_hash = file_sha256(source)
        matches_effective = (Path(existing.get("source_video", "")).resolve() == source
                             and existing.get("source_sha256") == source_hash)
        matches_original = (bool(existing.get("original_source_video"))
                            and Path(existing["original_source_video"]).resolve() == source
                            and existing.get("original_source_sha256") == source_hash)
        if not (matches_effective or matches_original):
            raise ProductionGateError("Existing run belongs to a different source; source/run mismatch")
        return existing
    effective_source, normalized = source_product_detection.ensure_cfr30(source, run / "normalized-source-cfr30.mp4")
    manifest_path = Path(__file__).resolve().parents[1] / "assets" / "manifest.json"
    state = {
        "schema_version": SCHEMA,
        "skill_version": skill_version(),
        "source_video": str(effective_source),
        "source_sha256": file_sha256(effective_source),
        "source_fingerprint": fingerprint(effective_source),
        "asset_manifest_sha256": file_sha256(manifest_path),
        "asset_manifest_fingerprint": fingerprint(manifest_path),
        "stage_order": list(STAGES),
        "stage_dependencies": {key: list(value) for key, value in STAGE_DEPENDENCIES.items()},
        "receipts": {},
        "delivery": None,
    }
    if normalized:
        state["original_source_video"] = str(source)
        state["original_source_sha256"] = file_sha256(source)
        state["source_normalized_to_cfr30"] = True
    atomic_json(state_path, state)
    return state


def fingerprint(path: Path) -> dict:
    stat = Path(path).stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def load_state(run: Path, *, deep: bool = False) -> tuple[Path, dict]:
    state_path = run.expanduser().resolve() / STATE_FILE
    state = load_json(state_path)
    if state.get("schema_version") != SCHEMA:
        raise ProductionGateError("Production run schema mismatch")
    if state.get("stage_order") != list(STAGES) or state.get("stage_dependencies") != {
        name: list(dependencies) for name, dependencies in STAGE_DEPENDENCIES.items()
    }:
        raise ProductionGateError("Run workflow differs from the single fixed stage order; do not choose another path")
    receipts = state.get("receipts")
    if not isinstance(receipts, dict) or set(receipts) - set(STAGES):
        raise ProductionGateError("Run contains invalid or unknown stage receipts")
    registered = [name for name in STAGES if name in receipts]
    if registered != list(STAGES[:len(registered)]):
        raise ProductionGateError("Run receipts skip a required stage; repair this run without advancing it")
    if any(not isinstance(receipts[name], dict) for name in registered):
        raise ProductionGateError("Every registered stage must contain a receipt binding")
    source = resolve(state.get("source_video", ""), state_path.parent)
    manifest = ROOT / "assets" / "manifest.json"
    if deep:
        if file_sha256(source) != state.get("source_sha256"):
            raise ProductionGateError("Source video changed after production run initialization")
        verify_assets()
        if not manifest_matches(manifest, state.get("asset_manifest_sha256")):
            raise ProductionGateError("Fixed product assets changed after production run initialization")
    else:
        for path, key in ((source, "source_fingerprint"), (manifest, "asset_manifest_fingerprint")):
            if state.get(key) and fingerprint(path) != state[key]:
                raise ProductionGateError(f"{key} changed; run verify to check the content before resuming")
    return state_path, state


# Assets that never reach generation (scan templates). Adding one must not invalidate runs made before it existed:
# such a run's manifest hash is the manifest without these rows (v7.1.0 added the LYMPHORIA.CO watermark template).
SCAN_ONLY_ROLES = {"watermark_template"}


def manifest_matches(manifest: Path, stored) -> bool:
    if file_sha256(manifest) == stored:
        return True
    data = json.loads(Path(manifest).read_text(encoding="utf-8"))
    data["files"] = [row for row in data.get("files", []) if not set(row.get("roles", [])) <= SCAN_ONLY_ROLES]
    raw = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest() == stored


def validate_visual_detection(receipt: Path, data: dict, state: dict) -> dict:
    try:
        result = source_product_detection.validate_gate_receipt(receipt, data)
    except ValueError as exc:
        raise ProductionGateError(str(exc)) from exc
    if result.get("source_sha256") != state["source_sha256"]:
        raise ProductionGateError("Visual detection receipt is not bound to this source video")
    return result


def validate_edit_source_spans(replacements: list[dict], detected_segments: list[dict]) -> None:
    """Replacements may split a locked interval into children, but together they cover each one exactly."""
    spans = sorted((float(r["source_start"]), float(r["source_end"]), str(r.get("id"))) for r in replacements)
    for segment in detected_segments:
        start, end = float(segment["start"]), float(segment["end"])
        inside = [s for s in spans if s[0] >= start - .02 and s[1] <= end + .02]
        cursor = start
        for a, b, identifier in inside:
            if abs(a - cursor) > .02:
                raise ProductionGateError(f"{segment['id']}: replacements leave a gap or overlap at {cursor:.3f}s ({identifier})")
            cursor = b
        if not inside or abs(cursor - end) > .02:
            raise ProductionGateError(f"{segment['id']}: replacements do not cover the locked interval {start:.3f}-{end:.3f}")
    covered = sum(1 for s in spans if any(s[0] >= float(g["start"]) - .02 and s[1] <= float(g["end"]) + .02
                                          for g in detected_segments))
    if covered != len(spans):
        raise ProductionGateError("Edit plan replaces picture outside the locked detection intervals")


def validate_visual_review(path: Path, edit_plan: dict, edit_plan_path: Path) -> dict:
    """One agent review record per replacement (v7): which file was used, what was rejected, sheets looked at."""
    review = load_json(path)
    if review.get("schema_version") != VISUAL_REVIEW_SCHEMA:
        raise ProductionGateError(f"Visual review schema must be {VISUAL_REVIEW_SCHEMA}")
    items = {str(row.get("id")): row for row in review.get("items", [])}
    edits = {str(row.get("id")): row for row in edit_plan.get("replacements", [])}
    if set(items) != set(edits):
        raise ProductionGateError("Visual review must cover every replacement in the edit plan exactly once")
    for identifier, row in items.items():
        selected = resolve(edits[identifier].get("generated_file", ""), edit_plan_path.parent)
        if row.get("selected_sha256") != file_sha256(selected):
            raise ProductionGateError(f"{identifier}: review is not bound to the edit plan's generated file")
        sheets = row.get("sheets_viewed")
        if not isinstance(sheets, list) or not sheets:
            raise ProductionGateError(f"{identifier}: review must list the frame sheets the agent looked at")
        for sheet in sheets:
            resolve(sheet, path.parent)
        attempts = row.get("attempts")
        if not isinstance(attempts, list) or not 1 <= len(attempts) <= 4:
            raise ProductionGateError(f"{identifier}: attempts must list one to four paid generations")
        if any(not str(a.get("task_id", "")).strip() for a in attempts):
            raise ProductionGateError(f"{identifier}: every paid attempt needs its task_id")
        if any(a.get("verdict") == "rejected" and not str(a.get("reason", "")).strip() for a in attempts):
            raise ProductionGateError(f"{identifier}: a rejected attempt needs the goof that rejected it")
        if row.get("goofs") not in ([], None):
            raise ProductionGateError(f"{identifier}: the used file still has goofs; fix or regenerate that shot")
    return review


def validate_visual(receipt: Path, data: dict, state: dict, detection: dict) -> dict:
    if data.get("schema_version") != VISUAL_GATE_SCHEMA:
        raise ProductionGateError(f"Visual receipt schema must be {VISUAL_GATE_SCHEMA}")
    if data.get("source_sha256") != state["source_sha256"]:
        raise ProductionGateError("Visual receipt is not bound to this source video")
    if data.get("asset_manifest_sha256") != state["asset_manifest_sha256"]:
        raise ProductionGateError("Visual receipt is not bound to the installed product assets")
    master = receipt_path(data, "visual_master", receipt)
    plan_path = receipt_path(data, "edit_plan", receipt)
    report_path = receipt_path(data, "visual_master_report", receipt)
    plan, report = load_json(plan_path), load_json(report_path)
    if data.get("mode") == "passthrough":
        if detection.get("segments"):
            raise ProductionGateError("Visual passthrough is allowed only when detection found no product conflicts")
        if plan.get("replacements") != [] or file_sha256(master) != state["source_sha256"]:
            raise ProductionGateError("Passthrough must preserve the exact source and an empty replacement plan")
        if (report.get("schema_version") != "visual-master-report-v2" or report.get("replacement_count") != 0
                or report.get("output_sha256") != state["source_sha256"]
                or report.get("edit_plan_sha256") != file_sha256(plan_path)):
            raise ProductionGateError("Passthrough report does not bind the unchanged source and empty plan")
        return {"visual_master": master, "visual_master_report": report_path, "edit_plan": plan_path}
    source = resolve(plan.get("source_video", ""), plan_path.parent)
    if file_sha256(source) != state["source_sha256"]:
        raise ProductionGateError("Visual edit plan is not bound to the production source")
    validate_edit_source_spans(plan.get("replacements", []), detection.get("segments", []))
    review_path = receipt_path(data, "review", receipt)
    validate_visual_review(review_path, plan, plan_path)
    if report.get("schema_version") != "visual-master-report-v2":
        raise ProductionGateError("Visual master must be produced by workflow.py render")
    if (report.get("source_sha256") != state["source_sha256"] or report.get("edit_plan_sha256") != file_sha256(plan_path)
            or report.get("output_sha256") != file_sha256(master)):
        raise ProductionGateError("Visual master report is not bound to this source, edit plan and master")
    return {"visual_master": master, "visual_master_report": report_path, "edit_plan": plan_path, "review": review_path}


def validate_audio(receipt: Path, data: dict, state: dict) -> dict:
    """v7: the agent's lyric changes + the graft. No style review, preflight contract, final ASR or seam listen."""
    if data.get("schema_version") != AUDIO_GATE_SCHEMA:
        raise ProductionGateError(f"Audio receipt schema must be {AUDIO_GATE_SCHEMA}")
    source_asr = receipt_path(data, "source_asr", receipt)
    changes = receipt_path(data, "changes", receipt)
    lyrics_map = receipt_path(data, "lyrics_map", receipt)
    graft_report = receipt_path(data, "graft_report", receipt)
    final_audio = receipt_path(data, "final_audio", receipt)
    words = load_json(source_asr)
    if words.get("status") != "asr_complete_unreviewed" or not words.get("words"):
        raise ProductionGateError("Source ASR words are missing")
    mapping = load_json(lyrics_map)
    if (mapping.get("built_by") != "lyric_changes.py" or mapping.get("asr_sha256") != file_sha256(source_asr)
            or mapping.get("changes_sha256") != file_sha256(changes)):
        raise ProductionGateError("Lyrics map must be built by lyric_changes.py from this ASR and changes file")
    graft = load_json(graft_report)
    if graft.get("schema_version") != "suno-graft-report-v1" or graft.get("full_mix_splice") is not True:
        raise ProductionGateError("Graft report schema is invalid")
    if graft.get("source_media_sha256") != state["source_sha256"]:
        raise ProductionGateError("Graft report is not built from this run's source video")
    if graft.get("lyrics_map_sha256") != file_sha256(lyrics_map):
        raise ProductionGateError("Graft report is not bound to the lyrics map")
    if graft.get("output_sha256") != file_sha256(final_audio):
        raise ProductionGateError("Graft report is not bound to the final audio")
    expected = float(graft["source_duration"]) - float(graft.get("deleted_seconds", 0))
    if abs(media_duration(final_audio) - expected) > .15:
        raise ProductionGateError("Grafted audio no longer keeps the source timeline minus deletion cuts")
    changed = {row["id"] for row in mapping.get("lines", []) if row.get("changed") and not row.get("deleted")}
    covered = {unit for window in graft.get("windows", []) for unit in window.get("unit_ids", [])}
    if changed - covered:
        raise ProductionGateError("Changed lyric lines are missing from the graft: " + ", ".join(sorted(changed - covered)))
    unclear = [w["id"] for w in graft.get("windows", []) if w.get("brand_heard") is False and not w.get("selection_basis")]
    accepted = set(data.get("accepted_unclear_windows") or [])
    if set(unclear) - accepted:
        raise ProductionGateError("Brand not heard in " + ", ".join(sorted(set(unclear) - accepted))
                                  + "; listen and `suno_graft.py select`, retry that window, or list it in accepted_unclear_windows")
    return {"source_asr": source_asr, "lyrics_map": lyrics_map, "graft_report": graft_report, "final_audio": final_audio}


def validate_hard_recut(receipt: Path, data: dict, state: dict, visual: dict, audio: dict) -> dict:
    if data.get("schema_version") != GRAFT_RECUT_SCHEMA:
        raise ProductionGateError(f"Recut receipt schema must be {GRAFT_RECUT_SCHEMA}")
    output = receipt_path(data, "strict_recut", receipt)
    report_path = receipt_path(data, "strict_recut_report", receipt)
    report = load_json(report_path)
    if report.get("schema_version") != "graft-recut-report-v1":
        raise ProductionGateError("Graft recut report schema is invalid")
    expected = {"source_sha256": file_sha256(visual["visual_master"]), "audio_sha256": file_sha256(audio["final_audio"]),
                "graft_report_sha256": file_sha256(audio["graft_report"]), "output_sha256": file_sha256(output)}
    if any(report.get(key) != value for key, value in expected.items()):
        raise ProductionGateError("Graft recut report lineage check failed")
    if report.get("timeline_mode") != "source_timeline_with_deletion_cuts":
        raise ProductionGateError("Graft recut must keep the source timeline")
    if report.get("audio_muxed") is not True or report.get("audio_stream_count") != 1:
        raise ProductionGateError("Graft recut must contain exactly one new-audio stream")
    frame_count = report.get("frame_count")
    if type(frame_count) is not int or frame_count <= 0 or frame_count != report.get("frames"):
        raise ProductionGateError("Graft recut report lacks a verified final frame count")
    if report.get("subtitle_policy") != SUBTITLE_POLICY:
        raise ProductionGateError("Graft recut must come from render_graft_recut.py with --lyrics-map and --edit-plan "
                                  "(source caption timeline drawn on generated shots, conflict words rewritten)")
    if report.get("caption_render") is None or report.get("caption_fix") is None:
        raise ProductionGateError("Run render_graft_recut.py with --lyrics-map and --edit-plan so generated shots get the source captions and conflicting words are rewritten")
    if (run_dir := receipt.parent.parent) and (run_dir / "watermark" / "scan.json").is_file() and not report.get("watermark"):
        raise ProductionGateError("A watermark scan exists; run render_graft_recut.py with --watermark-scan")
    if report.get("watermark") and (report["watermark"].get("verification") or {}).get("ok") is False:
        raise ProductionGateError("NUTRISECRET stamp verification failed")
    return {"strict_recut": output, "strict_recut_report": report_path}


def validate_final_audit(receipt: Path, data: dict, state: dict, recut: dict, audio: dict) -> dict:
    """v7: the agent looks at every edit seam of the final film once and records what it saw."""
    if data.get("schema_version") != FINAL_AUDIT_SCHEMA:
        raise ProductionGateError(f"Final check schema must be {FINAL_AUDIT_SCHEMA}")
    if str(data.get("status", "")).upper() != "PASS":
        raise ProductionGateError("Final check must pass")
    if data.get("final_video_sha256") != file_sha256(recut["strict_recut"]):
        raise ProductionGateError("Final check is not bound to the final rendered video")
    seams = data.get("seams_checked")
    if not isinstance(seams, list) or not seams:
        raise ProductionGateError("Final check must list the seam times the agent looked at")
    if not isinstance(data.get("findings"), list) or data["findings"]:
        raise ProductionGateError("Final check has unresolved findings; fix the step that caused them")
    return {"final_audit": receipt}


def validators_for(state: dict, context: dict) -> dict:
    return {
        "visual_detection": lambda p, d: validate_visual_detection(p, d, state),
        "visual": lambda p, d: validate_visual(p, d, state, context["visual_detection"]),
        "audio": lambda p, d: validate_audio(p, d, state),
        "hard_recut": lambda p, d: validate_hard_recut(p, d, state, context["visual"], context["audio"]),
        "final_audit": lambda p, d: validate_final_audit(p, d, state, context["hard_recut"], context["audio"]),
    }


def validate_bound_stages(state_path: Path, state: dict) -> tuple[dict, list[str]]:
    """Full verification for explicit verify and final delivery, not polling."""
    context: dict[str, dict] = {}
    passed: list[str] = []
    validators = validators_for(state, context)
    for stage in STAGES:
        binding = state.get("receipts", {}).get(stage)
        if not binding:
            continue
        missing = [dependency for dependency in STAGE_DEPENDENCIES[stage] if dependency not in context]
        if missing:
            raise ProductionGateError(f"{stage} is bound before required dependencies: {missing}")
        path = resolve(binding.get("path", ""), state_path.parent)
        validate_receipt_owner(path, state_path.parent)
        if file_sha256(path) != binding.get("sha256"):
            raise ProductionGateError(f"{stage} receipt changed after it was bound")
        context[stage] = validators[stage](path, load_json(path))
        passed.append(stage)
    return context, passed


def encode_context(value):
    if isinstance(value, Path):
        return {"$path": str(value)}
    if isinstance(value, dict):
        return {key: encode_context(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_context(item) for item in value]
    return value


def decode_context(value):
    if isinstance(value, dict):
        if set(value) == {"$path"}:
            return Path(value["$path"])
        return {key: decode_context(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode_context(item) for item in value]
    return value


def artifact_snapshot(receipt: Path, data: dict, context: dict) -> dict:
    """Track validated top-level artifacts without traversing thousands of frames."""
    paths = {receipt.resolve()}
    for value in data.values():
        if isinstance(value, str) and value and len(value) < 4096:
            try:
                path = Path(value).expanduser()
                path = path.resolve() if path.is_absolute() else (receipt.parent / path).resolve()
                if path.is_file():
                    paths.add(path)
            except (OSError, ValueError):
                pass
    def visit(value):
        if isinstance(value, Path):
            paths.add(value.resolve())
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
    visit(context)
    return {str(path): fingerprint(path) for path in sorted(paths)}


def cached_stages(state: dict) -> tuple[dict, list[str], dict | None]:
    context, passed = {}, []
    for stage in STAGES:
        binding = state.get("receipts", {}).get(stage)
        if not binding:
            break
        reason = None
        if "context" not in binding or not binding.get("artifacts"):
            reason = "Stored stage predates resumable validation; run verify once to cache it"
        else:
            expected = {name: state["receipts"][name]["sha256"] for name in STAGE_DEPENDENCIES[stage]}
            if binding.get("dependencies") != expected:
                reason = "Upstream receipt changed"
            else:
                for value, prior in binding["artifacts"].items():
                    path = Path(value)
                    if not path.is_file() or fingerprint(path) != prior:
                        reason = f"Artifact changed or missing: {value}"
                        break
        if reason:
            return context, passed, {"stage": stage, "reason": reason}
        context[stage] = decode_context(binding["context"])
        passed.append(stage)
    return context, passed, None


def unused_render_paths(stage: str, run: Path) -> dict:
    (media_key, media_name), (report_key, report_name) = RENDER_OUTPUTS[stage]
    media, report = run / media_name, run / report_name
    if not media.exists() and not report.exists():
        return {media_key: str(media), report_key: str(report)}
    revision = 1
    while True:
        revised_media = media.with_name(f"{media.stem}.r{revision}{media.suffix}")
        revised_report = (revised_media.with_suffix(".report.json") if stage == "visual" else
                          report.with_name(f"{report.stem}.r{revision}{report.suffix}"))
        if not revised_media.exists() and not revised_report.exists():
            return {media_key: str(revised_media), report_key: str(revised_report)}
        revision += 1


def invalidate_from(state: dict, stage: str, run: Path, *, keep_receipt: Path | None = None) -> list[str]:
    removed = []
    run = run.resolve()
    keep_receipt = keep_receipt.resolve() if keep_receipt else None
    archive = run / "history" / str(time.time_ns())
    for name in STAGES[STAGES.index(stage):]:
        if name in RENDER_OUTPUTS:
            state.setdefault("render_outputs", {})[name] = unused_render_paths(name, run)
        prior = state["receipts"].pop(name, None)
        if prior is not None:
            saved = {"stage": name, "binding": prior, "at": time.time()}
            gate = Path(prior["path"]).resolve()
            # Archive only registered gate receipts inside this run. Candidate
            # media, paid ledgers, external files and a newly supplied gate stay
            # untouched. In-place replacement may already have new gate bytes.
            if gate != keep_receipt and gate.is_file() and gate.is_relative_to(run):
                target = archive / gate.relative_to(run)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(gate), str(target))
                saved["archived_receipt"] = str(target)
            state.setdefault("superseded_receipts", []).append(saved)
            removed.append(name)
    if state.get("delivery"):
        state.setdefault("previous_deliveries", []).append(state["delivery"])
    state["delivery"] = None
    return removed


def bind_stage(run: Path, stage: str, receipt: Path, *, replace: bool = False) -> dict:
    if stage not in STAGES:
        raise ProductionGateError(f"Unknown stage: {stage}")
    run = run.expanduser().resolve()
    with exclusive_file_lock(run / ".production.lock"):
        state_path, state = load_state(run)
        context, passed, stale = cached_stages(state)
        position = STAGES.index(stage)
        if passed[:position] != list(STAGES[:position]):
            raise ProductionGateError(f"Stage {stage!r} is not ready; next stage is {STAGES[len(passed)]}")
        receipt = receipt.expanduser().resolve()
        validate_receipt_owner(receipt, run)
        data = load_json(receipt)
        old = state["receipts"].get(stage)
        if old and not replace:
            if stage in passed and old["path"] == str(receipt) and old["sha256"] == file_sha256(receipt):
                return state
            raise ProductionGateError(f"Stage {stage!r} is already bound or changed; use resume --stage {stage} --receipt PATH")
        result = validators_for(state, context)[stage](receipt, data)
        if old:
            invalidate_from(state, stage, run, keep_receipt=receipt)
        state["receipts"][stage] = {
            "path": str(receipt), "sha256": file_sha256(receipt),
            "context": encode_context(result), "artifacts": artifact_snapshot(receipt, data, result),
            "dependencies": {name: state["receipts"][name]["sha256"] for name in STAGE_DEPENDENCIES[stage]},
        }
        state.get("render_outputs", {}).pop(stage, None)
        atomic_json(state_path, state)
        return state


def verify_run(run: Path) -> dict:
    """Verify existing work once and cache it; never submit or regenerate media."""
    run = run.expanduser().resolve()
    with exclusive_file_lock(run / ".production.lock"):
        state_path, state = load_state(run, deep=True)
        try:
            context, passed = validate_bound_stages(state_path, state)
            reset = None
        except ProductionGateError as exc:
            # A skill upgrade can change one stage's receipt contract (v7: visual-gate-v2). Keep every stage that
            # still validates, reset the first one that does not (its media and paid ledgers stay), and say so.
            context, passed, reset = {}, [], None
            validators = validators_for(state, context)
            for stage in STAGES:
                binding = state.get("receipts", {}).get(stage)
                if not binding:
                    break
                try:
                    path = resolve(binding.get("path", ""), state_path.parent)
                    if file_sha256(path) != binding.get("sha256"):
                        raise ProductionGateError(f"{stage} receipt changed after it was bound")
                    context[stage] = validators[stage](path, load_json(path))
                    passed.append(stage)
                except ProductionGateError as stage_error:
                    if "changed after it was bound" in str(stage_error):
                        raise                       # edited receipts are reported, never silently reset
                    reset = {"stage": stage, "reason": str(stage_error)}
                    invalidate_from(state, stage, run)
                    break
            if reset is None:
                raise exc
        for stage in passed:
            binding = state["receipts"][stage]
            receipt = Path(binding["path"])
            binding.update(context=encode_context(context[stage]),
                           artifacts=artifact_snapshot(receipt, load_json(receipt), context[stage]),
                           dependencies={name: state["receipts"][name]["sha256"] for name in STAGE_DEPENDENCIES[stage]})
        state["source_fingerprint"] = fingerprint(Path(state["source_video"]))
        state["asset_manifest_fingerprint"] = fingerprint(ROOT / "assets" / "manifest.json")
        atomic_json(state_path, state)
    result = status(run)
    return {**result, "reset_stage": reset} if reset else result


def resume_run(run: Path, stage: str | None = None, receipt: Path | None = None) -> dict:
    if receipt is not None:
        if stage is None:
            raise ProductionGateError("--receipt requires --stage")
        bind_stage(run, stage, receipt, replace=True)
    elif stage is not None:
        run = run.expanduser().resolve()
        with exclusive_file_lock(run / ".production.lock"):
            state_path, state = load_state(run)
            invalidate_from(state, stage, run)
            atomic_json(state_path, state)
    return next_action(run)


def prepare_passthrough(run: Path) -> dict:
    """Reuse the exact source when the completed detection has no conflicts."""
    run = run.expanduser().resolve()
    _, state = load_state(run)
    context, passed, stale = cached_stages(state)
    if stale or "visual_detection" not in passed or context["visual_detection"].get("segments"):
        raise ProductionGateError("Passthrough requires an unchanged completed detection with zero conflicts")
    folder = run / "visual"
    plan, report, receipt = folder / "edit-plan.json", folder / "visual-master.report.json", folder / "visual-gate.json"
    atomic_json(plan, {"source_video": state["source_video"], "replacements": []})
    atomic_json(report, {"schema_version": "visual-master-report-v2", "mode": "passthrough",
                        "source_sha256": state["source_sha256"], "output_sha256": state["source_sha256"],
                        "edit_plan_sha256": file_sha256(plan), "replacement_count": 0, "replacements": []})
    atomic_json(receipt, {"schema_version": VISUAL_GATE_SCHEMA, "mode": "passthrough",
                         "source_sha256": state["source_sha256"], "asset_manifest_sha256": state["asset_manifest_sha256"],
                         "visual_master": state["source_video"], "edit_plan": str(plan), "visual_master_report": str(report)})
    bind_stage(run, "visual", receipt, replace="visual" in state["receipts"])
    return next_action(run)


def status(run: Path) -> dict:
    _, state = load_state(run)
    _, passed, stale = cached_stages(state)
    ready = [STAGES[len(passed)]] if len(passed) < len(STAGES) else []
    return {
        "status": "needs_resume" if stale else "delivered" if state.get("delivery") and not ready else "ready_to_deliver" if not ready else "running",
        "passed_stages": passed,
        "ready_stages": ready,
        "next_required_stage": None if not ready else ready[0],
        "stale": stale,
        "delivery": state.get("delivery"),
    }


def receipt_template(stage: str, run: Path, state: dict, context: dict) -> dict | None:
    path = lambda value: str(run / value)
    templates = {
        "visual": {"schema_version": VISUAL_GATE_SCHEMA, "source_sha256": state["source_sha256"],
            "asset_manifest_sha256": state["asset_manifest_sha256"],
            "edit_plan": path("edit-plan.json"), "review": path("visual-review.json"),
            "visual_master": path("visual-master.mp4"), "visual_master_report": path("visual-master.report.json")},
        "audio": {"schema_version": AUDIO_GATE_SCHEMA, "source_asr": path("audio/source.words.json"),
            "changes": path("audio/changes.json"), "lyrics_map": path("audio/lyrics-map.json"),
            "graft_report": path("audio/graft/graft-report.json"), "final_audio": path("audio/final-song.wav"),
            "accepted_unclear_windows": []},
        "hard_recut": {"schema_version": GRAFT_RECUT_SCHEMA, "strict_recut": path("recut/strict-recut.mp4"),
            "strict_recut_report": path("recut/strict-recut-report.json")},
        "final_audit": {"schema_version": FINAL_AUDIT_SCHEMA, "reviewer": "agent", "status": None,
            "final_video_sha256": None, "seams_checked": None, "findings": None, "known_defects": []},
    }
    value = templates.get(stage)
    # Reserve revision paths once at resume, so repeated next calls reuse them
    # even after rendering finishes but before the new gate is written.
    if stage in RENDER_OUTPUTS:
        value.update(state.get("render_outputs", {}).get(stage, {}))
    if stage == "final_audit" and "hard_recut" in context:
        # Hash only these final artifacts when the final review is actually next;
        # status polling does not call this helper or read media content.
        value["final_video_sha256"] = file_sha256(context["hard_recut"]["strict_recut"])
    return value


def next_action(run: Path) -> dict:
    """One deterministic hand-off to the agent; semantic steps are never fake shell jobs."""
    run = run.expanduser().resolve()
    _, state = load_state(run)
    result = status(run)
    command = lambda script, *args: [sys.executable, str(ROOT / "scripts" / "launch.py"), script, *map(str, args)]
    if result["stale"]:
        stage = result["stale"]["stage"]
        if "predates resumable" in result["stale"]["reason"]:
            return {**result, "action": "verify_existing_stage_cache", "inputs": [], "outputs": [],
                    "command": command("production_orchestrator.py", "verify", "--run", run),
                    "instruction": "Verify the existing artifacts once to cache this older run; no paid work is repeated."}
        return {**result, "action": "resume_changed_stage", "inputs": [], "outputs": [],
                "command": command("production_orchestrator.py", "resume", "--run", run, "--stage", stage),
                "instruction": result["stale"]["reason"] + ". Existing generated files and paid task ledgers are preserved."}
    if result["status"] == "delivered":
        return {**result, "action": "complete", "inputs": [], "outputs": [state["delivery"]["output"]], "command": None,
                "instruction": "Return the existing final video to the user."}
    if result["status"] == "ready_to_deliver":
        # Publish the validated audiovisual recut itself, including any resumed
        # revision, so delivery never collides with an older final.mp4 copy.
        output = decode_context(state["receipts"]["hard_recut"]["context"])["strict_recut"]
        return {**result, "action": "deliver", "inputs": [state["receipts"]["hard_recut"]["path"]], "outputs": [str(output)],
                "command": command("production_orchestrator.py", "deliver", "--run", run, "--output", output),
                "instruction": "Verify the bound final film and publish it."}
    stage = result["next_required_stage"]
    context, _, _ = cached_stages(state)
    if stage == "visual" and not context["visual_detection"].get("segments"):
        return {**result, "stage": stage, "action": "reuse_source_visuals", "inputs": [state["source_video"]],
                "outputs": [str(run / "visual" / "visual-gate.json")],
                "command": command("production_orchestrator.py", "prepare-passthrough", "--run", run),
                "instruction": "No product conflicts were detected. Reuse the source visuals and continue with the lyric graft and recut; no Mini job is needed."}
    import agent_native
    native_mode = agent_native.is_native()
    specs = {
        "visual_detection": ("visual-detection/visual-detection-gate.json", "source-product-detection.md",
            ("Burn physical timecodes into a detection-only copy; inspect the 1fps sweep sheets & timecoded video directly as Antigravity (zero external Gemini), import candidates via gemini_detect.py --import-candidates, then locally verify candidate boundaries at 0.1-second and frame-level precision. Lock original-source intervals."
             if native_mode else
             "Burn physical timecodes into a detection-only copy; use the fixed official Gemini detector, then locally verify candidate boundaries at 0.1-second and frame-level precision. Lock original-source intervals.")),
        "visual": ("visual/visual-gate.json", "visual-replacement.md",
            ("Clean each locked segment into a reference clip, inspect each clip directly via read_file to record segment facts (analyze_video_gemini.py --import-facts, zero external Gemini), write the five-section prompt from prompt_skeleton.py, generate via 100x with 100x-minimax-h3 standard 768P (never external APIMART; one paid try per segment; a goof is fixed by regenerating only that shot, at most 3 times per place), look at each candidate's video & frame sheet, write visual-review.json, render the visual master."
             if native_mode else
             "Clean each locked segment into a reference clip, get Gemini facts, write the five-section prompt from prompt_skeleton.py, generate via 100x with 100x-minimax-h3 standard 768P (never external APIMART; one paid try per segment; a goof is fixed by regenerating only that shot, at most 3 times per place), look at each candidate's frame sheet, write visual-review.json, render the visual master.")),
        "audio": ("audio/audio-gate.json", "audio-workflow.md",
            "Do not re-sing the song. lyric_changes.py transcribe/show; the agent writes changes.json (brand, product form, way of taking it, conflicting ingredients, giveaway promotions); lyric_changes.py build; suno_graft.py plan/run/assemble re-sings only those lines on the original song."),
        "hard_recut": ("recut/hard-recut-gate.json", "hard-recut.md",
            "render_graft_recut.py keeps the visual master on the source timeline, removes the frame-snapped deletion cuts, muxes the grafted audio, draws the source caption timeline on generated shots and rewrites conflicting caption words (--lyrics-map + --edit-plan) and stamps NUTRISECRET over the floating watermark (--watermark-scan)."),
        "final_audit": ("final-audit.json", "production-workflow.md",
            "Look once at every edit seam of the final film (replacement in/out points, deletion cuts) and the re-sung lines; record seams_checked and findings. Do not rescan the whole film."),
    }
    relative, reference, instruction = specs[stage]
    receipt = run / relative
    inputs = [state["source_video"], *[state["receipts"][name]["path"] for name in STAGE_DEPENDENCIES[stage]]]
    outputs = [str(receipt)]
    action, argv = "produce_stage", None
    if receipt.is_file():
        action = "bind_stage"
        argv = command("production_orchestrator.py", "bind", "--run", run, "--stage", stage, "--receipt", receipt)
        instruction = "Validate and register the existing stage artifact; reuse completed work. " + instruction
    elif stage == "visual_detection":
        folder = run / "visual-detection"
        source_map = folder / "source-map.json"
        candidates = folder / "gemini" / "candidates.json"
        review_folder = folder / "boundary-review"
        review_manifest = review_folder / "review-manifest.json"
        verified_review = review_folder / "verified-review.json"
        completed_detection = False
        if source_map.is_file() and candidates.is_file():
            try:
                gemini_detect.validate_cached_detection(folder / "gemini", source_map)
                completed_detection = True
            except (gemini_detect.DetectionError, OSError, ValueError, TypeError):
                # The one detector entry restores valid raw responses locally;
                # unknown submissions remain blocked, never automatically paid again.
                pass
        if not source_map.is_file():
            action = "prepare_timecoded_source"
            outputs = [str(source_map)]
            argv = command("source_product_detection.py", "prepare", state["source_video"], "--run", folder)
        elif not completed_detection:
            mapping = load_json(source_map)
            if mapping.get("source_sha256") != state["source_sha256"] or mapping.get("mapping_validated") is not True:
                raise ProductionGateError("Detection source-map does not belong to this source or its timecode mapping is unverified")
            timecoded = resolve(mapping.get("timecoded_video", ""), source_map.parent)
            action = "detect_products"
            outputs = [str(candidates)]
            inputs.extend((str(source_map), str(timecoded)))
            argv = (command("gemini_detect.py", timecoded, "--source-map", source_map,
                            "--output-dir", folder / "gemini")
                    if native_mode else
                    command("gemini_detect.py", timecoded, "--source-map", source_map,
                            "--output-dir", folder / "gemini", "--allow-upload"))
            instruction += (" Run gemini_detect.py to build/list 1fps timecoded sweep sheets, inspect them (and timecoded.mp4) directly with read_file, then run gemini_detect.py --import-candidates FILE.json to bind the candidate record locally with zero external Gemini calls."
                            if native_mode else
                            " Reuse or restore this exact official request's saved records. A candidates file alone is not completion; unresolved paid submissions must not be resubmitted.")
        elif not review_manifest.is_file():
            action = "prepare_boundary_review"
            outputs = [str(review_manifest), str(review_folder / "review-template.json")]
            inputs.extend((str(source_map), str(candidates)))
            argv = command("source_product_detection.py", "review", "--source-map", source_map,
                           "--candidates", candidates, "--output-dir", review_folder,
                           "--pad-seconds", "5", "--step-seconds", ".1")
        elif not verified_review.is_file():
            action = "review_boundaries"
            outputs = [str(verified_review)]
            inputs.extend((str(source_map), str(candidates), str(review_manifest), str(review_folder / "review-template.json")))
            instruction += " Inspect the candidate sheets, expand any boundary that remains visible, and verify exact first/last frames. Save actual findings as boundary-review/verified-review.json; an unfilled review template is not completion."
        else:
            action = "finalize_detection"
            inputs.extend((str(source_map), str(candidates), str(verified_review)))
            argv = command("source_product_detection.py", "finalize", "--source-map", source_map,
                           "--candidates", candidates, "--review", verified_review, "--output-dir", folder)
    schemas = {"visual_detection": source_product_detection.GATE_SCHEMA, "visual": VISUAL_GATE_SCHEMA,
               "audio": AUDIO_GATE_SCHEMA, "hard_recut": GRAFT_RECUT_SCHEMA, "final_audit": FINAL_AUDIT_SCHEMA}
    if action == "produce_stage" and stage in {"visual", "hard_recut"}:
        instruction += " Use the receipt template's render output/report paths; existing local renders receive an unused revision suffix. Keep all paid candidate files and ledgers."
    after_completion = (command("production_orchestrator.py", "next", "--run", run)
                        if stage == "visual_detection" or action == "bind_stage" else
                        command("production_orchestrator.py", "bind", "--run", run, "--stage", stage, "--receipt", receipt))
    return {**result, "stage": stage, "action": action, "inputs": inputs, "outputs": outputs,
            "receipt_schema": schemas[stage],
            "receipt_template": receipt_template(stage, run, state, context),
            "command": argv, "instruction": instruction, "reference": str(ROOT / "references" / reference),
            "after_completion": after_completion}


def deliver(run: Path, output: Path) -> dict:
    state_path, state = load_state(run, deep=True)
    context, passed = validate_bound_stages(state_path, state)
    if set(passed) != set(STAGES):
        ready = [stage for stage in STAGES if stage not in state.get("receipts", {})
                 and all(dependency in passed for dependency in STAGE_DEPENDENCIES[stage])]
        raise ProductionGateError(f"Final delivery is blocked; ready stages are {ready}")
    source = context["hard_recut"]["strict_recut"]
    output = output.expanduser().resolve()
    if state.get("delivery") and Path(state["delivery"]["output"]).resolve() == output and output.is_file():
        if file_sha256(output) == state["delivery"]["sha256"]:
            return load_json(Path(state["delivery"]["receipt"]))
    if output.exists() and output != Path(source).resolve():
        raise ProductionGateError(f"Refusing to overwrite delivery: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output != Path(source).resolve():
        shutil.copy2(source, output)
    delivery = {
        "schema_version": "replace-product-timecode-delivery-v2", "skill_version": skill_version(),
        "source_video_sha256": state["source_sha256"], "final_video": str(output),
        "final_video_sha256": file_sha256(output), "stage_receipts": state["receipts"],
        "source_timecoded_detection_verified": True, "audio_mux_verified": True,
        "final_audio_sha256": file_sha256(context["audio"]["final_audio"]),
        "subtitle_policy": SUBTITLE_POLICY, "final_check_verified": True,
        "known_defects": load_json(Path(state["receipts"]["final_audit"]["path"])).get("known_defects", []),
    }
    receipt_path = output.with_suffix(output.suffix + ".delivery.json")
    atomic_json(receipt_path, delivery)
    state["delivery"] = {"output": str(output), "sha256": delivery["final_video_sha256"],
                         "receipt": str(receipt_path)}
    atomic_json(state_path, state)
    return delivery


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init"); init.add_argument("source", type=Path); init.add_argument("--run", type=Path, required=True)
    bind = sub.add_parser("bind"); bind.add_argument("--run", type=Path, required=True)
    bind.add_argument("--stage", choices=STAGES, required=True); bind.add_argument("--receipt", type=Path, required=True)
    for name in ("status", "next", "verify", "prepare-passthrough"):
        show = sub.add_parser(name); show.add_argument("--run", type=Path, required=True)
    resume = sub.add_parser("resume"); resume.add_argument("--run", type=Path, required=True)
    resume.add_argument("--stage", choices=STAGES); resume.add_argument("--receipt", type=Path)
    finish = sub.add_parser("deliver"); finish.add_argument("--run", type=Path, required=True)
    finish.add_argument("--output", type=Path, required=True)
    return root


def main() -> int:
    args = parser().parse_args()
    if args.command == "init":
        result = init_run(args.source, args.run)
    elif args.command == "bind":
        bind_stage(args.run, args.stage, args.receipt)
        result = status(args.run)
    elif args.command == "status":
        result = status(args.run)
    elif args.command == "next":
        result = next_action(args.run)
    elif args.command == "verify":
        result = verify_run(args.run)
    elif args.command == "resume":
        result = resume_run(args.run, args.stage, args.receipt)
    elif args.command == "prepare-passthrough":
        result = prepare_passthrough(args.run)
    else:
        result = deliver(args.run, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ProductionGateError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc))
