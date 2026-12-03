#!/usr/bin/env python3
"""List the next fixed workflow step for independent video runs in a batch."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import production_orchestrator as production
from runtime_state import atomic_json

SCHEMA = "video-production-batch-v2"


def resolve(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def load_manifest(path: Path) -> list[dict]:
    data = production.load_json(path)
    if data.get("schema_version") != SCHEMA:
        raise ValueError(f"Batch schema must be {SCHEMA}")
    items = data.get("items")
    if not isinstance(items, list) or not 1 <= len(items) <= 100:
        raise ValueError("A batch manifest must contain 1..100 videos")
    if any(not isinstance(item, dict) for item in items):
        raise ValueError("Every batch item must be an object")
    ids = [item.get("id") for item in items]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Every item needs a unique id")
    for item in items:
        if any(not isinstance(item.get(key), str) or not item[key] for key in ("source", "run")):
            raise ValueError(f"{item['id']}: source and run are required")
        if "plan" in item or "command" in item:
            raise ValueError("Batch items use the fixed workflow; arbitrary command plans are removed")
    try:
        runs = [resolve(item["run"], path.parent) for item in items]
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError("Batch run paths cannot be resolved") from exc
    for index, run in enumerate(runs):
        for other in runs[index + 1:]:
            if run == other or run.is_relative_to(other) or other.is_relative_to(run):
                raise ValueError("Video run directories must be distinct and non-nested")
    return items


def inspect_batch(manifest: Path, command: str = "next", batch_run: Path | None = None) -> dict:
    if command not in {"init", "next", "status"}:
        raise ValueError("Batch command must be init, next or status")
    manifest = manifest.expanduser().resolve()
    results = []
    for item in load_manifest(manifest):
        run = resolve(item["run"], manifest.parent)
        try:
            source = resolve(item["source"], manifest.parent)
            state_file = run / production.STATE_FILE
            if command == "init" and not state_file.is_file():
                # Reject unreadable/zero-duration sources before creating a run
                # that would otherwise keep retrying expensive frame extraction.
                production.media_duration(source)
                production.init_run(source, run)
            state = production.load_json(state_file)
            state_source = Path(state.get("source_video", "")).resolve()
            orig_source = Path(state["original_source_video"]).resolve() if state.get("original_source_video") else None
            if source not in (state_source, orig_source):
                raise ValueError("Batch source/run mismatch; refusing to resume a different video")
            value = production.status(run) if command == "status" else production.next_action(run)
            results.append({"id": item["id"], "run": str(run), **value})
        except Exception as exc:
            # A damaged state can raise TypeError/KeyError as well as JSON or
            # filesystem errors. Keep it confined to its own video; interrupts
            # and other BaseException signals still stop the caller normally.
            results.append({"id": item["id"], "run": str(run), "status": "needs_attention",
                            "error_type": type(exc).__name__, "error": str(exc)})
    groups = {"ready": [], "attention": [], "delivered": []}
    for item in results:
        group = ("attention" if item["status"] == "needs_attention" else
                 "delivered" if item["status"] == "delivered" else "ready")
        groups[group].append(item["id"])
    if groups["attention"]:
        status = "partial_attention" if groups["ready"] or groups["delivered"] else "needs_attention"
    else:
        status = "ready" if groups["ready"] else "delivered"
    report = {"schema_version": SCHEMA, "manifest": str(manifest), "items": results,
              "status": status, "groups": groups,
              "counts": {name: len(ids) for name, ids in groups.items()},
              "continue_ids": groups["ready"],
              "instruction": "Continue every ready item independently at its own fixed next step; do not wait for attention items or for other videos to reach the same stage. Delivered items are finished. Repair or retry only each affected video."}
    if batch_run:
        try:
            atomic_json(batch_run.expanduser().resolve() / "batch-status.json", report)
        except OSError as exc:
            # Optional snapshot persistence must not hide already usable actions.
            report["report_write_error"] = str(exc)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("init", "next", "status"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--batch-run", type=Path)
    args = parser.parse_args()
    try:
        result = inspect_batch(args.manifest, args.command, args.batch_run)
    except (ValueError, OSError) as exc:
        # Invalid batch structure is rejected before any per-video work begins.
        print(json.dumps({"schema_version": SCHEMA, "status": "invalid_batch",
                          "error_type": type(exc).__name__, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    # Partial failures are data, not a process-wide stop signal for healthy runs.
    return 2 if result["status"] == "needs_attention" else 0


if __name__ == "__main__":
    raise SystemExit(main())
