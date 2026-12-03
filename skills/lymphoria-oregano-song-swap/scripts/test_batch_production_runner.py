#!/usr/bin/env python3
"""Offline tests for independent fixed-workflow runs; no API calls."""

import json
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import batch_production_runner as batch


class BatchProductionRunnerTests(unittest.TestCase):
    def manifest(self, root: Path, count: int) -> Path:
        path = root / "batch.json"
        path.write_text(json.dumps({"schema_version": batch.SCHEMA, "items": [
            {"id": f"V{index}", "source": f"source-{index}.mp4",
             "run": f"run-{index}"}
            for index in range(count)
        ]}))
        return path

    def test_manifest_allows_batch_items_within_bounds(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertEqual(len(batch.load_manifest(self.manifest(root, 10))), 10)
            with self.assertRaisesRegex(ValueError, "1..100"):
                batch.load_manifest(self.manifest(root, 0))
            with self.assertRaisesRegex(ValueError, "1..100"):
                batch.load_manifest(self.manifest(root, 101))

    def test_batch_initializes_runs_and_returns_fixed_next_actions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = self.manifest(root, 2)

            for index in range(2):
                (root / f"source-{index}.mp4").write_bytes(b"source")
            with patch.object(batch.production, "media_duration", return_value=1.0):
                report = batch.inspect_batch(manifest, "init", root / "batch-run")
            self.assertEqual(report["status"], "ready")
            self.assertEqual([item["action"] for item in report["items"]], ["prepare_timecoded_source", "prepare_timecoded_source"])
            with patch.object(batch.production, "init_run", side_effect=AssertionError("duplicate init")):
                batch.inspect_batch(manifest, "next")

    def test_resume_rejects_source_run_mismatch_and_arbitrary_plan(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = self.manifest(root, 1)
            (root / "source-0.mp4").write_bytes(b"source")
            with patch.object(batch.production, "media_duration", return_value=1.0):
                batch.inspect_batch(manifest, "init")
            data = json.loads(manifest.read_text())
            data["items"][0]["source"] = "different.mp4"
            manifest.write_text(json.dumps(data))
            result = batch.inspect_batch(manifest)
            self.assertIn("source/run mismatch", result["items"][0]["error"])
            data["items"][0]["plan"] = "arbitrary.json"
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "arbitrary"):
                batch.load_manifest(manifest)

    def initialize(self, root: Path, count: int) -> Path:
        manifest = self.manifest(root, count)
        for index in range(count):
            (root / f"source-{index}.mp4").write_bytes(b"source")
        with patch.object(batch.production, "media_duration", return_value=1.0):
            batch.inspect_batch(manifest, "init")
        return manifest

    def run_cli(self, manifest: Path, command="next") -> tuple[int, dict]:
        stream = io.StringIO()
        with patch.object(sys, "argv", ["batch_production_runner.py", command, str(manifest)]), \
                contextlib.redirect_stdout(stream):
            code = batch.main()
        return code, json.loads(stream.getvalue())

    def test_mixed_stages_and_corrupt_item_continue_healthy_videos_without_barrier(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            manifest = self.initialize(root, 4)
            (root / "run-1" / batch.production.STATE_FILE).write_text("{broken json")
            inspected = []
            def next_item(run):
                inspected.append(run.name)
                if run.name == "run-3":
                    return {"status": "delivered", "action": "complete", "outputs": ["final.mp4"]}
                stage = "visual" if run.name == "run-0" else "captions"
                return {"status": "running", "next_required_stage": stage,
                        "action": "produce_stage", "stage": stage, "command": None}
            with patch.object(batch.production, "next_action", side_effect=next_item):
                code, report = self.run_cli(manifest)
            self.assertEqual(code, 0)
            self.assertEqual(report["status"], "partial_attention")
            self.assertEqual(report["groups"], {"ready": ["V0", "V2"], "attention": ["V1"], "delivered": ["V3"]})
            self.assertEqual(report["counts"], {"ready": 2, "attention": 1, "delivered": 1})
            self.assertEqual(report["continue_ids"], ["V0", "V2"])
            self.assertEqual([report["items"][index]["stage"] for index in (0, 2)], ["visual", "captions"])
            self.assertEqual(inspected, ["run-0", "run-2", "run-3"])
            self.assertIn("do not wait", report["instruction"])

    def test_corrupt_state_type_is_isolated_before_later_valid_item(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = self.initialize(root, 2)
            state_file = root / "run-0" / batch.production.STATE_FILE
            state = json.loads(state_file.read_text())
            state["source_video"] = ["invalid path type"]
            state_file.write_text(json.dumps(state))
            report = batch.inspect_batch(manifest)
            self.assertEqual(report["items"][0]["error_type"], "TypeError")
            self.assertEqual(report["items"][1]["action"], "prepare_timecoded_source")
            self.assertEqual(report["continue_ids"], ["V1"])

    def test_duplicate_and_nested_run_paths_fail_before_initializing_any_video(self):
        for left, right in (("same", "same"), ("parent", "parent/child"),
                            ("parent/child", "parent"), ("same", "same/../same")):
            with self.subTest(paths=(left, right)), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                manifest = self.manifest(root, 2)
                data = json.loads(manifest.read_text())
                data["items"][0]["run"], data["items"][1]["run"] = left, right
                manifest.write_text(json.dumps(data))
                with patch.object(batch.production, "init_run") as initialize:
                    code, report = self.run_cli(manifest, "init")
                self.assertEqual(code, 2)
                self.assertEqual(report["status"], "invalid_batch")
                initialize.assert_not_called()

    def test_invalid_manifest_is_distinct_from_all_items_needing_attention(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = self.manifest(root, 2)
            # Well-formed input with missing per-video runs is an item-local issue.
            code, report = self.run_cli(manifest)
            self.assertEqual(code, 2)
            self.assertEqual(report["status"], "needs_attention")
            self.assertEqual(report["groups"]["attention"], ["V0", "V1"])
            manifest.write_text("{invalid batch json")
            code, report = self.run_cli(manifest)
            self.assertEqual(code, 2)
            self.assertEqual(report["status"], "invalid_batch")
            self.assertNotIn("items", report)

    def test_all_delivered_and_snapshot_failure_do_not_restart_or_block_items(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = self.initialize(root, 2)
            with patch.object(batch.production, "next_action", return_value={"status": "delivered", "action": "complete"}), \
                    patch.object(batch.production, "init_run", side_effect=AssertionError("must not restart")), \
                    patch.object(batch, "atomic_json", side_effect=OSError("snapshot unavailable")):
                report = batch.inspect_batch(manifest, "next", root / "snapshot")
            self.assertEqual(report["status"], "delivered")
            self.assertEqual(report["continue_ids"], [])
            self.assertEqual(report["groups"]["delivered"], ["V0", "V1"])
            self.assertIn("snapshot unavailable", report["report_write_error"])

    def test_real_corrupt_source_stays_attention_without_run_and_other_item_continues(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            manifest = self.manifest(root, 2)
            broken = root / "source-0.mp4"
            broken.write_bytes(b"not an mp4; deliberately corrupt media")
            healthy_fixture = root / "source-1.mp4"
            healthy_fixture.write_bytes(b"offline fixture for the separate healthy run")
            real_probe = batch.production.media_duration
            def probe(source):
                return real_probe(source) if source == broken else 1.0
            with patch.object(batch.production, "media_duration", side_effect=probe):
                report = batch.inspect_batch(manifest, "init")
            self.assertEqual(report["status"], "partial_attention")
            self.assertEqual(report["items"][0]["status"], "needs_attention")
            self.assertEqual(report["items"][0]["error_type"], "CalledProcessError")
            self.assertFalse((root / "run-0").exists())
            self.assertEqual(report["items"][1]["action"], "prepare_timecoded_source")
            self.assertEqual(report["continue_ids"], ["V1"])
            with patch.object(batch.production, "media_duration", side_effect=AssertionError("queries must not probe")):
                queried = batch.inspect_batch(manifest, "next")
            self.assertEqual(queried["groups"]["attention"], ["V0"])
            self.assertEqual(queried["continue_ids"], ["V1"])

    def test_existing_run_init_next_and_status_never_probe_source_again(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = self.initialize(root, 1)
            with patch.object(batch.production, "media_duration", side_effect=AssertionError("unexpected repeated probe")) as probe:
                for command in ("init", "next", "status"):
                    result = batch.inspect_batch(manifest, command)
                    self.assertEqual(result["status"], "ready")
                    self.assertEqual(result["continue_ids"], ["V0"])
            probe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
