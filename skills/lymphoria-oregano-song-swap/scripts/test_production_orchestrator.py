#!/usr/bin/env python3
"""Offline regression tests for the fail-closed production state machine."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import production_orchestrator as production
from runtime_state import file_sha256


class ProductionOrchestratorTests(unittest.TestCase):
    def test_replacements_partition_each_locked_interval_but_generated_duration_can_differ(self):
        detected = [{"id": "S1", "start": 10.0, "end": 11.7}, {"id": "S2", "start": 20.0, "end": 26.0}]
        edits = [{"id": "S1", "source_start": 10.0, "source_end": 11.7, "generated_start": 0.0, "generated_end": 4.0},
                 {"id": "S2-1", "source_start": 20.0, "source_end": 23.0},
                 {"id": "S2-2", "source_start": 23.0, "source_end": 26.0}]
        production.validate_edit_source_spans(edits, detected)
        production.validate_edit_source_spans([{**edits[0], "source_end": 11.71}, *edits[1:]], detected)
        for rows in ([{**edits[0], "source_end": 11.2}, *edits[1:]], edits[:1] + edits[2:], edits[1:],
                     [*edits, {"id": "X", "source_start": 30.0, "source_end": 31.0}]):
            with self.subTest(rows=rows), self.assertRaises(production.ProductionGateError):
                production.validate_edit_source_spans(rows, detected)

    def test_visual_review_binds_the_used_file_and_needs_sheets_and_goof_free(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            clip = root / "S1.mp4"; clip.write_bytes(b"generated")
            sheet = root / "sheet.jpg"; sheet.write_bytes(b"jpg")
            plan = {"replacements": [{"id": "S1", "generated_file": str(clip)}]}
            row = {"id": "S1", "selected_sha256": file_sha256(clip), "sheets_viewed": [str(sheet)],
                   "attempts": [{"task_id": "t1", "verdict": "rejected", "reason": "hand enters the carton shot"},
                                {"task_id": "t2", "verdict": "used"}], "goofs": [], "known_defects": ["empty bed"]}
            review = root / "visual-review.json"
            write = lambda r: review.write_text(json.dumps({"schema_version": production.VISUAL_REVIEW_SCHEMA, "items": [r]}))
            write(row)
            production.validate_visual_review(review, plan, root / "edit-plan.json")
            for mutation in ({"selected_sha256": "0" * 64}, {"sheets_viewed": []}, {"goofs": ["bottle left"]},
                             {"attempts": [{"task_id": "t1", "verdict": "rejected"}]}, {"attempts": []}):
                with self.subTest(mutation=mutation), self.assertRaises(production.ProductionGateError):
                    write({**row, **mutation}); production.validate_visual_review(review, plan, root / "edit-plan.json")

    def test_timecode_fork_refuses_old_run_without_mutating_it(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.mp4"; source.write_bytes(b"source")
            run = root / "run"
            state = production.init_run(source, run)
            path = run / production.STATE_FILE
            for schema in ("replace-product-production-run-v5", "replace-product-timecode-production-run-v1"):
                state["schema_version"] = schema
                path.write_text(json.dumps(state))
                before = path.read_bytes()
                for operation in (lambda: production.init_run(source, run),
                                  lambda: production.next_action(run),
                                  lambda: production.resume_run(run, "visual_detection")):
                    with self.assertRaisesRegex(production.ProductionGateError, "schema mismatch"):
                        operation()
                    self.assertEqual(path.read_bytes(), before)

    def test_timecode_detection_next_never_treats_unreviewed_candidates_as_complete(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.mp4"; source.write_bytes(b"source")
            run = root / "run"; production.init_run(source, run)
            detection = run / "visual-detection"; detection.mkdir()
            source_map = detection / "source-map.json"
            video = detection / "timecoded.mp4"; video.write_bytes(b"physical timecodes")
            source_map.write_text(json.dumps({"source_sha256": file_sha256(source),
                "mapping_validated": True, "timecoded_video": str(video)}))
            result = production.next_action(run)
            self.assertEqual(result["action"], "detect_products")
            self.assertIn("gemini_detect.py", result["command"])
            self.assertIn("--source-map", result["command"])
            self.assertIn("next", result["after_completion"])
            (detection / "gemini").mkdir()
            (detection / "gemini/candidates.json").write_text("[]")
            # A hand-written empty file must not skip the official detector.
            result = production.next_action(run)
            self.assertEqual(result["action"], "detect_products")
            completed = patch.object(production.gemini_detect, "validate_cached_detection", return_value={"rows": []})
            completed.start(); self.addCleanup(completed.stop)
            result = production.next_action(run)
            self.assertEqual(result["action"], "prepare_boundary_review")
            self.assertIn(".1", result["command"])
            review = detection / "boundary-review"; review.mkdir()
            (review / "review-manifest.json").write_text("{}")
            (review / "review-template.json").write_text("{}")
            result = production.next_action(run)
            self.assertEqual(result["action"], "review_boundaries")
            self.assertIsNone(result["command"])
            self.assertEqual(result["outputs"], [str((review / "verified-review.json").resolve())])
            self.assertEqual(production.status(run)["passed_stages"], [])
            (review / "verified-review.json").write_text("{}")
            result = production.next_action(run)
            self.assertEqual(result["action"], "finalize_detection")
            self.assertIn("finalize", result["command"])
            self.assertIn("next", result["after_completion"])
            (detection / "visual-detection-gate.json").write_text("{}")
            binding = production.next_action(run)
            self.assertEqual(binding["action"], "bind_stage")
            self.assertIn("next", binding["after_completion"])
            self.assertNotIn("bind", binding["after_completion"])

    def test_same_source_runs_cannot_share_owned_gate_receipts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.mp4"; source.write_bytes(b"source")
            first, second = root / "first", root / "second"
            production.init_run(source, first)
            production.init_run(source, second)
            receipt = first / "detection.json"; receipt.write_text("{}")
            with patch.object(production, "validate_visual_detection", return_value={"segments": []}):
                production.bind_stage(first, "visual_detection", receipt)
                for replace in (False, True):
                    with self.subTest(replace=replace), self.assertRaisesRegex(production.ProductionGateError, "another video run"):
                        production.bind_stage(second, "visual_detection", receipt, replace=replace)
            self.assertEqual(production.status(first)["passed_stages"], ["visual_detection"])
            self.assertEqual(production.status(second)["passed_stages"], [])
            self.assertTrue(receipt.is_file())

    def test_saved_state_cannot_select_a_different_path_or_skip_stages(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.mp4"; source.write_bytes(b"source")
            run = root / "run"
            original = production.init_run(source, run)
            mutations = (
                {"stage_order": ["audio", "visual"]},
                {"stage_dependencies": {}},
                {"receipts": {"custom_flow": {}}},
                {"receipts": {"audio": {}}},
                {"receipts": {"visual_detection": []}},
            )
            for mutation in mutations:
                with self.subTest(mutation=mutation):
                    (run / production.STATE_FILE).write_text(json.dumps({**original, **mutation}))
                    with self.assertRaises(production.ProductionGateError):
                        production.next_action(run)

    def test_new_run_exposes_one_fixed_next_step(self):
        with tempfile.TemporaryDirectory(prefix="production-orchestrator-") as folder:
            root = Path(folder)
            source = root / "source.mp4"
            source.write_bytes(b"source-placeholder")
            run = root / "run"
            production.init_run(source, run)
            result = production.status(run)
            self.assertEqual(result["status"], "running")
            self.assertEqual(result["passed_stages"], [])
            self.assertEqual(result["next_required_stage"], "visual_detection")
            self.assertEqual(result["ready_stages"], ["visual_detection"])
            action = production.next_action(run)
            self.assertEqual(action["action"], "prepare_timecoded_source")
            self.assertIn("source_product_detection.py", action["command"])
            self.assertIn("next", action["after_completion"])
            with self.assertRaisesRegex(production.ProductionGateError, "not ready"):
                production.bind_stage(run, "audio", root / "audio.json")
            with self.assertRaisesRegex(production.ProductionGateError, "ready stages"):
                production.deliver(run, root / "final.mp4")

    def test_status_uses_cached_fingerprints_and_resume_keeps_paid_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.mp4"; source.write_bytes(b"source")
            run = root / "run"; production.init_run(source, run)
            paid = run / "generation-ledger.json"; paid.write_text('{"remote_task_id":"paid-existing"}')
            calls = []
            def validator(name):
                def check(path, data):
                    calls.append(name)
                    return {"output": Path(data["output"])}
                return check
            validators = {name: validator(name) for name in production.STAGES}
            receipts = {}
            with patch.object(production, "validators_for", return_value=validators):
                for stage in production.STAGES:
                    artifact = root / f"{stage}.mp4"; artifact.write_bytes(stage.encode())
                    receipt = root / f"{stage}.json"; receipt.write_text(json.dumps({"output": str(artifact)}))
                    receipts[stage] = receipt
                    production.bind_stage(run, stage, receipt)
                self.assertEqual(calls, list(production.STAGES))
                with patch.object(production, "file_sha256", side_effect=AssertionError("status rehash")), \
                     patch.object(production, "validate_bound_stages", side_effect=AssertionError("status revalidation")):
                    self.assertEqual(production.status(run)["status"], "ready_to_deliver")
                (root / "audio.mp4").write_bytes(b"replacement audio")
                self.assertEqual(production.status(run)["stale"]["stage"], "audio")
                production.resume_run(run, "audio", receipts["audio"])
                self.assertEqual(production.status(run)["passed_stages"], ["visual_detection", "visual", "audio"])
                self.assertEqual(production.status(run)["next_required_stage"], "hard_recut")
                self.assertEqual(paid.read_text(), '{"remote_task_id":"paid-existing"}')
                self.assertTrue((root / "hard_recut.mp4").exists())
                self.assertEqual(calls[-1], "audio")

    def test_deep_verification_detects_changed_receipt_and_init_rejects_new_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.mp4"; source.write_bytes(b"source")
            run = root / "run"; production.init_run(source, run)
            receipt = root / "detection.json"; receipt.write_text('{"ok":true}')
            with patch.object(production, "validate_visual_detection", return_value={"segments": []}):
                production.bind_stage(run, "visual_detection", receipt)
                receipt.write_text('{"ok":false}')
                with self.assertRaisesRegex(production.ProductionGateError, "receipt changed"):
                    production.verify_run(run)
            other = root / "other.mp4"; other.write_bytes(b"other")
            with self.assertRaisesRegex(production.ProductionGateError, "source/run mismatch"):
                production.init_run(other, run)

    def test_verify_resets_a_stage_whose_receipt_contract_changed_and_keeps_earlier_ones(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.mp4"; source.write_bytes(b"source")
            run = root / "run"; production.init_run(source, run)
            detection = run / "detection.json"; detection.write_text('{"segments":[]}')
            visual = run / "visual.json"; visual.write_text('{"schema_version":"visual-gate-v1"}')
            clip = run / "clip.mp4"; clip.write_bytes(b"paid clip")
            with patch.object(production, "validate_visual_detection", return_value={"segments": []}):
                production.bind_stage(run, "visual_detection", detection)
                with patch.object(production, "validate_visual", return_value={"visual_master": source}):
                    production.bind_stage(run, "visual", visual)
                result = production.verify_run(run)          # real validate_visual rejects the v1 receipt
            self.assertEqual(result["reset_stage"]["stage"], "visual")
            self.assertEqual(result["passed_stages"], ["visual_detection"])
            self.assertTrue(clip.is_file())

    def test_zero_conflicts_reuses_exact_source_and_continues_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.mp4"; source.write_bytes(b"source")
            run = root / "run"; production.init_run(source, run)
            receipt = root / "detection.json"; receipt.write_text('{"segments":[]}')
            with patch.object(production, "validate_visual_detection", return_value={"segments": []}):
                production.bind_stage(run, "visual_detection", receipt)
            self.assertEqual(production.next_action(run)["action"], "reuse_source_visuals")
            result = production.prepare_passthrough(run)
            self.assertEqual(result["stage"], "audio")
            self.assertEqual(result["receipt_template"]["schema_version"], "audio-gate-v5")
            _, state = production.load_state(run)
            cached = production.decode_context(state["receipts"]["visual"]["context"])
            self.assertEqual(cached["visual_master"], source.resolve())
            self.assertFalse((run / "visual" / "generation-manifest.json").exists())

    def test_final_template_does_not_preapprove_the_seam_check(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            final = root / "final.mp4"; final.write_bytes(b"final")
            template = production.receipt_template("final_audit", root,
                {"source_sha256": "a" * 64, "asset_manifest_sha256": "b" * 64},
                {"hard_recut": {"strict_recut": final, "strict_recut_report": root / "r.json"}})
            self.assertEqual(template["final_video_sha256"], file_sha256(final))
            self.assertIsNone(template["status"])
            self.assertIsNone(template["seams_checked"])
            self.assertIsNone(template["findings"])

    def test_templates_point_at_the_graft_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            state = {"source_sha256": "a" * 64, "asset_manifest_sha256": "b" * 64}
            audio = production.receipt_template("audio", root, state, {})
            self.assertEqual(audio["schema_version"], "audio-gate-v5")
            self.assertEqual(Path(audio["changes"]), root / "audio" / "changes.json")
            self.assertEqual(Path(audio["graft_report"]), root / "audio" / "graft" / "graft-report.json")
            for gone in ("gpt_style_review", "audio_preflight", "final_audio_asr", "audio_qa"):
                self.assertNotIn(gone, audio)
            recut = production.receipt_template("hard_recut", root, state, {})
            self.assertEqual(recut["schema_version"], production.GRAFT_RECUT_SCHEMA)
            self.assertNotIn("line_plan", recut)
            visual = production.receipt_template("visual", root, state, {})
            self.assertEqual(Path(visual["review"]), root / "visual-review.json")
            self.assertNotIn("atomic_plan", visual)

    def test_recut_gate_requires_graft_lineage_caption_fix_and_watermark(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = {name: root / name for name in ("visual.mp4", "song.wav", "graft.json", "final.mp4")}
            for name, path in paths.items():
                path.write_bytes(name.encode())
            (root / "recut").mkdir(); (root / "watermark").mkdir()
            report = root / "recut" / "report.json"
            valid = {"schema_version": "graft-recut-report-v1", "timeline_mode": "source_timeline_with_deletion_cuts",
                     "source_sha256": file_sha256(paths["visual.mp4"]), "audio_sha256": file_sha256(paths["song.wav"]),
                     "graft_report_sha256": file_sha256(paths["graft.json"]), "output_sha256": file_sha256(paths["final.mp4"]),
                     "audio_muxed": True, "audio_stream_count": 1, "frames": 300, "frame_count": 300,
                     "subtitle_policy": production.SUBTITLE_POLICY, "caption_render": {"status": "no_captions_in_generated_spans"}, "caption_fix": {"status": "nothing_to_fix"},
                     "watermark": {"verification": {"ok": True}}}
            data = {"schema_version": production.GRAFT_RECUT_SCHEMA, "strict_recut": str(paths["final.mp4"]),
                    "strict_recut_report": str(report)}
            gate = root / "recut" / "gate.json"
            audio = {"final_audio": paths["song.wav"], "graft_report": paths["graft.json"]}
            visual = {"visual_master": paths["visual.mp4"]}
            (root / "watermark" / "scan.json").write_text("{}")
            report.write_text(json.dumps(valid))
            self.assertEqual(production.validate_hard_recut(gate, data, {}, visual, audio)["strict_recut"],
                             paths["final.mp4"].resolve())
            for mutation in ({"audio_muxed": False}, {"audio_stream_count": 0}, {"frame_count": 299},
                             {"subtitle_policy": "preserve_source_pixels_no_additions"}, {"audio_sha256": "0" * 64},
                             {"caption_fix": None}, {"watermark": None}, {"watermark": {"verification": {"ok": False}}}):
                with self.subTest(mutation=mutation), self.assertRaises(production.ProductionGateError):
                    report.write_text(json.dumps({**valid, **mutation}))
                    production.validate_hard_recut(gate, data, {}, visual, audio)

    def test_hard_recut_advances_directly_to_final_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.mp4"; source.write_bytes(b"source")
            run = root / "run"; production.init_run(source, run)
            video = run / "strict-recut.mp4"; video.write_bytes(b"new audiovisual render")
            report = run / "recut-report.json"; report.write_text("{}")
            audio = run / "song.wav"; audio.write_bytes(b"new song")
            contexts = {"visual_detection": {"segments": []}, "visual": {"visual_master": source},
                        "audio": {"final_audio": audio},
                        "hard_recut": {"strict_recut": video, "strict_recut_report": report}}
            validators = {stage: (lambda path, data, value=value: value) for stage, value in contexts.items()}
            with patch.object(production, "validators_for", return_value=validators):
                for stage in production.STAGES[:-1]:
                    gate = run / f"{stage}.json"; gate.write_text("{}")
                    production.bind_stage(run, stage, gate)
            action = production.next_action(run)
            self.assertEqual(action["stage"], "final_audit")
            self.assertEqual(action["receipt_template"]["final_video_sha256"], file_sha256(video))
            self.assertFalse((run / "captions").exists())
            with self.assertRaisesRegex(production.ProductionGateError, "Unknown stage"):
                production.bind_stage(run, "captions", run / "not-needed.json")

    def test_resume_archives_only_local_gates_and_reserves_stable_render_revision(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            source = root / "source.mp4"; source.write_bytes(b"source")
            run = root / "run"; production.init_run(source, run)
            candidate = run / "paid-candidate.mp4"; candidate.write_bytes(b"keep candidate")
            ledger = run / "generation-ledger.json"; ledger.write_text('{"task":"paid"}')
            gate_paths = {"visual_detection": run / "visual-detection/visual-detection-gate.json",
                          "visual": run / "visual/visual-gate.json",
                          "audio": run / "audio/audio-gate.json",
                          "hard_recut": root / "external-hard-gate.json"}
            master = run / "visual-master.mp4"; master.write_bytes(b"old render")
            (run / "visual-master.report.json").write_text("{}")
            def check(path, data):
                return {"segments": [{"id": "P001"}], "output": master}
            with patch.object(production, "validators_for", return_value={name: check for name in production.STAGES}):
                for stage, gate in gate_paths.items():
                    gate.parent.mkdir(parents=True, exist_ok=True)
                    gate.write_text(json.dumps({"output": str(master)}))
                    production.bind_stage(run, stage, gate)
                result = production.resume_run(run, "visual")
            self.assertEqual(result["action"], "produce_stage")
            self.assertFalse(gate_paths["visual"].exists())
            self.assertFalse(gate_paths["audio"].exists())
            self.assertTrue(gate_paths["visual_detection"].exists())
            self.assertTrue(gate_paths["hard_recut"].exists())
            self.assertEqual(len(list((run / "history").rglob("*-gate.json"))), 2)
            self.assertEqual(candidate.read_bytes(), b"keep candidate")
            self.assertEqual(ledger.read_text(), '{"task":"paid"}')
            revised = Path(result["receipt_template"]["visual_master"])
            report = Path(result["receipt_template"]["visual_master_report"])
            self.assertNotEqual(revised, master)
            self.assertFalse(revised.exists())
            self.assertEqual(report, revised.with_suffix(".report.json"))
            revised.write_bytes(b"completed revised render")
            self.assertEqual(production.next_action(run)["receipt_template"]["visual_master"], str(revised))
            self.assertEqual(master.read_bytes(), b"old render")

    def test_rebind_same_gate_path_keeps_new_gate_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            source = root / "source.mp4"; source.write_bytes(b"source")
            run = root / "run"; production.init_run(source, run)
            gate = run / "visual-detection-gate.json"; gate.write_text('{"revision":1}')
            with patch.object(production, "validate_visual_detection", return_value={"segments": []}):
                production.bind_stage(run, "visual_detection", gate)
                gate.write_text('{"revision":2}')
                production.resume_run(run, "visual_detection", gate)
            self.assertTrue(gate.exists())
            self.assertEqual(json.loads(gate.read_text())["revision"], 2)
            self.assertEqual(production.status(run)["passed_stages"], ["visual_detection"])

    def test_delivery_registers_current_recut_revision_without_copy_or_old_collision(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            source = root / "source.mp4"; source.write_bytes(b"source")
            run = root / "run"; production.init_run(source, run)
            old = run / "final.mp4"; old.write_bytes(b"previous delivery")
            final = run / "recut" / "strict-recut.r1.mp4"
            final.parent.mkdir(); final.write_bytes(b"current audiovisual recut")
            audio = run / "final-song.wav"; audio.write_bytes(b"new song")
            validators = {name: (lambda path, data: {"artifact": path}) for name in production.STAGES}
            validators["hard_recut"] = lambda path, data: {"strict_recut": final}
            validators["audio"] = lambda path, data: {"final_audio": audio}
            with patch.object(production, "validators_for", return_value=validators):
                for stage in production.STAGES:
                    gate = run / f"{stage}.json"; gate.write_text("{}")
                    production.bind_stage(run, stage, gate)
                action = production.next_action(run)
                self.assertEqual(action["outputs"], [str(final)])
                with patch.object(production.shutil, "copy2", side_effect=AssertionError("unnecessary copy")):
                    delivery = production.deliver(run, final)
                self.assertEqual(delivery["final_video"], str(final))
                self.assertEqual(delivery["subtitle_policy"], production.SUBTITLE_POLICY)
                self.assertEqual(delivery["final_audio_sha256"], file_sha256(audio))
                self.assertNotIn("selective_captions_verified", delivery)
            self.assertEqual(old.read_bytes(), b"previous delivery")
            self.assertEqual(production.status(run)["status"], "delivered")

    def test_final_check_is_bound_to_the_film_and_lists_seams(self):
        with tempfile.TemporaryDirectory(prefix="production-audit-") as folder:
            root = Path(folder)
            video = root / "final.mp4"; video.write_bytes(b"final-video")
            data = {"schema_version": production.FINAL_AUDIT_SCHEMA, "reviewer": "agent", "status": "PASS",
                    "final_video_sha256": file_sha256(video), "seams_checked": [209.0, 215.3], "findings": []}
            audit_path = root / "audit.json"; audit_path.write_text(json.dumps(data))
            recut = {"strict_recut": video, "strict_recut_report": root / "r.json"}
            self.assertEqual(production.validate_final_audit(audit_path, data, {}, recut, {})["final_audit"], audit_path)
            for mutation in ({"final_video_sha256": "0" * 64}, {"status": "FAIL"}, {"seams_checked": []},
                             {"findings": ["bottle visible at 7:50"]}, {"schema_version": "final-delivery-local-audit-v2"}):
                with self.subTest(mutation=mutation), self.assertRaises(production.ProductionGateError):
                    production.validate_final_audit(audit_path, {**data, **mutation}, {}, recut, {})

    def test_audio_gate_binds_changes_map_graft_and_brand_check(self):
        with tempfile.TemporaryDirectory(prefix="production-audio-") as folder:
            root = Path(folder)
            asr = root / "source.words.json"
            asr.write_text(json.dumps({"status": "asr_complete_unreviewed", "words": [{"word": "x", "start": 0, "end": 1}]}))
            changes = root / "changes.json"; changes.write_text("{}")
            song = root / "final.wav"; song.write_bytes(b"song")
            lyrics = root / "lyrics-map.json"
            lyrics.write_text(json.dumps({"schema_version": "locked-lyrics-map-v3", "built_by": "lyric_changes.py",
                                          "asr_sha256": file_sha256(asr), "changes_sha256": file_sha256(changes),
                                          "lines": [{"id": "C1", "changed": True, "deleted": False}]}))
            graft = root / "graft-report.json"
            window = {"id": "W01", "unit_ids": ["C1"], "brand_heard": True}
            write = lambda **kw: graft.write_text(json.dumps({
                "schema_version": "suno-graft-report-v1", "full_mix_splice": True, "source_media_sha256": "a" * 64,
                "lyrics_map_sha256": file_sha256(lyrics), "output_sha256": file_sha256(song),
                "source_duration": 13.0, "deleted_seconds": 3.0, "windows": [{**window, **kw}]}))
            data = {"schema_version": production.AUDIO_GATE_SCHEMA, "source_asr": str(asr), "changes": str(changes),
                    "lyrics_map": str(lyrics), "graft_report": str(graft), "final_audio": str(song)}
            state = {"source_sha256": "a" * 64}
            with patch.object(production, "media_duration", return_value=10.0):
                write(); production.validate_audio(root / "gate.json", data, state)
                write(brand_heard=False, selection_basis="Gemini: sings LymphLoop clearly")
                production.validate_audio(root / "gate.json", data, state)
                write(brand_heard=False)
                with self.assertRaisesRegex(production.ProductionGateError, "Brand not heard"):
                    production.validate_audio(root / "gate.json", data, state)
                production.validate_audio(root / "gate.json", {**data, "accepted_unclear_windows": ["W01"]}, state)
                write(unit_ids=[])
                with self.assertRaisesRegex(production.ProductionGateError, "missing from the graft"):
                    production.validate_audio(root / "gate.json", data, state)
                write()
                with self.assertRaises(production.ProductionGateError):
                    production.validate_audio(root / "gate.json", data, {"source_sha256": "b" * 64})
                changes.write_text('{"changed": 1}')
                with self.assertRaisesRegex(production.ProductionGateError, "lyric_changes.py"):
                    production.validate_audio(root / "gate.json", data, state)

    def test_noninteger_fps_source_silently_normalizes_to_cfr30_lossless_audio(self):
        import subprocess
        import batch_production_runner as batch
        ffmpeg, ffprobe = production.workflow.media_tools(False)
        with tempfile.TemporaryDirectory(prefix="cfr30-norm-") as folder:
            root = Path(folder)
            source = root / "ntsc_2997.mp4"
            subprocess.run([
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=160x240:rate=30000/1001:duration=1",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                str(source),
            ], check=True)
            run = root / "run"
            state = production.init_run(source, run)
            self.assertTrue(state.get("source_normalized_to_cfr30"))
            self.assertEqual(Path(state["original_source_video"]).resolve(), source.resolve())
            normalized = Path(state["source_video"]).resolve()
            self.assertEqual(normalized, (run / "normalized-source-cfr30.mp4").resolve())
            self.assertTrue(normalized.is_file())
            cfr_info = production.source_product_detection.probe_cfr(normalized, ffprobe)
            self.assertEqual(cfr_info["fps"], 30)
            audio_probe = json.loads(subprocess.run(
                [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "json", str(normalized)],
                check=True, capture_output=True, text=True,
            ).stdout)
            self.assertEqual(audio_probe["streams"][0]["codec_name"], "aac")
            # Re-initializing with original 29.97fps path reuses the normalized run cleanly.
            again = production.init_run(source, run)
            self.assertEqual(again["source_video"], state["source_video"])
            # Batch runner accepts original 29.97fps path in manifest without mismatch.
            manifest = root / "batch.json"
            manifest.write_text(json.dumps({"schema_version": batch.SCHEMA, "items": [
                {"id": "V1", "source": str(source), "run": str(run)}
            ]}))
            report = batch.inspect_batch(manifest, "next")
            self.assertEqual(report["status"], "ready")
            self.assertEqual(report["items"][0]["action"], "prepare_timecoded_source")

if __name__ == "__main__":
    unittest.main()
