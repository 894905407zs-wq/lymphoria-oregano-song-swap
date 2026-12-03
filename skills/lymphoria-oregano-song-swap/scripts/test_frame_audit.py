#!/usr/bin/env python3
"""Offline generated-candidate QA and single-entry regression tests."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import subprocess

import frame_audit
from runtime_state import file_sha256


class FrameAuditTests(unittest.TestCase):
    def test_candidate_library_has_no_source_detector_or_duplicate_cli(self):
        for name in ("SOURCE_EVIDENCE", "GATE_SCHEMA", "finalize", "validate_gate_receipt", "parser", "main"):
            self.assertFalse(hasattr(frame_audit, name), name)

    def test_workflow_exposes_only_candidate_audit_commands(self):
        import workflow

        parser = workflow.parser()
        args = parser.parse_args(["prepare-frame-audit", "candidate.mp4", "--run", "candidate-qa"])
        self.assertEqual(args.audit_purpose, "generated_candidate_qa")
        self.assertFalse(hasattr(workflow, "finalize_frame_audit"))
        for command in (["finalize-frame-audit"],
                        ["prepare-frame-audit", "candidate.mp4", "--run", "qa",
                         "--audit-purpose", "source_detection"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(command)

    def test_review_batches_keep_eight_sheet_limit_and_trailing_batch(self):
        sheets = [{"sheet_id": f"A{index:06d}", "frames": [{"start_seconds": index * 8.0,
                   "end_seconds": index * 8.0 + 8.0}]} for index in range(75)]
        batches = frame_audit._review_batches(sheets)
        self.assertEqual(len(batches), 10)
        self.assertTrue(all(len(row["sheet_ids"]) == 8 for row in batches[:-1]))
        self.assertEqual(len(batches[-1]["sheet_ids"]), 3)

    def test_actual_suspicious_region_is_densely_prepared(self):
        try:
            import av  # noqa: F401
            from PIL import Image  # noqa: F401
            import workflow
            ffmpeg, _ = workflow.media_tools(False)
        except (ImportError, ValueError) as exc:
            self.skipTest(str(exc))
        with tempfile.TemporaryDirectory(prefix="dense-prepare-") as folder:
            root = Path(folder)
            source = root / "source.mp4"
            subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                            "color=c=blue:size=160x240:rate=12:duration=3", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", str(source)], check=True)
            manifest = frame_audit.prepare(source, root / "coarse", 16, 360, audit_purpose="generated_candidate_qa")
            findings = frame_audit.load_object(root / "coarse" / "frame-findings.template.json")
            findings["review_batches"][0]["status"] = "reviewed"
            findings["sheets"][0]["status"] = "reviewed"
            coarse = frame_audit.load_object(manifest)
            hit = coarse["sheets"][0]["frames"][2]["frame_index"]
            findings["sheets"][0]["positive_frames"] = [
                {"frame_index": hit, "evidence": ["physical_action_error"]}
            ]
            findings_path = root / "coarse" / "frame-findings.json"
            findings_path.write_text(json.dumps(findings), encoding="utf-8")
            refinement = frame_audit.prepare_refinement(manifest, findings_path, root / "dense")
            data = frame_audit.load_object(refinement)
            self.assertEqual(data["sample_interval_seconds"], .1)
            self.assertTrue(data["sheets"])
            self.assertTrue(data["review_batches"])

    def fixture(self, root: Path, total_frames: int = 100, fps: float = 10.0):
        source = root / "source.mp4"
        source.write_bytes(b"source")
        step = round(fps * frame_audit.SAMPLE_INTERVAL_SECONDS)
        sampled_source_frames = list(range(0, total_frames, step))
        sheets = []
        for sheet_number, first in enumerate(range(0, len(sampled_source_frames), 16), 1):
            image = root / f"A{sheet_number:06d}.jpg"
            image.write_bytes(f"sheet-{sheet_number}".encode())
            rows = []
            for sample_index in range(first, min(first + 16, len(sampled_source_frames))):
                index = sampled_source_frames[sample_index]
                rows.append({
                    "sample_index": sample_index,
                    "frame_index": index,
                    "start_seconds": index / fps,
                    "end_seconds": min(total_frames / fps, index / fps + .5),
                    "position": "cell",
                })
            sheets.append({
                "sheet_id": f"A{sheet_number:06d}", "file": str(image),
                "sha256": file_sha256(image), "frames": rows,
            })
        manifest = {
            "schema_version": frame_audit.MANIFEST_SCHEMA,
            "detection_authority": frame_audit.AUTHORITY,
            "audit_purpose": "generated_candidate_qa",
            "source_video": str(source), "source_sha256": file_sha256(source),
            "duration_seconds": total_frames / fps, "nominal_fps": fps,
            "total_source_frames": total_frames, "total_frames": len(sampled_source_frames),
            "audited_sample_count": len(sampled_source_frames),
            "sample_interval_seconds": .5, "frames_per_sheet": 16,
            "review_batch_size": 8,
            "review_batches": [{"batch_id": "B0001", "sheet_ids": [row["sheet_id"] for row in sheets],
                                "sample_count": len(sampled_source_frames), "start_seconds": 0.0,
                                "end_seconds": total_frames / fps}],
            "max_tile_width": 360, "all_sampled_frames_present_once": True,
            "sheets": sheets,
        }
        manifest_path = root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        findings = {
            "schema_version": frame_audit.FINDINGS_SCHEMA,
            "detection_authority": frame_audit.AUTHORITY,
            "source_sha256": manifest["source_sha256"],
            "frame_audit_manifest_sha256": file_sha256(manifest_path),
            "reviewer": "local_gpt",
            "audit_purpose": "generated_candidate_qa",
            "review_batches": [{"batch_id": "B0001", "status": "reviewed",
                                "sheet_ids": [row["sheet_id"] for row in sheets], "notes": ""}],
            "sheets": [{
                "sheet_id": sheet["sheet_id"], "status": "reviewed",
                "positive_frames": [], "uncertain_frames": [], "notes": "",
            } for sheet in sheets],
        }
        return manifest_path, findings

    def dense_fixture(self, root: Path, coarse_manifest: Path, coarse_findings: Path,
                      times: list[float], hit_times: list[float]):
        coarse = frame_audit.load_object(coarse_manifest)
        image = root / "dense.jpg"
        image.write_bytes(b"dense-sheet")
        frames = []
        for sample_index, seconds in enumerate(times):
            frames.append({"sample_index": sample_index, "frame_index": round(seconds * 10),
                           "start_seconds": seconds, "end_seconds": seconds + .1,
                           "window_id": "R001", "position": "cell"})
        refinement = {
            "schema_version": frame_audit.REFINEMENT_SCHEMA, "status": "required",
            "detection_authority": frame_audit.AUTHORITY, "audit_purpose": coarse["audit_purpose"],
            "source_video": coarse["source_video"], "source_sha256": coarse["source_sha256"],
            "duration_seconds": coarse["duration_seconds"],
            "coarse_manifest": str(coarse_manifest), "coarse_manifest_sha256": file_sha256(coarse_manifest),
            "coarse_findings": str(coarse_findings), "coarse_findings_sha256": file_sha256(coarse_findings),
            "coarse_hit_count": len(hit_times),
            "windows": [{"id": "R001", "start": min(times), "end": max(times) + .1}],
            "sample_interval_seconds": .1, "frames_per_sheet": 16,
            "review_batch_size": 8,
            "review_batches": [{"batch_id": "B0001", "sheet_ids": ["D000001"],
                                "sample_count": len(times), "start_seconds": min(times),
                                "end_seconds": max(times) + .1}],
            "total_frames": len(times), "all_sampled_frames_present_once": True,
            "sheets": [{"sheet_id": "D000001", "file": str(image), "sha256": file_sha256(image),
                        "frames": frames}],
        }
        refinement_path = root / "dense-manifest.json"
        refinement_path.write_text(json.dumps(refinement), encoding="utf-8")
        findings = {
            "schema_version": frame_audit.REFINEMENT_FINDINGS_SCHEMA,
            "detection_authority": frame_audit.AUTHORITY, "reviewer": "local_gpt",
            "audit_purpose": coarse["audit_purpose"], "source_sha256": coarse["source_sha256"],
            "refinement_manifest_sha256": file_sha256(refinement_path),
            "review_batches": [{"batch_id": "B0001", "status": "reviewed",
                                "sheet_ids": ["D000001"], "notes": ""}],
            "sheets": [{"sheet_id": "D000001", "status": "reviewed",
                        "positive_frames": [{"frame_index": round(value * 10),
                                             "evidence": ["physical_action_error"]} for value in hit_times],
                        "uncertain_frames": [], "notes": ""}],
        }
        findings_path = root / "dense-findings.json"
        findings_path.write_text(json.dumps(findings), encoding="utf-8")
        return refinement_path, findings_path

    def test_refinement_only_samples_boundaries_and_uncertainty(self):
        frames = [{"frame_index": index, "start_seconds": index / 2,
                   "end_seconds": index / 2 + .5} for index in range(40)]
        findings = {"sheets": [{"uncertain_frames": [{"frame_index": 20}]}]}
        focus = frame_audit._refinement_focus(frames, set(range(4, 36)), findings)
        self.assertEqual(focus, {4, 20, 35})
        windows = frame_audit._candidate_windows(frames, focus, 20.0)
        self.assertLess(sum(row["end"] - row["start"] for row in windows), 5)

    def test_missing_sheet_blocks_gate(self):
        with tempfile.TemporaryDirectory(prefix="frame-audit-") as folder:
            root = Path(folder)
            manifest_path, findings = self.fixture(root)
            findings["sheets"].pop()
            findings_path = root / "findings.json"
            findings_path.write_text(json.dumps(findings), encoding="utf-8")
            with self.assertRaisesRegex(frame_audit.FrameAuditError, "exactly once"):
                frame_audit.finalize_candidate(manifest_path, findings_path, root / "candidate.json")

    def test_padding_other_than_one_second_is_forbidden(self):
        frames = [{"sample_index": i, "frame_index": i * 5,
                   "start_seconds": i / 2, "end_seconds": (i + 1) / 2}
                  for i in range(20)]
        with self.assertRaisesRegex(frame_audit.FrameAuditError, "exactly 1.0"):
            frame_audit.build_intervals(frames, {50}, 10.0, 0.5)

    def test_clean_generated_candidate_uses_same_batched_half_second_gate(self):
        with tempfile.TemporaryDirectory(prefix="candidate-audit-") as folder:
            root = Path(folder)
            manifest_path, findings = self.fixture(root)
            manifest = frame_audit.load_object(manifest_path)
            manifest["audit_purpose"] = "generated_candidate_qa"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            findings["audit_purpose"] = "generated_candidate_qa"
            findings["frame_audit_manifest_sha256"] = file_sha256(manifest_path)
            findings_path = root / "candidate-findings.json"
            findings_path.write_text(json.dumps(findings), encoding="utf-8")
            receipt = frame_audit.finalize_candidate(
                manifest_path, findings_path, root / "candidate-frame-audit.json")
            result = frame_audit.validate_candidate_gate_receipt(
                receipt, frame_audit.load_object(receipt))
            self.assertEqual(result["defect_ranges"], [])
            self.assertEqual(result["clean_ranges"], [{"start": 0.0, "end": 10.0}])

    def test_defective_candidate_finishes_one_review_and_can_optionally_be_refined(self):
        with tempfile.TemporaryDirectory(prefix="candidate-audit-") as folder:
            root = Path(folder)
            manifest_path, findings = self.fixture(root)
            manifest = frame_audit.load_object(manifest_path)
            manifest["audit_purpose"] = "generated_candidate_qa"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            findings["audit_purpose"] = "generated_candidate_qa"
            findings["frame_audit_manifest_sha256"] = file_sha256(manifest_path)
            findings["sheets"][0]["positive_frames"] = [
                {"frame_index": 50, "evidence": ["physical_action_error"]}]
            findings_path = root / "candidate-findings.json"
            findings_path.write_text(json.dumps(findings), encoding="utf-8")
            receipt = frame_audit.finalize_candidate(
                manifest_path, findings_path, root / "candidate-frame-audit.json")
            result = frame_audit.validate_candidate_gate_receipt(receipt, frame_audit.load_object(receipt))
            self.assertEqual((result["defect_ranges"][0]["start"], result["defect_ranges"][0]["end"]), (4.0, 6.5))
            self.assertEqual(result["clean_ranges"], [{"start": 0.0, "end": 4.0}, {"start": 6.5, "end": 10.0}])
            dense_manifest, dense_findings = self.dense_fixture(
                root, manifest_path, findings_path, [4.5 + i / 10 for i in range(16)], [])
            refined = frame_audit.finalize_candidate(
                manifest_path, findings_path, root / "refined-candidate.json", dense_manifest, dense_findings)
            result = frame_audit.validate_candidate_gate_receipt(refined, frame_audit.load_object(refined))
            self.assertEqual(result["defect_ranges"], [])


if __name__ == "__main__":
    unittest.main()
