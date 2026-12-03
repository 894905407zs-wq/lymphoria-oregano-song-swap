"""Offline scheduler invariants; never calls a provider or creates a paid task."""
import json
import io
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.error
import argparse
import subprocess

import generation_runtime as runtime
import workflow
import frame_audit


class Helpers:
    MODEL = "seedance-2.0-mini"

    def __init__(self):
        self.events = []
        self.validations = 0

    def validate_generation_manifest(self, manifest, path, jobs):
        self.validations += 1
        if any(job.get("gate_rejected") for job in jobs):
            raise ValueError("Evidence gate rejected this job")

    def apimart_key(self):
        return "offline-test-account"

    def emit(self, name, **fields):
        self.events.append((name, fields))

    def video_url(self, data):
        return data.get("url")


class FakeBackend:
    def __init__(self):
        self.submits, self.uploads, self.polls, self.downloads = [], [], [], []
        self.lock = threading.Lock()
        self.active = self.peak = 0
        self.submit_error = None
        self.poll_errors = 0
        self.download_errors = 0
        self.fail_tasks = set()
        self.slow_tasks = set()
        self.hold_tasks = set()
        self.delays = .01

    def upload(self, path):
        with self.lock:
            self.uploads.append(Path(path).read_bytes())
        return "https://assets.invalid/" + runtime.file_sha256(path)

    def submit(self, payload):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.submits.append(payload)
            task = "task-" + str(len(self.submits))
        try:
            time.sleep(self.delays)
            if self.submit_error:
                raise self.submit_error
            return {"task_id": task, "response": {"task_id": task}}
        finally:
            with self.lock:
                self.active -= 1

    def poll(self, task):
        with self.lock:
            self.polls.append(task)
            if self.poll_errors:
                self.poll_errors -= 1
                raise TimeoutError("temporary query outage")
        if task in self.hold_tasks:
            return {"status": "processing"}
        if task in self.fail_tasks:
            return {"status": "failed", "error": "explicit provider failure"}
        if task in self.slow_tasks:
            self.slow_tasks.remove(task)
            return {"status": "processing"}
        return {"status": "completed", "url": "https://video.invalid/" + task}

    def download(self, url, path):
        with self.lock:
            self.downloads.append(url)
            if self.download_errors:
                self.download_errors -= 1
                Path(path).write_bytes(b"partial")
                raise TimeoutError("download interrupted")
        Path(path).write_bytes(b"valid-video:" + url.encode())

    def validate(self, path):
        if not Path(path).read_bytes().startswith(b"valid-video:"):
            raise ValueError("invalid video")
        return {"duration": 6, "frames": 180, "width": 720, "height": 1280}


class GenerationRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ref = self.root / "product.jpg"
        self.ref.write_bytes(b"product-reference")
        self.manifest = self.root / "manifest.json"
        self.helpers, self.backend = Helpers(), FakeBackend()
        self.args = SimpleNamespace(manifest=self.manifest, run=self.root / "run", allow_submit=True,
            max_active=3, network_workers=3, max_retries=3, poll_seconds=.005,
            max_poll_errors=2, max_transport_retries=2)
        self.write_jobs(1)

    def tearDown(self):
        self.tmp.cleanup()

    def write_jobs(self, count, **extra):
        duration = extra.pop("duration", 6)
        self.manifest.write_text(json.dumps({"jobs": [dict(id=f"S{x}", duration=duration, prompt=f"prompt {x}",
            reference_assets=[str(self.ref)], **extra) for x in range(count)]}), encoding="utf-8")

    def run_runtime(self):
        return runtime.generate(self.args, self.helpers, backend=self.backend)

    def ledger(self):
        return json.loads((self.args.run / "generation-ledger.json").read_text())

    def reject(self, job_id="S0"):
        state = self.ledger()["jobs"][job_id]
        path = self.root / "rejections.json"
        path.write_text(json.dumps({"rejections": [{"job_id": job_id, "task_id": state["task_id"],
            "attempt": state["submit_attempts"], "reason": "hand intersects product",
            "failure_causes": ["physical_action"]}]}))
        self.args.retry_rejected = path

    def test_bounded_parallel_and_deduplicated_upload(self):
        self.write_jobs(8)
        self.backend.delays = .04
        self.assertEqual(self.run_runtime(), 0)
        self.assertGreater(self.backend.peak, 1)
        self.assertLessEqual(self.backend.peak, 3)
        self.assertEqual(len(self.backend.uploads), 1)
        self.assertEqual(len(self.backend.submits), 8)
        self.assertEqual(sum(name == "downloaded" for name, _ in self.helpers.events), 8)

    def test_account_scoped_asset_url_cache_avoids_reupload_across_runs(self):
        cache = self.root / "asset-url-cache.json"
        self.args.remote_asset_cache = cache
        self.args.asset_cache_ttl_seconds = 3600
        self.assertEqual(self.run_runtime(), 0)
        self.assertEqual(len(self.backend.uploads), 1)
        second = SimpleNamespace(**vars(self.args))
        second.run = self.root / "second-run"
        self.assertEqual(runtime.generate(second, self.helpers, backend=self.backend), 0)
        self.assertEqual(len(self.backend.uploads), 1)
        second_ledger = json.loads((second.run / "generation-ledger.json").read_text())
        self.assertTrue(next(iter(second_ledger["assets"].values()))["cache_reused"])

    def test_seedance_duration_accepts_integer_four_to_fifteen_only(self):
        for duration in (4, 15):
            with self.subTest(duration=duration):
                self.write_jobs(1, duration=duration)
                jobs, _ = runtime.load_ready(self.args, self.helpers)
                self.assertEqual(jobs["S0"]["duration"], duration)
        for duration in (3, 16, 4.5):
            with self.subTest(duration=duration):
                self.write_jobs(1, duration=duration)
                with self.assertRaisesRegex(ValueError, "integer from 4 to 15"):
                    runtime.load_ready(self.args, self.helpers)

    def test_unknown_post_never_retried(self):
        self.backend.submit_error = TimeoutError("POST response lost")
        self.assertEqual(self.run_runtime(), 3)
        self.assertEqual(self.run_runtime(), 3)
        self.assertEqual(len(self.backend.submits), 1)
        self.assertEqual(self.ledger()["jobs"]["S0"]["status"], "submission_unknown")

    def test_independent_runs_have_no_local_global_admission_cap(self):
        self.backend.submit_error = TimeoutError("POST response lost")
        self.assertEqual(self.run_runtime(), 3)
        second_backend = FakeBackend()
        second = SimpleNamespace(**vars(self.args))
        second.run = self.root / "independent-run"
        self.assertEqual(runtime.generate(second, self.helpers, backend=second_backend), 0)
        self.assertEqual(len(second_backend.submits), 1)

    def test_per_run_limit_accepts_provider_capacity_ceiling(self):
        self.args.max_active = 600
        self.assertEqual(self.run_runtime(), 0)
        self.args.run = self.root / "too-high"
        self.args.max_active = 601
        with self.assertRaisesRegex(ValueError, "1..600 per run"):
            self.run_runtime()

    def test_provider_rate_limit_does_not_consume_generation_attempt(self):
        self.backend.submit_error = runtime.SubmissionRateLimited("HTTP 429: busy")
        self.assertEqual(self.run_runtime(), 3)
        state = self.ledger()["jobs"]["S0"]
        self.assertEqual(state["submit_attempts"], 0)
        self.assertEqual(state["attempt_history"], [])
        self.assertTrue(state["transport_paused"])
        self.assertEqual(len(self.backend.submits), self.args.max_transport_retries)

    def test_query_outage_resumes_same_task_without_paid_retry(self):
        self.backend.poll_errors = 2
        self.assertEqual(self.run_runtime(), 3)
        self.assertEqual(self.run_runtime(), 0)
        self.assertEqual(len(self.backend.submits), 1)
        self.assertEqual(set(self.backend.polls), {"task-1"})
        self.assertEqual(self.ledger()["jobs"]["S0"]["submit_attempts"], 1)

    def test_download_outage_and_corruption_redownload_same_task(self):
        self.backend.download_errors = 2
        self.assertEqual(self.run_runtime(), 3)
        self.assertEqual(self.run_runtime(), 0)
        state = self.ledger()["jobs"]["S0"]
        target = Path(state["result_file"])
        target.write_bytes(b"valid-video:locally-corrupted")
        self.assertEqual(self.run_runtime(), 0)
        self.assertEqual(target.read_bytes(), b"valid-video:https://video.invalid/task-1")
        self.assertEqual(len(self.backend.submits), 1)
        self.assertFalse(target.with_name(target.name + ".part").exists())

    def test_expired_download_url_is_refreshed_on_same_task(self):
        original_poll, original_download = self.backend.poll, self.backend.download

        def rotated_url(task):
            receipt = original_poll(task)
            receipt["url"] = "https://video.invalid/fresh" if self.backend.downloads else "https://video.invalid/expired"
            return receipt

        def transfer(url, path):
            if url.endswith("/expired"):
                self.backend.downloads.append(url)
                raise urllib.error.HTTPError(url, 403, "signature expired", {}, io.BytesIO())
            original_download(url, path)

        with patch.object(self.backend, "poll", side_effect=rotated_url), patch.object(self.backend, "download", side_effect=transfer):
            self.assertEqual(self.run_runtime(), 0)
        self.assertEqual(len(self.backend.submits), 1)
        self.assertEqual(self.backend.polls, ["task-1", "task-1"])
        self.assertEqual(self.backend.downloads, ["https://video.invalid/expired", "https://video.invalid/fresh"])
        self.assertEqual(self.ledger()["jobs"]["S0"]["submit_attempts"], 1)

    def test_download_resume_does_not_submit_again(self):
        self.args.max_active = 1
        self.backend.download_errors = 2
        self.assertEqual(self.run_runtime(), 3)
        ledger = self.ledger()
        self.assertEqual(ledger["jobs"]["S0"]["status"], "refreshing_download")
        self.assertEqual(ledger["jobs"]["S0"]["download_errors"], 2)
        self.assertTrue(ledger["jobs"]["S0"]["remote_completed"])
        self.assertEqual(self.run_runtime(), 0)
        self.assertEqual(len(self.backend.submits), 1)

    def test_explicit_failure_retries_up_to_four_and_keeps_history(self):
        self.backend.fail_tasks = {f"task-{x}" for x in range(1, 10)}
        self.assertEqual(self.run_runtime(), 2)
        self.assertEqual(len(self.backend.submits), 4)
        self.assertEqual(self.run_runtime(), 2)
        self.assertEqual(len(self.backend.submits), 4)
        self.assertEqual(len(self.ledger()["jobs"]["S0"]["attempt_history"]), 4)

    def test_candidate_bound_qa_retry_is_idempotent_and_preserves_files(self):
        self.assertEqual(self.run_runtime(), 0)
        first = Path(self.ledger()["jobs"]["S0"]["result_file"])
        self.reject()
        self.assertEqual(self.run_runtime(), 0)
        second = Path(self.ledger()["jobs"]["S0"]["result_file"])
        self.assertNotEqual(first, second)
        self.assertTrue(first.is_file() and second.is_file())
        self.assertEqual(self.run_runtime(), 0)
        self.assertEqual(len(self.backend.submits), 2)

    def test_wrong_candidate_cannot_authorize_qa_retry(self):
        self.assertEqual(self.run_runtime(), 0)
        self.reject()
        payload = json.loads(self.args.retry_rejected.read_text())
        payload["rejections"][0]["task_id"] = "wrong-candidate"
        self.args.retry_rejected.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.run_runtime()
        self.assertEqual(len(self.backend.submits), 1)

    def test_microprint_drift_cannot_authorize_paid_retry(self):
        self.assertEqual(self.run_runtime(), 0)
        self.reject()
        payload = json.loads(self.args.retry_rejected.read_text())
        payload["rejections"][0]["reason"] = "tiny ingredient text shifted"
        payload["rejections"][0]["failure_causes"] = ["microprint_drift"]
        self.args.retry_rejected.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "nonblocking"):
            self.run_runtime()
        self.assertEqual(len(self.backend.submits), 1)

    def test_hash_binding_and_evidence_gate_before_network(self):
        self.write_jobs(1, gate_rejected=True)
        with self.assertRaisesRegex(ValueError, "Evidence gate"):
            self.run_runtime()
        self.assertFalse(self.backend.submits or self.backend.uploads)
        self.write_jobs(1)
        self.assertEqual(self.run_runtime(), 0)
        self.ref.write_bytes(b"different product reference at same path")
        with self.assertRaisesRegex(ValueError, "content changed"):
            self.run_runtime()
        self.assertEqual(len(self.backend.submits), 1)
        self.reject()
        self.assertEqual(self.run_runtime(), 0)
        self.assertEqual(len(self.backend.uploads), 2)

    def test_ready_manifest_can_append_without_repaying_completed_jobs(self):
        self.write_jobs(3)
        ready = self.root / "ready.json"
        ready.write_text(json.dumps({"job_ids": ["S0"]}))
        self.args.ready_jobs = ready
        self.assertEqual(self.run_runtime(), 0)
        ready.write_text(json.dumps({"job_ids": ["S1", "S2"]}))
        self.assertEqual(self.run_runtime(), 0)
        self.assertEqual(len(self.backend.submits), 3)
        self.assertEqual(len(self.backend.uploads), 1)
        self.assertEqual(len(self.ledger()["jobs"]), 3)

    def test_new_ready_batch_also_recovers_previously_accepted_task(self):
        self.write_jobs(2)
        ready = self.root / "ready.json"
        ready.write_text(json.dumps({"job_ids": ["S0"]}))
        self.args.ready_jobs = ready
        self.backend.poll_errors = 2
        self.assertEqual(self.run_runtime(), 3)
        ready.write_text(json.dumps({"job_ids": ["S1"]}))
        self.assertEqual(self.run_runtime(), 0)
        self.assertEqual(len(self.backend.submits), 2)
        self.assertTrue(all(s["status"] == "completed" for s in self.ledger()["jobs"].values()))

    def test_watch_admits_new_job_before_first_job_completes(self):
        self.args.watch_manifest = True
        self.args.idle_exit_seconds = 1
        self.args.close_queue = self.root / "queue.closed"
        self.backend.hold_tasks.add("task-1")
        results, errors = [], []

        def runner():
            try:
                results.append(self.run_runtime())
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=runner)
        thread.start()
        deadline = time.monotonic() + 3
        while len(self.backend.polls) < 1 and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(self.backend.polls)
        runtime.atomic_json(self.manifest, {"jobs": [dict(id=f"S{x}", duration=6, prompt=f"prompt {x}",
            reference_assets=[str(self.ref)]) for x in range(2)]})
        while len(self.backend.submits) < 2 and time.monotonic() < deadline:
            time.sleep(.01)
        admitted_while_first_active = len(self.backend.submits) == 2 and "task-1" in self.backend.hold_tasks
        while not any(name == "downloaded" and fields["job"] == "S1" for name, fields in self.helpers.events) and time.monotonic() < deadline:
            time.sleep(.01)
        downloaded_while_first_active = any(name == "downloaded" and fields["job"] == "S1" for name, fields in self.helpers.events) and "task-1" in self.backend.hold_tasks
        self.backend.hold_tasks.clear()
        self.args.close_queue.touch()
        thread.join(3)
        self.assertFalse(thread.is_alive(), "watch scheduler did not honor close-queue")
        self.assertFalse(errors)
        self.assertTrue(admitted_while_first_active)
        self.assertTrue(downloaded_while_first_active)
        self.assertEqual(results, [0])
        self.assertTrue(any(name == "jobs_admitted" for name, _ in self.helpers.events))

    def test_watch_empty_queue_exits_after_finite_idle(self):
        self.args.watch_manifest = True
        self.args.idle_exit_seconds = .1
        runtime.atomic_json(self.manifest, {"jobs": []})
        start = time.monotonic()
        self.assertEqual(self.run_runtime(), 0)
        self.assertLess(time.monotonic() - start, 1)
        self.assertFalse(self.backend.submits)

    def test_http_gateway_errors_remain_ambiguous_and_clear_rejections_are_distinct(self):
        helper = SimpleNamespace(API_ROOT="https://offline.invalid/v1", task_id=lambda result: result.get("task_id"))
        backend = runtime.Backend(helper, "test-secret", self.args)
        for status in (408, 409, 500, 502, 503, 504):
            error = urllib.error.HTTPError("https://offline.invalid", status, "gateway", {}, io.BytesIO(b"upstream"))
            with patch.object(runtime.urllib.request, "urlopen", side_effect=error):
                with self.assertRaises(RuntimeError) as raised:
                    backend.submit({"prompt": "test"})
                self.assertNotIsInstance(raised.exception, runtime.ExplicitSubmissionFailure)
        error = urllib.error.HTTPError("https://offline.invalid", 422, "invalid", {}, io.BytesIO(b"invalid prompt"))
        with patch.object(runtime.urllib.request, "urlopen", side_effect=error):
            with self.assertRaises(runtime.ExplicitSubmissionFailure):
                backend.submit({"prompt": "test"})
        error = urllib.error.HTTPError("https://offline.invalid", 429, "limited", {}, io.BytesIO(b"try later"))
        with patch.object(runtime.urllib.request, "urlopen", side_effect=error):
            with self.assertRaises(runtime.SubmissionRateLimited):
                backend.submit({"prompt": "test"})

    def test_video_generation_defaults_to_x100_minimax_h3_768p_and_blocks_apimart(self):
        parsed = workflow.parser().parse_args(["generate", str(self.manifest), "--run", str(self.args.run)])
        self.assertEqual(parsed.channel, "x100")
        self.assertEqual(parsed.x100_model, "100x-minimax-h3")
        self.assertEqual(parsed.x100_line, "standard")
        self.assertEqual(parsed.x100_resolution, "768P")
        with self.assertRaises(SystemExit):
            workflow.parser().parse_args(["generate", str(self.manifest), "--run", str(self.args.run), "--channel", "apimart"])
        self.args.channel = "apimart"
        with self.assertRaisesRegex(ValueError, "locked to 100x"):
            self.run_runtime()
        self.args.channel = "x100"
        with patch.object(runtime, "_load_x100_module", return_value=SimpleNamespace()):
            x100_backend = runtime.X100Backend(self.helpers, SimpleNamespace())
        self.assertEqual(x100_backend.model, "100x-minimax-h3")
        self.assertEqual(x100_backend.line, "standard")
        self.assertEqual(x100_backend.resolution_override, "768P")


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.ffmpeg, cls.ffprobe = workflow.media_tools(False)
        except ValueError as exc:
            raise unittest.SkipTest(str(exc))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="fallback-render-")
        self.root = Path(self.tmp.name)
        self.source, self.replacement = self.root / "source.mp4", self.root / "safe.mp4"
        for target, color, duration in ((self.source, "blue", 2), (self.replacement, "green", 1)):
            subprocess.run([self.ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                            f"color=c={color}:size=160x240:rate=12:duration={duration}",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(target)], check=True)
        self.plan_path = self.root / "edit-plan.json"
        self.output = self.root / "final.mp4"

    def tearDown(self):
        self.tmp.cleanup()

    def render(self, status, **fields):
        plan = {"source_video": str(self.source), "replacements": [{"id": "S01", "qa_status": status,
            "source_start": .5, "source_end": 1.5, "generated_file": str(self.replacement), **fields}]}
        runtime.atomic_json(self.plan_path, plan)
        args = argparse.Namespace(plan=self.plan_path, output=self.output, fetch_media_tools=False)
        workflow.render(args)
        return json.loads(self.output.with_suffix(".report.json").read_text())

    def test_ordinary_approved_render_retains_frame_count(self):
        report = self.render("approved")
        self.assertEqual(report["output_probe"]["frames"], 24)
        self.assertEqual(report["replacements"][0]["qa_status"], "approved")

    def test_eof_single_frame_conflict_replaces_only_actual_last_frame(self):
        report = self.render("approved", source_start=23 / 12, source_end=2.0)
        self.assertEqual(report["output_probe"]["frames"], 24)
        self.assertEqual(report["replacements"][0]["source_start_frame"], 23)
        self.assertEqual(report["replacements"][0]["source_end_frame"], 24)
        pixels = subprocess.run([self.ffmpeg, "-hide_banner", "-loglevel", "error",
            "-i", str(self.output), "-vf", "scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            check=True, capture_output=True).stdout
        self.assertEqual(len(pixels), 24 * 3)
        for index in range(23):
            red, green, blue = pixels[index * 3:index * 3 + 3]
            self.assertGreater(blue, max(red, green) + 100)
        red, green, blue = pixels[-3:]
        self.assertGreater(green, max(red, blue) + 60)

    def test_single_target_frame_can_select_single_generated_frame(self):
        report = self.render("approved", source_start=23 / 12, source_end=2.0,
                             generated_start=.5, generated_end=7 / 12)
        self.assertEqual(report["output_probe"]["frames"], 24)

if __name__ == "__main__":
    unittest.main()
