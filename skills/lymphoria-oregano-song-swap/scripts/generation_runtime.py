"""Recoverable per-run Seedance scheduling. Network errors never re-submit accepted tasks.

Called by workflow.generate(args, helpers); helpers is the workflow module. The
Backend implementation can be injected for offline tests.  APIMART account-wide
capacity is provider-managed; separate runs never share a local admission cap.
"""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from runtime_state import atomic_json, file_sha256, record_event
from portable_lock import exclusive_file_lock, LockBusyError


class ExplicitSubmissionFailure(RuntimeError):
    """Provider explicitly rejected a request; no accepted task is known."""


class SubmissionRateLimited(ExplicitSubmissionFailure):
    """Provider rejected admission before accepting a paid generation task."""


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


@contextmanager
def run_lock(run):
    """Only one scheduler may mutate or submit for the same run at a time."""
    path = run / ".generation-runtime.lock"
    try:
        with exclusive_file_lock(path):
            yield
    except LockBusyError as exc:
        raise ValueError("This run already has an active generation scheduler") from exc


class Backend:
    def __init__(self, helpers, key, args):
        self.helpers, self.key, self.args = helpers, key, args

    def upload(self, path):
        path = Path(path)
        if path.suffix.lower() == ".mp4":
            return self.helpers.upload_video(path, self.key)
        return self.helpers.upload_image(path, self.key)

    def submit(self, payload):
        request = urllib.request.Request(self.helpers.API_ROOT + "/videos/generations",
            data=json.dumps(payload, ensure_ascii=False).encode(), method="POST",
            headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=240) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:2000]
            # Gateways may return 408/5xx after the upstream accepted the POST.
            if exc.code == 429:
                raise SubmissionRateLimited(f"HTTP 429: {detail}") from exc
            if exc.code in {400, 401, 402, 403, 404, 413, 415, 422}:
                raise ExplicitSubmissionFailure(f"HTTP {exc.code}: {detail}") from exc
            raise RuntimeError(f"Ambiguous submission HTTP {exc.code}: {detail}") from exc
        identifier = self.helpers.task_id(result)
        if not identifier:
            # HTTP success without a task id is also ambiguous, never safe to re-POST.
            raise RuntimeError("Submission response has no task id; reconciliation is required")
        return {"task_id": str(identifier), "response": result}

    def poll(self, identifier):
        request = urllib.request.Request(self.helpers.API_ROOT + "/tasks/" +
            urllib.parse.quote(identifier, safe="") + "?language=zh",
            headers={"Authorization": "Bearer " + self.key})
        return self.helpers.request_json(request, 90)

    def download(self, url, path):
        request = urllib.request.Request(url, headers={"User-Agent": "Codex-Replace-Product/4.1"})
        with urllib.request.urlopen(request, timeout=300) as response, Path(path).open("wb") as handle:
            shutil.copyfileobj(response, handle, 1024 * 1024)
            handle.flush()
            os.fsync(handle.fileno())

    def validate(self, path):
        _, ffprobe = self.helpers.media_tools(getattr(self.args, "fetch_media_tools", False))
        info = self.helpers.probe(path, ffprobe)
        if info["duration"] <= 0 or info["frames"] < 1 or info["width"] < 1 or info["height"] < 1:
            raise ValueError("Downloaded media has no usable video frames")
        return info


def _load_x100_module():
    node_bin = Path.home() / ".local" / "node22" / "bin"
    if node_bin.is_dir() and str(node_bin) not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = f"{node_bin}{os.pathsep}{os.environ.get('PATH', '')}"
    candidates = [Path(__file__).resolve().parent]
    if os.environ.get("X100_CLIENT_DIR"):
        candidates.insert(0, Path(os.environ["X100_CLIENT_DIR"]).expanduser())
    candidates += sorted(Path.home().glob(".*/skills/ai-song-ad/scripts"))
    for folder in candidates:
        if (folder / "x100.py").is_file():
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
            import x100  # noqa: E402
            return x100
    raise RuntimeError("100x client x100.py not found; set X100_CLIENT_DIR")


class X100Backend:
    """100x channel backend (default 100x-minimax-h3 standard 768P; external APIMART is disabled for video)."""

    def __init__(self, helpers, args, model=None, line=None, resolution=None):
        self.helpers = helpers
        self.args = args
        self.model = str(model or getattr(args, "x100_model", None) or os.environ.get("REPLACE_PRODUCT_X100_MODEL") or "100x-minimax-h3").strip()
        self.line = str(line or getattr(args, "x100_line", None) or os.environ.get("REPLACE_PRODUCT_X100_LINE") or "standard").strip()
        default_res = "768P" if self.model == "100x-minimax-h3" else ""
        self.resolution_override = str(resolution or getattr(args, "x100_resolution", None) or os.environ.get("REPLACE_PRODUCT_X100_RESOLUTION") or default_res).strip()
        self.x100 = _load_x100_module()
        self._client = None
        self._lock = threading.Lock()

    def _get_client(self):
        with self._lock:
            if self._client is None:
                self._client = self.x100.Client()
            return self._client

    def close(self):
        with self._lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None

    def upload(self, path):
        path = Path(path).resolve()
        seconds = None
        if path.suffix.lower() == ".mp4":
            _, ffprobe = self.helpers.media_tools(getattr(self.args, "fetch_media_tools", False))
            info = self.helpers.probe(path, ffprobe)
            seconds = float(info["duration"])
            if path.stat().st_size > 20 * 1024 * 1024:
                raise ExplicitSubmissionFailure(f"100x upload limit is 20 MB; {path.name} is {path.stat().st_size / 1e6:.1f} MB")
        return self.x100.upload(path, seconds)

    def submit(self, payload):
        client = self._get_client()
        # Keep exact order: @视频1 first, then @图片1..N.
        references = list(payload.get("video_urls") or []) + list(payload.get("image_urls") or [])
        resolution = str(self.resolution_override or payload.get("resolution", "768P")).upper()
        aspect_ratio = str(payload.get("size", "9:16"))
        qargs = {
            "model": self.model,
            "prompt": str(payload["prompt"]),
            "mode": "reference",
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "duration_seconds": int(payload["duration"]),
            "references": references,
            "line": self.line,
        }
        idem_key = "rp_" + digest({
            "model": self.model,
            "line": self.line,
            "resolution": resolution,
            "prompt": qargs["prompt"],
            "references": references,
            "duration": qargs["duration_seconds"],
            "seed": payload.get("seed"),
        })[:40]
        entry = {"key": idem_key}
        try:
            self.x100.submit(client, "video", qargs, entry)
        except self.x100.X100Error as exc:
            code = str(getattr(exc, "code", "")).upper()
            if "RATE" in code or "429" in str(exc):
                raise SubmissionRateLimited(str(exc)) from exc
            if any(tok in code for tok in ("INSUFFICIENT", "BALANCE", "BUDGET", "VALIDATION", "INVALID", "UNAVAILABLE", "MODERATION", "NSFW", "FORBIDDEN", "UNAUTHORIZED")):
                raise ExplicitSubmissionFailure(str(exc)) from exc
            raise RuntimeError(f"Ambiguous 100x submission ({code}): {exc}") from exc
        identifier = entry.get("task_id")
        if not identifier:
            raise RuntimeError("100x submission response has no task_id; reconciliation is required")
        return {
            "task_id": str(identifier),
            "response": {"provider": "x100", "model": self.model, "line": self.line, "resolution": resolution,
                         "quote_id": entry.get("quote_id"), "credits": entry.get("credits"),
                         "submit_resp": entry.get("submit_resp")},
        }

    def poll(self, identifier):
        client = self._get_client()
        try:
            task = client.task(identifier)
        except self.x100.X100Error as exc:
            if str(getattr(exc, "code", "")).upper() == "100X_GENERATION_FAILED":
                return {"data": {"status": "failed", "error": str(exc)}}
            raise
        st = str(task.get("status", "")).lower()
        credits = task.get("credits")
        if st in self.x100.DONE:
            urls = self.x100.output_urls(task)
            videos = [{"url": urls[0]}] if urls else []
            return {"data": {"status": "completed", "result": {"videos": videos},
                             "credits_cost": credits, "cost": credits, "raw": task}}
        if st in self.x100.FAILED:
            return {"data": {"status": "failed", "error": task.get("error") or task,
                             "credits_cost": credits, "cost": credits}}
        return {"data": {"status": "processing", "progress": task.get("progress"), "raw": task}}

    def download(self, url, path):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        # media.mjs opens O_EXCL, so download to a fresh unique filename first.
        tmp = target.parent / f".{target.stem}.{uuid.uuid4().hex[:8]}.x100.mp4"
        try:
            self.x100.download(url, tmp)
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def validate(self, path):
        _, ffprobe = self.helpers.media_tools(getattr(self.args, "fetch_media_tools", False))
        info = self.helpers.probe(path, ffprobe)
        if info["duration"] <= 0 or info["frames"] < 1 or info["width"] < 1 or info["height"] < 1:
            raise ValueError("Downloaded media has no usable video frames")
        return info


def job_binding(job):
    """Bind prompts, reviewed evidence and reference bytes, not just filenames."""
    assets = set()
    for field in ("reference_assets", "review_frame_assets", "person_reference_assets",
                  "scene_reference_assets", "product_reference_assets"):
        assets.update(job.get(field, []))
    for field in ("target_clip", "gemini_prompt_file", "gpt_review_file", "reference_video", "reference_video_receipt", "prompt_skeleton"):
        if job.get(field):
            assets.add(job[field])
    return digest({"job": job, "files": {str(Path(p).resolve()): file_sha256(Path(p))
                                        for p in sorted(assets)}})


def uploaded_files(job):
    """Reference video (if any) first, then the product photos; videos go to video_urls, images to image_urls."""
    return ([job["reference_video"]] if job.get("reference_video") else []) + list(job.get("reference_assets", []))


VIDEO_URL_MAX_AGE = 2 * 86400   # APIMART keeps uploaded videos 3 days


def read_rejections(path):
    if not path:
        return []
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    items = payload.get("rejections", []) if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        raise ValueError("retry-rejected must be an array or an object with rejections")
    for item in items:
        if not isinstance(item, dict) or not all(k in item for k in ("job_id", "task_id", "attempt", "reason", "failure_causes")):
            raise ValueError("Each rejection requires job_id, task_id, attempt, reason and failure_causes")
        if not str(item["reason"]).strip():
            raise ValueError("QA rejection reason must not be empty")
        causes = item.get("failure_causes")
        if not isinstance(causes, list) or not causes or any(not str(value).strip() for value in causes):
            raise ValueError("QA rejection failure_causes must be a non-empty string array")
        allowed = {"competitor_residue", "core_product_identity", "product_scale", "product_form",
                   "physical_action", "person_scene", "unwanted_overlay", "screen_reconstruction",
                   "microprint_drift", "other_blocking"}
        unknown = set(map(str, causes)) - allowed
        if unknown:
            raise ValueError(f"Unsupported QA failure_causes: {sorted(unknown)}")
        if set(map(str, causes)) <= {"microprint_drift"}:
            raise ValueError("Microprint drift is nonblocking and cannot authorize another paid generation")
    return items


def rejection_key(item):
    # A second reason for the same candidate must not authorize another retry.
    return digest([str(item["job_id"]), str(item["task_id"]), int(item["attempt"])])


def load_ready(args, helpers, resume_ids=()):
    path = Path(args.manifest).resolve()
    raw = path.read_bytes()
    manifest = json.loads(raw)
    jobs = manifest.get("jobs", [])
    if not isinstance(jobs, list):
        raise ValueError("generation manifest jobs must be an array")
    if not jobs and not getattr(args, "watch_manifest", False):
        raise ValueError("generation manifest has no jobs")
    ids = [str(job["id"]) for job in jobs]
    if len(ids) != len(set(ids)):
        raise ValueError("generation manifest has duplicate job ids")
    ready_path = getattr(args, "ready_jobs", None)
    if ready_path:
        ready = json.loads(Path(ready_path).read_text(encoding="utf-8"))
        ready = ready.get("job_ids") if isinstance(ready, dict) else ready
        if not isinstance(ready, list) or any(not isinstance(x, str) for x in ready):
            raise ValueError("ready-jobs must contain a job_ids string array")
        unknown = set(ready) - set(ids)
        if unknown:
            raise ValueError("Unknown ready job ids: " + ", ".join(sorted(unknown)))
        required = set(ready) | set(resume_ids)
        if set(resume_ids) - set(ids):
            raise ValueError("The manifest must retain unfinished jobs for safe resume")
        jobs = [job for job in jobs if str(job["id"]) in required]
    if jobs:
        helpers.validate_generation_manifest(manifest, path, jobs)
    for job in jobs:
        duration = job.get("duration")
        if isinstance(duration, bool) or int(duration) != duration or not 4 <= int(duration) <= 15:
            raise ValueError(f"{job['id']}: duration must be an integer from 4 to 15")
    return {str(job["id"]): job for job in jobs}, hashlib.sha256(raw).hexdigest()


def generate(args, helpers=None, *, backend=None):
    """Run all currently ready jobs. Append ready jobs to the manifest and rerun.

    Return 0 when generated candidates are complete, 2 for exhausted generation
    failures, and 3 when submission reconciliation or transport recovery is needed.
    Completed means downloaded and decoded, not approved by visual QA.
    """
    if helpers is None:
        import workflow as helpers
    if not getattr(args, "allow_submit", False):
        raise ValueError("Paid submission not authorized")
    max_active = int(getattr(args, "max_active", 8))
    legacy_workers = getattr(args, "network_workers", None)
    lane_limits = ({kind: int(legacy_workers) for kind in ("upload", "submit", "poll", "download")}
                   if legacy_workers is not None else {
                       "upload": int(getattr(args, "upload_workers", 8)),
                       "submit": int(getattr(args, "submit_workers", 12)),
                       "poll": int(getattr(args, "poll_workers", 16)),
                       "download": int(getattr(args, "download_workers", 4)),
                   })
    retries = int(getattr(args, "max_retries", 3))
    if (not 1 <= max_active <= 600 or not 0 <= retries <= 3 or
            any(not 1 <= value <= 32 for value in lane_limits.values())):
        raise ValueError("max-active must be 1..600 per run, each network lane 1..32 and max-retries 0..3")
    idle_exit = float(getattr(args, "idle_exit_seconds", 30))
    if not 0 <= idle_exit <= 3600:
        raise ValueError("idle-exit-seconds must be finite and between 0 and 3600")
    run = Path(args.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    with run_lock(run):
        return _run(args, helpers, run, max_active, lane_limits, 1 + retries, backend)


def _run(args, helpers, run, max_active, lane_limits, max_attempts, backend):
    ledger_path = run / "generation-ledger.json"
    prior = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else None
    resume_ids = [job_id for job_id, state in (prior or {}).get("jobs", {}).items()
                  if state.get("status") not in {"completed", "failed_final"}]
    jobs, manifest_hash = load_ready(args, helpers, resume_ids)
    rejections = read_rejections(getattr(args, "retry_rejected", None))
    ledger = prior if prior is not None else {
        "schema_version": 2, "model": helpers.MODEL, "manifest": str(Path(args.manifest).resolve()),
        "manifest_hashes": [], "assets": {}, "jobs": {}, "applied_rejections": [],
        "retry_policy": {"max_attempts": max_attempts}}
    if ledger.get("schema_version") != 2:
        raise ValueError("Legacy generation ledger requires explicit migration; do not re-submit its tasks")
    if ledger.get("model") != helpers.MODEL:
        raise ValueError("Ledger model mismatch")
    max_attempts = min(max_attempts, int(ledger["retry_policy"]["max_attempts"]), 4)
    channel = str(getattr(args, "channel", None) or os.environ.get("REPLACE_PRODUCT_GEN_CHANNEL") or "x100").strip().lower()
    if channel != "x100":
        raise ValueError(
            f"Unsupported video generation channel {channel!r}: video generation is locked to 100x (x100); "
            "external APIMART is disabled for video generation (only Suno audio grafting uses APIMART)"
        )
    key = ""
    account = "x100"
    if ledger.get("account_hash") not in (None, account):
        raise ValueError("This ledger belongs to a different generation channel/account")
    ledger["account_hash"] = account
    ledger["channel"] = "x100"
    backend = backend or X100Backend(helpers, args)
    applied = set(ledger.get("applied_rejections", []))
    pending_rejections = {}
    for rejection in rejections:
        token = rejection_key(rejection)
        if token in applied:
            continue
        job_id = str(rejection["job_id"])
        state = ledger["jobs"].get(job_id)
        if (job_id not in jobs or not state or state.get("status") != "completed" or
            str(state.get("task_id")) != str(rejection["task_id"]) or
            int(state.get("submit_attempts", 0)) != int(rejection["attempt"])):
            raise ValueError(f"{job_id}: QA rejection does not match the current completed candidate")
        if job_id in pending_rejections:
            raise ValueError(f"{job_id}: duplicate QA rejection")
        pending_rejections[job_id] = rejection
    # Bind all changes before submitting anything. An approved QA rejection may
    # bring a newly GPT-reviewed prompt; every attempt retains its own binding.
    for job_id, job in jobs.items():
        binding = job_binding(job)
        state = ledger["jobs"].get(job_id)
        if state and state.get("binding_hash") != binding and job_id not in pending_rejections:
            raise ValueError(f"{job_id}: manifest/evidence content changed; a candidate-bound QA rejection is required")
        if not state:
            state = {"status": "prepared", "submit_attempts": 0, "attempt_history": [], "binding_hash": binding}
            ledger["jobs"][job_id] = state
        if job_id in pending_rejections:
            rejection = pending_rejections[job_id]
            state["attempt_history"][-1]["qa"] = {"status": "rejected", "reason": rejection["reason"]}
            state["status"] = "prepared" if state["submit_attempts"] < max_attempts else "failed_final"
            state["binding_hash"] = binding
            state["qa_rejection"] = rejection
            ledger["applied_rejections"].append(rejection_key(rejection))
        # Interruption after POST preparation is ambiguous even if the process
        # died before sending. Conservative reconciliation prevents duplicates.
        if state.get("status") == "submitting":
            state["status"] = "submitted" if state.get("task_id") else "submission_unknown"
            state["last_error"] = "Interrupted during POST; reconcile the existing submission before continuing"
        if state.get("status") == "submission_unknown" and state.get("task_id"):
            state["status"] = "submitted"
        if state.get("status") in {"download_pending", "downloading", "refreshing_download", "completed"}:
            state["remote_completed"] = True
        if state.get("remote_completed") and state.get("status") in {"submitted", "processing"}:
            state["status"] = "refreshing_download"
        if state.get("status") == "downloading":
            state["status"] = "download_pending"
        state["poll_errors"] = 0
        state["download_errors"] = 0
        state.pop("transport_paused", None)
        state.pop("slot_key", None)  # obsolete pre-v5.5 cross-run admission field
        # Reuse only the exact already validated candidate; recover missing or
        # changed local files by downloading the same accepted task again.
        if state.get("status") == "completed":
            result_path = Path(state.get("result_file", ""))
            if not result_path.is_file() or file_sha256(result_path) != state.get("result_sha256"):
                state["status"] = "download_pending" if state.get("result_url") else "refreshing_download"
    if manifest_hash not in ledger["manifest_hashes"]:
        ledger["manifest_hashes"].append(manifest_hash)
    ledger["manifest_sha256"] = manifest_hash

    def save():
        atomic_json(ledger_path, ledger)

    def event(name, **fields):
        record_event(run, "generation", name, **fields)
        helpers.emit(name, **fields)

    def error_text(exc):
        text = str(exc)
        return (text.replace(key, "[redacted]") if key else text)[:2000]

    def current_attempt(state):
        return state["attempt_history"][-1]

    def set_failed(job_id, state, reason):
        current_attempt(state).update({"status": "failed", "error": reason})
        state["last_error"] = reason
        state["status"] = "prepared" if state["submit_attempts"] < max_attempts else "failed_final"
        event("task_failed", job=job_id, attempt=state["submit_attempts"], retrying=state["status"] == "prepared", error=reason)
    save()

    asset_paths, job_assets = {}, {}
    for job_id, job in jobs.items():
        values = []
        for path_text in uploaded_files(job):
            path = Path(path_text).resolve()
            content_hash = file_sha256(path)
            values.append(content_hash)
            asset_paths.setdefault(content_hash, path)
        job_assets[job_id] = values
    cache_path = getattr(args, "remote_asset_cache", None)
    cache_path = Path(cache_path).expanduser().resolve() if cache_path else None
    cache_ttl = float(getattr(args, "asset_cache_ttl_seconds", 21600))
    if cache_ttl < 0 or cache_ttl > 86400:
        raise ValueError("asset-cache-ttl-seconds must be 0..86400")

    def load_asset_cache():
        if not cache_path or not cache_path.is_file() or cache_ttl == 0:
            return {}
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if data.get("schema_version") != 1 or data.get("account_hash") != account:
                return {}
            now = time.time()
            return {content_hash: row for content_hash, row in data.get("assets", {}).items()
                    if isinstance(row, dict) and str(row.get("url", "")).startswith(("http://", "https://", "100x_asset_"))
                    and now-float(row.get("uploaded_at", 0)) <= cache_ttl}
        except (OSError, ValueError, TypeError):
            return {}

    def save_asset_cache():
        if not cache_path or cache_ttl == 0:
            return
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        lock = cache_path.with_suffix(cache_path.suffix + ".lock")
        with exclusive_file_lock(lock):
            existing = load_asset_cache()
            for content_hash, row in ledger["assets"].items():
                if content_hash in asset_paths and row.get("url"):
                    existing[content_hash] = {"url": row["url"], "uploaded_at": row.get("uploaded_at", time.time())}
            atomic_json(cache_path, {"schema_version": 1, "account_hash": account, "assets": existing})

    if not getattr(args, "refresh_uploads", False):
        for content_hash, row in load_asset_cache().items():
            if content_hash in asset_paths and content_hash not in ledger["assets"]:
                ledger["assets"][content_hash] = {**row, "sha256": content_hash,
                    "source_path": str(asset_paths[content_hash]), "cache_reused": True}
    if getattr(args, "refresh_uploads", False):
        for job_id in jobs:
            if ledger["jobs"][job_id]["status"] == "prepared":
                for content_hash in job_assets[job_id]:
                    ledger["assets"].pop(content_hash, None)
        save()

    poll_interval = max(0.0, float(getattr(args, "poll_seconds", 20)))
    transport_limit = max(1, int(getattr(args, "max_transport_retries", getattr(args, "max_poll_errors", 5))))
    upload_errors, upload_due, upload_blocked = {}, {}, set()
    futures = {}
    due = {}
    inflight = set()
    watch = bool(getattr(args, "watch_manifest", False))
    close_queue = getattr(args, "close_queue", None)
    idle_exit = float(getattr(args, "idle_exit_seconds", 30))
    idle_since, last_scan, queue_error = None, 0.0, None

    def queue_signature():
        paths = [Path(args.manifest)]
        if getattr(args, "ready_jobs", None):
            paths.append(Path(args.ready_jobs))
        values = []
        for path in paths:
            stat = path.stat()
            values.append((str(path), stat.st_mtime_ns, stat.st_size))
        return tuple(values)

    signature = queue_signature()

    def admit_queue():
        nonlocal manifest_hash
        unfinished = [job_id for job_id, state in ledger["jobs"].items()
                      if state["status"] not in {"completed", "failed_final"}]
        candidates, updated_hash = load_ready(args, helpers, unfinished)
        bindings = {job_id: job_binding(job) for job_id, job in candidates.items()}
        for job_id, binding in bindings.items():
            if job_id in ledger["jobs"] and ledger["jobs"][job_id]["binding_hash"] != binding:
                raise ValueError(f"{job_id}: hot manifest changed an existing job; stop and use candidate-bound QA retry")
        added = []
        # No admissions occur until the entire changed batch passes its gates.
        for job_id, job in candidates.items():
            if job_id not in ledger["jobs"]:
                ledger["jobs"][job_id] = {"status": "prepared", "submit_attempts": 0,
                    "attempt_history": [], "binding_hash": bindings[job_id]}
                added.append(job_id)
            if job_id not in jobs:
                jobs[job_id] = job
                hashes = []
                for value in uploaded_files(job):
                    path = Path(value).resolve()
                    content_hash = file_sha256(path)
                    hashes.append(content_hash)
                    asset_paths.setdefault(content_hash, path)
                job_assets[job_id] = hashes
        manifest_hash = updated_hash
        ledger["manifest_sha256"] = updated_hash
        if updated_hash not in ledger["manifest_hashes"]:
            ledger["manifest_hashes"].append(updated_hash)
        save()
        if added:
            event("jobs_admitted", jobs=added, manifest_sha256=updated_hash)
        return bool(added)

    def enqueue(executor, kind, identity, function, *params):
        token = (kind, identity)
        active_for_lane = sum(1 for current_kind, _ in inflight if current_kind == kind)
        if token in inflight or active_for_lane >= lane_limits[kind]:
            return False
        future = executor.submit(function, *params)
        futures[future] = token
        inflight.add(token)
        return True

    def obtain_file(url, target, expected_hash=None):
        target.parent.mkdir(parents=True, exist_ok=True)
        # A crash after atomic rename but before ledger commit is recoverable.
        if target.is_file() and (expected_hash is None or file_sha256(target) == expected_hash):
            info = backend.validate(target)
            return {"probe": info, "sha256": file_sha256(target)}
        temporary = target.with_name(target.name + ".part")
        backend.download(url, temporary)
        if not temporary.is_file() or temporary.stat().st_size <= 0:
            raise ValueError("Empty video download")
        info = backend.validate(temporary)
        content_hash = file_sha256(temporary)
        os.replace(temporary, target)
        return {"probe": info, "sha256": content_hash}

    # A single small global pool lets slow uploads starve task polling. Reserve a
    # logical lane for every transport type while keeping one shared executor.
    try:
      with ThreadPoolExecutor(max_workers=sum(lane_limits.values()), thread_name_prefix="seedance-network") as executor:
        while True:
            queue_closed = bool(close_queue and Path(close_queue).exists())
            if watch and (queue_closed or time.monotonic() - last_scan >= .1):
                last_scan = time.monotonic()
                try:
                    fresh_signature = queue_signature()
                    if fresh_signature != signature:
                        signature = fresh_signature
                        if admit_queue():
                            idle_since = None
                        queue_error = None
                except Exception as exc:
                    # A bad new batch must not stop polling already paid tasks.
                    message = error_text(exc)
                    if message != queue_error:
                        event("queue_update_rejected", error=message)
                    queue_error = message
            # Consume completions immediately; a downloaded event is ready for
            # independent visual QA while other candidates are still rendering.
            for future in [f for f in futures if f.done()]:
                kind, identity = futures.pop(future)
                inflight.remove((kind, identity))
                try:
                    result = future.result()
                    if kind == "upload":
                        ledger["assets"][identity] = {"url": str(result), "sha256": identity,
                            "uploaded_at": time.time(), "source_path": str(asset_paths[identity])}
                        save_asset_cache()
                        event("asset_uploaded", sha256=identity, asset=asset_paths[identity].name)
                    elif kind == "submit":
                        state = ledger["jobs"][identity]
                        identifier = result.get("task_id")
                        if not identifier:
                            raise RuntimeError("Submission response has no task id")
                        state.update({"status": "submitted", "task_id": str(identifier), "submit_response": result.get("response")})
                        current_attempt(state).update({"status": "submitted", "task_id": str(identifier)})
                        due[identity] = time.monotonic()
                        event("submitted", job=identity, task_id=str(identifier), attempt=state["submit_attempts"], max_attempts=max_attempts)
                    elif kind == "poll":
                        state = ledger["jobs"][identity]
                        data = result.get("data", result)
                        if not isinstance(data, dict):
                            raise ValueError("Unexpected provider task response")
                        status = str(data.get("status", "unknown")).lower()
                        state.update({"server_status": status, "progress": data.get("progress"), "latest": result})
                        if status == "completed":
                            state["remote_completed"] = True
                            url = helpers.video_url(data)
                            if not url:
                                raise ValueError("Completed task has no video URL; retry lookup of the same task")
                            state.update({"status": "download_pending", "result_url": url, "poll_errors": 0,
                                          "credits_cost": data.get("credits_cost"), "cost": data.get("cost")})
                            current_attempt(state).update({"status": "provider_completed", "credits_cost": data.get("credits_cost"), "cost": data.get("cost")})
                            due[identity] = time.monotonic()
                        elif state.get("remote_completed"):
                            # An expired download is not permission to render again.
                            raise ValueError(f"Previously completed task URL refresh returned {status}; retry the same task")
                        elif status in {"failed", "error", "cancelled", "canceled"}:
                            state["poll_errors"] = 0
                            current_attempt(state).update({"credits_cost": data.get("credits_cost"), "cost": data.get("cost")})
                            set_failed(identity, state, error_text(data.get("error") or data))
                        else:
                            state["poll_errors"] = 0
                            state["status"] = "processing"
                            due[identity] = time.monotonic() + poll_interval
                    else:
                        state = ledger["jobs"][identity]
                        state.update({"status": "completed", "result_sha256": result["sha256"], "probe": result["probe"], "download_errors": 0})
                        current_attempt(state).update({"status": "completed", "result_file": state["result_file"], "result_sha256": result["sha256"]})
                        save()
                        event("downloaded", job=identity, task_id=state["task_id"], attempt=state["submit_attempts"], file=state["result_file"], qa_status="pending")
                except Exception as exc:
                    message = error_text(exc)
                    if kind == "upload":
                        upload_errors[identity] = upload_errors.get(identity, 0) + 1
                        if upload_errors[identity] >= transport_limit:
                            upload_blocked.add(identity)
                        upload_due[identity] = time.monotonic() + min(60, max(poll_interval, .05) * 2 ** min(upload_errors[identity]-1, 4))
                        event("upload_error", sha256=identity, count=upload_errors[identity], error=message)
                    elif kind == "submit":
                        state = ledger["jobs"][identity]
                        if isinstance(exc, SubmissionRateLimited):
                            state["rate_limit_errors"] = state.get("rate_limit_errors", 0) + 1
                            current_attempt(state).update({"status": "not_submitted_rate_limited", "error": message})
                            state["transport_events"] = [*state.get("transport_events", []), {
                                "event": "rate_limited", "error": message, "at": time.time()}][-50:]
                            state["attempt_history"].pop()
                            state["submit_attempts"] -= 1
                            state.update({"status": "prepared", "last_error": message})
                            if state["rate_limit_errors"] >= transport_limit:
                                state["transport_paused"] = True
                            else:
                                due[identity] = time.monotonic() + max(1.0, poll_interval)
                            event("submission_rate_limited", job=identity,
                                  count=state["rate_limit_errors"], paid_attempt_consumed=False)
                        elif isinstance(exc, ExplicitSubmissionFailure):
                            set_failed(identity, state, message)
                        else:
                            state.update({"status": "submission_unknown", "last_error": message})
                            current_attempt(state).update({"status": "submission_unknown", "error": message})
                            # Treat as active in this run: the provider might be rendering.
                            event("submission_unknown", job=identity, attempt=state["submit_attempts"], error=message)
                    else:
                        state = ledger["jobs"][identity]
                        counter = "poll_errors" if kind == "poll" else "download_errors"
                        state[counter] = state.get(counter, 0) + 1
                        # Refresh presigned URLs by querying the same task, without
                        # losing the download retry counter or reserving a new slot.
                        state["status"] = "refreshing_download" if kind == "download" or state.get("remote_completed") else "processing"
                        state["last_error"] = message
                        if state[counter] >= transport_limit:
                            state["transport_paused"] = True
                        due[identity] = time.monotonic() + min(60, max(poll_interval, .05) * 2 ** min(state[counter]-1, 4))
                        event(kind + "_error", job=identity, task_id=state["task_id"], count=state[counter], error=message)
                save()

            now = time.monotonic()
            # Polling and downloads remain responsive even with many pending uploads.
            for job_id in jobs:
                state = ledger["jobs"][job_id]
                if state.get("transport_paused") or due.get(job_id, 0) > now:
                    continue
                if state["status"] in {"submitted", "processing", "refreshing_download"}:
                    enqueue(executor, "poll", job_id, backend.poll, state["task_id"])
                elif state["status"] == "download_pending":
                    if not state.get("result_url"):
                        state["status"] = "refreshing_download"
                        continue
                    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", job_id)[:60] + "-" + digest(job_id)[:8]
                    target = run / "generated" / safe_name / f"attempt-{state['submit_attempts']:03d}.mp4"
                    state["result_file"] = str(target)
                    if enqueue(executor, "download", job_id, obtain_file, state["result_url"], target, state.get("result_sha256")):
                        state["status"] = "downloading"
                        save()

            for job_id, job in jobs.items():
                state = ledger["jobs"][job_id]
                if (state["status"] != "prepared" or state.get("transport_paused") or due.get(job_id, 0) > now or
                        sum(1 for kind, _ in inflight if kind == "submit") >= lane_limits["submit"]):
                    continue
                if state["submit_attempts"] >= max_attempts:
                    state["status"] = "failed_final"
                    save()
                    continue
                missing = [h for h in job_assets[job_id] if h not in ledger["assets"]]
                if missing:
                    for content_hash in missing:
                        if content_hash not in upload_blocked and upload_due.get(content_hash, 0) <= now:
                            enqueue(executor, "upload", content_hash, backend.upload, asset_paths[content_hash])
                    continue
                active_in_this_run = sum(
                    1 for candidate in ledger["jobs"].values()
                    if candidate.get("status") in {"submitting", "submission_unknown", "submitted", "processing"}
                    and not candidate.get("remote_completed")
                )
                if active_in_this_run >= max_active:
                    continue
                attempt = int(state["submit_attempts"]) + 1
                # Recheck bytes immediately before the paid POST.
                try:
                    if job_binding(job) != state["binding_hash"]:
                        raise ValueError("Evidence changed during preparation")
                except Exception as exc:
                    state.update({"transport_paused": True, "last_error": error_text(exc)})
                    save()
                    continue
                stale = [h for h in job_assets[job_id] if asset_paths[h].suffix.lower() == ".mp4"
                         and time.time() - float(ledger["assets"][h].get("uploaded_at", 0)) > VIDEO_URL_MAX_AGE]
                if stale:
                    for content_hash in stale:
                        ledger["assets"].pop(content_hash, None)
                    save()
                    continue
                videos = [ledger["assets"][h]["url"] for h in job_assets[job_id] if asset_paths[h].suffix.lower() == ".mp4"]
                payload = {"model": helpers.MODEL, "prompt": str(job["prompt"]),
                    "image_urls": [ledger["assets"][h]["url"] for h in job_assets[job_id] if asset_paths[h].suffix.lower() != ".mp4"],
                    "duration": int(job["duration"]), "size": job.get("size", "9:16"),
                    "resolution": job.get("resolution", "720p"), "generate_audio": False,
                    "return_last_frame": False, "seed": int(job.get("seed", 2026092900)) + attempt - 1,
                    "nsfw_check": True}
                if videos:
                    payload["video_urls"] = videos
                if not payload["image_urls"]:
                    payload.pop("image_urls")
                state.update({"status": "submitting", "submit_attempts": attempt,
                              "task_id": None, "request": {k: v for k, v in payload.items() if k not in {"image_urls", "video_urls"}}})
                for field in ("result_file", "result_sha256", "result_url", "transport_paused", "remote_completed"):
                    state.pop(field, None)
                state["attempt_history"].append({"attempt": attempt, "status": "submitting",
                    "binding_hash": state["binding_hash"], "manifest_sha256": manifest_hash,
                    "request": state["request"], "reference_sha256": job_assets[job_id]})
                save()  # Durable before POST: a crash must not cause re-submission.
                enqueue(executor, "submit", job_id, backend.submit, payload)

            selected_states = [ledger["jobs"][job_id] for job_id in jobs]
            if not futures:
                runnable = [state for state in selected_states if state["status"] not in {"completed", "failed_final", "submission_unknown"}
                            and not state.get("transport_paused")]
                runnable = [state for state in runnable if state["status"] != "prepared" or
                            not any(h in upload_blocked for j, s in ledger["jobs"].items() if s is state for h in job_assets.get(j, []))]
                if not runnable:
                    blocked = bool(queue_error) or any(state["status"] not in {"completed", "failed_final"} for state in selected_states)
                    failed = sum(state["status"] == "failed_final" for state in selected_states)
                    if watch and not queue_closed:
                        if idle_since is None:
                            idle_since = time.monotonic()
                        if time.monotonic() - idle_since < idle_exit:
                            time.sleep(min(.1, max(.01, idle_exit - (time.monotonic() - idle_since))))
                            continue
                    save()
                    event("generation_finished", completed=sum(state["status"] == "completed" for state in selected_states),
                          failed=failed, blocked=blocked, ledger=str(ledger_path), queue_error=queue_error)
                    return 3 if blocked else (2 if failed else 0)
                idle_since = None
            else:
                idle_since = None
            if futures:
                wait(tuple(futures), timeout=.25, return_when=FIRST_COMPLETED)
            else:
                time.sleep(min(1.0, max(.05, poll_interval)))
    finally:
        if hasattr(backend, "close"):
            backend.close()
