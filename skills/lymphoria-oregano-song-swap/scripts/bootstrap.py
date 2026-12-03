"""Prepare a private runtime and native credential store; never change system configuration."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import venv
import wave

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASR_MODELS = {"en": "small.en", "es": "small"}
IMPORTS = ("cv2", "onnxruntime", "jsonschema", "PIL", "static_ffmpeg", "keyring", "numpy", "faster_whisper", "ctranslate2")


class SetupError(RuntimeError):
    pass


def private_python(root):
    return root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, data):
    from runtime_state import atomic_json
    atomic_json(path, data)


def run(command, **kwargs):
    return subprocess.run(list(map(str, command)), check=True, **kwargs)


def private_environment():
    # Inherited pip target/prefix/user settings must not redirect a private install.
    env = {name: value for name, value in os.environ.items()
           if not name.startswith("PIP_") and name not in {"PYTHONHOME", "PYTHONPATH"}}
    env.update(PYTHONNOUSERSITE="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_REQUIRE_VIRTUALENV="1", PIP_CONFIG_FILE=os.devnull)
    return env


def ensure_venv(root, *, check_only=False):
    target, executable = root / ".venv", private_python(root)
    if not target.exists():
        if check_only:
            raise SetupError("Private runtime is not prepared; run scripts/bootstrap.py first")
        print("Preparing the skill's private Python environment...", flush=True)
        try:
            venv.EnvBuilder(with_pip=True).create(target)
        except (OSError, subprocess.SubprocessError) as exc:
            raise SetupError("Cannot create the private environment. Use a writable skill folder and Python with venv/ensurepip support") from exc
    if not executable.is_file():
        raise SetupError("Existing .venv has no usable Python; it was preserved. Environments cannot be copied between devices")
    try:
        result = run([executable, "-I", "-c", "import json,sys; print(json.dumps({'prefix':sys.prefix,'base':sys.base_prefix,'version':list(sys.version_info[:3])}))"],
                     capture_output=True, text=True, timeout=30)
        info = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise SetupError("Existing private Python cannot run on this device; it was preserved") from exc
    if Path(info["prefix"]).resolve() != target.resolve() or info["prefix"] == info["base"]:
        raise SetupError("Refusing dependency installation outside this skill's private virtual environment")
    if tuple(info["version"]) < (3, 10):
        raise SetupError("Python 3.10 or newer is required")
    return executable


def imports_ready(executable):
    code = "import importlib; " + "; ".join(f"importlib.import_module({name!r})" for name in IMPORTS)
    try:
        run([executable, "-I", "-c", code], capture_output=True, timeout=120, env=private_environment())
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def ensure_dependencies(root, executable, *, check_only=False):
    requirements = root / "requirements.txt"
    if not requirements.is_file():
        raise SetupError("Shared package is missing requirements.txt")
    signature = sha256(requirements)
    receipt = root / ".runtime" / "dependencies.json"
    prior = {}
    if receipt.is_file():
        try:
            prior = json.loads(receipt.read_text(encoding="utf-8"))
        except ValueError:
            pass
    ready = prior.get("requirements_sha256") == signature and imports_ready(executable)
    if not ready:
        if check_only:
            raise SetupError("Dependencies are incomplete or requirements changed; run scripts/bootstrap.py")
        print("Installing/verifying dependencies inside the private environment...", flush=True)
        try:
            run([executable, "-I", "-m", "pip", "--disable-pip-version-check", "install", "--no-input", "-r", requirements], env=private_environment())
        except (OSError, subprocess.SubprocessError) as exc:
            raise SetupError("Private installation failed. Check network access and compatible Python/OS/CPU wheels; no global packages were changed") from exc
        if not imports_ready(executable):
            raise SetupError("Native imports failed. CTranslate2 needs a supported OS/CPU; Windows may require Microsoft's Visual C++ runtime")
    try:
        run([executable, "-I", "-m", "pip", "check"], capture_output=True, text=True, env=private_environment(), timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        raise SetupError("Private dependencies have unresolved compatibility conflicts") from exc
    if not check_only:
        save_json(receipt, {"requirements_sha256": signature, "python": str(executable), "checked_at": time.time()})


def verify_assets(root):
    manifest_path = root / "assets" / "manifest.json"
    if not manifest_path.is_file():
        raise SetupError("Shared package is missing assets/manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SetupError("Invalid bundled asset manifest") from exc
    rows = manifest.get("files")
    if not isinstance(rows, list) or not rows:
        raise SetupError("Asset manifest requires a non-empty files array")
    files, fonts, roles, seen = [], [], set(), set()
    for row in rows:
        relative = Path(str(row.get("path", "")))
        target = (root / relative).resolve()
        expected, assigned = row.get("sha256", ""), row.get("roles", [])
        if relative.is_absolute() or not target.is_relative_to(root.resolve()) or target in seen:
            raise SetupError("Asset manifest has duplicate or out-of-package paths")
        if not isinstance(assigned, list) or not assigned or not all(isinstance(role, str) for role in assigned):
            raise SetupError(f"Asset roles are missing: {relative}")
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
            raise SetupError(f"Asset hash is missing: {relative}")
        if not target.is_file() or sha256(target) != expected.lower():
            raise SetupError(f"Bundled asset is missing or changed: {relative}")
        files.append(str(relative))
        seen.add(target)
        roles.update(assigned)
        if "timecode_font" in assigned:
            fonts.append(target)
    if not fonts:
        raise SetupError("Shared package must include a licensed font with role timecode_font")
    for filename in ("product-profile.json", "product/pouch-views.png", "product/pouch-hand-scale.png",
                     "product/softgels-hand.png", "nutrisecret-formula.png", "nutrisecret-product-detail-page.png"):
        if (root / "assets" / filename).resolve() not in seen:
            raise SetupError(f"Required fixed asset is not hash-verified by the manifest: {filename}")
    return {"manifest_sha256": sha256(manifest_path), "file_count": len(files), "files": files,
            "font": str(fonts[0]), "roles": sorted(roles)}


def font_information(path):
    from PIL import ImageFont
    try:
        family, style = ImageFont.truetype(str(path), 32).getname()
    except (OSError, ValueError) as exc:
        raise SetupError("Bundled timecode/audit font cannot be loaded") from exc
    return {"path": str(Path(path).resolve()), "family": family, "style": style}


def check_media(ffmpeg, ffprobe, font):
    try:
        filters = run([ffmpeg, "-hide_banner", "-filters"], capture_output=True, text=True, timeout=30).stdout
        encoders = run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=30).stdout
        if not re.search(r"(?m)^\s*\S+\s+drawtext\s", filters):
            raise SetupError("FFmpeg does not provide drawtext for source timecodes")
        if not re.search(r"(?m)^\s*\S+\s+libx264\s", encoders):
            raise SetupError("FFmpeg does not provide the libx264 video encoder")
        run([ffprobe, "-version"], capture_output=True, timeout=30)
        with tempfile.TemporaryDirectory(prefix="lymphloop-media-check-") as folder:
            work = Path(folder)
            (work / "fonts").mkdir()
            font_source = Path(font["path"])
            copied_font = "fonts/timecode" + font_source.suffix
            shutil.copyfile(font_source, work / copied_font)
            run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:size=160x240:rate=10:duration=0.2",
                 "-vf", f"drawtext=fontfile={copied_font}:text=F000000:fontsize=16:fontcolor=white:x=4:y=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "test.mp4"],
                cwd=work, capture_output=True, timeout=60)
            result = run([ffprobe, "-v", "error", "-show_streams", "-of", "json", work / "test.mp4"], capture_output=True, text=True, timeout=30)
            if not any(row.get("codec_type") == "video" for row in json.loads(result.stdout).get("streams", [])):
                raise SetupError("Media smoke test produced no video stream")
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise SetupError("FFmpeg/FFprobe failed the local timecode-and-video smoke test") from exc
    return {"ffmpeg": str(Path(ffmpeg).resolve()), "ffprobe": str(Path(ffprobe).resolve()), "drawtext": True, "libx264": True, "smoke_test": True}


def ensure_media(root, font, *, allow_download=True):
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if ffmpeg and ffprobe:
        try:
            return check_media(ffmpeg, ffprobe, font)
        except SetupError:
            pass
    try:
        from static_ffmpeg.run import get_or_fetch_platform_executables_else_raise, get_platform_dir
        suffix = ".exe" if os.name == "nt" else ""
        cache = Path(get_platform_dir())
        if not cache.resolve().is_relative_to((root / ".venv").resolve()):
            raise SetupError("Refusing FFmpeg downloads outside this skill's private environment")
        f1, f2 = cache / ("ffmpeg" + suffix), cache / ("ffprobe" + suffix)
        if f1.is_file() and f2.is_file():
            return check_media(str(f1), str(f2), font)
        if not allow_download:
            raise SetupError("Compatible FFmpeg is not cached; run bootstrap with network access")
        print("Preparing compatible private FFmpeg/FFprobe binaries...", flush=True)
        f1, f2 = get_or_fetch_platform_executables_else_raise()
        return check_media(str(f1), str(f2), font)
    except Exception as exc:
        if isinstance(exc, SetupError):
            raise
        raise SetupError("Could not prepare FFmpeg/FFprobe for this OS/CPU. Network access or a compatible binary build is required") from exc


def check_audio_decoder(decoder=None):
    """Exercise the real ASR decoder API; successful imports/model loading are insufficient."""
    try:
        if decoder is None:
            from faster_whisper.audio import decode_audio
            decoder = decode_audio
        fixture = io.BytesIO()
        with wave.open(fixture, "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes(b"\x00\x00" * 1600)
        fixture.seek(0)
        decoded = decoder(fixture, sampling_rate=16000)
        if len(decoded) != 1600:
            raise ValueError("Unexpected decoded sample count")
    except Exception as exc:
        raise SetupError("ASR audio decoder smoke test failed. Reinstall the bundled pinned dependencies; incompatible PyAV/faster-whisper versions cannot transcribe audio") from exc
    return True


def prepare_asr(root, model, *, allow_download=True):
    cache = root / ".runtime" / "models"
    try:
        import ctranslate2
        compute_types = sorted(ctranslate2.get_supported_compute_types("cpu"))
        if not compute_types:
            raise SetupError("CTranslate2 reports no supported CPU compute types")
        check_audio_decoder()
        from transcribe_audio import prefetch_model
        if allow_download:
            print(f"Preparing the public speech model ({model}); no user audio/video is uploaded...", flush=True)
            path = prefetch_model(model, cache)
        else:
            path = cache / model
            if not path.is_dir():
                raise SetupError("Speech model is not cached; run bootstrap with network access")
        from faster_whisper import WhisperModel
        compute = "int8" if "int8" in compute_types else "float32"
        loaded = WhisperModel(str(path), device="cpu", compute_type=compute, local_files_only=True)
        del loaded
    except Exception as exc:
        if isinstance(exc, SetupError):
            raise
        raise SetupError("Speech runtime/model preparation failed. Check download access, CTranslate2 OS/CPU support and Windows Visual C++ runtime availability") from exc
    return {"model": model, "cache": str(cache.resolve()), "path": str(Path(path).resolve()),
            "device": "cpu", "compute_type": compute, "load_verified": True,
            "decode_verified": True}


def prepare_asr_routes(root, models, *, allow_download=True):
    if models != DEFAULT_ASR_MODELS:
        raise SetupError("ASR routing must use small.en for English and small for Spanish")
    routes = {language: prepare_asr(root, model, allow_download=allow_download)
              for language, model in models.items()}
    return {"routing_authority": "gemini_source_language", "cache": routes["en"]["cache"],
            "routes": routes, "load_verified": all(row["load_verified"] for row in routes.values())}


def finish_setup(root, args):
    if Path(sys.prefix).resolve() != (root / ".venv").resolve():
        raise SetupError("Finishing setup requires this skill's private Python; run bootstrap normally")
    assets = verify_assets(root)
    font = font_information(Path(assets["font"]))
    media = ensure_media(root, font, allow_download=not args.check)
    asr = prepare_asr_routes(root, {"en": args.asr_model_en, "es": args.asr_model_es},
                             allow_download=not args.check)
    import credentials
    if not args.skip_credentials and not args.check:
        credentials.configure_all(non_interactive=args.non_interactive)
    credentials_status = {provider: None if args.skip_credentials else bool(credentials.read_saved(provider))
                          for provider in credentials.PROVIDERS}
    required_credentials_ready = (not args.skip_credentials and
                                  all(credentials_status[provider] for provider in credentials.REQUIRED_PROVIDERS))
    if not args.skip_credentials and not required_credentials_ready:
        raise SetupError("Official Gemini, Aiberm and APIMART keys are required; run bootstrap in your interactive terminal")
    report = {"schema_version": 1, "skill_root": str(root.resolve()), "python": str(private_python(root)), "platform": sys.platform,
        "machine": platform.machine(), "python_version": platform.python_version(), "requirements_sha256": sha256(root / "requirements.txt"),
        "assets": assets, "font": font, "media": media, "asr": asr, "credentials": credentials_status,
        "ready": required_credentials_ready, "paid_api_called": False, "credential_validity_checked": False,
        "credential_check_skipped": args.skip_credentials, "checked_at": time.time()}
    if not args.check:
        save_json(root / ".runtime" / "setup.json", report)
    print(json.dumps({"event": "setup_checked" if args.check else "setup_complete", "ready": report["ready"],
        "dependencies": True, "assets": assets["file_count"], "ffmpeg_drawtext_x264": True,
        "asr_models": {key: value["model"] for key, value in asr["routes"].items()},
        "credentials": credentials_status, "paid_api_called": False}, ensure_ascii=False), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-deps", action="store_true", help="Compatibility alias; full setup is now the default")
    parser.add_argument("--non-interactive", action="store_true", help="Fail instead of requesting missing keys")
    parser.add_argument("--skip-credentials", action="store_true", help="Prepare dependencies/assets only; no credential writes")
    parser.add_argument("--asr-model-en", default=DEFAULT_ASR_MODELS["en"])
    parser.add_argument("--asr-model-es", default=DEFAULT_ASR_MODELS["es"])
    parser.add_argument("--check", action="store_true", help="Local health check; no downloads, prompts or paid API")
    parser.add_argument("--finish-setup", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if sys.version_info < (3, 10):
        parser.error("Python 3.10+ is required to start this installer")
    try:
        if args.finish_setup:
            finish_setup(ROOT, args)
            return 0
        verify_assets(ROOT)
        executable = ensure_venv(ROOT, check_only=args.check)
        ensure_dependencies(ROOT, executable, check_only=args.check)
        command = [executable, ROOT / "scripts" / "bootstrap.py", "--finish-setup",
                   "--asr-model-en", args.asr_model_en, "--asr-model-es", args.asr_model_es]
        for flag, enabled in (("--non-interactive", args.non_interactive), ("--skip-credentials", args.skip_credentials), ("--check", args.check)):
            if enabled:
                command.append(flag)
        return subprocess.run(list(map(str, command)), env=private_environment()).returncode
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(f"Setup incomplete: {exc}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
