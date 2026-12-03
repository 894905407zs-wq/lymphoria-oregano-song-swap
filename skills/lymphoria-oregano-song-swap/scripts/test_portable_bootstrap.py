"""Offline portable setup tests. Downloads, installs and credential stores are mocked."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import warnings

import bootstrap
import credentials
import launch


class PortableSetupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="portable skill's ")
        self.root = Path(self.temp.name)
        self.rows = []
        self.root.joinpath("requirements.txt").write_text("example-package==1.0\n")
        for name in ("product-profile.json", "product/carton-views.jpg", "product/carton-hand-scale.jpg", "product/sealed-packet-hand.jpg", "product/opened-packet-hand.jpg",
                     "lymphloop-liquid-color.jpg", "lymphloop-product-detail-page.png", "fonts/Test.ttf"):
            path = self.root / "assets" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture-" + name.encode())
            self.rows.append({"path": "assets/" + name, "sha256": bootstrap.sha256(path),
                              "roles": ["timecode_font" if name.endswith("ttf") else "product_reference"]})
        bootstrap.save_json(self.root / "assets" / "manifest.json", {"schema_version": 1, "files": self.rows})

    def tearDown(self):
        self.temp.cleanup()

    def make_python(self):
        path = bootstrap.private_python(self.root)
        path.parent.mkdir(parents=True)
        path.touch()
        return path

    def test_asset_hashes_and_required_product_profile_are_verified(self):
        result = bootstrap.verify_assets(self.root)
        self.assertEqual(result["file_count"], 8)
        self.root.joinpath("assets/product/carton-views.jpg").write_bytes(b"different product")
        with self.assertRaisesRegex(bootstrap.SetupError, "missing or changed"):
            bootstrap.verify_assets(self.root)

    def test_outside_package_assets_are_rejected(self):
        self.rows[0]["path"] = "../outside.json"
        bootstrap.save_json(self.root / "assets/manifest.json", {"files": self.rows})
        with self.assertRaisesRegex(bootstrap.SetupError, "out-of-package"):
            bootstrap.verify_assets(self.root)

    def test_fresh_venv_creation_is_scoped_and_repeat_preserves_it(self):
        builder = Mock()
        builder.create.side_effect = lambda target: self.make_python()
        info = json.dumps({"prefix": str(self.root / ".venv"), "base": "/system", "version": [3, 12, 0]})
        with patch.object(bootstrap.venv, "EnvBuilder", return_value=builder), \
             patch.object(bootstrap, "run", return_value=SimpleNamespace(stdout=info)):
            self.assertEqual(bootstrap.ensure_venv(self.root), bootstrap.private_python(self.root))
            bootstrap.ensure_venv(self.root)
        builder.create.assert_called_once_with(self.root / ".venv")

    def test_refuses_global_interpreter_and_broken_existing_venv(self):
        self.make_python()
        info = json.dumps({"prefix": "/system", "base": "/system", "version": [3, 12, 0]})
        with patch.object(bootstrap, "run", return_value=SimpleNamespace(stdout=info)):
            with self.assertRaisesRegex(bootstrap.SetupError, "outside"):
                bootstrap.ensure_venv(self.root)

    def test_dependency_installs_are_private_and_cached(self):
        executable = self.make_python()
        with patch.object(bootstrap, "imports_ready", return_value=True), patch.object(bootstrap, "run") as execute:
            bootstrap.ensure_dependencies(self.root, executable)
            bootstrap.ensure_dependencies(self.root, executable)
        installs = [call for call in execute.call_args_list if "install" in call.args[0]]
        self.assertEqual(len(installs), 1)
        self.assertEqual(installs[0].args[0][0], executable)
        self.assertNotIn("--user", installs[0].args[0])
        self.assertEqual(installs[0].kwargs["env"]["PIP_REQUIRE_VIRTUALENV"], "1")

    def test_check_mode_never_installs_missing_dependencies(self):
        with patch.object(bootstrap, "run") as execute:
            with self.assertRaisesRegex(bootstrap.SetupError, "incomplete"):
                bootstrap.ensure_dependencies(self.root, bootstrap.private_python(self.root), check_only=True)
        execute.assert_not_called()

    def test_inherited_pip_settings_cannot_redirect_private_install(self):
        with patch.dict(os.environ, {"PIP_TARGET": "/outside", "PIP_USER": "true", "PYTHONPATH": "/other/runtime"}):
            env = bootstrap.private_environment()
        self.assertNotIn("PIP_TARGET", env)
        self.assertNotIn("PIP_USER", env)
        self.assertNotIn("PYTHONPATH", env)
        self.assertEqual(env["PIP_CONFIG_FILE"], os.devnull)

    def test_missing_timecode_filter_is_rejected_even_when_ffmpeg_exists(self):
        with patch.object(bootstrap, "run", side_effect=[SimpleNamespace(stdout=" T.. scale V->V"), SimpleNamespace(stdout=" V....D libx264 H.264")]):
            with self.assertRaisesRegex(bootstrap.SetupError, "drawtext"):
                bootstrap.check_media("ffmpeg", "ffprobe", {})

    def test_media_setup_needs_timecode_not_subtitle_rendering(self):
        responses = [SimpleNamespace(stdout=" T.. drawtext V->V"),
                     SimpleNamespace(stdout=" V....D libx264 H.264"),
                     SimpleNamespace(stdout="version"), SimpleNamespace(stdout=""),
                     SimpleNamespace(stdout='{"streams":[{"codec_type":"video"}]}')]
        with patch.object(bootstrap, "run", side_effect=responses) as execute:
            media = bootstrap.check_media("ffmpeg", "ffprobe", {
                "path": str(self.root / "assets/fonts/Test.ttf")})
        self.assertTrue(media["drawtext"])
        self.assertNotIn("ass", media)
        render = execute.call_args_list[3].args[0]
        self.assertIn("drawtext=", render[render.index("-vf") + 1])

    def test_asr_decoder_api_is_actually_exercised(self):
        def decode(source, sampling_rate):
            self.assertEqual(source.read(4), b"RIFF")
            self.assertEqual(sampling_rate, 16000)
            return [0.0] * 1600
        self.assertTrue(bootstrap.check_audio_decoder(decode))
        incompatible = Mock(side_effect=TypeError("metadata_errors is unsupported"))
        with self.assertRaisesRegex(bootstrap.SetupError, "incompatible PyAV"):
            bootstrap.check_audio_decoder(incompatible)

    def test_timecode_edition_requires_drawtext_and_two_credentials(self):
        with patch.object(bootstrap, "run", side_effect=[SimpleNamespace(stdout=" T.. ass V->V"), SimpleNamespace(stdout=" V....D libx264 H.264")]):
            with self.assertRaisesRegex(bootstrap.SetupError, "drawtext"):
                bootstrap.check_media("ffmpeg", "ffprobe", {})
        self.assertEqual(credentials.REQUIRED_PROVIDERS, ('gemini', 'apimart'))

    def test_incompatible_system_ffmpeg_falls_back_to_private_download(self):
        import static_ffmpeg.run as static
        cache = self.root / ".venv" / "private-bin"
        media = {"ffmpeg": str(cache / "ffmpeg"), "ffprobe": str(cache / "ffprobe")}
        with patch.object(bootstrap.shutil, "which", side_effect=["/system/ffmpeg", "/system/ffprobe"]), \
             patch.object(bootstrap, "check_media", side_effect=[bootstrap.SetupError("no drawtext"), media]), \
             patch.object(static, "get_platform_dir", return_value=str(cache)), \
             patch.object(static, "get_or_fetch_platform_executables_else_raise", return_value=(media["ffmpeg"], media["ffprobe"])) as download:
            self.assertEqual(bootstrap.ensure_media(self.root, {}), media)
        download.assert_called_once()

    def test_finish_skip_credentials_never_reads_or_writes_keys(self):
        args = argparse.Namespace(check=False, skip_credentials=True, non_interactive=True,
                                  asr_model_en="small.en", asr_model_es="small")
        with patch.object(sys, "prefix", str(self.root / ".venv")), \
             patch.object(bootstrap, "font_information", return_value={"path": "font", "family": "Font"}), \
             patch.object(bootstrap, "ensure_media", return_value={"drawtext": True}), \
             patch.object(bootstrap, "prepare_asr_routes", return_value={
                 "routing_authority": "gemini_source_language", "cache": str(self.root / ".runtime/models"),
                 "routes": {"en": {"model": "small.en"}, "es": {"model": "small"}},
                 "load_verified": True}), \
             patch.object(credentials, "configure_all") as configure, patch.object(credentials, "read_saved") as read:
            report = bootstrap.finish_setup(self.root, args)
        configure.assert_not_called()
        read.assert_not_called()
        self.assertFalse(report["ready"])
        self.assertFalse(report["paid_api_called"])

    def test_launcher_changes_child_environment_only_and_preserves_arguments(self):
        config = {"python": str(self.root / ".venv/bin/python"), "media": {"ffmpeg": "/private/media/ffmpeg", "ffprobe": "/private/media/ffprobe"},
                  "asr": {"routing_authority": "gemini_source_language",
                          "cache": str(self.root / ".runtime/models"),
                          "routes": {"en": {"model": "small.en", "path": str(self.root / ".runtime/models/small.en")},
                                     "es": {"model": "small", "path": str(self.root / ".runtime/models/small")}}},
                  "font": {"path": "font.ttf", "family": "Font"}}
        Path(config["asr"]["routes"]["en"]["path"]).mkdir(parents=True)
        Path(config["asr"]["routes"]["es"]["path"]).mkdir(parents=True)
        old_path = os.environ.get("PATH")
        child = launch.environment(config)
        self.assertEqual(os.environ.get("PATH"), old_path)
        self.assertTrue(child["PATH"].startswith("/private/media"))
        self.assertEqual(child["REPLACE_PRODUCT_MODEL_CACHE"], config["asr"]["cache"])
        self.assertEqual(child["REPLACE_PRODUCT_DEFAULT_ASR_MODEL_EN"], "small.en")
        self.assertEqual(child["REPLACE_PRODUCT_DEFAULT_ASR_MODEL_ES"], "small")
        scripts = self.root / "scripts"
        scripts.mkdir()
        (scripts / "workflow.py").touch()
        with patch.object(launch, "ROOT", self.root), patch.object(launch, "runtime_config", return_value=config), \
             patch("production_guard.check_production_stage", return_value=None), \
             patch.object(launch.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as execute:
            self.assertEqual(launch.main(["workflow.py", "prepare-evidence-bundle", "a video's input.mp4"]), 0)
        self.assertEqual(execute.call_args.args[0][-1], "a video's input.mp4")
        self.assertNotIn("shell", execute.call_args.kwargs)

    def test_launcher_rejects_old_english_only_asr_runtime(self):
        executable = self.make_python()
        ffmpeg = self.root / "ffmpeg"; ffmpeg.touch()
        ffprobe = self.root / "ffprobe"; ffprobe.touch()
        config = {"skill_root": str(self.root), "python": str(executable),
                  "platform": sys.platform, "machine": launch.platform.machine(),
                  "requirements_sha256": bootstrap.sha256(self.root / "requirements.txt"),
                  "assets": {"manifest_sha256": bootstrap.sha256(self.root / "assets/manifest.json")},
                  "media": {"ffmpeg": str(ffmpeg), "ffprobe": str(ffprobe)},
                  "asr": {"cache": str(self.root / ".runtime/models"), "model": "small.en"},
                  "font": {"path": "font.ttf", "family": "Font"}}
        bootstrap.save_json(self.root / ".runtime/setup.json", config)
        self.assertIsNone(launch.runtime_config(self.root))

    def test_launcher_invalidates_changed_requirements_and_asset_manifest(self):
        executable = self.make_python()
        ffmpeg = self.root / "ffmpeg"
        ffprobe = self.root / "ffprobe"
        ffmpeg.touch()
        ffprobe.touch()
        config = {"skill_root": str(self.root), "python": str(executable),
                  "platform": sys.platform, "machine": launch.platform.machine(),
                  "requirements_sha256": bootstrap.sha256(self.root / "requirements.txt"),
                  "assets": {"manifest_sha256": bootstrap.sha256(self.root / "assets/manifest.json")},
                  "media": {"ffmpeg": str(ffmpeg), "ffprobe": str(ffprobe)},
                  "asr": {"routing_authority": "gemini_source_language", "cache": str(self.root / ".runtime/models"),
                          "routes": {"en": {"model": "small.en", "path": str(self.root / "models/small.en")},
                                     "es": {"model": "small", "path": str(self.root / "models/small")}}}}
        Path(config["asr"]["routes"]["en"]["path"]).mkdir(parents=True)
        Path(config["asr"]["routes"]["es"]["path"]).mkdir(parents=True)
        receipt = self.root / ".runtime/setup.json"
        bootstrap.save_json(receipt, config)
        self.assertIsNotNone(launch.runtime_config(self.root))
        self.root.joinpath("requirements.txt").write_text("example-package==2.0\n")
        self.assertIsNone(launch.runtime_config(self.root))
        config["requirements_sha256"] = bootstrap.sha256(self.root / "requirements.txt")
        bootstrap.save_json(receipt, config)
        self.assertIsNotNone(launch.runtime_config(self.root))
        self.rows[0]["roles"] = ["changed_role"]
        bootstrap.save_json(self.root / "assets/manifest.json", {"schema_version": 1, "files": self.rows})
        self.assertIsNone(launch.runtime_config(self.root))

    def test_launcher_invalidates_copied_runtime_and_machine_change(self):
        executable = self.make_python()
        config = {"skill_root": str(self.root), "python": str(executable),
                  "platform": sys.platform, "machine": launch.platform.machine(),
                  "requirements_sha256": bootstrap.sha256(self.root / "requirements.txt"),
                  "assets": {"manifest_sha256": bootstrap.sha256(self.root / "assets/manifest.json")},
                  "media": {"ffmpeg": str(executable), "ffprobe": str(executable)},
                  "asr": {"routing_authority": "gemini_source_language", "cache": str(self.root / ".runtime/models"),
                          "routes": {"en": {"model": "small.en", "path": str(self.root / "models/small.en")},
                                     "es": {"model": "small", "path": str(self.root / "models/small")}}}}
        Path(config["asr"]["routes"]["en"]["path"]).mkdir(parents=True)
        Path(config["asr"]["routes"]["es"]["path"]).mkdir(parents=True)
        receipt = self.root / ".runtime/setup.json"
        bootstrap.save_json(receipt, config)
        with patch.object(launch.platform, "machine", return_value="different-cpu"):
            self.assertIsNone(launch.runtime_config(self.root))
        config["skill_root"] = str(self.root / "another-device")
        bootstrap.save_json(receipt, config)
        self.assertIsNone(launch.runtime_config(self.root))


class SecureCredentialTests(unittest.TestCase):
    def test_existing_keys_are_not_overwritten_or_printed(self):
        output = io.StringIO()
        with patch.object(credentials, "read_saved", return_value="private-existing-key"), \
             patch.object(credentials, "native_backend") as backend, patch.object(credentials, "hidden_input") as hidden, redirect_stdout(output):
            self.assertEqual(credentials.configure_provider("gemini"), "existing")
        backend.assert_not_called()
        hidden.assert_not_called()
        self.assertNotIn("private-existing-key", output.getvalue())

    def test_hidden_input_refuses_getpass_echo_fallback(self):
        def warning(*args):
            warnings.warn("cannot disable echo", credentials.getpass.GetPassWarning)
        with patch.object(sys.stdin, "isatty", return_value=True), patch.object(credentials.getpass, "getpass", side_effect=warning):
            with self.assertRaisesRegex(credentials.CredentialError, "no visible-input fallback"):
                credentials.hidden_input("Gemini")

    def test_native_store_failure_has_no_plaintext_fallback_or_secret_output(self):
        backend = Mock()
        backend.get_password.return_value = None
        backend.set_password.side_effect = RuntimeError("private-new-key could not be saved")
        output = io.StringIO()
        with patch.object(credentials, "read_saved", return_value=None), patch.object(credentials, "native_backend", return_value=backend), \
             patch.object(credentials, "hidden_input", return_value="private-new-key"), redirect_stdout(output), redirect_stderr(output):
            self.assertEqual(credentials.main(["set", "gemini"]), 1)
        self.assertNotIn("private-new-key", output.getvalue())
        self.assertIn("no plaintext fallback", output.getvalue())

    def test_two_keys_saved_via_native_api_and_verified_without_extra_questions(self):
        values = {}
        backend = Mock()
        backend.get_password.side_effect = lambda service, account: values.get(service)
        backend.set_password.side_effect = lambda service, account, value: values.update({service: value})
        with patch.object(credentials, "read_saved", return_value=None), patch.object(credentials, "native_backend", return_value=backend), \
             patch.object(credentials, "hidden_input", side_effect=["official-secret", "aiberm-secret", "apimart-secret"]):
            self.assertEqual(credentials.configure_all(), {"gemini": "saved", "apimart": "saved"})
        self.assertEqual(len(values), 2)

    def test_all_alias_includes_official_detection_key(self):
        seen = []
        with patch.object(credentials, "read_saved", side_effect=lambda provider: seen.append(provider) or "present"), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(credentials.main(["status", "all"]), 0)
        self.assertEqual(seen, ["gemini", "apimart"])


if __name__ == '__main__':
    unittest.main()
