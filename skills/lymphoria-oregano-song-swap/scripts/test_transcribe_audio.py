"""Offline ASR contract tests; no model downloads and no audio API calls."""
from collections import namedtuple
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import transcribe_audio as transcriber
from runtime_state import file_sha256


Word = namedtuple("Word", "start end word probability")
Segment = namedtuple("Segment", "id start end text words avg_logprob")
Info = namedtuple("Info", "language language_probability duration")


def examples():
    return [Segment(0, 0.12, 1.9, "Drink one pack.", [Word(0.12, 0.53, " Drink", 0.99), Word(0.65, 0.95, " one", 0.95), Word(1.3, 1.9, " pack.", 0.98)], -0.2)]


class TranscribeAudioTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.cache = self.root / "models"
        self.model_dir = self.cache / "small.en"
        self.model_dir.mkdir(parents=True)
        for name in transcriber.REQUIRED_MODEL_FILES:
            (self.model_dir / name).write_bytes(b"fake-model" if name == "model.bin" else b"{}")
        self.audio = self.root / "song.wav"
        self.audio.write_bytes(b"fake-audio-input")
        self.prefix = self.root / "result"

    def tearDown(self):
        self.temporary.cleanup()

    def args(self, *extra):
        return transcriber.argument_parser().parse_args([str(self.audio), "--output-prefix", str(self.prefix),
                                                          "--model-cache", str(self.cache), "--language", "en", *extra])

    def factory(self, segments=None):
        engine = Mock()
        engine.transcribe.return_value = (iter(examples() if segments is None else segments), Info("en", 0.99, 3.0))
        return Mock(return_value=engine), engine

    def test_help_works_without_site_packages(self):
        result = subprocess.run([sys.executable, "-S", str(Path(transcriber.__file__)), "--help"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--prefetch", result.stdout)

    def test_gemini_language_routes_models_and_explicit_override_wins(self):
        with patch.dict(os.environ, {"REPLACE_PRODUCT_DEFAULT_ASR_MODEL_EN": "tiny.en",
                                     "REPLACE_PRODUCT_DEFAULT_ASR_MODEL_ES": "tiny"}):
            self.assertEqual(transcriber.routed_model("en"), "tiny.en")
            self.assertEqual(transcriber.routed_model("es"), "tiny")
            self.assertEqual(transcriber.selected_model("medium.en", "en"), "medium.en")
        with patch.dict(os.environ, clear=True):
            self.assertEqual(transcriber.routed_model("en"), "small.en")
            self.assertEqual(transcriber.routed_model("es"), "small")
            parsed = transcriber.argument_parser().parse_args([])
            self.assertEqual(parsed.model, "auto")
            self.assertIsNone(parsed.language)

    def test_cpu_offline_output_uses_real_model_word_intervals(self):
        factory, engine = self.factory()
        report = transcriber.transcribe_audio(self.args(), model_factory=factory, versions={"test": "1"})
        self.assertTrue(factory.call_args.kwargs["local_files_only"])
        self.assertFalse(factory.call_args.kwargs["use_auth_token"])
        self.assertEqual(factory.call_args.kwargs["device"], "cpu")
        self.assertTrue(engine.transcribe.call_args.kwargs["word_timestamps"])
        self.assertEqual(engine.transcribe.call_args.kwargs["language"], "en")
        self.assertNotIn("initial_prompt", engine.transcribe.call_args.kwargs)
        words = json.loads(self.prefix.with_suffix(".words.json").read_text())
        self.assertEqual(words["audio_sha256"], file_sha256(self.audio))
        self.assertEqual([(word["start"], word["end"]) for word in words["words"]], [(0.12, 0.53), (0.65, 0.95), (1.3, 1.9)])
        self.assertTrue(report["semantic_review_required"])
        self.assertFalse(report["content_verified"])
        self.assertEqual(report["status"], "asr_complete_unreviewed")
        self.assertIn("00:00:00,120 --> 00:00:01,900", self.prefix.with_suffix(".srt").read_text())
        raw = json.loads(self.prefix.with_suffix(".raw.json").read_text())
        self.assertEqual(raw["segments"][0]["avg_logprob"], -0.2)

    def test_spanish_route_uses_multilingual_small_and_pins_es(self):
        spanish_model = self.cache / "small"
        spanish_model.mkdir(parents=True)
        for name in transcriber.REQUIRED_MODEL_FILES:
            (spanish_model / name).write_bytes(b"fake-model" if name == "model.bin" else b"{}")
        args = self.args("--language", "es", "--output-prefix", str(self.root / "spanish"))
        engine = Mock()
        spanish = [Segment(0, .1, 1.0, "Tómalo.", [Word(.1, .8, " Tómalo.", .98)], -.1)]
        engine.transcribe.return_value = (iter(spanish), Info("es", .99, 1.2))
        factory = Mock(return_value=engine)
        transcriber.transcribe_audio(args, model_factory=factory, versions={"test": "1"})
        self.assertEqual(Path(factory.call_args.args[0]), spanish_model)
        self.assertEqual(engine.transcribe.call_args.kwargs["language"], "es")
        words = json.loads((self.root / "spanish.words.json").read_text())
        self.assertEqual(words["settings"]["model"], "small")
        self.assertEqual(words["settings"]["model_route"], "gemini_source_language")

    def test_valid_cache_reuses_without_model_inference(self):
        factory, _ = self.factory()
        args = self.args()
        transcriber.transcribe_audio(args, model_factory=factory, versions={"test": "1"})
        unused = Mock(side_effect=AssertionError("Model must not load again"))
        report = transcriber.transcribe_audio(args, model_factory=unused, versions={"test": "1"})
        self.assertTrue(report["reused"])
        unused.assert_not_called()

    def test_audio_or_output_mutation_never_reuses_stale_timeline(self):
        factory, _ = self.factory()
        transcriber.transcribe_audio(self.args(), model_factory=factory, versions={})
        self.audio.write_bytes(b"a-new-song-of-the-same-duration")
        with self.assertRaisesRegex(transcriber.TranscriptionError, "Existing outputs"):
            transcriber.transcribe_audio(self.args(), model_factory=factory, versions={})
        self.audio.write_bytes(b"fake-audio-input")
        self.prefix.with_suffix(".srt").write_text("tampered")
        with self.assertRaisesRegex(transcriber.TranscriptionError, "Existing outputs"):
            transcriber.transcribe_audio(self.args(), model_factory=factory, versions={})

    def test_missing_model_or_tokenizer_never_loads_model(self):
        (self.model_dir / "tokenizer.json").unlink()
        factory = Mock(side_effect=AssertionError("No runtime network fallback"))
        with self.assertRaisesRegex(transcriber.TranscriptionError, "No automatic network"):
            transcriber.transcribe_audio(self.args(), model_factory=factory, versions={})
        factory.assert_not_called()

    def test_explicit_prefetch_uses_public_download_without_token(self):
        other_cache = self.root / "prepared"
        calls = []

        def download(model, **kwargs):
            calls.append((model, kwargs))
            directory = Path(kwargs["output_dir"])
            for name in transcriber.REQUIRED_MODEL_FILES:
                (directory / name).write_bytes(b"model" if name == "model.bin" else b"{}")

        result = transcriber.prefetch_model("small.en", other_cache, downloader=download)
        self.assertEqual(result, other_cache / "small.en")
        self.assertFalse(calls[0][1]["use_auth_token"])
        self.assertFalse(calls[0][1]["local_files_only"])
        transcriber.prefetch_model("small.en", other_cache, downloader=Mock(side_effect=AssertionError("Already cached")))
        self.assertTrue((result / "model-receipt.json").is_file())

    def test_invalid_intervals_keep_raw_and_do_not_invent_timestamps(self):
        invalid = [Segment(0, 0, 1, "Drink", [Word(0.5, 0.4, "Drink", 1.0)], -0.2)]
        factory, _ = self.factory(invalid)
        with self.assertRaisesRegex(transcriber.TranscriptionError, "Invalid word interval"):
            transcriber.transcribe_audio(self.args(), model_factory=factory, versions={})
        self.assertFalse(self.prefix.with_suffix(".words.json").exists())
        raw = json.loads(self.prefix.with_suffix(".raw.json").read_text())
        self.assertEqual(raw["segments"][0]["words"][0]["start"], 0.5)
        self.assertEqual(raw["status"], "failed")

    def test_multiword_timestamp_not_divided_by_character_weights(self):
        invalid = [Segment(0, 0, 1, "Drink one", [Word(0.1, 0.8, "Drink one", 0.9)], -0.2)]
        factory, _ = self.factory(invalid)
        with self.assertRaisesRegex(transcriber.TranscriptionError, "inventing word boundaries"):
            transcriber.transcribe_audio(self.args(), model_factory=factory, versions={})
        self.assertFalse(self.prefix.with_suffix(".srt").exists())

    def test_empty_asr_does_not_replace_with_approved_lyrics(self):
        factory, _ = self.factory([])
        with self.assertRaisesRegex(transcriber.TranscriptionError, "No timed"):
            transcriber.transcribe_audio(self.args(), model_factory=factory, versions={})
        self.assertFalse(self.prefix.with_suffix(".words.json").exists())

    def test_partial_generator_failure_keeps_finished_raw_segments(self):
        def partial():
            yield examples()[0]
            raise RuntimeError("interrupted decoder")

        factory, engine = self.factory()
        engine.transcribe.return_value = (partial(), Info("en", 0.99, 3.0))
        with self.assertRaisesRegex(RuntimeError, "interrupted decoder"):
            transcriber.transcribe_audio(self.args(), model_factory=factory, versions={})
        raw = json.loads(self.prefix.with_suffix(".raw.json").read_text())
        self.assertEqual(len(raw["segments"]), 1)
        self.assertFalse(self.prefix.with_suffix(".words.json").exists())

    def test_cue_splitting_uses_next_word_onset_and_real_end(self):
        words, _ = transcriber.canonical_words([segment._asdict() | {"words": [word._asdict() for word in segment.words]} for segment in examples()])
        srt = transcriber.words_to_srt(words, max_words=1)
        self.assertIn("00:00:00,120 --> 00:00:00,530", srt)
        self.assertIn("00:00:00,650 --> 00:00:00,950", srt)
        self.assertIn("00:00:01,300 --> 00:00:01,900", srt)

    def test_low_probability_retained_for_review_not_rewritten(self):
        raw = [segment._asdict() | {"words": [word._asdict() for word in segment.words]} for segment in examples()]
        raw[0]["words"][1]["probability"] = 0.2
        words, warnings = transcriber.canonical_words(raw)
        self.assertEqual(words[1]["word"], "one")
        self.assertEqual(warnings[0]["type"], "low_word_probability")

if __name__ == "__main__":
    unittest.main()
