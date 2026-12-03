import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import suno_graft as graft
from render_graft_recut import keep_ranges


def words(*items):
    return [{"word": w, "start": s, "end": e} for w, s, e in items]


def line(identifier, start, end, original, revised=None, deleted=False):
    revised = original if revised is None else revised
    return {"id": identifier, "start": start, "end": end, "original_text": original, "revised_text": revised,
            "deleted": deleted, "changed": deleted or revised != original}


class SunoGraftTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(); self.root = Path(self.folder.name)
        self.media = self.root / "source.wav"
        subprocess.run([graft.ffmpeg_bin(), "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=220:d=20",
                        "-ac", "2", "-ar", "48000", str(self.media)], check=True)
        self.style = self.root / "style.txt"; self.style.write_text("pop, female vocal")

    def tearDown(self):
        self.folder.cleanup()

    def plan(self, lines, asr_words):
        lyrics_map = self.root / "map.json"
        lyrics_map.write_text(json.dumps({"schema_version": "locked-lyrics-map-v3", "source_language": "en", "lines": lines}))
        asr = self.root / "asr.json"
        asr.write_text(json.dumps({"status": "asr_complete_unreviewed", "words": asr_words}))
        args = type("A", (), {"lyrics_map": lyrics_map, "source_asr": asr, "source_media": self.media,
                              "style_file": self.style, "fps": 30.0, "output": self.root / "plan.json"})
        return graft.build_plan(args)

    def test_changed_line_uses_asr_times_and_new_words_in_both_fields(self):
        lines = [line("L1", 0.5, 3.0, "red clover"),
                 line("L2", 3.4, 6.0, "it's called Lymphoria half a dropper", "it's called LymphLoop one stick pack"),
                 line("L3", 6.2, 8.0, "tastes like honey")]
        asr = words(("red", .6, 1.0), ("clover", 1.0, 2.9), ("it's", 2.9, 3.1), ("called", 3.1, 3.4),
                    ("lymphoria", 3.4, 4.2), ("half", 4.2, 4.6), ("a", 4.6, 4.7), ("dropper", 4.7, 5.9),
                    ("tastes", 5.9, 6.3), ("like", 6.3, 6.6), ("honey", 6.6, 7.8))
        plan = self.plan(lines, asr)
        self.assertEqual(len(plan["windows"]), 1)
        window = plan["windows"][0]
        self.assertEqual(window["unit_ids"], ["L2"])
        self.assertLessEqual(window["start_s"], 2.9)       # never starts after the first sung onset
        self.assertGreaterEqual(window["start_s"], 2.75)
        self.assertLessEqual(window["end_s"], 5.9)          # stops before the next line
        self.assertIn("LymphLoop", window["prompt"])        # old words in prompt make Suno sing them
        self.assertNotIn("Lymphoria", window["prompt"])
        self.assertEqual(window["infill_lyrics"], "it's called LymphLoop one stick pack")

    def test_adjacent_changed_lines_merge_and_deleted_line_becomes_frame_snapped_cut(self):
        lines = [line("L1", 0.5, 2.0, "take two drops", "drink one stick"),
                 line("L2", 2.3, 4.0, "of lymphoria", "of LymphLoop"),
                 line("L3", 4.2, 6.0, "keep going"),
                 line("L4", 6.1, 9.0, "buy two get one free", "", deleted=True),
                 line("L5", 9.2, 11.0, "money back")]
        asr = words(("take", .5, .9), ("two", .9, 1.2), ("drops", 1.2, 2.0), ("of", 2.3, 2.6), ("lymphoria", 2.6, 4.0),
                    ("keep", 4.2, 4.8), ("going", 4.8, 6.0), ("buy", 6.1, 6.5), ("two", 6.5, 7.0), ("get", 7.0, 7.5),
                    ("one", 7.5, 8.0), ("free", 8.0, 9.0), ("money", 9.2, 9.9), ("back", 9.9, 11.0))
        plan = self.plan(lines, asr)
        self.assertEqual([w["unit_ids"] for w in plan["windows"]], [["L1", "L2"]])
        cut = plan["deletions"][0]
        self.assertEqual(cut["unit_id"], "L4")
        for value in (cut["start_s"], cut["end_s"]):
            self.assertAlmostEqual(value * 30, round(value * 30), places=3)
        self.assertLess(cut["end_s"], 9.2)

    def test_candidate_must_sing_new_words(self):
        window = {"start_s": 2.0, "end_s": 6.0, "infill_lyrics": "it's called LymphLoop one stick pack",
                  "original_text": "it's called Lymphoria half a dropper"}
        audio = self.root / "cand.wav"
        subprocess.run([graft.ffmpeg_bin(), "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=8", str(audio)], check=True)
        for sung, expected in ((["it's", "called", "lymph", "loop", "one", "stick", "packed"], "new_words"),
                               (["it's", "called", "lymph", "flow", "one", "stick", "pack"], "unverified"),
                               (["it's", "called", "lymphoria", "half", "a", "dropper"], "old_words"),
                               (["thanks", "for", "watching"], "unverified"), ([], "unverified")):
            fake = [{"word": w, "start": 2.2 + i * .4, "end": 2.5 + i * .4} for i, w in enumerate(sung)]
            with patch.object(graft, "candidate_words", return_value=fake):
                self.assertEqual(graft.score_candidate(audio, window, "en")["verdict"], expected)

    def test_fuller_of_two_takes_is_selected(self):
        ledger = graft.Ledger(self.root / "ledger.json")
        record = ledger.window("W01")
        record["attempts"] = [{"label": "W01-a1", "task_id": "t", "candidates": [{"file": "a"}, {"file": "b"}]}]
        window = {"id": "W01", "start_s": 2.0, "end_s": 6.0, "infill_lyrics": "LymphLoop one stick pack morning and night",
                  "original_text": "Lymphoria half a dropper morning and night"}
        takes = {"a": "lymph loop one stick pack", "b": "lymph loop one stick pack morning and night"}
        def fake(path, *_):
            sung = takes[str(path)]
            return {"file": str(path), "sha256": "x", "asr_text": sung, "score_revised": .8, "score_original": .3,
                    "coverage": len(sung.split()) / 8, "pass": True, "verdict": "new_words"}
        with patch.object(graft, "score_candidate", side_effect=fake):
            result = graft.run_window(object(), ledger, {"tags": "", "source_language": "en"}, window, "src", self.root, 4)
        self.assertEqual(result["file"], "b")

    def test_unverified_candidates_never_trigger_a_paid_retry(self):
        ledger = graft.Ledger(self.root / "ledger.json")
        record = ledger.window("W01")
        record["attempts"] = [{"label": "W01-a1", "task_id": "t", "candidates": [{"file": str(self.media)}]}]
        window = {"id": "W01", "start_s": 2.0, "end_s": 6.0, "infill_lyrics": "new words here", "original_text": "old words there"}
        unverified = {"file": str(self.media), "sha256": "x", "asr_text": "", "score_revised": 0, "score_original": 0,
                      "pass": False, "verdict": "unverified"}
        with patch.object(graft, "score_candidate", return_value=unverified), \
             patch.object(graft, "paid_post", side_effect=AssertionError("must not POST")):
            result = graft.run_window(object(), ledger, {"tags": "", "source_language": "en"}, window, "src", self.root, 4)
        self.assertEqual(result["selection"], "NEEDS_LISTEN")

    def test_shortened_window_becomes_a_picture_cut(self):
        rng = np.random.default_rng(2)
        src = rng.standard_normal((30 * graft.SR, 2)).astype(np.float32) * .1
        graft.write_wav(self.media, src)
        decoded = graft.decode(self.media)
        # window 10..18 s re-sung 3 s shorter: candidate = src[8:12] + src[15:20] (2 s context each side)
        cand = np.concatenate([decoded[8 * graft.SR:12 * graft.SR], decoded[15 * graft.SR:20 * graft.SR]])
        cand_path = self.root / "W01-a1-c1.wav"; graft.write_wav(cand_path, cand)
        plan = {"source_media": str(self.media), "source_media_sha256": graft.file_sha256(self.media),
                "source_duration": 30.0, "fps": 30.0, "lyrics_map_sha256": "x", "deletions": [],
                "windows": [{"id": "W01", "unit_ids": ["L2"], "start_s": 10.0, "end_s": 18.0, "removed_words_center_s": 13.5}]}
        plan_path = self.root / "plan.json"; plan_path.write_text(json.dumps(plan))
        ledger_path = self.root / "ledger.json"
        ledger_path.write_text(json.dumps({"windows": {"W01": {"selected": {
            "file": str(cand_path), "sha256": graft.file_sha256(cand_path), "selection": "PASS", "attempt": 1, "asr_text": ""}}}}))
        args = type("A", (), {"plan": plan_path, "ledger": ledger_path, "output": self.root / "out.wav", "report": self.root / "r.json"})
        report = graft.assemble(args)
        self.assertAlmostEqual(report["windows"][0]["shrink_s"], 3.0, delta=.01)
        self.assertAlmostEqual(report["output_duration"], 27.0, delta=.01)
        cut = report["deletions"][0]
        self.assertEqual(cut["kind"], "window_shrink")
        self.assertAlmostEqual(cut["end_s"] - cut["start_s"], 3.0, delta=1 / 30)

    def test_unknown_paid_post_is_never_resent(self):
        ledger = graft.Ledger(self.root / "ledger.json")
        record = {"label": "W01-a1", "status": "posting"}
        with self.assertRaises(graft.GraftError):
            graft.paid_post(object(), ledger, record, "/music/generations/replaceMusic", {})

    def test_assemble_keeps_source_outside_window_and_aligns_offset(self):
        rng = np.random.default_rng(1)
        src = rng.standard_normal((20 * graft.SR, 2)).astype(np.float32) * .1
        graft.write_wav(self.media, src)
        decoded = graft.decode(self.media)
        offset = 5.0 - 2.0 - .0145
        cand = decoded[int(offset * graft.SR):int((offset + 8.0) * graft.SR)].copy()
        cand[int(2.5 * graft.SR):int(5.5 * graft.SR)] *= .3          # "new" vocal region
        cand_path = self.root / "W01-a1-c1.wav"; graft.write_wav(cand_path, cand)
        plan = {"source_media": str(self.media), "source_media_sha256": graft.file_sha256(self.media),
                "source_duration": 20.0, "fps": 30.0, "lyrics_map_sha256": "x", "deletions": [],
                "windows": [{"id": "W01", "unit_ids": ["L2"], "start_s": 5.0, "end_s": 9.0}]}
        plan_path = self.root / "plan.json"; plan_path.write_text(json.dumps(plan))
        ledger_path = self.root / "ledger.json"
        ledger_path.write_text(json.dumps({"windows": {"W01": {"selected": {
            "file": str(cand_path), "sha256": graft.file_sha256(cand_path), "selection": "PASS", "attempt": 1, "asr_text": ""}}}}))
        args = type("A", (), {"plan": plan_path, "ledger": ledger_path, "output": self.root / "out.wav", "report": self.root / "r.json"})
        report = graft.assemble(args)
        self.assertAlmostEqual(report["windows"][0]["candidate_offset_s"], offset, delta=.002)
        out = graft.decode(self.root / "out.wav")
        self.assertEqual(len(out), len(decoded))
        entry, exit_ = report["windows"][0]["entry_s"], report["windows"][0]["exit_s"]
        a, b = int((entry - .07) * graft.SR), int((exit_ + .07) * graft.SR)
        np.testing.assert_allclose(out[:a], decoded[:a], atol=1e-4)
        np.testing.assert_allclose(out[b:], decoded[b:], atol=1e-4)

    def test_keep_ranges_removes_only_cut_frames(self):
        self.assertEqual(keep_ranges([], 30, 300), [(0, 300)])
        self.assertEqual(keep_ranges([{"start_s": 2.0, "end_s": 3.0}], 30, 300), [(0, 60), (90, 300)])


if __name__ == "__main__":
    unittest.main()
