"""Regression tests for v1.2.0 upgrades (14s Suno window split, original context prompt,
Demucs exit-seam anomaly detection & 0-drift polish, pixel-IoU bold subtitle calibration,
and 3D/dark-skin anti-pale-hand prompt guard)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import types
import unittest
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import audio_seam_polish as asp
import ground_truth_captions as gtc
import prompt_skeleton as ps
import suno_graft as graft


class V12UpgradeRegressionTests(unittest.TestCase):
    def test_suno_plan_auto_splits_over_14s_and_keeps_original_context(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Create 30s silent source wav
            sr = graft.SR
            src_wav = root / "src.wav"
            graft.write_wav(src_wav, np.zeros((sr * 30, 2), dtype=np.float32))
            # Build 4 consecutive changed lines spanning 22s (t=4..26s)
            lines = [
                {"id": "L0", "start": 1.0, "end": 3.5, "changed": False, "deleted": False,
                 "original_text": "original intro line", "revised_text": "original intro line"},
                {"id": "C1", "start": 4.0, "end": 9.5, "changed": True, "deleted": False,
                 "original_text": "old line one", "revised_text": "new line one"},
                {"id": "C2", "start": 10.0, "end": 15.0, "changed": True, "deleted": False,
                 "original_text": "red clover calms the swelling", "revised_text": "olive leaf calms the bloating"},
                {"id": "C3", "start": 15.5, "end": 21.0, "changed": True, "deleted": False,
                 "original_text": "it is called lymphoria", "revised_text": "it is called NutriSecret"},
                {"id": "C4", "start": 21.5, "end": 25.5, "changed": True, "deleted": False,
                 "original_text": "tastes like honey", "revised_text": "no harsh aftertaste"},
                {"id": "L5", "start": 26.0, "end": 29.0, "changed": False, "deleted": False,
                 "original_text": "original outro line", "revised_text": "original outro line"},
            ]
            words = []
            for ln in lines:
                toks = ln["original_text"].split()
                dt = (ln["end"] - ln["start"]) / len(toks)
                for idx, tok in enumerate(toks):
                    words.append({"start": round(ln["start"] + idx * dt, 3),
                                  "end": round(ln["start"] + (idx + 1) * dt, 3), "word": tok})
            lm_p = root / "lyrics-map.json"
            asr_p = root / "asr.json"
            out_p = root / "plan.json"
            lm_p.write_text(json.dumps({"schema_version": "locked-lyrics-map-v3", "source_language": "en",
                                        "style": "R&B", "lines": lines}))
            asr_p.write_text(json.dumps({"status": "asr_complete_unreviewed", "words": words}))
            args = types.SimpleNamespace(lyrics_map=lm_p, source_asr=asr_p, source_media=src_wav,
                                         style_file=None, fps=25.0, max_window_s=14.0, output=out_p)
            plan = graft.build_plan(args)
            self.assertEqual(len(plan["windows"]), 2, "22s consecutive rewrite must auto-split into 2 sub-windows <=14s")
            w1, w2 = plan["windows"]
            self.assertLessEqual(w1["end_s"] - w1["start_s"], 14.5)
            self.assertLessEqual(w2["end_s"] - w2["start_s"], 14.5)
            # CRITICAL: W02's pre-window prompt context MUST be W01's ORIGINAL audio text ("red clover..."),
            # NOT W01's revised text ("olive leaf...")!
            w2_first_line = w2["prompt"].splitlines()[0]
            self.assertEqual(w2_first_line, "red clover calms the swelling")
            # CRITICAL: W01's post-window prompt context MUST be W02's ORIGINAL audio text ("it is called lymphoria")
            w1_last_line = w1["prompt"].splitlines()[-1]
            self.assertEqual(w1_last_line, "it is called lymphoria")

    def test_audio_seam_detects_premature_onset_and_polishes_with_zero_drift(self):
        sr = asp.SR
        t = np.arange(sr * 4, dtype=np.float32) / sr
        tone = 0.25 * np.sin(2 * np.pi * 440.0 * t)[:, None] * np.ones((1, 2), dtype=np.float32)
        inst = 0.08 * np.sin(2 * np.pi * 110.0 * t)[:, None] * np.ones((1, 2), dtype=np.float32)

        # Case 1 (S009-3 style): word ends at 1.80s -> 200ms silence valley -> premature "Se-" onset at 2.02..2.12s
        voc_s009 = np.zeros_like(tone)
        voc_s009[int(1.0 * sr):int(1.80 * sr)] = tone[int(1.0 * sr):int(1.80 * sr)]
        voc_s009[int(2.02 * sr):int(2.14 * sr)] = tone[int(2.02 * sr):int(2.14 * sr)]
        diag1 = asp.detect_exit_vocal_anomaly(voc_s009, sr, local_exit_s=2.10)
        self.assertEqual(diag1["anomaly"], "premature_onset_after_valley")
        self.assertLess(diag1["clean_gate_s"], 1.98)

        # Polish block and verify stray "Se-" at 2.02..2.12s is completely removed while instrumental stays solid!
        polished = asp.polish_seam_block(voc_s009, inst, inst, sr, clean_gate_s=diag1["clean_gate_s"], inst_xf_start_s=1.80)
        self.assertEqual(polished.shape, voc_s009.shape)
        # Subtract instrumental to check residual vocal energy at 2.05..2.12s (should only be soft reverb tail, far below original -12dB!)
        resid = polished[int(2.05 * sr):int(2.12 * sr)] - inst[int(2.05 * sr):int(2.12 * sr)]
        self.assertLess(float(np.sqrt(np.mean(resid ** 2))), 0.04)

        # Case 2 (S006-1 style): active vocal still singing straight across exit_s=2.00s
        voc_s006 = np.zeros_like(tone)
        voc_s006[int(1.0 * sr):int(2.30 * sr)] = tone[int(1.0 * sr):int(2.30 * sr)]
        diag2 = asp.detect_exit_vocal_anomaly(voc_s006, sr, local_exit_s=2.00)
        self.assertEqual(diag2["anomaly"], "abrupt_active_vocal")
        self.assertTrue(diag2["needs_sustain"])

        # Verify exact 0-sample drift on splice
        dst = inst.copy()
        orig_len = len(dst)
        asp.splice_block_exact(dst, polished, block_t0=0.0, splice_in_s=0.5, splice_out_s=3.5, sr=sr)
        self.assertEqual(len(dst), orig_len)

    def test_ground_truth_calibrate_matches_bold_35px_subtitle(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Synthesize a 5-frame 720x1280 video with Helvetica Bold 35px + 4px black outline at cap_top_y=806
            helv = "/System/Library/Fonts/Helvetica.ttc"
            if not Path(helv).is_file():
                self.skipTest("Helvetica.ttc not present on this OS")
            f = ImageFont.truetype(helv, 35, index=1)
            cap_off = ImageDraw.Draw(Image.new("RGBA", (720, 1280))).textbbox((0, 0), "T", font=f)[1]
            vid = root / "synth.mp4"
            vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (720, 1280))
            for txt in ("That's waste", "to that wedding"):
                im = Image.new("RGB", (720, 1280), (95, 55, 80))
                d = ImageDraw.Draw(im)
                tb = d.textbbox((0, 0), txt, font=f)
                tx = (720 - (tb[2] - tb[0])) / 2.0 - tb[0]
                ty = 806 - cap_off
                d.text((tx, ty), txt, font=f, fill=(255, 255, 255), stroke_width=4, stroke_fill=(0, 0, 0))
                bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
                for _ in range(5):
                    vw.write(bgr)
            vw.release()

            out_style = root / "style.json"
            out_proof = root / "proof.png"
            st = gtc.calibrate_style(vid, [(0.08, "That's waste"), (0.28, "to that wedding")], out_style, out_proof)
            self.assertTrue(out_proof.is_file())
            self.assertAlmostEqual(st["cap_top_y"], 806, delta=2)
            self.assertAlmostEqual(st["fixed_cx"], 360.0, delta=1.0)
            self.assertEqual(st["stroke_width"], 4)
            self.assertGreaterEqual(st["font_size"], 33)
            self.assertLessEqual(st["font_size"], 37)
            self.assertGreater(st["mean_iou"], 0.65)

    def test_prompt_skeleton_enforces_anti_pale_hand_leak_guard(self):
        sk = ps.build("pouch_and_softgels", "棕色滴剂瓶", ["pouch_pour_softgels", "softgels_in_hand"])
        self.assertIn("绝不采用图中的写实浅肤色人手", sk)
        self.assertIn("100%保持@视频1的人物肤色", sk)
        self.assertIn("绝不出现参考图中的写实浅肤色人手", sk)


if __name__ == "__main__":
    unittest.main()
