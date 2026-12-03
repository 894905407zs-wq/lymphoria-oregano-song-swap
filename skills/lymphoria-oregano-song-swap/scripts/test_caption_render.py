"""Unit tests locking in pixel-matched black-outlined & karaoke subtitle rendering."""
from __future__ import annotations

import unittest
import numpy as np
from PIL import Image, ImageDraw

import caption_fix as cf
import caption_render as cr


def _render_synthetic_outlined(text: str, size: int = 24, sw: int = 2, bg=(180, 180, 180)):
    """Draw a synthetic white+black-outlined subtitle on a bright background (like a white pouch)."""
    img = Image.new("RGB", (720, 1280), bg)
    style = {
        "outlined": True,
        "font_path": next((p for p, _ in cr.OUTLINE_FONT_CANDIDATES if cr.Path(p).is_file()), None),
        "font_index": next((i for p, i in cr.OUTLINE_FONT_CANDIDATES if cr.Path(p).is_file()), 0),
        "font_size": float(size),
        "stroke_width": sw,
        "shadow_alpha": 90,
        "fixed_cx": 360.0,
        "fixed_base_y": 780.0,
        "highlight": None,
    }
    cr.draw_lines(img, [{"text": text, "cx": 360.0, "cy": 773.0, "lit": False}], style, {})
    return np.asarray(img), style


class OutlinedCaptionRenderTests(unittest.TestCase):
    def test_measure_outline_and_bright_background_rescue(self):
        frame, _ = _render_synthetic_outlined("and 70% off right now", size=24, sw=2, bg=(235, 235, 235))
        # Box around y=758..788, x=220..500 on bright white-ish background
        st = cr.line_state(frame, [220, 758, 280, 30], highlight=None, text="and 70% off right now", film_outlined=True)
        self.assertIsNotNone(st)
        self.assertTrue(st["outlined"])
        self.assertFalse(st["lit"])
        self.assertGreaterEqual(st["letter"], 16)

    def test_clean_line_preserves_punctuation_hyphens_percent_and_fixes_typos(self):
        words = ["two", "softgels", "every", "morning", "it's", "called", "Resilia", "NutriSecret", "from", "years", "fact", "that"]
        self.assertEqual(cr.clean_line('"I\'ve been taking it', words, outlined=True), '"I\'ve been taking it')
        self.assertEqual(cr.clean_line("and 70% off right now", words, outlined=True), "and 70% off right now")
        self.assertEqual(cr.clean_line("with a 30-day guarantee", words, outlined=True), "with a 30-day guarantee")
        self.assertEqual(cr.clean_line("trom years", words, outlined=True), "from years")
        self.assertEqual(cr.clean_line("the faot that", words, outlined=True), "the fact that")
        self.assertEqual(cr.clean_line("-everything starts coming back", words, outlined=True), "everything starts coming back")
        self.assertEqual(cr.clean_line("and | found out", ["and", "i", "found", "out"], outlined=True), "and I found out")
        # Quiet verse where Whisper returned zero words
        self.assertEqual(cr.clean_line("and no cupplement", [], outlined=True), "and no supplement")
        self.assertEqual(cr.clean_line("was a crimelscene", [], outlined=True), "was a crime scene")
        # Spanish accents & inverted punctuation preserved
        self.assertEqual(cr.clean_line("¡Dos cápsulas cada mañana!", ["dos", "cápsulas", "cada", "mañana"], outlined=True), "¡Dos cápsulas cada mañana!")

    def test_karaoke_remap_preserves_brand_case_and_quotes(self):
        mapping = {"resilia": "NutriSecret", "60 softgels": "300 softgels"}
        self.assertEqual(cr.karaoke_remap("It's called RESILIA", mapping), "It's called NUTRISECRET")
        self.assertEqual(cr.karaoke_remap("It's called Resilia", mapping), "It's called NutriSecret")
        self.assertEqual(cr.karaoke_remap('"60 softgels in every pouch."', mapping), '"300 softgels in every pouch."')

    def test_style_from_locks_baseline_and_center(self):
        samples = []
        for txt in ("are fixing each other", "and 70% off right now", "It's called RESILIA", "and I sat on that porch"):
            frame, _ = _render_synthetic_outlined(txt, size=24, sw=2, bg=(70, 60, 60))
            st = cr.line_state(frame, [200, 756, 320, 34], highlight=None, text=txt, film_outlined=True)
            self.assertIsNotNone(st)
            samples.append({
                "text": txt, "letter": st["letter"], "box_h": None, "pad": None,
                "outlined": st["outlined"], "w_top": st["w_top"], "w_bot": st["w_bot"],
                "w_width": st["w_width"], "w_cx": st["w_cx"],
            })
        detected = cr.style_from(samples, highlight=(190, 100, 80), W=720, H=1280)
        self.assertTrue(detected["outlined"])
        self.assertIsNone(detected["highlight"])
        self.assertAlmostEqual(detected["fixed_cx"], 360.0, delta=0.5)
        self.assertAlmostEqual(detected["fixed_base_y"], 780.0, delta=2.0)
        self.assertIn(detected["stroke_width"], (2, 3))
        self.assertGreaterEqual(detected["font_size"], 22.0)
        self.assertLessEqual(detected["font_size"], 26.0)

    def test_caption_fix_detects_and_draws_outlined_kept_shot(self):
        frame, _ = _render_synthetic_outlined("It's called RESILIA", size=24, sw=2, bg=(90, 105, 50))
        spans = cf.word_edits("It's called RESILIA", {"resilia": "NutriSecret"})
        self.assertEqual(spans, [(12, 19, "NUTRISECRET")])
        located = cf.locate(frame, [250, 756, 220, 32], "It's called RESILIA", spans, highlight=None)
        self.assertEqual(len(located), 1)
        self.assertTrue(located[0]["outlined"])
        out_img = cf.draw_word(Image.fromarray(frame), located[0], highlight=None)
        self.assertEqual(out_img.size, (720, 1280))


if __name__ == "__main__":
    unittest.main()
