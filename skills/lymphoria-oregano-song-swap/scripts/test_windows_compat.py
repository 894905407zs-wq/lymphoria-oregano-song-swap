#!/usr/bin/env python3
"""Offline cross-platform / Windows compatibility regression tests."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import caption_clean as cc
import caption_fix as cf
import generation_runtime as gr
import ocr_scan
import package_skill
import watermark_brand as wb
import watermark_stamp as ws
import workflow


class WindowsCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ffmpeg, cls.ffprobe = workflow.media_tools(False)

    def _make_video(self, root: Path, frames: int = 6) -> Path:
        out = root / "sample.mp4"
        subprocess.run([
            self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c=black:size=160x240:rate=6:duration={frames / 6:.3f}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out),
        ], check=True)
        return out

    def test_win32_selects_cross_platform_ocr_without_swift_or_fcntl(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            with patch.object(cc.sys, "platform", "win32"), patch.dict(os.environ, {}, clear=False):
                os.environ.pop("REPLACE_PRODUCT_OCR_BACKEND", None)
                self.assertFalse(cc.use_vision_ocr())
                self.assertEqual(cc.scanner(work).name, "ocr_scan.py")
                cmd = cc.scanner_cmd(work)
                self.assertEqual(cmd[1:], [str(cc.HERE / "ocr_scan.py"), "text"])
                wcmd = ws.watermark_scanner_cmd(work)
                self.assertEqual(wcmd[1:], [str(ws.HERE / "ocr_scan.py"), "watermark"])

    def test_ocr_scan_text_and_watermark_match_swift_json_schemas(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = self._make_video(root, frames=6)
            calls = {"n": 0}

            def fake_ocr(_bgr):
                calls["n"] += 1
                return [
                    ([[10, 180], [140, 180], [140, 200], [10, 200]], "Diente de león", 0.96),
                    ([[5, 10], [80, 10], [80, 28], [5, 28]], "@LYMPHORIA", 0.91),
                    ([[5, 40], [80, 40], [80, 58], [5, 58]], "LyMPHOR", 0.91),
                ], None

            text_json = root / "text.json"
            text_rec = ocr_scan.scan_text(video, text_json, ocr_fn=fake_ocr)
            loaded_text = json.loads(text_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded_text["type"], "lymphloop_text_scan")
            self.assertEqual(loaded_text["frame_count"], 6)
            self.assertEqual(loaded_text["width"], 160)
            self.assertEqual(loaded_text["height"], 240)
            # Identical solid frames reuse cached OCR result (only 1 OCR call for 6 identical frames).
            self.assertEqual(calls["n"], 1)
            self.assertTrue(any(d["text"] == "Diente de león" for d in loaded_text["detections"]))
            self.assertEqual(text_rec["frame_count"], 6)

            wm_json = root / "wm.json"
            ocr_scan.scan_watermark(
                video, wm_json, "deadbeef",
                pattern=r"(PHOR|HORI|RHOR|MPHO(?!O))",
                target="LYMPHORIA",
                step=2,
                ranges_spec="0-6",
                ocr_fn=fake_ocr,
            )
            loaded_wm = json.loads(wm_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded_wm["type"], "lymphloop_watermark_scan")
            self.assertEqual(loaded_wm["scanned_frames"], 3)
            self.assertEqual([d["frame"] for d in loaded_wm["detections"]], [0, 2, 4])
            # Cursive "LyMPHOR" is filtered out; "@LYMPHORIA" is kept with +2px padding.
            self.assertTrue(all(d["text"] == "@LYMPHORIA" for d in loaded_wm["detections"]))
            self.assertEqual(loaded_wm["detections"][0]["bbox"], [3, 8, 79, 22])

    def test_bundled_font_fallback_exists_for_windows_and_linux(self):
        self.assertTrue(any(Path(p).is_file() and p.endswith("LiberationSans-Bold.ttf") for p in wb.FONTS))
        self.assertTrue(any(Path(p).is_file() and p.endswith("LiberationSans-Bold.ttf") for p, _ in cf.FONTS))
        self.assertTrue(any("C:/Windows/Fonts/" in p for p in wb.FONTS))
        self.assertTrue(any("C:/Windows/Fonts/" in p for p, _ in cf.FONTS))

    def test_vendored_x100_client_loads_self_contained_without_external_skill(self):
        mod = gr._load_x100_module()
        self.assertEqual(Path(mod.__file__).resolve(), (Path(gr.__file__).resolve().parent / "x100.py").resolve())
        self.assertTrue(hasattr(mod, "Client") and hasattr(mod, "upload") and hasattr(mod, "download"))

    def test_package_skill_allowlist_passes_secret_and_path_scan(self):
        selected = package_skill.files(package_skill.ROOT)
        names = {rel for rel, _ in selected}
        self.assertIn("scripts/ocr_scan.py", names)
        self.assertIn("scripts/x100.py", names)
        self.assertIn("scripts/test_windows_compat.py", names)


if __name__ == "__main__":
    unittest.main()
