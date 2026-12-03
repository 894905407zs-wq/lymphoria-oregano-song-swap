"""Tests verifying that ALL external Gemini steps in replace-product-prompts-timecode
now execute natively via the current Antigravity agent with zero external Gemini calls."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import agent_native as an
import analyze_video_gemini as avg
import flash_screen
import gemini_detect as gd
import ingredient_detect as ing
import media_pipeline as media
import production_guard as guard
import production_orchestrator as po
from runtime_state import atomic_json, file_sha256
import watermark_brand as wb


def _make_mp4(path: Path, dur=2.0, fps=24):
    subprocess.run([
        media.binary('ffmpeg'), '-v', 'error', '-y',
        '-f', 'lavfi', '-i', f'color=c=teal:s=360x640:r={fps}:d={dur}',
        '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', str(path),
    ], check=True)


class TimecodeNativeZeroGeminiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / 'source.mp4'
        self.timecoded = self.root / 'timecoded.mp4'
        self.source.write_bytes(b'src-video-bytes')
        self.timecoded.write_bytes(b'tc-video-bytes')
        self.source_map = self.root / 'source-map.json'
        atomic_json(self.source_map, {
            'source_video': str(self.source),
            'source_sha256': file_sha256(self.source),
            'timecoded_video': str(self.timecoded),
            'timecoded_sha256': file_sha256(self.timecoded),
            'fps': 30,
            'frame_count': 300,
            'mapping_validated': True,
        })

    def tearDown(self):
        self.tmp.cleanup()

    def test_is_native_defaults_true_and_env_override(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('REPLACE_PRODUCT_ALLOW_EXTERNAL_GEMINI', None)
            os.environ.pop('REPLACE_PRODUCT_NO_EXTERNAL_GEMINI', None)
            self.assertTrue(an.is_native())
        with patch.dict(os.environ, {'REPLACE_PRODUCT_ALLOW_EXTERNAL_GEMINI': '1'}, clear=False):
            self.assertFalse(an.is_native())

    def test_gemini_detect_native_prompt_and_import_passes_cached_gate(self):
        out_dir = self.root / 'gemini'
        # Step 1: running without --import-candidates returns agent inspection instructions (no network/key)
        with patch.object(gd.urllib.request, 'urlopen', side_effect=AssertionError('no network')), \
                patch.object(gd.credentials, 'read_saved', side_effect=AssertionError('no key')):
            r1 = gd.execute(argparse.Namespace(
                video=self.timecoded, output_dir=out_dir, source_map=self.source_map,
                allow_upload=False, import_candidates=None,
            ))
            self.assertEqual(r1['status'], 'agent_inspection_required')
            self.assertEqual(r1['mode'], an.NATIVE_MODE)

            # Step 2: importing agent-authored candidates writes full canonical records and passes validate_cached_detection
            cand_in = self.root / 'agent_cands.json'
            rows = [{'start_time': '00:00:01:00', 'end_time': '00:00:03:15', 'type': '完整展示', 'details': '棕色滴剂瓶'}]
            atomic_json(cand_in, rows)
            r2 = gd.execute(argparse.Namespace(
                video=self.timecoded, output_dir=out_dir, source_map=self.source_map,
                allow_upload=False, import_candidates=cand_in,
            ))
            self.assertEqual(r2['status'], 'completed')
            self.assertEqual(r2['mode'], an.NATIVE_MODE)
            self.assertEqual(r2['count'], 1)

            # Fail-closed gate must validate the native records cleanly
            verified = gd.validate_cached_detection(out_dir, self.source_map)
            self.assertEqual(verified['rows'], rows)

    def test_ingredient_detect_native_import_filters_our_ingredients(self):
        out_dir = self.root / 'ingredients'
        findings = [
            {'start_time': '00:00:01:00', 'end_time': '00:00:02:00', 'ingredient': 'dandelion', 'visual': 'yellow flower', 'caption_text': ''},
            {'start_time': '00:00:04:00', 'end_time': '00:00:05:10', 'ingredient': 'stillingia', 'visual': 'root', 'caption_text': 'STILLINGIA'},
        ]
        in_file = self.root / 'agent_ingredients.json'
        atomic_json(in_file, findings)
        buf = io.StringIO()
        with patch.object(gd.urllib.request, 'urlopen', side_effect=AssertionError('no network')), \
                patch.object(ing.credentials, 'read_saved', side_effect=AssertionError('no key')), \
                contextlib.redirect_stdout(buf):
            rc = ing.main(['--source-map', str(self.source_map), '--output-dir', str(out_dir), '--import-findings', str(in_file)])
        self.assertEqual(rc, 0)
        summary = json.loads(buf.getvalue())
        self.assertEqual(summary['mode'], an.NATIVE_MODE)
        self.assertEqual(summary['findings'], 2)
        self.assertEqual(len(summary['to_review']), 1)
        self.assertEqual(summary['to_review'][0][2], 'stillingia')

    def test_analyze_video_gemini_prepare_native_and_import_facts(self):
        clip = self.root / 'S001.mp4'
        clip.write_bytes(b'clip-bytes')
        facts_in = self.root / 'S001-raw.json'
        facts_out = self.root / 'S001-facts.json'
        atomic_json(facts_in, {
            'segment_id': 'S001',
            'shots': [{'start': 0.0, 'end': 4.0, 'what_is_seen': 'Woman holds bottle', 'competitor': 'amber dropper bottle'}],
        })
        buf1, buf2 = io.StringIO(), io.StringIO()
        with patch.object(avg, 'obtain_key', side_effect=AssertionError('no key')):
            with patch.object(sys, 'argv', ['analyze', str(clip), '--stage', 'reverse', '--product-form', 'sachet',
                                            '--output', str(facts_out), '--prepare-native']), \
                    contextlib.redirect_stdout(buf1):
                self.assertEqual(avg.main(), 0)
            info = json.loads(buf1.getvalue())
            self.assertEqual(info['mode'], an.NATIVE_MODE)

            with patch.object(sys, 'argv', ['analyze', str(clip), '--stage', 'reverse', '--product-form', 'sachet',
                                            '--output', str(facts_out), '--response-json', '--import-facts', str(facts_in)]), \
                    contextlib.redirect_stdout(buf2):
                self.assertEqual(avg.main(), 0)
        written = json.loads(facts_out.read_text(encoding='utf-8'))
        self.assertEqual(written['prompt_source'], 'agent_segment_facts')
        self.assertTrue(facts_out.with_suffix('.request-cache.json').is_file())

    def test_flash_screen_blocked_and_watermark_runs_native(self):
        with self.assertRaises(RuntimeError):
            flash_screen.call_flash([('text', 'hi')], {}, self.root)

        vid = self.root / 'wm.mp4'
        _make_mp4(vid, dur=1.0, fps=24)
        plan_rec = {
            'track_list': [{'id': 0, 'vertical': True, 'box': [10, 10, 20, 120], 'mid': 5,
                            'frames': 4, 'orient': 'v_down', 'orient_source': 'default'}],
            'stamps': {'5': [{'track': 0, 'orient': 'v_down'}]},
        }
        places = [{'id': 0, 'box': [10, 10, 20, 120], 'vertical': True, 'orient': 'v_down', 'first': 2}]
        res = wb.orient_tracks(plan_rec, vid, self.root, places=places)
        self.assertEqual(res['track_list'][0]['orient'], 'v_down')
        classified = wb.classify_places(places, vid, [], self.root)
        self.assertEqual(classified[0]['kind'], 'unsure')
        self.assertIn('agent_native', classified[0]['kind_reason'])

    def test_production_guard_accepts_native_flags_and_orchestrator_uses_native_mode(self):
        run = self.root / 'run'
        po.init_run(self.source, run)
        vd = run / 'visual-detection'
        vd.mkdir(parents=True)
        atomic_json(vd / 'source-map.json', {
            'source_video': str(self.source), 'source_sha256': file_sha256(self.source),
            'timecoded_video': str(self.timecoded), 'timecoded_sha256': file_sha256(self.timecoded),
            'fps': 30, 'frame_count': 300, 'mapping_validated': True,
        })
        nxt = po.next_action(run)
        self.assertEqual(nxt['action'], 'detect_products')
        self.assertIn('gemini_detect.py', nxt['command'])
        self.assertNotIn('--allow-upload', nxt['command'])
        self.assertIn('--import-candidates', nxt['instruction'])

        # production_guard must allow native import flags at visual_detection stage
        cands = vd / 'agent-cands.json'
        cands.write_text('[]', encoding='utf-8')
        self.assertEqual(
            guard.check_production_stage('gemini_detect.py', [
                str(self.timecoded), '--source-map', str(vd / 'source-map.json'),
                '--output-dir', str(vd / 'gemini'), '--import-candidates', str(cands),
            ]),
            run.resolve(),
        )


if __name__ == '__main__':
    unittest.main()
