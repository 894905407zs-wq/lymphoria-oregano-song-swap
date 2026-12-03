"""Fixes found on film 2799042573824154 (2026-11-21): caption words, kept spans, watermark timeline, other products."""
import json
from pathlib import Path
import tempfile
import unittest

import caption_fix
import ingredient_detect
import lyric_changes
import watermark_stamp


def line(identifier, original, revised, changed=True):
    return {'id': identifier, 'original_text': original, 'revised_text': revised, 'changed': changed, 'deleted': False}


class CaptionWordMapTests(unittest.TestCase):
    def test_phrases_map_whole_and_short_words_never_alone(self):
        mapping = caption_fix.word_map({'lines': [
            line('A', 'Stillingia, cleavers, prickly ash, red clover', 'Dandelion, cleavers, burdock root, red clover'),
            line('B', 'half a dropper morning and night', 'one stick pack morning and night'),
            line('C', 'tastes like honey', 'tastes like honey', changed=False)]})
        self.assertEqual(mapping['stillingia'], 'Dandelion')
        self.assertEqual(mapping['prickly ash'], 'burdock root')
        self.assertEqual((mapping['prickly'], mapping['ash']), ('burdock', 'root'))     # karaoke shows one word at a time
        self.assertEqual(mapping['half a dropper'], 'one stick pack')
        self.assertNotIn('a', mapping)
        self.assertNotIn('half', mapping)

    def test_real_lyric_wins_over_asr_hearing(self):
        row = line('C3', 'quickly ash gets the flow a', 'burdock root gets the flow her')
        row['lyric_original'] = 'prickly ash gets the flow her'
        mapping = caption_fix.word_map({'lines': [row]})
        self.assertEqual(mapping['prickly ash'], 'burdock root')
        self.assertNotIn('quickly ash', mapping)
        self.assertNotIn('a', mapping)

    def test_short_lone_words_never_map(self):
        mapping = caption_fix.word_map({'lines': [line('X', 'take a pill', 'take her pill'),
                                                  line('Y', 'the bottle and me', 'the box from me')]})
        self.assertEqual(mapping.get('bottle'), 'box')
        self.assertNotIn('a', mapping)
        self.assertNotIn('and', mapping)

    def test_case_follows_the_caption(self):
        self.assertEqual(caption_fix.match_case('Prickly', 'burdock'), 'Burdock')
        self.assertEqual(caption_fix.match_case('PRICKLY ASH', 'burdock root'), 'BURDOCK ROOT')
        self.assertEqual(caption_fix.match_case('prickly', 'Burdock'), 'burdock')

    def test_only_kept_picture_is_checked(self):
        spans = caption_fix.spans_to_check([{'start_s': 10.0, 'end_s': 20.0}], 30, 3000, [(330, 450), (480, 510)], pad=0)
        self.assertEqual(spans, [[300, 330], [450, 480], [510, 600]])


class WatermarkTimelineTests(unittest.TestCase):
    def test_kept_ranges_and_generated_spans_map_to_film_frames(self):
        video = {'frame_count': 250, 'video': {'width': 720, 'height': 1280}}
        tl = watermark_stamp.timeline({}, video, {'kept_frame_ranges': [[0, 100], [150, 300]]},
                                      {'replacements': [{'source_start': 2.0, 'source_end': 3.0}]}, 30.0)
        rows = [(s['source_in'], s['source_out'], s['out_in'], s['out_out'], s['picture_id']) for s in tl['segments']]
        self.assertEqual(rows, [(0, 60, 0, 60, None), (60, 90, 60, 90, 'generated'), (90, 100, 90, 100, None),
                                (150, 300, 100, 250, None)])


class WatermarkTemplateTests(unittest.TestCase):
    """Stored LYMPHORIA.CO template (ported from lymphloop-swap-claude): template first, OCR only as fallback."""

    def test_template_is_packaged(self):
        import watermark_template
        meta = watermark_template.available('LYMPHORIA')
        self.assertIsNotNone(meta)
        self.assertEqual(len(watermark_template.load(meta)['places']), 6)
        self.assertIsNone(watermark_template.available('NUFLOS'))

    def test_runs_grow_fades_and_pad(self):
        import numpy as np, watermark_template as wt
        col = np.zeros(100, np.float32); col[40:50] = .9; col[37:40] = .25; col[60] = .1
        on = wt.runs(col)
        self.assertTrue(on[37 - wt.PAD] and on[49 + wt.PAD])
        self.assertFalse(on[37 - wt.PAD - 1] or on[60])

    def _scan(self, template_result, ocr=False):
        from unittest import mock
        import watermark_template
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(watermark_stamp.media, 'probe', return_value={'frame_count': 10, 'video': {'width': 720, 'height': 1280}}), \
                mock.patch.object(watermark_stamp, 'file_sha256', return_value='x'), \
                mock.patch.object(watermark_template, 'scan', return_value=template_result) as tpl, \
                mock.patch.object(watermark_stamp.wb, 'fast_scan', side_effect=RuntimeError('ocr')) as ocr_scan:
            try:
                out = watermark_stamp.scan(Path(folder) / 'a.mp4', Path(folder) / 'wm', ocr=ocr)
            except RuntimeError:
                out = 'ocr'
            return out, tpl.called, ocr_scan.called

    def test_template_match_skips_ocr(self):
        hit = {'scanned_frames': 10, 'detections': [{'frame': 3, 'bbox': [1, 1, 2, 2]}], 'template': {'places': []},
               'positions': [{'box': [1, 1, 2, 2], 'orient': 'h', 'frames': 1, 'bursts': 1, 'offset_px': [0, 0]}]}
        out, tpl, ocr = self._scan(hit)
        self.assertEqual((out['method'], out['overlay_frames'], tpl, ocr), ('template', 1, True, False))

    def test_no_match_or_frame_mismatch_falls_back_to_ocr(self):
        self.assertEqual(self._scan(None)[0], 'ocr')
        self.assertEqual(self._scan({'scanned_frames': 9})[0], 'ocr')
        out, tpl, _ = self._scan({'scanned_frames': 10}, ocr=True)
        self.assertEqual((out, tpl), ('ocr', False))


class ScanOnlyAssetTests(unittest.TestCase):
    def test_run_made_before_scan_template_still_matches(self):
        import hashlib, production_orchestrator as po
        from runtime_state import atomic_json
        with tempfile.TemporaryDirectory() as folder:
            m = Path(folder) / 'manifest.json'
            rows = [{'path': 'a.jpg', 'sha256': '1', 'bytes': 1, 'roles': ['product_box']}]
            atomic_json(m, {'schema_version': 1, 'files': rows})
            old = hashlib.sha256(m.read_bytes()).hexdigest()
            atomic_json(m, {'schema_version': 1, 'files': rows + [{'path': 'w.npz', 'sha256': '2', 'bytes': 1, 'roles': ['watermark_template']}]})
            self.assertTrue(po.manifest_matches(m, old))
            atomic_json(m, {'schema_version': 1, 'files': [{**rows[0], 'sha256': '9'}]})
            self.assertFalse(po.manifest_matches(m, old))


class CaptionLineTests(unittest.TestCase):
    """Which OCR text in a source span is the song's caption (caption_copy helpers, 2026-11-21)."""

    def test_only_sung_caption_lines_in_band(self):
        import caption_copy
        det = lambda f, text, box: {'frame': f, 'text': text, 'bbox': box, 'confidence': 1}
        scan = {'width': 720, 'height': 1280, 'detections': [
            det(0, 'No alcohol', [280, 830, 160, 34]), det(3, 'No alcohol', [280, 830, 160, 34]),
            det(1, 'lymphatic drainage', [230, 700, 260, 40]),       # bottle print, also sung nowhere
            det(2, 'LYMPHORIA', [250, 1042, 130, 26]),               # floating watermark
            det(2, 'Buy 2, Get 1 FREE', [250, 900, 220, 30])]}       # phone page, not sung
        lines, band = caption_copy.caption_lines(scan, {'no', 'alcohol', 'sip'})
        self.assertEqual(sorted(lines), [0, 1, 2, 3])                # frames 1-2 bridged inside the line
        self.assertAlmostEqual(band, (830 + 17) / 1280, places=3)

    def test_short_sung_word_is_a_caption(self):
        import caption_copy
        scan = {'width': 720, 'height': 1280, 'detections': [{'frame': 0, 'text': 'it', 'bbox': [385, 833, 29, 29], 'confidence': 1}]}
        self.assertEqual(sorted(caption_copy.caption_lines(scan, {'it', 'grab'})[0]), [0])

    def test_product_print_is_not_a_caption_unless_sung(self):
        import caption_copy
        self.assertTrue(caption_copy.product_print('lymphatic drainage', {'no'}))
        self.assertFalse(caption_copy.product_print('lymphatic system', {'lymphatic', 'system'}))


class CaptionRenderTests(unittest.TestCase):
    """Generated shots: the source caption timeline drawn new (user 2026-11-22)."""

    def test_clean_line_against_lyrics(self):
        import caption_render as cr
        words = ['a', 'little', 'bottle', 'out', 'Lymphoria', 'there']
        self.assertEqual(cr.clean_line('DEdittle bottle', words), 'little bottle')
        self.assertEqual(cr.clean_line('BUR Lymphoria', words), 'Lymphoria')
        self.assertEqual(cr.clean_line('there,', words), 'there,')

    def test_karaoke_remap_cuts_phrase_in_proportion(self):
        import caption_render as cr
        m = {'half a dropper under your tongue': 'Just sip one stick pack', 'bottle': 'box', 'prickly ash': 'burdock root'}
        self.assertEqual(cr.karaoke_remap('Half', m), 'Just')
        self.assertEqual(cr.karaoke_remap('Half a', m), 'Just sip')
        self.assertEqual(cr.karaoke_remap('under your tongue', m), 'one stick pack')
        self.assertEqual(cr.karaoke_remap('a little bottle', m), 'a little box')
        self.assertEqual(cr.karaoke_remap('Prickly Ash', m), 'Burdock Root')
        self.assertEqual(cr.karaoke_remap('your face', m), 'your face')       # a lone common word is never swapped

    def test_events_fill_gaps_keep_single_reads_build_up(self):
        import caption_render as cr
        line = lambda t, lit=True: [{'text': t, 'cx': 360, 'cy': 850, 'lit': lit}]
        tl = [{'frame': f, 'lines': []} for f in range(60)]
        for f in range(0, 10): tl[f]['lines'] = line('a')
        for f in (14, 22): tl[f]['lines'] = line('little')        # OCR reads it every few frames only
        for f in range(30, 50): tl[f]['lines'] = line('a little bottle')
        ev = cr.events(tl)
        self.assertEqual([(e['start'], e['end'], e['lines'][0]['text']) for e in ev],
                         [(0, 14, 'a'), (14, 30, 'a little'), (30, 50, 'a little bottle')])

    def test_rows_join_the_highlighted_piece(self):
        import caption_render as cr
        rows = cr.rows_of([{'text': 'bottle', 'bbox': [400, 828, 100, 38], 'lit': True},
                           {'text': 'a little', 'bbox': [280, 834, 110, 28], 'lit': False}])
        self.assertEqual([(r['text'], r['lit']) for r in rows], [('a little bottle', True)])


class CaptionWordReplaceTests(unittest.TestCase):
    """Only the replaced word is erased and redrawn (2026-11-21, 2799042573824154 "DEdittle box" / "BUR LymphLoop")."""

    def test_word_edits_longest_first_no_overlap(self):
        mp = {'prickly ash': 'burdock root', 'prickly': 'burdock', 'ash': 'root', 'bottle': 'box'}
        self.assertEqual(caption_fix.word_edits('Prickly Ash and a bottle', mp), [(0, 11, 'Burdock Root'), (18, 24, 'box')])

    def test_last_word_on_box_dress_behind_first_word(self):
        import numpy as np
        h = 30
        white = np.zeros((50, 200), bool); green = np.zeros((50, 200), bool)
        white[15:40, 10:60] = True                   # "little" on a green dress
        green[:, 0:75] = True
        green[10:45, 90:170] = True                  # highlight box with "bottle"
        white[15:40, 100:160] = True; green[15:40, 100:160] = False
        runs = caption_fix.word_runs(white, green, h)
        self.assertEqual([r[2] for r in runs], [False, True])
        self.assertEqual(runs[0][:2], (10, 60))

    def test_unsung_ocr_words_do_not_count(self):
        vocab = {'lymphoria', 'little', 'bottle'}
        self.assertFalse(caption_fix.sung_word('BUR', vocab))
        self.assertTrue(caption_fix.sung_word('Lymphoria', vocab))
        self.assertTrue(caption_fix.sung_word('litlle', vocab))


class SinglePassRecutTests(unittest.TestCase):
    """render_graft_recut.py decodes and encodes once: deletion cut and new audio in one pass (2026-11-22)."""

    def test_cut_and_mux_in_one_encode(self):
        import subprocess, sys
        from runtime_state import file_sha256
        import render_graft_recut as rr
        ffmpeg = rr.media_tools(False)[0]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            master, audio = root / 'master.mp4', root / 'song.wav'
            subprocess.run([ffmpeg, '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=180x320:rate=30:duration=2',
                            '-pix_fmt', 'yuv420p', '-c:v', 'libx264', str(master)], check=True)
            subprocess.run([ffmpeg, '-v', 'error', '-f', 'lavfi', '-i', 'sine=frequency=440:duration=1.5', str(audio)], check=True)
            report = root / 'graft-report.json'
            report.write_text(json.dumps({'schema_version': 'suno-graft-report-v1', 'output_sha256': file_sha256(audio), 'fps': 30,
                                          'source_media': str(master), 'deletions': [{'start_s': 0.5, 'end_s': 1.0}]}))
            out, rep = root / 'out.mp4', root / 'out.json'
            argv = sys.argv
            sys.argv = ['render_graft_recut.py', '--visual-master', str(master), '--audio', str(audio),
                        '--graft-report', str(report), '--output', str(out), '--report', str(rep)]
            try:
                rr.main()
            finally:
                sys.argv = argv
            data = json.loads(rep.read_text())
            self.assertEqual((data['frames'], data['deleted_frames']), (45, 15))
            self.assertAlmostEqual(data['audio_duration'], 1.5, delta=.1)


class LyricChangesTests(unittest.TestCase):
    """v7: the agent writes changes.json from the source ASR; no Gemini preflight or GPT style review."""
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(); self.addCleanup(self.dir.cleanup)
        root = Path(self.dir.name)
        text = ("I said but I take drainage drops she turned the bottle over "
                "then she pulled a little bottle out of her purse its called lymphoria half a dropper "
                "my daughter was still in high school").split()
        self.asr = root / 'words.json'
        self.asr.write_text(json.dumps({'status': 'asr_complete_unreviewed',
                                        'words': [{'word': w, 'start': i * .5, 'end': i * .5 + .4} for i, w in enumerate(text)]}))
        self.changes, self.out = root / 'changes.json', root / 'map.json'
        self.base = {'competitor_brand': 'Lymphoria', 'competitor_words': ['dropper', 'drops', 'bottle', 'Stillingia'], 'changes': [
            {'id': 'C1', 'w': [0, 11], 'lyric': 'I said, but I take drainage drops! She turned the bottle over',
             'revised': 'I said, but I take drainage drops! She turned the bottle over', 'product_ref': 'other_product'},
            {'id': 'C2', 'w': [12, 27], 'lyric': "Then she pulled a little bottle out of her purse. It's called Lymphoria, half a dropper",
             'revised': "Then she pulled a little box out of her purse. It's called LymphLoop, one stick pack", 'product_ref': 'target'}]}

    def build(self, spec):
        self.changes.write_text(json.dumps(spec))
        return lyric_changes.build(self.asr, self.changes, self.out)

    def test_other_product_kept_target_changed_and_neighbours_filled(self):
        result = self.build(self.base)
        lines = {l['id']: l for l in result['lines']}
        self.assertFalse(lines['C1']['changed'])
        self.assertTrue(lines['C2']['changed'])
        self.assertEqual(lines['C2']['lyric_original'][:8], 'Then she')
        self.assertTrue(any(i.startswith('U') for i in lines))          # unchanged words become plain lines
        self.assertEqual(result['changes_sha256'], lyric_changes.file_sha256(self.changes))
        # "still in" sounds like Stillingia: reported for the agent to judge, not an error
        self.assertEqual([x['words'] for x in result['unlisted_competitor_words']], [['Stillingia']])

    def test_target_line_must_drop_competitor_words_and_sing_our_brand(self):
        for revised in ("Then she pulled a little bottle out of her purse. It's called LymphLoop, one stick pack",
                        "Then she pulled a little box out of her purse. It's called it, one stick pack"):
            spec = json.loads(json.dumps(self.base)); spec['changes'][1]['revised'] = revised
            with self.subTest(revised=revised), self.assertRaises(lyric_changes.LyricError):
                self.build(spec)

    def test_other_product_line_is_never_rewritten(self):
        spec = json.loads(json.dumps(self.base)); spec['changes'][0]['revised'] = 'I take drainage sticks'
        with self.assertRaises(lyric_changes.LyricError):
            self.build(spec)

    def test_brand_is_required_and_ranges_cannot_overlap(self):
        spec = json.loads(json.dumps(self.base)); del spec['competitor_brand']
        with self.assertRaises(lyric_changes.LyricError):
            self.build(spec)
        spec = json.loads(json.dumps(self.base)); spec['changes'][1]['w'] = [10, 27]
        with self.assertRaises(lyric_changes.LyricError):
            self.build(spec)


class IngredientMatchTests(unittest.TestCase):
    def test_our_herbs_are_kept_and_others_reviewed(self):
        ours = {'cleavers', 'red clover', 'burdock root', 'burdock', 'dandelion'}
        self.assertTrue(ingredient_detect.is_ours('Cleavers', '', ours))
        self.assertTrue(ingredient_detect.is_ours('unknown', 'Red Clover', ours))
        self.assertFalse(ingredient_detect.is_ours('Prickly Ash', 'Prickly Ash', ours))
        self.assertFalse(ingredient_detect.is_ours('Stillingia', '', ours))


if __name__ == '__main__':
    unittest.main()
