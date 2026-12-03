"""Offline real-media parity, cache invalidation and shared-slot tests."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops
import media_preparation as media
from runtime_state import file_sha256
import workflow


class MediaPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ffmpeg, cls.ffprobe = workflow.media_tools(False)

    def make_video(self, path):
        subprocess.run([self.ffmpeg, '-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i',
                        'testsrc2=size=160x240:rate=24:duration=3', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(path)], check=True)

    def test_batched_frames_match_independent_exact_source_extraction(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/'source.mp4'
            self.make_video(source)
            times = [0.25, 0.75, 1.25, 1.75, 2.1, 2.5]
            samples = [(at, root/f'batch-{i}.jpg') for i, at in enumerate(times)]
            media.extract_frames(source, samples, self.ffmpeg)
            for i, at in enumerate(times):
                single = root/f'single-{i}.jpg'
                subprocess.run([self.ffmpeg, '-y', '-hide_banner', '-loglevel', 'error', '-ss', f'{at:.6f}', '-i', str(source),
                                '-frames:v', '1', '-q:v', '2', str(single)], check=True)
                with Image.open(single) as left, Image.open(samples[i][1]) as right:
                    self.assertIsNone(ImageChops.difference(left.convert('RGB'), right.convert('RGB')).getbbox(), f'time={at}')

    def test_evidence_bundle_cache_resume_and_changed_interval_invalidation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/'source.mp4'
            self.make_video(source)
            segments = root/'segments.json'
            segments.write_text(json.dumps({'segments': [{'id':'S01','start':0.1,'end':2.5,'person_reference_times':[0.5,1.5]}]}))
            args = argparse.Namespace(video=source, segments=segments, run=root/'run', candidate_count=5,
                                      samples_per_second=2, fetch_media_tools=False, prep_workers=1)
            workflow.prepare_evidence_bundle(args)
            initial = json.loads((args.run/'segment-manifest.json').read_text())
            with patch.object(media, '_transcode', side_effect=AssertionError('cached transcode')), \
                 patch.object(media, 'extract_frames', side_effect=AssertionError('cached frames')):
                workflow.prepare_evidence_bundle(args)
            old_clip = Path(initial['segments'][0]['target_clip'])
            old_hash = file_sha256(old_clip)
            segments.write_text(json.dumps({'segments': [{'id':'S01','start':0.2,'end':2.5,'person_reference_times':[0.5,1.5]}]}))
            workflow.prepare_evidence_bundle(args)
            updated = json.loads((args.run/'segment-manifest.json').read_text())
            self.assertNotEqual(initial['segments'][0]['target_clip'], updated['segments'][0]['target_clip'])
            self.assertEqual(file_sha256(old_clip), old_hash)
            self.assertTrue(list((args.run/'manifest-history').glob('*.json')))

    def test_shot_endpoint_snaps_to_last_in_shot_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/'source.mp4'
            self.make_video(source)
            times = media.snap_reference_times(source, [1.5, 3], 0, 3, self.ffprobe)
            self.assertLess(times[-1], 3)
            self.assertAlmostEqual(times[-1], 71/24, places=5)
            media.extract_frames(source, [(times[-1], root/'last.jpg')], self.ffmpeg)
            self.assertTrue((root/'last.jpg').is_file())

    def test_evidence_bundle_builds_both_manifests_with_one_frame_extraction(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/'source.mp4'
            self.make_video(source)
            segments = root/'segments.json'
            segments.write_text(json.dumps({'segments': [
                {'id':'S01','start':0.1,'end':2.5,'person_reference_times':[0.5,1.5]}
            ]}))
            args = argparse.Namespace(video=source, segments=segments, run=root/'run', candidate_count=5,
                                      samples_per_second=2, fetch_media_tools=False, prep_workers=1)
            with patch.object(media, 'extract_frames', wraps=media.extract_frames) as extraction:
                workflow.prepare_evidence_bundle(args)
            self.assertEqual(extraction.call_count, 1)
            bundle = json.loads((args.run/'evidence-bundle.json').read_text())
            self.assertEqual(bundle['decode_policy'], 'one_combined_frame_extraction_per_segment')
            self.assertTrue((args.run/'segment-manifest.json').is_file())
            self.assertTrue((args.run/'prompt-review-manifest.json').is_file())

    def prepare_reference_fixture(self, root):
        source = root / 'source.mp4'
        self.make_video(source)
        segments = root / 'segments.json'
        segments.write_text(json.dumps({'segments': [{'id': 'S01', 'start': .5, 'end': 1.5}]}))
        prep = argparse.Namespace(video=source, segments=segments, run=root / 'run', candidate_count=3,
                                  samples_per_second=2, fetch_media_tools=False, prep_workers=1)
        workflow.prepare_evidence_bundle(prep)
        registration = argparse.Namespace(video=source, run=prep.run, segment_id='S01', role='person',
                                          source_time=.75, crop=[20, 30, 80, 100], same_scene_reason='',
                                          fetch_media_tools=False)
        return prep, registration

    def test_register_real_crop_and_nearby_reference_preserves_bundle_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            prep, args = self.prepare_reference_fixture(root)
            person = workflow.register_reference(args)
            with Image.open(person) as image:
                # The inherited API normalizes small crops to a >=300px short
                # edge for reference upload; source crop coordinates stay 80x100.
                self.assertEqual(image.size, (300, 376))
            with patch.object(media.subprocess, 'run', wraps=media.subprocess.run) as run:
                self.assertEqual(workflow.register_reference(args), person)
                self.assertFalse(any(str(command.args[0][0]) == self.ffmpeg for command in run.call_args_list))
            args.role, args.source_time, args.crop = 'scene', 2.0, None
            args.same_scene_reason = 'Same person and kitchen immediately after this product shot'
            scene = workflow.register_reference(args)
            manifest_path = prep.run / 'segment-manifest.json'
            bundle = json.loads((prep.run / 'evidence-bundle.json').read_text())
            self.assertEqual(bundle['segment_manifest_sha256'], file_sha256(manifest_path))
            workflow.prepare_evidence_bundle(prep)
            manifest = json.loads(manifest_path.read_text())
            segment = manifest['segments'][0]
            self.assertIn(str(person), [row['file'] for row in segment['person_candidates']])
            self.assertNotIn(str(scene), [row['file'] for row in segment['person_candidates']])
            self.assertIn(str(scene), [row['file'] for row in segment['scene_candidates']])
            self.assertNotIn(str(person), [row['file'] for row in segment['scene_candidates']])
            for role in ('person', 'scene'):
                row = next(row for row in segment[role + '_candidates'] if row.get('registration'))
                media.validate_registered_reference(row, segment, manifest)

    def test_reference_registration_rejects_invalid_source_time_crop_and_missing_reason(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _, args = self.prepare_reference_fixture(root)
            invalid = [({'source_time': 3.0}, 'within'), ({'source_time': -1}, 'within'),
                       ({'source_time': float('nan')}, 'within'),
                       ({'source_time': 2.0}, 'same-scene-reason'),
                       ({'crop': [-1, 0, 20, 20]}, 'crop'),
                       ({'crop': [0, 0, 300, 100]}, 'crop'),
                       ({'crop': [0, 0, 1, 1]}, 'crop'),
                       ({'crop': [0, 0, 20.5, 20]}, 'integer'),
                       ({'segment_id': 'missing'}, 'existing segment')]
            for fields, message in invalid:
                with self.subTest(fields=fields):
                    changed = argparse.Namespace(**{**vars(args), **fields})
                    with self.assertRaisesRegex(ValueError, message):
                        workflow.register_reference(changed)
            other = root / 'other.mp4'
            other.write_bytes(args.video.read_bytes() + b'different-source')
            args.video = other
            with self.assertRaisesRegex(ValueError, 'same source'):
                workflow.register_reference(args)

    def test_generation_accepts_registered_source_reference_and_rejects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            prep, args = self.prepare_reference_fixture(root)
            person = workflow.register_reference(args)
            args.role, args.source_time, args.crop = 'scene', 2.0, None
            args.same_scene_reason = 'Same kitchen and cast in the adjacent shot'
            scene = workflow.register_reference(args)
            segment_manifest = prep.run / 'segment-manifest.json'
            review_manifest = prep.run / 'prompt-review-manifest.json'
            segment = json.loads(segment_manifest.read_text())['segments'][0]
            review = json.loads(review_manifest.read_text())['segments'][0]['review_frames'][0]['file']
            product = root / 'product.png'
            Image.new('RGB', (50, 50), 'cyan').save(product)
            beat = {'start': 0, 'end': 1, 'shot': 'medium', 'characters': ['P1'], 'scene': 'kitchen',
                    'action': 'holds box', 'product_interaction': 'holds LymphLoop', 'prompt_text': 'Hold box.'}
            gemini, gpt = root / 'gemini.json', root / 'gpt.json'
            gemini.write_text(json.dumps({'segment_id': 'S01', 'prompt_source': 'gemini_segment_reverse',
                                         'source_timeline': [beat], 'replacement_timeline': [beat]}))
            gpt.write_text(json.dumps({'segment_id': 'S01', 'review_source': 'gpt_frame_review', 'status': 'approved',
                'checks': {key: True for key in ('generation_ready', 'person_cards_correct', 'product_reference_correct',
                                               'source_reconstruction_complete', 'second_timeline_complete')},
                'second_timeline': [beat], 'final_seedance_prompt': 'Hold box.',
                'character_card_bindings': [{'reference_assets': [str(person)]}],
                'product_reference_assets': [str(product)]}))
            job = {'id': 'S01', 'prompt_source': 'gpt_reviewed_gemini_segment_reverse', 'prompt': 'Hold box.',
                   'target_clip': segment['target_clip'], 'source_start': .5, 'source_end': 1.5, 'people_present': True,
                   'scene_reference_assets': [str(scene)], 'person_reference_assets': [str(person)],
                   'product_reference_assets': [str(product)], 'reference_assets': list(map(str, (scene, person, product))),
                   'review_frame_assets': [review], 'gemini_prompt_file': str(gemini), 'gpt_review_file': str(gpt)}
            generation = {'schema_version': 3, 'segment_manifest': str(segment_manifest),
                          'prompt_review_manifest': str(review_manifest), 'jobs': [job]}
            workflow.validate_generation_manifest(generation, root / 'generation.json', [job])
            person.write_bytes(person.read_bytes() + b'changed')
            with self.assertRaisesRegex(ValueError, 'bytes changed'):
                workflow.validate_generation_manifest(generation, root / 'generation.json', [job])


if __name__ == '__main__':
    unittest.main()
