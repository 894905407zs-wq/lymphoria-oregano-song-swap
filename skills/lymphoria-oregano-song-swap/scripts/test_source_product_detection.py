"""Offline control/evidence tests. Fixtures are not real semantic QA approvals."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import gemini_detect
import source_product_detection as detection
from runtime_state import atomic_json, file_sha256
import workflow


class OfflineReply:
    def __init__(self, body=b'', headers=None):
        self.body = json.dumps(body).encode() if not isinstance(body, bytes) else body
        self.headers = headers or {}
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def read(self): return self.body


class SourceProductDetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ffmpeg, cls.ffprobe = workflow.media_tools(False)

    def video(self, root, fps=30):
        source = root / 'source.mp4'
        subprocess.run([self.ffmpeg,'-hide_banner','-loglevel','error','-f','lavfi','-i',
                        f'testsrc2=size=240x320:rate={fps}:duration=2','-c:v','libx264','-pix_fmt','yuv420p',str(source)],check=True)
        return source

    def fixture(self, root, fps=30):
        source = self.video(root, fps)
        source_map = detection.prepare(source, root/'detection')
        candidate = self.offline_detect(source_map, [{'start_time': detection.frame_to_tc(fps,fps),
            'end_time':detection.frame_to_tc(fps+fps//2,fps),'type':'complete','details':'Synthetic test interval'}])
        manifest = detection.review(source_map,candidate,root/'coarse')
        return source_map,candidate,manifest

    def offline_detect(self, source_map, rows):
        """Run the actual detector against a fake transport, never an API."""
        uploaded = {'name':'files/offline-fixture',
                    'uri':gemini_detect.API+'/v1beta/files/offline-fixture', 'state':'ACTIVE'}
        raw = {'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':json.dumps(rows)}]}}]}
        transport = Mock(side_effect=[
            OfflineReply(headers={'X-Goog-Upload-URL':gemini_detect.API+'/upload/offline-fixture'}),
            OfflineReply({'file':uploaded}), OfflineReply(uploaded), OfflineReply(raw)])
        output = source_map.parent/'gemini'
        args = argparse.Namespace(video=Path(detection.load(source_map)['timecoded_video']),
            output_dir=output, source_map=source_map, allow_upload=True)
        result = gemini_detect.execute(args, opener=transport,
            key_reader=Mock(return_value='offline-key'), sleep=lambda _:None)
        self.assertEqual(transport.call_count, 4)
        return Path(result['candidates'])

    def swept(self, root, source_map):
        manifest = detection.sweep(source_map, root/'sweep')
        return {'manifest': str(manifest), 'manifest_sha256': file_sha256(manifest), 'reviewed': True, 'findings': []}

    def reviewed(self, root, source_map, candidate, coarse, first, last):
        data = detection.load(source_map)
        fine = detection.review(source_map,candidate,root/'fine',step_frames=1,
            frame_ranges=[[max(0,first-1),min(data['last_frame'],first+1)],
                          [max(0,last-1),min(data['last_frame'],last+1)]])
        value = detection.load(root/'coarse/review-template.json')
        value.update(mapping_spot_checks_reviewed=True,outer_edges_clear=True,full_sweep=self.swept(root,source_map),
            review_manifests=[{'path':str(p),'sha256':file_sha256(p)} for p in (coarse,fine)],
            reviewed_window_ids=list({row['window_id'] for p in (coarse,fine) for row in detection.load(p)['windows']}),
            intervals=[{'candidate_index':1,'first_visible_frame':first,'last_visible_frame':last,
                        'type':'fixture','details':'Offline schema fixture, not a real product finding'}])
        path = root/'verified.json'; atomic_json(path,value)
        return path

    def test_cfr_24_25_30_sampling_and_cache(self):
        for fps in (24,25,30):
            with self.subTest(fps=fps), tempfile.TemporaryDirectory() as temp:
                root=Path(temp); source_map,candidate,manifest=self.fixture(root,fps)
                data=detection.load(source_map)
                self.assertEqual(data['fps'],fps)
                self.assertEqual(data['frame_count'],fps*2)
                self.assertEqual(len(data['source_pts_seconds']),fps*2)
                frames=detection.load(manifest)['images']
                self.assertTrue(frames)
                self.assertEqual(len({row['frame'] for row in frames}),len(frames))
                with patch.object(detection.subprocess,'run',side_effect=AssertionError('cached prepare must not decode')):
                    self.assertEqual(detection.prepare(root/'source.mp4',root/'detection'),source_map)
                with patch.object(detection,'_extract',side_effect=AssertionError('cached review must not extract')):
                    self.assertEqual(detection.review(source_map,candidate,root/'coarse'),manifest)

    def test_end_padding_is_idempotent_and_includes_eof(self):
        for first,last,expected in ((30,45,49),(30,59,60)):
            with self.subTest(last=last),tempfile.TemporaryDirectory() as temp:
                root=Path(temp); source_map,candidate,coarse=self.fixture(root)
                checked=self.reviewed(root,source_map,candidate,coarse,first,last)
                gate=detection.finalize(source_map,candidate,checked,root/'final')
                result=detection.validate_gate_receipt(gate,detection.load(gate))
                self.assertEqual(result['segments'][0]['end_frame_exclusive'],expected)
                self.assertEqual(result['segments'][0]['start_frame'],first)
                before=file_sha256(gate)
                self.assertEqual(detection.finalize(source_map,candidate,checked,root/'final'),gate)
                self.assertEqual(before,file_sha256(gate))
                self.assertEqual(result['segments'][0]['end'],expected/30)
                detected=detection.load(root/'final/detected-segments.json')
                self.assertEqual(detected['source_video'],str((root/'source.mp4').resolve()))
                self.assertNotEqual(detected['source_video'],detection.load(source_map)['timecoded_video'])

    def test_unreviewed_or_coarse_only_cannot_finalize(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source_map,candidate,coarse=self.fixture(root)
            with self.assertRaisesRegex(detection.DetectionError,'actually review'):
                detection.finalize(source_map,candidate,root/'coarse/review-template.json',root/'final')
            checked=self.reviewed(root,source_map,candidate,coarse,30,45)
            value=detection.load(checked)
            value['review_manifests']=value['review_manifests'][:1]
            value['reviewed_window_ids']=[row['window_id'] for row in detection.load(coarse)['windows']]
            atomic_json(checked,value)
            with self.assertRaisesRegex(detection.DetectionError,'frame-by-frame'):
                detection.finalize(source_map,candidate,checked,root/'final')

    def test_bad_json_timecodes_and_noninteger_rate(self):
        for tc in ('00:60:00:00','00:00:60:00','-1:00:00:00','00:00:00:30','x',None):
            with self.subTest(tc=tc),self.assertRaises(detection.DetectionError):
                detection.tc_to_frame(tc,30)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source=self.video(root,'30000/1001')
            with self.assertRaisesRegex(detection.DetectionError,'noninteger'):
                detection.prepare(source,root/'detector')
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source_map,candidate,_=self.fixture(root)
            atomic_json(candidate,[{'start_time':'00:00:01:00','end_time':'00:00:03:00','type':'x','details':'x'}])
            with self.assertRaisesRegex(detection.DetectionError,'outside'):
                detection.candidates(candidate,detection.load(source_map))
            atomic_json(candidate,{'intervals':[]})
            with self.assertRaisesRegex(detection.DetectionError,'array'):
                detection.candidates(candidate,detection.load(source_map))

    def test_actual_pts_not_only_metadata_are_checked(self):
        fake={'streams':[{'avg_frame_rate':'30/1','r_frame_rate':'30/1','time_base':'1/30000','width':10,'height':10}],
              'frames':[{'best_effort_timestamp':value} for value in (0,1000,2200,3000)]}
        with patch.object(detection.subprocess,'run',return_value=subprocess.CompletedProcess([],0,json.dumps(fake),'')):
            with self.assertRaisesRegex(detection.DetectionError,'PTS'):
                detection.probe_cfr(Path('fixture.mp4'),'ffprobe')

    def test_extension_reuses_existing_frame_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source_map,candidate,manifest=self.fixture(root)
            cache=root/'detection/frame-cache'/detection.load(source_map)['timecoded_sha256'][:16]
            before={p.name:p.stat().st_mtime_ns for p in cache.glob('*.jpg')}
            extended=detection.review(source_map,candidate,root/'extended',extend_manifest=manifest,extend_seconds=3,edge='after')
            self.assertTrue(detection.load(extended)['windows'])
            self.assertTrue(all((cache/name).stat().st_mtime_ns==mtime for name,mtime in before.items()))

    def test_empty_candidates_still_need_actual_mapping_review(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source=self.video(root)
            source_map=detection.prepare(source,root/'detection')
            candidate=self.offline_detect(source_map,[])
            manifest=detection.review(source_map,candidate,root/'empty')
            self.assertEqual(detection.load(manifest)['images'],[])
            checked=detection.load(root/'empty/review-template.json')
            checked.update(mapping_spot_checks_reviewed=True,outer_edges_clear=True,full_sweep=self.swept(root,source_map))
            review_path=root/'verified.json'; atomic_json(review_path,checked)
            gate=detection.finalize(source_map,candidate,review_path,root/'final')
            self.assertEqual(detection.validate_gate_receipt(gate,detection.load(gate))['segments'],[])
            self.assertEqual(detection.load(root/'final/verified-intervals.json'),[])

    def test_handwritten_empty_candidates_cannot_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source=self.video(root)
            source_map=detection.prepare(source,root/'detection')
            candidate=root/'handwritten/candidates.json'; atomic_json(candidate,[])
            detection.review(source_map,candidate,root/'empty')
            checked=detection.load(root/'empty/review-template.json')
            checked.update(mapping_spot_checks_reviewed=True,outer_edges_clear=True,full_sweep=self.swept(root,source_map))
            review_path=root/'verified.json'; atomic_json(review_path,checked)
            with patch.object(gemini_detect.credentials,'read_saved',side_effect=AssertionError('no key lookup')), \
                 patch.object(gemini_detect.urllib.request,'urlopen',side_effect=AssertionError('no network')), \
                 self.assertRaisesRegex(detection.DetectionError,'Official Gemini detection record'):
                detection.finalize(source_map,candidate,review_path,root/'final')
            self.assertFalse((root/'final/visual-detection-gate.json').exists())

    def test_gate_binds_gemini_records_and_detects_later_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source_map,candidate,coarse=self.fixture(root)
            checked=self.reviewed(root,source_map,candidate,coarse,30,45)
            gate=detection.finalize(source_map,candidate,checked,root/'final')
            receipt=detection.load(gate)
            for name in ('state','request','response'):
                path=candidate.parent/(name+'.json')
                self.assertEqual(receipt['gemini_'+name],str(path))
                self.assertEqual(receipt['gemini_'+name+'_sha256'],file_sha256(path))
                original=path.read_bytes()
                with path.open('ab') as output: output.write(b'\n')
                with self.assertRaisesRegex(detection.DetectionError,'gemini_'+name):
                    detection.validate_gate_receipt(gate,receipt)
                path.write_bytes(original)
            with patch.object(gemini_detect.credentials,'read_saved',side_effect=AssertionError('no key lookup')), \
                 patch.object(gemini_detect.urllib.request,'urlopen',side_effect=AssertionError('no network')):
                detection.validate_gate_receipt(gate,receipt)

    def test_candidate_path_must_be_validated_file_not_identical_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source_map,candidate,coarse=self.fixture(root)
            copy=candidate.parent/'handwritten.json'; shutil.copy2(candidate,copy)
            checked=self.reviewed(root,source_map,candidate,coarse,30,45)
            with self.assertRaisesRegex(detection.DetectionError,'Candidate path must be'):
                detection.finalize(source_map,copy,checked,root/'final')

    def test_gate_cannot_rebind_request_to_an_unrelated_identical_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source_map,candidate,coarse=self.fixture(root)
            checked=self.reviewed(root,source_map,candidate,coarse,30,45)
            gate=detection.finalize(source_map,candidate,checked,root/'final')
            receipt=detection.load(gate)
            copied=root/'request-copy.json'; shutil.copy2(candidate.parent/'request.json',copied)
            receipt['gemini_request']=str(copied)
            receipt['gemini_request_sha256']=file_sha256(copied)
            with self.assertRaisesRegex(detection.DetectionError,'Gate Gemini records do not match'):
                detection.validate_gate_receipt(gate,receipt)

    def test_missing_images_and_missing_candidate_windows_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source_map,candidate,coarse=self.fixture(root)
            checked=self.reviewed(root,source_map,candidate,coarse,30,45)
            value=detection.load(checked)
            value['review_manifests']=value['review_manifests'][1:]
            fine=detection.load(root/'fine/review-manifest.json')
            value['reviewed_window_ids']=[window['window_id'] for window in fine['windows']]
            atomic_json(checked,value)
            with self.assertRaisesRegex(detection.DetectionError,'initial local boundary'):
                detection.finalize(source_map,candidate,checked,root/'final')
            original=detection.load(coarse)
            original['images']=original['images'][1:]
            atomic_json(coarse,original)
            with self.assertRaisesRegex(detection.DetectionError,'missing actual'):
                detection._validate_review_manifest(coarse,source_map,candidate)

    def test_source_cache_rejects_changed_source_and_map_checks(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source_map,_,_=self.fixture(root)
            data=detection.load(source_map)
            data['mapping_spot_checks']=[]
            with self.assertRaisesRegex(detection.DetectionError,'first/middle/last'):
                detection.validate_map(source_map,data)
            with (root/'source.mp4').open('ab') as source:
                source.write(b'changed-test-fixture')
            with self.assertRaisesRegex(detection.DetectionError,'bytes changed'):
                detection.prepare(root/'source.mp4',root/'detection')

    def test_real_timecode_burn_from_apostrophe_install_path(self):
        with tempfile.TemporaryDirectory() as temp:
            moved=Path(temp)/"O'Brien relocated skill 中文"
            fonts=moved/'assets/fonts'; fonts.mkdir(parents=True)
            shutil.copy2(detection.ROOT/'assets/fonts/LiberationSans-Bold.ttf',fonts/'LiberationSans-Bold.ttf')
            source=self.video(moved)
            # Exercise the real FFmpeg filter parser, not a mocked subprocess.
            with patch.object(detection,'ROOT',moved):
                source_map=detection.prepare(source,moved/'run with spaces')
            data=detection.validate_map(source_map)
            self.assertEqual(data['frame_count'],60)
            self.assertTrue(all(Path(row['file']).is_file() for row in data['mapping_spot_checks']))

    def test_insufficient_initial_padding_or_sampling_cannot_pass(self):
        for settings in ({'pad_seconds':0},{'step_seconds':.2}):
            with self.subTest(settings=settings),tempfile.TemporaryDirectory() as temp:
                root=Path(temp); source_map,candidate,_=self.fixture(root)
                inadequate=detection.review(source_map,candidate,root/'inadequate',**settings)
                checked=self.reviewed(root,source_map,candidate,inadequate,30,45)
                with self.assertRaisesRegex(detection.DetectionError,'outer 5 seconds / inner 1 second'):
                    detection.finalize(source_map,candidate,checked,root/'final')

    def test_dense_initial_windows_allow_24_25fps_and_clipped_edges(self):
        for fps in (24,25):
            with self.subTest(fps=fps),tempfile.TemporaryDirectory() as temp:
                root=Path(temp); source_map,candidate,coarse=self.fixture(root,fps)
                checked=self.reviewed(root,source_map,candidate,coarse,fps,fps+fps//2)
                gate=detection.finalize(source_map,candidate,checked,root/'final')
                self.assertEqual(detection.validate_gate_receipt(gate,detection.load(gate))['segments'][0]['start_frame'],fps)


if __name__=='__main__':
    unittest.main()


class SweepAndSnapTests(unittest.TestCase):
    def test_review_without_full_sweep_is_rejected_and_snap_moves_to_cuts(self):
        data = {'fps': 30, 'frame_count': 900, 'source_sha256': 'x'}
        with patch.object(detection, 'shot_cuts', return_value=[100, 400, 700]):
            rows = detection.snap_to_shots([{'first': 130, 'end': 380, 'last_visible': 377, 'details': 'a'},
                                            {'first': 600, 'end': 690, 'last_visible': 687, 'details': 'b'}], 'm', data)
        self.assertEqual([(r['first'], r['end']) for r in rows], [(100, 400), (600, 700)])
        self.assertEqual(rows[0]['first_visible'], 130)
        self.assertFalse(rows[1]['snap']['start_on_cut'])      # no cut within 3 s before 600

    def test_padding_past_a_cut_ends_on_that_cut(self):
        data = {'fps': 30, 'frame_count': 900, 'source_sha256': 'x'}
        with patch.object(detection, 'shot_cuts', return_value=[300, 360]):
            rows = detection.snap_to_shots([{'first': 200, 'end': 302, 'last_visible': 298, 'details': 'a'}], 'm', data)
        self.assertEqual(rows[0]['end'], 300)
