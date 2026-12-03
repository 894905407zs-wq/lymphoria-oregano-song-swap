"""Offline tests only: no real credential lookup or billable requests."""
import argparse
import contextlib
import copy
import importlib.util
import io
import json
import os
import re
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

import analyze_video_gemini as gemini
import package_skill as pack
import workflow


class GeminiTests(unittest.TestCase):
    def request(self,tmp,handler,consent=True,extra=()):
        video=Path(tmp)/'中文 视频.mp4'; video.write_bytes(b'not-real-media-for-mocked-api')
        prompt=Path(tmp)/'request.txt'; prompt.write_text('Reconstruct this current segment.',encoding='utf-8')
        output=Path(tmp)/'result.md'
        args=['analyze',str(video),'--output',str(output),'--stage','reverse','--product-form','sachet',
              '--prompt-file',str(prompt)] + (['--allow-upload'] if consent else []) + list(extra)
        buf=io.StringIO()
        with patch.dict(os.environ,{'GEMINI_API_KEY':'unit-test-not-secret'},clear=True), \
             patch.object(sys,'argv',args), patch.object(gemini.urllib.request,'urlopen',handler), \
             contextlib.redirect_stdout(buf),contextlib.redirect_stderr(buf):
            result=gemini.main()
        return result,output,buf.getvalue()

    def test_consent_blocks_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit),patch.object(gemini.urllib.request,'urlopen') as call:
                self.request(tmp,call,False)
            call.assert_not_called()

    def test_success_and_payload(self):
        def success(req,timeout):
            payload=json.loads(req.data)
            self.assertEqual(payload['contents'][0]['parts'][0]['videoMetadata']['fps'],24)
            self.assertEqual(req.full_url,'https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent')
            self.assertEqual(req.headers['X-goog-api-key'], 'unit-test-not-secret')
            return io.BytesIO(json.dumps({'modelVersion':'gemini-3.8-flash','candidates':[{'finishReason':'STOP','content':{'parts':[{'text':'观察结果'}]}}]}).encode())
        with tempfile.TemporaryDirectory() as tmp:
            code,out,log=self.request(tmp,success)
            self.assertEqual(code,0);self.assertEqual(out.read_text(),'观察结果')
            self.assertTrue(out.with_suffix('.response.json').exists());self.assertNotIn('unit-test-not-secret',log)

    def test_http_error_redacted_no_retry(self):
        count=[]
        def fail(req,timeout):
            count.append(1)
            raise urllib.error.HTTPError(req.full_url,503,'busy',{},io.BytesIO(b'busy unit-test-not-secret'))
        with tempfile.TemporaryDirectory() as tmp:
            code,out,log=self.request(tmp,fail)
            self.assertEqual(code,1);self.assertEqual(len(count),1)
            data=out.with_suffix('.error.json').read_text()
            self.assertNotIn('unit-test-not-secret',data+log);self.assertIn('[redacted]',data)
            self.assertFalse(out.exists())

    def test_removed_routes_and_missing_stage_fail_before_credentials(self):
        for extra in ([], ['--stage','general'], ['--stage','qa'], ['--stage','final-audit'],
                      ['--stage','audio','--provider','google'], ['--stage','audio','--agentic'],
                      ['--stage','audio','--save-keychain']):
            with self.subTest(args=extra), patch.object(sys,'argv',[
                    'analyze','missing.mp4','--output','unused.json','--allow-upload',*extra]), \
                 patch.object(gemini,'obtain_key') as key, \
                 patch.object(gemini.urllib.request,'urlopen') as call, \
                 contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    gemini.main()
                self.assertEqual(error.exception.code,2)
                key.assert_not_called()
                call.assert_not_called()

    def test_reverse_requires_current_segment_prompt(self):
        with patch.object(sys,'argv',['analyze','missing.mp4','--output','unused.json',
                '--stage','reverse','--product-form','sachet','--allow-upload']), \
             patch.object(gemini,'obtain_key') as key, \
             patch.object(gemini.urllib.request,'urlopen') as call, \
             contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                gemini.main()
            key.assert_not_called()
            call.assert_not_called()

    def test_verified_cache_reuse_does_not_query_credentials_or_pay(self):
        def success(req,timeout):
            return io.BytesIO(json.dumps({'candidates':[{'finishReason':'STOP',
                'content':{'parts':[{'text':'Approved prompt.'}]}}]}).encode())
        with tempfile.TemporaryDirectory() as tmp:
            code,out,_=self.request(tmp,success)
            self.assertEqual(code,0)
            with patch.object(gemini,'obtain_key') as key, \
                 patch.object(gemini.urllib.request,'urlopen') as call:
                code,_,log=self.request(tmp,call,extra=['--reuse-verified'])
                self.assertEqual(code,0)
                self.assertIn('verified_cache_hit',log)
                key.assert_not_called()
                call.assert_not_called()

    def test_incomplete_result_is_not_cached_or_automatically_resubmitted(self):
        def incomplete(req,timeout):
            return io.BytesIO(json.dumps({'candidates':[{'finishReason':'MAX_TOKENS',
                'content':{'parts':[{'text':'Partial prompt.'}]}}]}).encode())
        with tempfile.TemporaryDirectory() as tmp:
            code,out,_=self.request(tmp,incomplete)
            self.assertEqual(code,2)
            self.assertFalse(out.with_suffix('.request-cache.json').exists())
            with patch.object(gemini,'obtain_key') as key, \
                 patch.object(gemini.urllib.request,'urlopen') as call:
                with self.assertRaises(SystemExit):
                    self.request(tmp,call,extra=['--reuse-verified'])
                key.assert_not_called()
                call.assert_not_called()


class ShareTests(unittest.TestCase):
    def test_packaged_markdown_routes_resolve_without_retired_workflows(self):
        selected = dict(pack.files(pack.ROOT))
        for relative, data in selected.items():
            if not relative.endswith('.md'):
                continue
            for target in re.findall(r'\]\(([^)]+)\)', data.decode('utf-8')):
                if '://' in target or target.startswith('#'):
                    continue
                target = target.split('#', 1)[0]
                self.assertTrue((pack.ROOT / relative).parent.joinpath(target).is_file(),
                                f'{relative}: broken local route {target}')

    def test_allowlist_and_secret_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'skill';shutil.copytree(pack.ROOT,root,ignore=shutil.ignore_patterns('__pycache__','.venv'))
            (root/'.env').write_text('private')
            (root/'private-video.mp4').write_bytes(b'private')
            selected=dict(pack.files(root))
            self.assertNotIn('.env',selected);self.assertNotIn('private-video.mp4',selected)
            self.assertFalse(any(name.startswith('vendor/') for name in selected))
            self.assertIn('references/audio-workflow.md', selected)
            self.assertNotIn('scripts/suno_full_song.py', selected)
            self.assertIn('scripts/suno_graft.py', selected)
            self.assertIn('scripts/lyric_changes.py', selected)
            self.assertNotIn('scripts/build_uniform_subtitles.py', selected)
            self.assertNotIn('scripts/remove_burned_subtitles.py', selected)
            self.assertNotIn('scripts/subtitle_inpaint_utils.py', selected)
            self.assertNotIn('scripts/build_caption_anchored_plan.py', selected)
            self.assertIn('scripts/render_graft_recut.py', selected)
            self.assertNotIn('scripts/build_selective_caption_plan.py', selected)
            self.assertNotIn('scripts/render_selective_captions.py', selected)
            self.assertNotIn('scripts/production_runner.py', selected)
            self.assertNotIn('scripts/run_steps.py', selected)
            self.assertNotIn('scripts/pipeline.py', selected)
            self.assertNotIn('scripts/compose_replacement.py', selected)
            self.assertIn('scripts/batch_production_runner.py', selected)
            self.assertNotIn('scripts/transcribe_audio_batch.py', selected)
            self.assertNotIn('scripts/benchmark_run.py', selected)
            self.assertNotIn('scripts/validate_selective_caption_audit.py', selected)
            self.assertNotIn('scripts/validate_audio_preflight.py', selected)
            self.assertNotIn('references/selective-caption-recut.md', selected)
            self.assertIn('references/hard-recut.md', selected)
            with (root/'README.md').open('a') as f:f.write('\n'+'AIza'+'x'*35)
            with self.assertRaises(ValueError):pack.files(root)


class ProductionWorkflowTests(unittest.TestCase):
    def test_segment_validation_and_overlap_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'segments.json'
            path.write_text(json.dumps({'segments': [
                {'id': 'B', 'start': 2, 'end': 3}, {'id': 'A', 'start': 0.5, 'end': 1.5}
            ]}))
            items = workflow.load_segments(path, Path('source.mp4'), 4)
            self.assertEqual([item['id'] for item in items], ['A', 'B'])
            path.write_text(json.dumps({'segments': [
                {'id': 'A', 'start': 0, 'end': 2}, {'id': 'B', 'start': 1.9, 'end': 3}
            ]}))
            with self.assertRaises(ValueError):
                workflow.load_segments(path, Path('source.mp4'), 4)

    def test_generation_requires_explicit_paid_authorization(self):
        args = argparse.Namespace(allow_submit=False, max_active=8)
        with self.assertRaises(ValueError):
            workflow.generate(args)

    def test_generation_evidence_is_locked_to_current_segment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip, frame, product, review_frame = (root/'S001.mp4', root/'S001-1.jpg', root/'product.png',
                                                  root/'S001-review.jpg')
            for path in (clip, frame, product, review_frame):
                path.write_bytes(b'test')
            segment_manifest = root/'segment-manifest.json'
            segment_manifest.write_text(json.dumps({'segments': [{
                'id': 'S001', 'start': 1.0, 'end': 3.0, 'target_clip': str(clip),
                'person_candidates': [{'file': str(frame), 'source_time': 1.5}],
                'scene_candidates': [{'file': str(frame), 'source_time': 1.5}]
            }]}))
            prompt_review_manifest = root/'prompt-review-manifest.json'
            prompt_review_manifest.write_text(json.dumps({'segments': [{
                'id': 'S001', 'start': 1.0, 'end': 3.0,
                'review_frames': [{'file': str(review_frame), 'relative_time': 0.5, 'source_time': 1.5}]
            }]}))
            source_timeline = [
                {'start': 0.0, 'end': 1.0, 'shot': 'medium', 'characters': ['P1'], 'scene': 'kitchen',
                 'action': 'looks down', 'product_interaction': 'holds source product'},
                {'start': 1.0, 'end': 2.0, 'shot': 'close', 'characters': ['P1'], 'scene': 'kitchen',
                 'action': 'looks up', 'product_interaction': 'keeps holding source product'}]
            replacement_timeline = [
                {**source_timeline[0], 'product_interaction': 'holds LymphLoop box', 'prompt_text': 'Beat one.'},
                {**source_timeline[1], 'product_interaction': 'keeps holding LymphLoop box', 'prompt_text': 'Beat two.'}]
            gemini_file = root/'gemini.json'
            gemini_file.write_text(json.dumps({
                'segment_id': 'S001', 'prompt_source': 'gemini_segment_reverse',
                'source_timeline': source_timeline, 'replacement_timeline': replacement_timeline
            }))
            gpt_file = root/'gpt-review.json'
            final_prompt = '[0-1秒] Beat one. [1-2秒] Beat two.'
            gpt_review = {
                'segment_id': 'S001', 'review_source': 'gpt_frame_review', 'status': 'approved',
                'checks': {'generation_ready': True, 'person_cards_correct': True,
                           'product_reference_correct': True, 'source_reconstruction_complete': True,
                           'second_timeline_complete': True},
                'character_card_bindings': [{'character_id': 'P1', 'reference_assets': [str(frame)]}],
                'product_reference_assets': [str(product)], 'second_timeline': replacement_timeline,
                'final_seedance_prompt': final_prompt
            }
            gpt_file.write_text(json.dumps(gpt_review))
            manifest_path = root/'generation-manifest.json'
            job = {
                'id': 'S001', 'prompt': final_prompt,
                'prompt_source': 'gpt_reviewed_gemini_segment_reverse', 'target_clip': str(clip),
                'source_start': 1.0, 'source_end': 3.0, 'people_present': True,
                'scene_reference_assets': [str(frame)], 'person_reference_assets': [str(frame)],
                'product_reference_assets': [str(product)], 'reference_assets': [str(frame), str(product)],
                'review_frame_assets': [str(review_frame)], 'gemini_prompt_file': str(gemini_file),
                'gpt_review_file': str(gpt_file), 'gpt_review': {'status': 'approved'},
                'second_timeline': replacement_timeline, 'duration': 5
            }
            manifest = {'schema_version': 3, 'segment_manifest': str(segment_manifest),
                        'prompt_review_manifest': str(prompt_review_manifest), 'jobs': [job]}
            workflow.validate_generation_manifest(manifest, manifest_path, manifest['jobs'])

            failed_review = copy.deepcopy(gpt_review)
            failed_review['checks']['second_timeline_complete'] = False
            gpt_file.write_text(json.dumps(failed_review))
            with self.assertRaisesRegex(ValueError, 'all GPT frame review checks'):
                workflow.validate_generation_manifest(manifest, manifest_path, manifest['jobs'])
            gpt_file.write_text(json.dumps(gpt_review))

            changed = copy.deepcopy(manifest)
            changed['jobs'][0]['source_end'] = 3.2
            with self.assertRaisesRegex(ValueError, 'interval changed'):
                workflow.validate_generation_manifest(changed, manifest_path, changed['jobs'])

            unrelated = root/'unrelated.jpg'
            unrelated.write_bytes(b'test')
            wrong_reference = copy.deepcopy(manifest)
            wrong_reference['jobs'][0]['scene_reference_assets'] = [str(unrelated)]
            wrong_reference['jobs'][0]['reference_assets'].append(str(unrelated))
            with self.assertRaisesRegex(ValueError, "this segment's prepared candidates"):
                workflow.validate_generation_manifest(wrong_reference, manifest_path, wrong_reference['jobs'])


if __name__=='__main__': unittest.main()
