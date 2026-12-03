"""Offline fixed-payload, upload-resume and no-double-billing detector tests."""
import argparse
import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import gemini_detect as detect
from runtime_state import atomic_json, file_sha256


KEY = 'offline-key-never-log'
FILE = {'name':'files/test-file','uri':detect.API+'/v1beta/files/test-file','state':'ACTIVE'}
ROWS = [{'start_time':'00:00:01:00','end_time':'00:00:02:29','type':'完整展示','details':'瓶身正面'}]


def response(rows=ROWS, finish='STOP'):
    return {'candidates':[{'finishReason':finish,'content':{'parts':[{'text':json.dumps(rows,ensure_ascii=False)}]}}]}


class Reply:
    def __init__(self,body=b'',headers=None):
        self.body=json.dumps(body,ensure_ascii=False).encode() if not isinstance(body,bytes) else body
        self.headers=headers or {}
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def read(self):return self.body


class GeminiDetectTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.source=self.root/'source.mp4';self.source.write_bytes(b'original-video')
        self.video=self.root/'timecoded.mp4';self.video.write_bytes(b'timecoded-video')
        self.source_map=self.root/'source-map.json'
        atomic_json(self.source_map,{'source_video':str(self.source),'source_sha256':file_sha256(self.source),
            'timecoded_video':str(self.video),'timecoded_sha256':file_sha256(self.video),'fps':30,'frame_count':300})
        self.output=self.root/'gemini'
        self.args=argparse.Namespace(video=self.video,output_dir=self.output,source_map=self.source_map,allow_upload=True)
        self.keys=Mock(return_value=KEY)
    def tearDown(self):self.temp.cleanup()
    def opener(self,last=None):
        return Mock(side_effect=[Reply(headers={'X-Goog-Upload-URL':detect.API+'/upload/session'}),
            Reply({'file':{**FILE,'state':'PROCESSING'}}),Reply(FILE),last or Reply(response())])
    def run_detector(self,opener):
        return detect.execute(self.args,opener=opener,key_reader=self.keys,sleep=lambda _:None)

    def test_one_fixed_request_contains_exact_anchor_video_and_complete_prompt(self):
        opener=self.opener()
        result=self.run_detector(opener)
        self.assertEqual(result['count'],1)
        self.keys.assert_called_once_with('gemini')
        post=opener.call_args_list[-1].args[0]
        self.assertEqual(post.full_url,detect.API+'/v1beta/models/gemini-3.1-pro-preview:generateContent')
        payload=json.loads(post.data)
        self.assertEqual(payload['generationConfig'],detect.GENERATION_CONFIG)
        self.assertEqual(len(payload['contents']),1)
        parts=payload['contents'][0]['parts']
        self.assertEqual(len(parts),3)
        self.assertEqual(base64.b64decode(parts[0]['inlineData']['data']),detect.ANCHOR.read_bytes())
        self.assertEqual(parts[1]['fileData']['fileUri'],FILE['uri'])
        self.assertEqual(parts[2]['text'].encode('utf-8'),detect.PROMPT.read_bytes())
        self.assertEqual(json.loads((self.output/'candidates.json').read_text()),ROWS)
        for path in self.output.glob('*.json'):
            self.assertNotIn(KEY,path.read_text())

    def test_exact_cache_uses_no_key_or_network_and_recovers_missing_candidates(self):
        self.run_detector(self.opener())
        self.keys.reset_mock()
        network=Mock(side_effect=AssertionError('no request permitted'))
        result=self.run_detector(network)
        self.assertTrue(result['cache_hit'])
        network.assert_not_called();self.keys.assert_not_called()
        (self.output/'candidates.json').unlink()
        result=self.run_detector(network)
        self.assertEqual(result['count'],1)
        network.assert_not_called();self.keys.assert_not_called()

    def test_changed_inputs_or_corrupt_candidates_cannot_hit_cache(self):
        self.run_detector(self.opener())
        atomic_json(self.output/'candidates.json',[])
        with self.assertRaisesRegex(detect.DetectionError,'differ'):
            self.run_detector(Mock())
        self.video.write_bytes(b'changed')
        with self.assertRaisesRegex(detect.DetectionError,'binding failed'):
            self.run_detector(Mock())

    def test_changed_saved_payload_cannot_authorize_cached_response(self):
        self.run_detector(self.opener())
        path=self.output/'request.json'
        saved=json.loads(path.read_text())
        saved['payload']['contents'][0]['parts'][2]['text']='different prompt'
        atomic_json(path,saved)
        network=Mock()
        with self.assertRaisesRegex(detect.DetectionError,'fixed detector contract'):
            self.run_detector(network)
        network.assert_not_called()

    def test_request_file_without_raw_blocks_even_if_state_was_not_advanced(self):
        self.run_detector(self.opener())
        (self.output/'response.json').unlink();(self.output/'candidates.json').unlink()
        state=json.loads((self.output/'state.json').read_text())
        state['status']='uploading';atomic_json(self.output/'state.json',state)
        network=Mock()
        with self.assertRaisesRegex(detect.DetectionError,'never resubmit'):
            self.run_detector(network)
        network.assert_not_called()

    def test_unknown_analysis_post_is_never_repeated(self):
        opener=self.opener()
        opener.side_effect=[Reply(headers={'X-Goog-Upload-URL':detect.API+'/upload/session'}),
            Reply({'file':FILE}),Reply(FILE),TimeoutError('unknown')]
        with self.assertRaises(detect.DetectionError):self.run_detector(opener)
        self.assertEqual(json.loads((self.output/'state.json').read_text())['status'],'request_unknown')
        network=Mock()
        with self.assertRaisesRegex(detect.DetectionError,'never resubmit'):
            self.run_detector(network)
        network.assert_not_called()

    def test_saved_raw_valid_response_can_resume_without_another_paid_request(self):
        opener=self.opener(last=Reply(response(finish='MAX_TOKENS')))
        with self.assertRaisesRegex(detect.DetectionError,'STOP'):
            self.run_detector(opener)
        atomic_json(self.output/'response.json',response())
        network=Mock()
        self.assertTrue(self.run_detector(network)['cache_hit'])
        network.assert_not_called()

    def test_truncated_response_never_resubmits(self):
        with self.assertRaises(detect.DetectionError):
            self.run_detector(self.opener(last=Reply(b'{"candidates":[')))
        network=Mock()
        with self.assertRaises(detect.DetectionError):self.run_detector(network)
        network.assert_not_called()

    def test_upload_file_metadata_is_reused_after_processing_interruption(self):
        opener=Mock(side_effect=[Reply(headers={'X-Goog-Upload-URL':detect.API+'/upload/session'}),
                                Reply({'file':{**FILE,'state':'PROCESSING'}}),TimeoutError('poll')])
        with self.assertRaises(detect.DetectionError):self.run_detector(opener)
        network=Mock(side_effect=[Reply(FILE),Reply(response())])
        self.run_detector(network)
        self.assertEqual(len(network.call_args_list),2)
        self.assertEqual(network.call_args_list[0].args[0].get_method(),'GET')

    def test_partial_upload_resumes_at_reported_offset(self):
        opener=Mock(side_effect=[Reply(headers={'X-Goog-Upload-URL':detect.API+'/upload/session'}),TimeoutError('upload')])
        with self.assertRaises(detect.DetectionError):self.run_detector(opener)
        network=Mock(side_effect=[Reply(headers={'X-Goog-Upload-Status':'active','X-Goog-Upload-Size-Received':'5'}),
                                  Reply({'file':FILE}),Reply(FILE),Reply(response())])
        self.run_detector(network)
        upload=network.call_args_list[1].args[0]
        self.assertEqual(upload.data,self.video.read_bytes()[5:])
        self.assertEqual(upload.get_header('X-goog-upload-offset'),'5')

    def test_failed_or_illegal_response_is_not_a_candidate_timeline(self):
        mapping={'fps':30,'frame_count':300}
        for rows in ({},[{'start_time':'00:00:00:00'}],
                     [{**ROWS[0],'end_time':'00:00:02:30'}],
                     [{**ROWS[0],'end_time':'00:00:13:00'}],
                     [{**ROWS[0],'start_time':'00:00:04:00'}]):
            with self.subTest(rows=rows),self.assertRaises(detect.DetectionError):
                detect.parse_response(response(rows),mapping)
        self.assertEqual(detect.parse_response(response([]),mapping),[])
        clamped = detect.parse_response(response([{**ROWS[0],'end_time':'00:00:10:12'}]),mapping)
        self.assertEqual((clamped[0]['end_time'], clamped[0]['end_time_reported']), ('00:00:09:29', '00:00:10:12'))

    def test_authorization_and_credentials_are_checked_before_upload(self):
        self.args.allow_upload=False
        opener=Mock()
        with self.assertRaisesRegex(detect.DetectionError,'authorization'):
            self.run_detector(opener)
        opener.assert_not_called();self.keys.assert_not_called()
        self.args.allow_upload=True;self.keys.return_value=None
        with self.assertRaisesRegex(detect.DetectionError,'credential'):
            self.run_detector(opener)
        opener.assert_not_called()

    def test_cli_has_no_model_provider_anchor_or_prompt_override(self):
        for flag in ('--model','--provider','--anchor','--prompt','--temperature'):
            with self.subTest(flag=flag),self.assertRaises(SystemExit):
                detect.main([str(self.video),'--output-dir',str(self.output),'--source-map',str(self.source_map),flag,'override'])

    def test_validator_is_read_only_offline_and_returns_completed_records(self):
        self.run_detector(self.opener())
        before={path.name:path.read_bytes() for path in self.output.iterdir() if path.is_file()}
        with patch.object(detect.credentials,'read_saved',side_effect=AssertionError('no key lookup')), \
             patch.object(detect.urllib.request,'urlopen',side_effect=AssertionError('no network')):
            validated=detect.validate_cached_detection(self.output,self.source_map)
        self.assertEqual(validated['rows'],ROWS)
        self.assertEqual(validated['candidates_path'],(self.output/'candidates.json').resolve())
        after={path.name:path.read_bytes() for path in self.output.iterdir() if path.is_file()}
        self.assertEqual(before,after)

    def test_validator_cannot_accept_handwritten_candidates_alone(self):
        self.output.mkdir();atomic_json(self.output/'candidates.json',ROWS)
        with self.assertRaisesRegex(detect.DetectionError,'restore existing raw records'):
            detect.validate_cached_detection(self.output,self.source_map)

    def test_validator_rejects_missing_candidate_but_execute_can_restore_it(self):
        self.run_detector(self.opener());(self.output/'candidates.json').unlink()
        with self.assertRaisesRegex(detect.DetectionError,'restore existing raw records'):
            detect.validate_cached_detection(self.output,self.source_map)
        self.run_detector(Mock(side_effect=AssertionError('no network')))
        self.assertEqual(detect.validate_cached_detection(self.output,self.source_map)['rows'],ROWS)

    def test_validator_requires_completed_stop_and_exact_fixed_payload(self):
        self.run_detector(self.opener())
        state_path=self.output/'state.json';saved_state=json.loads(state_path.read_text())
        atomic_json(state_path,{**saved_state,'status':'request_unknown'})
        with self.assertRaisesRegex(detect.DetectionError,'not completed'):
            detect.validate_cached_detection(self.output,self.source_map)
        atomic_json(state_path,saved_state)
        request_path=self.output/'request.json';saved_request=json.loads(request_path.read_text())
        bad_request=json.loads(json.dumps(saved_request));bad_request['payload']['generationConfig']['temperature']=.1
        atomic_json(request_path,bad_request)
        with self.assertRaisesRegex(detect.DetectionError,'fixed detector contract'):
            detect.validate_cached_detection(self.output,self.source_map)
        atomic_json(request_path,saved_request)
        atomic_json(self.output/'response.json',response(finish='MAX_TOKENS'))
        atomic_json(state_path,{**saved_state,'response_sha256':file_sha256(self.output/'response.json')})
        with self.assertRaisesRegex(detect.DetectionError,'STOP'):
            detect.validate_cached_detection(self.output,self.source_map)


if __name__=='__main__':unittest.main()
