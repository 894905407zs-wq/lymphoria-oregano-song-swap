"""Offline stage-order and run-isolation checks; no model/provider calls."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import launch
import production_guard as guard
import production_orchestrator as production


class ProductionStageGuardTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix='production-stage-guard-')
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name).resolve()
        self.run = self.root / 'video-a'
        self.source = self.root / 'source.mp4'
        self.source.write_bytes(b'offline source fixture')
        production.init_run(self.source, self.run)
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def current(self, stage, stale=None):
        return patch.object(production, 'status', return_value={
            'next_required_stage': stage, 'stale': stale,
            'status': 'running' if stage else 'ready_to_deliver'})

    def test_fresh_run_cannot_launch_audio_before_credentials_or_setup(self):
        arguments = ['suno_graft.py', 'run', '--plan', str(self.run / 'audio/graft/plan.json'),
                     '--output-dir', str(self.run / 'audio/graft'), '--allow-submit']
        with patch.object(launch, 'runtime_config', side_effect=AssertionError('setup must not run')):
            with self.assertRaises(SystemExit):
                launch.main(arguments)
        self.assertFalse((self.run / 'audio').exists())

    def test_production_commands_without_initialized_run_fail_before_setup(self):
        fresh = self.root / 'uninitialized'
        fresh.mkdir()
        manifest = fresh / 'generation.json'
        manifest.write_text(json.dumps({'jobs': [{'id': 'S1'}]}))
        source_map = fresh / 'source-map.json'
        source_map.write_text(json.dumps({'timecoded_video': str(self.source)}))
        commands = [
            ('workflow.py', ['generate', str(manifest), '--run', str(fresh / 'generation'), '--allow-submit']),
            ('gemini_detect.py', [str(self.source), '--source-map', str(source_map),
                                  '--output-dir', str(fresh / 'detection'), '--allow-upload']),
            ('analyze_video_gemini.py', [str(self.source), '--stage', 'reverse',
                                       '--output', str(fresh / 'facts.json'), '--allow-upload']),
            ('suno_graft.py', ['run', '--plan', str(fresh / 'plan.json'), '--output-dir', str(fresh / 'graft'), '--allow-submit']),
        ]
        for environment in ({}, {guard.PRODUCTION_MODE_ENV: guard.PRODUCTION_MODE_VALUE}):
            for script, arguments in commands:
                with self.subTest(script=script, environment=environment), \
                     patch.dict(os.environ, environment, clear=True), \
                     patch.object(guard.Path, 'cwd', return_value=self.root), \
                     patch.object(production, 'status', side_effect=AssertionError('no initialized run')), \
                     patch.object(launch, 'runtime_config', side_effect=AssertionError('setup must not run')), \
                     patch.object(launch.subprocess, 'run') as execute, \
                     contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaisesRegex(guard.ProductionStageError, 'requires an initialized run'):
                        guard.check_production_stage(script, arguments)
                    with self.assertRaises(SystemExit) as error:
                        launch.main([script, *arguments])
                    self.assertEqual(error.exception.code, 2)
                    execute.assert_not_called()

    def test_fixed_commands_accept_only_their_stage(self):
        commands = [
            ('visual_detection', 'source_product_detection.py', ['prepare', str(self.source), '--run', str(self.run/'visual-detection')]),
            ('visual_detection', 'gemini_detect.py', [str(self.run/'visual-detection/timecoded.mp4'), '--source-map', str(self.run/'visual-detection/source-map.json'), '--output-dir', str(self.run/'visual-detection/gemini'), '--allow-upload']),
            ('visual', 'workflow.py', ['generate', str(self.run/'generation.json'), '--run', str(self.run/'generation'), '--allow-submit']),
            ('audio', 'suno_graft.py', ['run', '--plan', str(self.run/'audio/graft/plan.json'), '--output-dir', str(self.run/'audio/graft'), '--allow-submit']),
            ('audio', 'lyric_changes.py', ['build', '--source-asr', str(self.run/'audio/source.words.json'), '--changes', str(self.run/'audio/changes.json'), '--output', str(self.run/'audio/lyrics-map.json')]),
            ('hard_recut', 'render_graft_recut.py', ['--source', str(self.source), '--output', str(self.run/'recut/out.mp4')]),
        ]
        for stage, script, arguments in commands:
            with self.subTest(stage=stage), self.current(stage):
                self.assertEqual(guard.check_production_stage(script, arguments), self.run)
            wrong = 'audio' if stage in {'visual_detection', 'visual', 'final_audit'} else 'visual_detection'
            with self.subTest(stage=stage, wrong=wrong), self.current(wrong):
                with self.assertRaises(guard.ProductionStageError):
                    guard.check_production_stage(script, arguments)

    def test_candidate_audit_defaults_to_visual_stage(self):
        args = ['prepare-frame-audit', str(self.source), '--run', str(self.run/'qa')]
        for purpose in ([], ['--audit-purpose', 'generated_candidate_qa']):
            with self.subTest(purpose=purpose), self.current('visual'):
                self.assertEqual(guard.check_production_stage('workflow.py', args + purpose), self.run)
            with self.current('visual_detection'), self.assertRaises(guard.ProductionStageError):
                guard.check_production_stage('workflow.py', args + purpose)
        for stage in ('visual_detection', 'visual', 'final_audit'):
            with self.current(stage), self.assertRaises(guard.ProductionStageError):
                guard.check_production_stage('workflow.py', args + ['--audit-purpose', 'unlisted-purpose'])

    def test_recut_stage_cannot_rewrite_lyrics_or_call_suno(self):
        with self.current('hard_recut'):
            self.assertEqual(guard.check_production_stage('transcribe_audio.py', [
                str(self.run/'audio/final.wav'), '--language', 'en', '--output-prefix', str(self.run/'alignment/local')]), self.run)
            with self.assertRaises(guard.ProductionStageError):
                guard.check_production_stage('lyric_changes.py', ['build', '--source-asr', str(self.run/'audio/w.json'),
                    '--changes', str(self.run/'audio/c.json'), '--output', str(self.run/'audio/m.json')])
            with self.assertRaises(guard.ProductionStageError):
                guard.check_production_stage('suno_graft.py', ['run', '--plan', str(self.run/'audio/p.json'), '--output-dir', str(self.run/'audio/g'), '--allow-submit'])
        # reading the transcript is not production work
        self.assertIsNone(guard.check_production_stage('lyric_changes.py', ['show', '--source-asr', str(self.run/'audio/w.json')]))

    def test_recovery_cannot_modify_sibling_skill_run(self):
        state_file = self.run / production.STATE_FILE
        state = json.loads(state_file.read_text())
        state['schema_version'] = 'replace-product-production-run-v5'
        state_file.write_text(json.dumps(state))
        before = state_file.read_bytes()
        with self.assertRaisesRegex(guard.ProductionStageError, 'another skill version'):
            guard.check_production_stage('suno_graft.py', [
                'run', '--plan', str(self.run/'audio/graft/plan.json'), '--output-dir', str(self.run/'audio/graft')])
        self.assertEqual(state_file.read_bytes(), before)

    def test_completed_mini_redownload_is_allowed_but_unsubmitted_job_is_not(self):
        directory = self.run/'generation'
        directory.mkdir()
        manifest = self.run/'generation.json'
        manifest.write_text(json.dumps({'jobs': [{'id': 'S1'}]}))
        ledger = directory/'generation-ledger.json'
        ledger.write_text(json.dumps({'jobs': {'S1': {'task_id': 'existing', 'status': 'completed'}}}))
        args = ['generate', str(manifest), '--run', str(directory), '--allow-submit']
        with self.current('final_audit'):
            self.assertEqual(guard.check_production_stage('workflow.py', args), self.run)
            manifest.write_text(json.dumps({'jobs': [{'id': 'S1'}, {'id': 'S2'}]}))
            with self.assertRaises(guard.ProductionStageError):
                guard.check_production_stage('workflow.py', args)
            manifest.write_text(json.dumps({'jobs': [{'id': 'S1'}]}))
            with self.assertRaises(guard.ProductionStageError):
                guard.check_production_stage('workflow.py', args + ['--watch-manifest'])

    def test_cross_run_paths_cannot_redirect_work_or_recovery(self):
        other = self.root/'video-b'
        production.init_run(self.source, other)
        with self.current('audio'):
            with self.assertRaisesRegex(guard.ProductionStageError, 'mix different runs'):
                guard.check_production_stage('lyric_changes.py', [
                    'build', '--source-asr='+str(self.run/'audio/source.words.json'), '--changes', str(self.run/'audio/c.json'),
                    '--output='+str(other/'audio/lyrics-map.json')])
        with patch.dict(os.environ, {guard.PRODUCTION_RUN_ENV: str(self.run)}):
            with self.assertRaisesRegex(guard.ProductionStageError, 'mix different runs'):
                guard.check_production_stage('suno_graft.py', ['run', '--plan', str(other/'audio/plan.json'), '--output-dir', str(other/'audio/graft')])

    def test_hard_recut_paths_cannot_mix_runs(self):
        other = self.root/'video-b'
        production.init_run(self.source, other)
        with self.current('hard_recut'), self.assertRaisesRegex(guard.ProductionStageError, 'mix different runs'):
            guard.check_production_stage('render_graft_recut.py', [
                '--source', str(self.source), '--plan', str(self.run/'recut/plan.json'),
                '--output', str(other/'recut/out.mp4')])

    def test_removed_caption_stage_cannot_accept_alignment_or_render_work(self):
        with self.current('captions'):
            for script, args in [
                ('transcribe_audio.py', [str(self.run/'audio/final.wav'), '--output-prefix', str(self.run/'alignment/local')]),
                ('render_graft_recut.py', ['--source', str(self.source), '--output', str(self.run/'recut/out.mp4')]),
            ]:
                with self.subTest(script=script), self.assertRaises(guard.ProductionStageError):
                    guard.check_production_stage(script, args)

    def test_one_runs_rejection_does_not_block_another_runs_ready_stage(self):
        other = self.root/'video-b'
        production.init_run(self.source, other)
        def run_status(run):
            return {'next_required_stage': 'visual_detection' if run == self.run else 'audio',
                    'status': 'running', 'stale': None}
        with patch.object(production, 'status', side_effect=run_status):
            with self.assertRaises(guard.ProductionStageError):
                guard.check_production_stage('suno_graft.py', ['run', '--plan', str(self.run/'audio/plan.json'), '--output-dir', str(self.run/'audio/graft')])
            self.assertEqual(guard.check_production_stage('suno_graft.py', [
                'run', '--plan', str(other/'audio/plan.json'), '--output-dir', str(other/'audio/graft')]), other)

    def test_cli_abbreviations_and_equal_syntax_do_not_hide_run_paths(self):
        for args in ([str(self.source), '--sta', 'reverse', '--out', str(self.run/'audio/qa.json')],
                     [str(self.source), '--stage=reverse', '--output='+str(self.run/'audio/qa.json')]):
            with self.subTest(args=args), self.assertRaises(guard.ProductionStageError):
                guard.check_production_stage('analyze_video_gemini.py', args)

    def test_asr_input_and_output_must_belong_to_the_same_run(self):
        other = self.root/'video-b'
        production.init_run(self.source, other)
        with self.assertRaisesRegex(guard.ProductionStageError, 'mix different runs'):
            guard.check_production_stage('transcribe_audio.py', [
                str(self.run/'audio/final.wav'), '--language', 'en',
                '--output-prefix', str(other/'audio/asr')])

    def test_stale_and_completed_runs_do_not_admit_new_work(self):
        args = ['--source', str(self.source), '--output', str(self.run/'recut/final.mp4')]
        with self.current('hard_recut', {'reason': 'Artifact changed'}), self.assertRaisesRegex(guard.ProductionStageError, 'resume/verify'):
            guard.check_production_stage('render_graft_recut.py', args)
        with self.current(None), self.assertRaises(guard.ProductionStageError):
            guard.check_production_stage('render_graft_recut.py', args)

    def test_help_read_only_and_setup_remain_available_without_a_run(self):
        with patch.object(production, 'status', side_effect=AssertionError('read-only operation')):
            for script, args in [('workflow.py', ['doctor']), ('analyze_video_gemini.py', ['--help']),
                                 ('production_orchestrator.py', ['status', '--run', str(self.run)]),
                                 ('transcribe_audio.py', ['--prefetch', '--language', 'en'])]:
                self.assertIsNone(guard.check_production_stage(script, args))

    def test_next_command_for_initialized_run_launches_with_its_own_context(self):
        next_step = production.next_action(self.run)
        self.assertEqual(next_step['next_required_stage'], 'visual_detection')
        args = next_step['command'][2:]
        self.assertEqual(args[:2], ['source_product_detection.py', 'prepare'])
        with patch.object(launch, 'runtime_config', return_value={'python': 'offline-python'}), \
             patch.object(launch, 'environment', return_value={'UNCHANGED': 'yes'}), \
             patch.object(launch.subprocess, 'run') as execute:
            execute.return_value.returncode = 0
            self.assertEqual(launch.main(args), 0)
            self.assertEqual(execute.call_args.kwargs['env'][guard.PRODUCTION_RUN_ENV], str(self.run))
        self.assertNotIn(guard.PRODUCTION_RUN_ENV, os.environ)


if __name__ == '__main__':
    unittest.main()
