#!/usr/bin/env python3
"""Offline checks for the public launcher surface before environment setup."""

import argparse
import contextlib
import io
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import production_guard as guard
import launch
import workflow


class ProductionGuardTests(unittest.TestCase):
    def test_launcher_help_lists_public_entries_without_setup(self):
        output = io.StringIO()
        with patch.object(launch, 'runtime_config', side_effect=AssertionError('help needs no setup')), \
                contextlib.redirect_stdout(output):
            with self.assertRaises(SystemExit) as result:
                launch.main(['--help'])
        self.assertEqual(result.exception.code, 0)
        for script in guard.PUBLIC_SCRIPTS:
            self.assertIn(script, output.getvalue())
        self.assertNotIn('frame_audit.py', output.getvalue())

    def test_launcher_rejects_nonpublic_scripts_before_setup_even_for_help(self):
        for script in ('frame_audit.py', 'runtime_state.py', 'test_production_guard.py',
                       'arbitrary.py', '../workflow.py', 'bootstrap.py', 'launch.py',
                       'build_selective_caption_plan.py', 'render_selective_captions.py',
                       'validate_selective_caption_audit.py', 'subtitle_inpaint_utils.py'):
            for arguments in ([], ['--help']):
                with self.subTest(script=script, arguments=arguments), \
                     patch.object(launch, 'runtime_config', side_effect=AssertionError('setup must not run')), \
                     patch.object(launch.subprocess, 'run') as execute, \
                     contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        launch.main([script, *arguments])
                    self.assertEqual(error.exception.code, 2)
                    execute.assert_not_called()

    def test_subtitle_processing_scripts_are_physically_absent(self):
        for script in ('build_selective_caption_plan.py', 'render_selective_captions.py',
                       'validate_selective_caption_audit.py', 'subtitle_inpaint_utils.py'):
            with self.subTest(script=script):
                self.assertNotIn(script, guard.PUBLIC_SCRIPTS)
                self.assertFalse((launch.ROOT / 'scripts' / script).exists())

    def test_unlisted_commands_are_rejected_before_setup_without_a_run(self):
        for script in guard.PUBLIC_COMMANDS:
            for arguments in ([], ['unlisted-command'], ['unlisted-command', '--help']):
                with self.subTest(script=script, arguments=arguments), \
                     patch.object(launch, 'runtime_config', side_effect=AssertionError('setup must not run')), \
                     contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        launch.main([script, *arguments])
                    self.assertEqual(error.exception.code, 2)

    def test_every_public_script_exists_and_exposes_help_without_stage_lookup(self):
        with patch.object(guard, '_production_root', side_effect=AssertionError('help needs no run')):
            for script in guard.PUBLIC_SCRIPTS:
                with self.subTest(script=script):
                    self.assertTrue((launch.ROOT / 'scripts' / script).is_file())
                    self.assertIsNone(guard.check_production_stage(script, ['--help']))
            for script, commands in guard.PUBLIC_COMMANDS.items():
                for command in commands:
                    self.assertIsNone(guard.check_production_stage(script, [command, '--help']))

    def test_workflow_public_commands_match_its_actual_parser(self):
        subparsers = next(action for action in workflow.parser()._actions
                         if isinstance(action, argparse._SubParsersAction))
        self.assertEqual(set(subparsers.choices), guard.PUBLIC_COMMANDS['workflow.py'])

    def test_analysis_stage_is_required_before_setup(self):
        for stage_arguments in ([], ['--stage', 'unlisted-stage'], ['--stage', 'unlisted-stage', '--help']):
            with self.subTest(arguments=stage_arguments), \
                 patch.object(launch, 'runtime_config', side_effect=AssertionError('setup must not run')), \
                 contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    launch.main(['analyze_video_gemini.py', 'source.mp4', '--output', 'analysis.json', *stage_arguments])
                self.assertEqual(error.exception.code, 2)

    def test_production_environment_preserves_base_without_mutating_it(self):
        base = {'UNCHANGED': 'yes'}
        run = Path('isolated-run').resolve()
        with patch.dict(os.environ, {}, clear=True):
            result = guard.production_environment(run, base)
            self.assertEqual(result['UNCHANGED'], 'yes')
            self.assertEqual(result[guard.PRODUCTION_RUN_ENV], str(run))
            self.assertEqual(result[guard.PRODUCTION_MODE_ENV], guard.PRODUCTION_MODE_VALUE)
            self.assertEqual(base, {'UNCHANGED': 'yes'})
            self.assertNotIn(guard.PRODUCTION_RUN_ENV, os.environ)


if __name__ == "__main__":
    unittest.main()
