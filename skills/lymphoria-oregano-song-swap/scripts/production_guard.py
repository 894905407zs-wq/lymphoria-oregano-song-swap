"""Public entry, stage-order and run-isolation checks for the fixed workflow."""

from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Mapping


PRODUCTION_MODE_ENV = "REPLACE_PRODUCT_PRODUCTION_MODE"
PRODUCTION_RUN_ENV = "REPLACE_PRODUCT_PRODUCTION_RUN"
PRODUCTION_MODE_VALUE = "replace-product-prompts-timecode-v1"
STATE_FILE = "production-run.json"
PUBLIC_SCRIPTS = frozenset({
    'analyze_video_gemini.py', 'asset_registry.py', 'batch_production_runner.py',
    'credentials.py', 'gemini_detect.py', 'package_skill.py',
    'align_shots.py', 'ingredient_detect.py', 'production_orchestrator.py', 'prompt_skeleton.py', 'reference_video.py',
    'brand_text_fix.py', 'render_graft_recut.py', 'watermark_stamp.py',
    'source_product_detection.py',
    'lyric_changes.py', 'suno_graft.py', 'transcribe_audio.py',
    'workflow.py',
})
PUBLIC_COMMANDS = {
    'workflow.py': frozenset({
        'doctor', 'prepare-frame-audit', 'prepare-evidence-bundle',
        'register-reference', 'generate', 'render',
    }),
    'source_product_detection.py': frozenset({'prepare', 'sweep', 'review', 'finalize'}),
}
ANALYSIS_STAGES = {'reverse': {'visual'}}


class ProductionStageError(ValueError):
    """A production command does not belong to this run's current stage."""


# These are the existing public CLI paths, not a configurable execution graph.
_PATH_OPTIONS = {
    '--run', '--output', '--output-dir', '--output-prefix', '--report', '--input',
    '--source', '--audio', '--manifest', '--findings', '--refinement-manifest',
    '--refinement-findings', '--segments', '--image', '--prompt-file', '--lyrics',
    '--style-file', '--negative-tags-file', '--audio-preflight', '--plan', '--selections',
    '--analysis', '--lyrics-map', '--new-asr', '--timing-anchors',
    '--work-dir',
    '--gemini-analysis', '--gpt-review', '--source-audio', '--final-lyrics', '--source-analysis',
    '--ready-jobs', '--retry-rejected', '--close-queue', '--receipt', '--final', '--audit',
    '--source-map', '--candidates', '--review', '--extend-manifest',
    '--bottle-detection', '--changes', '--source-asr', '--source-media', '--reference-receipt', '--scan', '--video', '--recut-report', '--edit-plan', '--watermark-scan', '--ledger', '--graft-report', '--visual-master',
    '--import-candidates', '--import-findings', '--import-facts',
}
_OUTPUT_OPTIONS = {'--run', '--output', '--output-dir', '--output-prefix', '--report', '--work-dir'}
_BOOL_OPTIONS = {
    '--allow-upload', '--allow-submit', '--response-json', '--reuse-verified',
    '--fetch-media-tools', '--check-model', '--refresh-uploads',
    '--watch-manifest', '--resume', '--status-only', '--prepare',
    '--prefetch', '--vad-filter', '--overwrite', '--ocr-scan', '--prepare-native', '--help', '-h',
}
# Exact scalar options must not be mistaken for abbreviated path options.
_SCALAR_OPTIONS = {
    '--stage', '--style', '--negative-tags', '--model', '--product-form',
    '--fps', '--duration', '--title', '--attempt', '--version', '--vocal-gender',
    '--language', '--device', '--compute-type', '--revision', '--segment-id', '--role',
    '--source-time', '--same-scene-reason', '--source-duration', '--audio-duration',
    '--max-attempts', '--attach-task', '--forget-unknown', '--accept-leftovers', '--lyrics-text', '--competitor',
    '--source-start', '--source-end', '--target',
}


def _command_tokens(arguments: list[str]) -> tuple[list[str], dict[str, list[str]]]:
    """Separate existing CLI paths from scalar values without running a tool.

    Unknown value options consume their own value; the actual tool remains the
    authority for syntax, types and required arguments. Both --x=y and --x y work.
    """
    positional, options = [], {}
    index = 0
    while index < len(arguments):
        token = arguments[index]
        if token == '--':
            positional.extend(arguments[index + 1:])
            break
        if not token.startswith('-'):
            positional.append(token)
            index += 1
            continue
        name, equals, value = token.partition('=')
        boolean = name in _BOOL_OPTIONS or (
            name not in _SCALAR_OPTIONS and any(option.startswith(name) for option in _BOOL_OPTIONS)
            and not any(option.startswith(name) for option in _PATH_OPTIONS | _SCALAR_OPTIONS))
        count = 0 if boolean else (4 if '--crop'.startswith(name) else 1)
        values = [value] if equals else arguments[index + 1:index + 1 + count]
        options.setdefault(name, []).extend(values)
        index += 1 if equals else 1 + count
    return positional, options


def _option(options: dict, name: str, default=None):
    matches = [values for key, values in options.items()
               if key == name or (key not in _SCALAR_OPTIONS and name.startswith(key))]
    return matches[-1][-1] if matches and matches[-1] else default


def _flag(options: dict, name: str) -> bool:
    return any(key == name or (key not in _SCALAR_OPTIONS and name.startswith(key)) for key in options)


def _production_root(value: object) -> Path | None:
    if value is None:
        return None
    try:
        path = Path(value).expanduser().resolve()
        for parent in (path, *path.parents):
            if (parent / STATE_FILE).is_file():
                return parent
    except (OSError, TypeError, ValueError):
        pass
    return None


def _stages_for(script: str, command: str, options: dict) -> set[str] | None:
    """None is a read-only/setup operation; an empty set is not a production path."""
    if script in {'production_orchestrator.py', 'batch_production_runner.py',
                  'asset_registry.py', 'credentials.py', 'package_skill.py'}:
        return None
    if script == 'workflow.py':
        if command == 'doctor':
            return None
        return {
            'prepare-frame-audit': {'visual'},
            'prepare-evidence-bundle': {'visual'}, 'register-reference': {'visual'},
            'generate': {'visual'}, 'render': {'visual'},
        }.get(command, set())
    if script in {'reference_video.py', 'prompt_skeleton.py', 'align_shots.py', 'brand_text_fix.py'}:
        return {'visual'}
    if script == 'source_product_detection.py':
        return {'visual_detection'}
    if script in {'gemini_detect.py', 'ingredient_detect.py'}:
        return {'visual_detection'}
    if script == 'analyze_video_gemini.py':
        return ANALYSIS_STAGES[_option(options, '--stage')]
    if script == 'lyric_changes.py':
        return None if command == 'show' else {'audio'}
    if script == 'suno_graft.py':
        return {'audio'}
    if script == 'transcribe_audio.py':
        return None if _flag(options, '--prefetch') else {'audio', 'hard_recut'}
    if script == 'watermark_stamp.py':
        return {'visual', 'audio', 'hard_recut'}
    if script == 'render_graft_recut.py':
        return {'hard_recut'}
    return set()


def _completed_mini_recovery(command: str, options: dict, positional: list[str]) -> bool:
    """The existing queue may re-download completed tasks, but never admit new work."""
    if command != 'generate' or any(_flag(options, flag) for flag in ('--watch-manifest', '--retry-rejected')):
        return False
    directory = _option(options, '--run')
    if not directory or len(positional) < 2:
        return False
    try:
        ledger = json.loads((Path(directory).expanduser().resolve() / 'generation-ledger.json').read_text())
        manifest = json.loads(Path(positional[1]).expanduser().resolve().read_text())
        jobs = manifest['jobs']
        return bool(jobs) and all(
            (state := ledger['jobs'].get(str(job['id']), {})).get('task_id')
            and (state.get('remote_completed') is True or state.get('status') in {
                'completed', 'download_pending', 'downloading', 'refreshing_download'})
            for job in jobs)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def check_production_stage(script: str, arguments: list[str]) -> Path | None:
    """Check one launch before setup, credentials or paid work. No state is mutated."""
    if script not in PUBLIC_SCRIPTS:
        raise ProductionStageError('Choose a public bundled script.')
    positional, options = _command_tokens(arguments)
    command = positional[0] if positional else ''
    option_arguments = arguments[:arguments.index('--')] if '--' in arguments else arguments
    help_requested = '--help' in option_arguments or '-h' in option_arguments
    if script in PUBLIC_COMMANDS and command not in PUBLIC_COMMANDS[script]:
        if command or not help_requested:
            raise ProductionStageError(f'{script}: choose a public command: ' + ', '.join(sorted(PUBLIC_COMMANDS[script])))
    if script == 'analyze_video_gemini.py':
        stage = _option(options, '--stage')
        if (stage is not None or not help_requested) and stage not in ANALYSIS_STAGES:
            raise ProductionStageError('analyze_video_gemini.py requires --stage reverse.')
    if help_requested:
        return None
    if (script == 'workflow.py' and command == 'prepare-frame-audit'
            and _option(options, '--audit-purpose', 'generated_candidate_qa') != 'generated_candidate_qa'):
        raise ProductionStageError('Candidate review requires audit-purpose generated_candidate_qa.')
    stages = _stages_for(script, command, options)
    if stages is None:
        return None
    paths = positional[1:] if script in {'workflow.py', 'source_product_detection.py', 'lyric_changes.py', 'suno_graft.py'} else positional[:]
    output_paths = []
    for option, values in options.items():
        matches = [name for name in _PATH_OPTIONS if option == name or (
            option not in _SCALAR_OPTIONS and name.startswith(option))]
        if matches:
            paths.extend(values)
        if any(name in _OUTPUT_OPTIONS for name in matches):
            output_paths.extend(values)
    roots = {root for value in paths if (root := _production_root(value)) is not None}
    configured = os.environ.get(PRODUCTION_RUN_ENV)
    if configured and (root := _production_root(configured)) is not None:
        roots.add(root)
    if not roots and (root := _production_root(Path.cwd())) is not None:
        roots.add(root)
    if not roots:
        raise ProductionStageError('Production command requires an initialized run; pass a path inside its run.')
    if len(roots) != 1:
        raise ProductionStageError('One production command cannot mix different runs: ' + ', '.join(map(str, sorted(roots))))
    run = roots.pop()
    # Check fork ownership before recovery shortcuts: these may download paid
    # outputs, but must never touch a sibling skill's still-running ledger.
    from production_orchestrator import SCHEMA
    if json.loads((run / STATE_FILE).read_text(encoding='utf-8')).get('schema_version') != SCHEMA:
        raise ProductionStageError('This timecode skill cannot operate on another skill version\'s run.')
    for value in output_paths:
        if not Path(value).expanduser().resolve().is_relative_to(run):
            raise ProductionStageError(f'Production output must stay inside its run {run}: {value}')
    if script == 'workflow.py' and _completed_mini_recovery(command, options, positional):
        return run
    from production_orchestrator import status
    try:
        current = status(run)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise ProductionStageError(f'Cannot determine this run\'s stage; use status/verify: {exc}') from exc
    if current.get('stale'):
        raise ProductionStageError('Production run needs resume/verify before new work: ' + current['stale']['reason'])
    stage = current.get('next_required_stage')
    if stage not in stages:
        allowed = ', '.join(sorted(stages)) or 'no production stage'
        raise ProductionStageError(f'{script} {command}: allowed at {allowed}; this run is at {stage or current["status"]}. Use production_orchestrator.py next --run {run}; resume the affected stage before changing prior work.')
    return run


def production_environment(run: Path, base: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    env[PRODUCTION_MODE_ENV] = PRODUCTION_MODE_VALUE
    env[PRODUCTION_RUN_ENV] = str(Path(run).expanduser().resolve())
    return env
