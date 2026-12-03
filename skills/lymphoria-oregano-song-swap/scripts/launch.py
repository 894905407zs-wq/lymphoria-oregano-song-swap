"""Run a bundled script with private Python, media tools and model cache."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def runtime_config(root):
    from bootstrap import private_python, sha256
    path = root / '.runtime' / 'setup.json'
    if not path.is_file():
        return None
    try:
        config = json.loads(path.read_text(encoding='utf-8'))
        if Path(config['skill_root']).resolve() != root.resolve() or config['platform'] != sys.platform:
            return None
        if config.get('machine') != platform.machine():
            return None
        if config.get('requirements_sha256') != sha256(root / 'requirements.txt'):
            return None
        if config.get('assets', {}).get('manifest_sha256') != sha256(root / 'assets' / 'manifest.json'):
            return None
        asr = config.get('asr', {})
        if asr.get('routing_authority') != 'gemini_source_language':
            return None
        routes = asr.get('routes', {})
        if routes.get('en', {}).get('model') != 'small.en' or routes.get('es', {}).get('model') != 'small':
            return None
        route_paths = [routes[language].get('path') for language in ('en', 'es')]
        if any(not isinstance(value, str) or not value or not Path(value).is_dir() for value in route_paths):
            return None
        if Path(config['python']).resolve() != private_python(root).resolve():
            return None
        if not all(Path(item).is_file() for item in (config['python'], config['media']['ffmpeg'], config['media']['ffprobe'])):
            return None
        return config
    except (KeyError, OSError, ValueError):
        return None


def environment(config):
    env = os.environ.copy()
    env.pop('PYTHONHOME', None)
    env.pop('PYTHONPATH', None)
    directories = list(dict.fromkeys(str(Path(config['media'][name]).parent) for name in ('ffmpeg', 'ffprobe')))
    env['PATH'] = os.pathsep.join(directories + [str(Path(config['python']).parent), env.get('PATH', '')])
    env['PYTHONNOUSERSITE'] = '1'
    env['REPLACE_PRODUCT_FFMPEG'] = config['media']['ffmpeg']
    env['REPLACE_PRODUCT_FFPROBE'] = config['media']['ffprobe']
    env['REPLACE_PRODUCT_MODEL_CACHE'] = config['asr']['cache']
    env['REPLACE_PRODUCT_DEFAULT_ASR_MODEL_EN'] = config['asr']['routes']['en']['model']
    env['REPLACE_PRODUCT_DEFAULT_ASR_MODEL_ES'] = config['asr']['routes']['es']['model']
    return env


def main(argv=None):
    from production_guard import (PUBLIC_SCRIPTS, check_production_stage,
                                  production_environment, ProductionStageError)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('script', choices=sorted(PUBLIC_SCRIPTS),
                        help='Public bundled script filename, e.g. workflow.py')
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    target = ROOT / 'scripts' / args.script
    if not target.is_file():
        parser.error('Bundled script not found')
    try:
        production_run = check_production_stage(args.script, args.arguments)
    except ProductionStageError as exc:
        parser.error(str(exc))
    config = runtime_config(ROOT)
    if config is None:
        result = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'bootstrap.py')])
        if result.returncode:
            return result.returncode
        config = runtime_config(ROOT)
    if config is None:
        raise SystemExit('Private setup is incomplete; run scripts/bootstrap.py in your own terminal')
    child_env = environment(config)
    if production_run is not None:
        child_env = production_environment(production_run, child_env)
    return subprocess.run([config['python'], str(target), *args.arguments], env=child_env).returncode


if __name__ == '__main__':
    raise SystemExit(main())
