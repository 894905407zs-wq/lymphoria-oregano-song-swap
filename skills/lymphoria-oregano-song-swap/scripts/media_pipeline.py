"""Minimal media helpers for the vendored watermark code (lymphloop-swap-claude names, this skill's tools)."""
from __future__ import annotations
from fractions import Fraction
import json
from pathlib import Path
import subprocess

from workflow import media_tools


def binary(name):
    ffmpeg, ffprobe = media_tools(False)
    return ffprobe if name == 'ffprobe' else ffmpeg


def ratio(value):
    f = Fraction(str(value))
    if f <= 0:
        raise ValueError('Frame rate must be positive')
    return f


def probe(path, include_frames=False):
    args = [binary('ffprobe'), '-v', 'error', *(['-count_frames'] if include_frames else []), '-show_streams', '-show_format',
            '-of', 'json', str(path)]
    raw = json.loads(subprocess.run(args, check=True, capture_output=True, text=True).stdout)
    video = next((s for s in raw['streams'] if s['codec_type'] == 'video'), None)
    audio = next((s for s in raw['streams'] if s['codec_type'] == 'audio'), None)
    answer = {'path': str(Path(path).resolve()), 'video': video, 'audio': audio,
              'format_duration': float(raw.get('format', {}).get('duration', 0))}
    if video:
        rate = video.get('avg_frame_rate', '0/0')
        if rate == '0/0':
            rate = video.get('r_frame_rate', '0/0')
        answer['fps'] = str(ratio(rate))
        answer['frame_count'] = int(video.get('nb_read_frames') or video.get('nb_frames') or 0)
    return answer
