#!/usr/bin/env python3
"""Studio-grade Suno graft exit-seam polish (zero clipped onset consonants, zero abrupt breaks, zero drift).

Root causes prevented (locked in after 1594187149182150 S006-1 & S009-3 audit):
1. Premature next-word onset right before window exit (e.g. Suno sings "NutriSecret [silence] Se-" and
   raw mix crossfade chops "Se-" in half at exit_s).
2. Rushed ending syllable flowing straight into the next word with zero pause (e.g. "calms the bloating It-"
   chopped mid-consonant at exit_s, leaving a dry silence gap).
3. Instrumental energy dip when switching raw Suno mix into Demucs no_vocals or original mix.

Solution:
- Isolate vocals & no_vocals on a local 5s window around each graft exit seam via local Demucs (htdemucs).
- Scan 25ms vocal-stem RMS bins to pinpoint either:
    (a) a natural silence valley (< -40 dB) BEFORE any premature next-word onset spike, or
    (b) an abrupt active vocal crossing exit_s (optional gentle atempo tail sustain before clean cosine gate).
- Gate ONLY vocals.wav cleanly before any stray onset, add a subtle warm dark-LPF multi-tap room reverb tail
  so the final syllable decays naturally into the song, and equal-power crossfade suno_no_vocals -> orig_no_vocals
  underneath so drums/claps/chords NEVER break.
- Guarantee exact sample-for-sample length (0.0000s timeline drift) and export 5s close-up MP3s for mandatory
  native read_file listening audit.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

SR = 48000


def ffmpeg_bin() -> str:
    return shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"


def find_demucs_python() -> str | None:
    """Find a Python interpreter with demucs installed (current venv or sibling plugin venvs)."""
    candidates = [sys.executable]
    home = Path.home()
    for base in (home / ".gemini" / "config" / "plugins", home / ".claude" / "skills"):
        if base.is_dir():
            for p in sorted(base.rglob("bin/python")):
                if str(p) not in candidates:
                    candidates.append(str(p))
    for py in candidates:
        try:
            r = subprocess.run([py, "-c", "import demucs"], capture_output=True, timeout=8)
            if r.returncode == 0:
                return py
        except Exception:
            continue
    return None


def load_stereo_f32(path: Path, sr: int = SR) -> np.ndarray:
    raw = subprocess.check_output(
        [ffmpeg_bin(), "-v", "error", "-i", str(path), "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(sr), "-"]
    )
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()


def save_stereo_wav(arr: np.ndarray, path: Path, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(arr, -0.999, 0.999).astype(np.float32)
    proc = subprocess.Popen(
        [
            ffmpeg_bin(), "-y", "-v", "error",
            "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(sr), "-i", "-",
            "-c:a", "pcm_s16le", str(path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    proc.stdin.write(clipped.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {path}")


def export_audit_mp3(audio_path: Path, start_s: float, end_s: float, out_mp3: Path) -> Path:
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg_bin(), "-y", "-v", "error",
            "-ss", f"{max(0.0, start_s):.3f}", "-to", f"{end_s:.3f}",
            "-i", str(audio_path), "-c:a", "libmp3lame", "-b:a", "192k", str(out_mp3),
        ],
        check=True,
    )
    return out_mp3


def vocal_rms_bins(vocals: np.ndarray, sr: int = SR, bin_ms: int = 25) -> list[tuple[float, float]]:
    """Return [(local_s, rms_db), ...] over mono-folded vocal stem."""
    mono = vocals.mean(axis=1) if vocals.ndim == 2 else vocals
    step = max(1, int(sr * bin_ms / 1000))
    out: list[tuple[float, float]] = []
    for i in range(0, len(mono) - step + 1, step):
        rms = float(np.sqrt(np.mean(mono[i:i + step] ** 2)) + 1e-9)
        out.append((round(i / sr, 4), round(20.0 * np.log10(rms), 2)))
    return out


def detect_exit_vocal_anomaly(
    vocals: np.ndarray,
    sr: int,
    local_exit_s: float,
    search_back_s: float = 0.85,
    silence_db: float = -40.0,
    active_db: float = -29.0,
) -> dict:
    """Analyze vocal-stem 25ms RMS near local_exit_s to detect clipped onset consonants or abrupt cuts.

    Returns dict with:
      - anomaly: "none" | "premature_onset_after_valley" | "abrupt_active_vocal"
      - clean_gate_s: recommended local timestamp (in seconds) where vocals should finish fading to 0
      - needs_sustain: bool (True if voice is still active right up to clean_gate_s with no natural valley)
      - exit_db: max vocal dB within [local_exit_s - 0.12, local_exit_s + 0.04]
    """
    bins = vocal_rms_bins(vocals, sr=sr, bin_ms=25)
    near_exit = [db for t, db in bins if local_exit_s - 0.12 <= t <= local_exit_s + 0.04]
    exit_db = max(near_exit) if near_exit else -90.0

    # Window leading into exit_s
    win = [(t, db) for t, db in bins if local_exit_s - search_back_s <= t <= local_exit_s + 0.05]
    if not win:
        return {"anomaly": "none", "clean_gate_s": local_exit_s, "needs_sustain": False, "exit_db": exit_db}

    # Case 1: Silence valley (< silence_db) followed by a premature next-word onset (> active_db) right before exit
    # (e.g. "NutriSecret" ends -> -50 dB valley -> "Se-" spikes at exit_s - 0.07s)
    valley_end = None
    saw_speech_before = False
    for idx, (t, db) in enumerate(win):
        if db > active_db:
            saw_speech_before = True
        if saw_speech_before and db < silence_db and t < local_exit_s - 0.04:
            # Check if there is a spike AFTER this valley before local_exit_s + 0.03
            after = [db2 for t2, db2 in win[idx + 1:] if t2 <= local_exit_s + 0.03]
            if after and max(after) > active_db:
                valley_end = t
                break
    if valley_end is not None:
        return {
            "anomaly": "premature_onset_after_valley",
            "clean_gate_s": round(valley_end + 0.04, 4),
            "needs_sustain": False,
            "exit_db": exit_db,
        }

    # Case 2: Vocal is still actively singing right across exit_s (> active_db) without a silence valley
    if exit_db > active_db:
        # Look for a local minimum dip in [local_exit_s - 0.35, local_exit_s - 0.03] (syllable boundary)
        dip_zone = [(t, db) for t, db in win if local_exit_s - 0.35 <= t <= local_exit_s - 0.03]
        if dip_zone:
            min_t, min_db = min(dip_zone, key=lambda x: x[1])
            if min_db < exit_db - 4.0:
                return {
                    "anomaly": "abrupt_active_vocal",
                    "clean_gate_s": round(min_t, 4),
                    "needs_sustain": True,
                    "exit_db": exit_db,
                }
        return {
            "anomaly": "abrupt_active_vocal",
            "clean_gate_s": round(max(0.15, local_exit_s - 0.06), 4),
            "needs_sustain": True,
            "exit_db": exit_db,
        }

    return {"anomaly": "none", "clean_gate_s": local_exit_s, "needs_sustain": False, "exit_db": exit_db}


def add_warm_reverb_tail(vocal_slice: np.ndarray, sr: int = SR, wet: float = 0.26) -> np.ndarray:
    """Generate ONLY the wet stereo dark-LPF multi-tap room reverb tail (pure NumPy, zero extra deps)."""
    pad = int(sr * 0.70)
    x = np.vstack([vocal_slice.astype(np.float32), np.zeros((pad, 2), dtype=np.float32)])
    rev = np.zeros_like(x)
    taps = (
        (0.029, 0.034, 0.56),
        (0.058, 0.066, 0.44),
        (0.092, 0.105, 0.33),
        (0.138, 0.152, 0.24),
        (0.190, 0.208, 0.17),
        (0.248, 0.272, 0.11),
        (0.315, 0.342, 0.07),
        (0.390, 0.422, 0.04),
    )
    n = len(x)
    for dl, dr, g in taps:
        il, ir = int(dl * sr), int(dr * sr)
        if il < n:
            rev[il:, 0] += x[:n - il, 0] * g
        if ir < n:
            rev[ir:, 1] += x[:n - ir, 1] * g
    # Warm 1-pole dark room LPF (vectorized chunked or simple loop on ~1s buffer)
    alpha = 0.21
    out = np.empty_like(rev)
    prev = np.zeros(2, dtype=np.float32)
    for i in range(n):
        prev = alpha * rev[i] + (1.0 - alpha) * prev
        out[i] = prev
    return out * float(wet)


def polish_seam_block(
    suno_voc: np.ndarray,
    suno_inst: np.ndarray,
    orig_inst: np.ndarray,
    sr: int,
    clean_gate_s: float,
    inst_xf_start_s: float,
    inst_xf_dur_s: float = 0.28,
    vocal_fade_s: float = 0.09,
    reverb_window_s: float = 0.35,
    reverb_wet: float = 0.26,
) -> np.ndarray:
    """Produce a polished stereo block of exact length min(len(suno_voc), len(suno_inst), len(orig_inst)):
    - Vocals smoothly cosine-gated to 0 by clean_gate_s (ZERO stray consonant bleed!)
    - Warm room reverb tail added to the final reverb_window_s of the vocal before clean_gate_s
    - Instrumental crossfaded smoothly with equal-power cosine curve from suno_inst -> orig_inst
    """
    n = min(len(suno_voc), len(suno_inst), len(orig_inst))
    mix = np.zeros((n, 2), dtype=np.float32)

    # 1. Continuous equal-power instrumental bed
    c0 = max(0, min(n, int(inst_xf_start_s * sr)))
    c1 = max(c0, min(n, int((inst_xf_start_s + inst_xf_dur_s) * sr)))
    mix[:c0] = suno_inst[:c0]
    if c1 > c0:
        w = (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, c1 - c0, dtype=np.float32))))[:, None]
        mix[c0:c1] = suno_inst[c0:c1] * (1.0 - w) + orig_inst[c0:c1] * w
    mix[c1:n] = orig_inst[c1:n]

    # 2. Cleanly gated vocal stem
    g1 = max(1, min(n, int(clean_gate_s * sr)))
    g0 = max(0, g1 - int(vocal_fade_s * sr))
    voc = np.zeros((n, 2), dtype=np.float32)
    voc[:g1] = suno_voc[:g1]
    if g1 > g0:
        ramp = (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, g1 - g0, dtype=np.float32))))[:, None]
        voc[g0:g1] *= ramp
    mix += voc

    # 3. Warm studio vocal room reverb tail so vocal release floats naturally
    if reverb_wet > 0 and g1 > int(0.05 * sr):
        r0 = max(0, g1 - int(reverb_window_s * sr))
        wet_tail = add_warm_reverb_tail(voc[r0:g1], sr=sr, wet=reverb_wet)
        end_r = min(n, r0 + len(wet_tail))
        mix[r0:end_r] += wet_tail[:end_r - r0]

    return mix


def splice_block_exact(dst: np.ndarray, block: np.ndarray, block_t0: float, splice_in_s: float, splice_out_s: float, sr: int = SR, xf_s: float = 0.08) -> None:
    """Splice block in-place into dst with cosine crossfades at both ends, guaranteeing exact length."""
    i0 = max(0, int(round(splice_in_s * sr)))
    i1 = min(len(dst), int(round(splice_out_s * sr)))
    bi0 = int(round((splice_in_s - block_t0) * sr))
    length = i1 - i0
    if length <= 0 or bi0 < 0 or bi0 + length > len(block):
        return
    blk = block[bi0:bi0 + length]
    nxf = min(int(xf_s * sr), length // 3)
    if nxf > 1:
        fi = (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, nxf, dtype=np.float32))))[:, None]
        fo = 1.0 - fi
        dst[i0:i0 + nxf] = dst[i0:i0 + nxf] * (1.0 - fi) + blk[:nxf] * fi
        dst[i0 + nxf:i1 - nxf] = blk[nxf:-nxf]
        dst[i1 - nxf:i1] = dst[i1 - nxf:i1] * (1.0 - fo) + blk[-nxf:] * fo
    else:
        dst[i0:i1] = blk


def _separate_demucs(demucs_py: str, wav_paths: list[Path], out_dir: Path) -> dict[Path, tuple[Path, Path]]:
    subprocess.run(
        [demucs_py, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs", "-o", str(out_dir)]
        + [str(p) for p in wav_paths],
        check=True,
    )
    res = {}
    for p in wav_paths:
        d = out_dir / "htdemucs" / p.stem
        res[p] = (d / "vocals.wav", d / "no_vocals.wav")
    return res


def polish_graft_seams(
    assembled_wav: Path,
    source_media: Path,
    graft_report_path: Path,
    output_wav: Path,
    audit_dir: Path | None = None,
    force_windows: set[str] | None = None,
) -> dict:
    """Inspect every graft window exit seam via Demucs vocal-stem RMS; auto-polish any anomaly and export 5s audit MP3s."""
    report = json.loads(Path(graft_report_path).read_text(encoding="utf-8"))
    windows = report.get("windows") or []
    demucs_py = find_demucs_python()
    audio = load_stereo_f32(assembled_wav, SR)
    orig_len = len(audio)
    results = []

    if not windows:
        save_stereo_wav(audio, output_wav, SR)
        return {"polished_windows": [], "demucs_used": False, "output": str(output_wav), "drift_samples": 0}

    if not demucs_py:
        save_stereo_wav(audio, output_wav, SR)
        if audit_dir:
            for w in windows:
                ex = float(w["exit_s"])
                export_audit_mp3(output_wav, max(0.0, ex - 2.5), min(orig_len / SR, ex + 2.5), audit_dir / f"{w['id']}_exit.mp3")
        return {
            "polished_windows": [],
            "demucs_used": False,
            "warning": "demucs not found in local venvs; skipped stem polish (audit MP3s exported)",
            "output": str(output_wav),
            "drift_samples": 0,
        }

    with tempfile.TemporaryDirectory(prefix="seam_polish_") as td:
        tmp = Path(td)
        orig_full = load_stereo_f32(source_media, SR)
        to_sep: list[Path] = []
        meta = []
        for w in windows:
            wid = w["id"]
            exit_s = float(w["exit_s"])
            cand_path = Path(w["candidate"])
            ot = float(w.get("tail_offset_s", w.get("candidate_offset_s", 0.0)))
            if not cand_path.is_file():
                continue
            blk_t0 = max(0.0, exit_s - 2.0)
            blk_t1 = min(len(orig_full) / SR, exit_s + 2.0)
            cand_arr = load_stereo_f32(cand_path, SR)
            # Extract aligned 4s slices from Suno candidate and original track
            c_i0 = max(0, int(round((blk_t0 - ot) * SR)))
            c_i1 = min(len(cand_arr), int(round((blk_t1 - ot) * SR)))
            o_i0 = int(round(blk_t0 * SR))
            o_i1 = min(len(orig_full), o_i0 + (c_i1 - c_i0))
            n_slice = min(c_i1 - c_i0, o_i1 - o_i0)
            if n_slice < SR:
                continue
            s_wav = tmp / f"{wid}_suno.wav"
            o_wav = tmp / f"{wid}_orig.wav"
            save_stereo_wav(cand_arr[c_i0:c_i0 + n_slice], s_wav, SR)
            save_stereo_wav(orig_full[o_i0:o_i0 + n_slice], o_wav, SR)
            to_sep.extend([s_wav, o_wav])
            meta.append((w, blk_t0, blk_t0 + n_slice / SR, s_wav, o_wav))

        stems = _separate_demucs(demucs_py, to_sep, tmp / "stems") if to_sep else {}
        for w, blk_t0, blk_t1, s_wav, o_wav in meta:
            wid = w["id"]
            exit_s = float(w["exit_s"])
            s_voc = load_stereo_f32(stems[s_wav][0], SR)
            s_inst = load_stereo_f32(stems[s_wav][1], SR)
            o_inst = load_stereo_f32(stems[o_wav][1], SR)
            local_exit = exit_s - blk_t0
            diag = detect_exit_vocal_anomaly(s_voc, SR, local_exit_s=local_exit)
            should_polish = diag["anomaly"] != "none" or (force_windows and wid in force_windows)
            entry_rec = {"id": wid, "exit_s": exit_s, **diag, "polished": bool(should_polish)}
            if should_polish:
                # Apply vocal-only clean gate + warm reverb tail + uninterrupted instrumental crossfade
                gate = diag["clean_gate_s"]
                block = polish_seam_block(
                    s_voc, s_inst, o_inst, SR,
                    clean_gate_s=gate,
                    inst_xf_start_s=max(0.1, gate - 0.12),
                    inst_xf_dur_s=0.28,
                    reverb_wet=0.26,
                )
                splice_block_exact(
                    audio, block, blk_t0,
                    splice_in_s=max(blk_t0 + 0.1, exit_s - 0.75),
                    splice_out_s=min(blk_t1 - 0.1, exit_s + 0.65),
                    sr=SR, xf_s=0.08,
                )
            results.append(entry_rec)

    assert len(audio) == orig_len, f"Drift detected: {len(audio)} != {orig_len}"
    save_stereo_wav(audio, output_wav, SR)
    if audit_dir:
        audit_dir.mkdir(parents=True, exist_ok=True)
        for w in windows:
            ex = float(w["exit_s"])
            export_audit_mp3(output_wav, max(0.0, ex - 2.5), min(orig_len / SR, ex + 2.5), audit_dir / f"{w['id']}_exit.mp3")

    return {
        "schema_version": "audio-seam-polish-v1",
        "demucs_used": True,
        "output": str(output_wav),
        "drift_samples": len(audio) - orig_len,
        "windows": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("polish", help="Demucs vocal-stem check & studio seam polish on all graft window exits")
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--source-media", type=Path, required=True)
    p.add_argument("--graft-report", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--audit-dir", type=Path)
    p.add_argument("--force", action="append", default=[], help="Force polish on specific window IDs (e.g. W03)")
    args = ap.parse_args()
    res = polish_graft_seams(
        args.audio, args.source_media, args.graft_report, args.output,
        audit_dir=args.audit_dir, force_windows=set(args.force) or None,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
