"""Waveform energy analysis, speech/silence detection, and WAV onset trimming."""

from __future__ import annotations

import math
import struct
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class AudioActivityWindow:
    """Detected contiguous speech or silence interval in an audio track."""

    start_ms: int
    end_ms: int
    kind: Literal["speech", "silence"]
    rms_dbfs: float


@dataclass(frozen=True)
class AudioAnalysisReport:
    """Frame-level energy summary with detected speech and silence intervals."""

    duration_ms: int
    noise_floor_dbfs: float
    speech_threshold_dbfs: float
    speech_windows: list[AudioActivityWindow]
    silence_windows: list[AudioActivityWindow]


def _read_pcm16_frames(wav_path: Path) -> tuple[int, list[int]]:
    """Read mono/stereo 16-bit PCM WAV samples downmixed to mono ints."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth != 2 or not raw or sample_rate <= 0:
        return max(1, sample_rate), []
    total_samples = len(raw) // 2
    vals = struct.unpack(f"<{total_samples}h", raw)
    if channels <= 1:
        return sample_rate, list(vals)
    mono = [
        int(sum(vals[i : i + channels]) / channels)
        for i in range(0, len(vals) - channels + 1, channels)
    ]
    return sample_rate, mono


def _frame_rms_dbfs(samples: list[int]) -> float:
    if not samples:
        return -90.0
    mean_sq = sum(s * s for s in samples) / len(samples)
    if mean_sq <= 1.0:
        return -90.0
    return max(-90.0, 20.0 * math.log10(math.sqrt(mean_sq) / 32768.0))


def _merge_bool_runs(
    flags: list[bool],
    *,
    frame_ms: int,
    max_gap_frames: int,
    min_run_frames: int,
) -> list[tuple[int, int]]:
    """Fill short False dips inside True runs and keep contiguous runs >= min_run_frames."""
    smoothed = list(flags)
    idx = 0
    n = len(smoothed)
    while idx < n:
        if not smoothed[idx]:
            start = idx
            while idx < n and not smoothed[idx]:
                idx += 1
            if start > 0 and idx < n and (idx - start) <= max_gap_frames:
                for k in range(start, idx):
                    smoothed[k] = True
        else:
            idx += 1

    runs: list[tuple[int, int]] = []
    idx = 0
    while idx < n:
        if smoothed[idx]:
            start = idx
            while idx < n and smoothed[idx]:
                idx += 1
            if (idx - start) >= min_run_frames:
                runs.append((start * frame_ms, idx * frame_ms))
        else:
            idx += 1
    return runs


def analyze_wav_activity(
    wav_path: Path,
    *,
    frame_ms: int = 20,
    min_speech_ms: int = 240,
    min_silence_ms: int = 800,
) -> AudioAnalysisReport:
    """Analyze a PCM WAV file to detect real speech intervals and silent intervals."""
    if not wav_path.exists():
        return AudioAnalysisReport(
            duration_ms=0,
            noise_floor_dbfs=-90.0,
            speech_threshold_dbfs=-38.0,
            speech_windows=[],
            silence_windows=[],
        )

    sample_rate, mono = _read_pcm16_frames(wav_path)
    duration_ms = int((len(mono) / max(1, sample_rate)) * 1000)
    if not mono:
        return AudioAnalysisReport(
            duration_ms=duration_ms,
            noise_floor_dbfs=-90.0,
            speech_threshold_dbfs=-38.0,
            speech_windows=[],
            silence_windows=[],
        )

    samples_per_frame = max(1, int(sample_rate * frame_ms / 1000))
    frame_dbs: list[float] = []
    for off in range(0, len(mono), samples_per_frame):
        chunk = mono[off : off + samples_per_frame]
        if chunk:
            frame_dbs.append(_frame_rms_dbfs(chunk))

    if not frame_dbs:
        return AudioAnalysisReport(
            duration_ms=duration_ms,
            noise_floor_dbfs=-90.0,
            speech_threshold_dbfs=-38.0,
            speech_windows=[],
            silence_windows=[],
        )

    sorted_dbs = sorted(frame_dbs)
    p20_idx = min(len(sorted_dbs) - 1, max(0, int(len(sorted_dbs) * 0.2)))
    p95_idx = min(len(sorted_dbs) - 1, max(0, int(len(sorted_dbs) * 0.95)))
    noise_floor = sorted_dbs[p20_idx]
    peak_level = sorted_dbs[p95_idx]

    # Guard: genuinely silent recordings never reach -42 dBFS anywhere
    if peak_level < -42.0:
        return AudioAnalysisReport(
            duration_ms=duration_ms,
            noise_floor_dbfs=round(noise_floor, 2),
            speech_threshold_dbfs=-38.0,
            speech_windows=[],
            silence_windows=[
                AudioActivityWindow(
                    start_ms=0,
                    end_ms=duration_ms,
                    kind="silence",
                    rms_dbfs=round(peak_level, 2),
                )
            ]
            if duration_ms >= min_silence_ms
            else [],
        )

    # Low dynamic range with audible level (>= -42 dBFS) represents continuous active audio
    if (peak_level - noise_floor) < 6.0:
        return AudioAnalysisReport(
            duration_ms=duration_ms,
            noise_floor_dbfs=round(noise_floor, 2),
            speech_threshold_dbfs=round(peak_level - 6.0, 2),
            speech_windows=[
                AudioActivityWindow(
                    start_ms=0,
                    end_ms=duration_ms,
                    kind="speech",
                    rms_dbfs=round(peak_level, 2),
                )
            ]
            if duration_ms >= min_speech_ms
            else [],
            silence_windows=[],
        )

    speech_thresh = max(
        -46.0,
        min(peak_level - 4.0, max(noise_floor + 8.0, peak_level - 18.0)),
    )
    is_speech = [db >= speech_thresh for db in frame_dbs]

    speech_runs = _merge_bool_runs(
        is_speech,
        frame_ms=frame_ms,
        max_gap_frames=max(1, 240 // frame_ms),
        min_run_frames=max(1, min_speech_ms // frame_ms),
    )

    speech_windows: list[AudioActivityWindow] = []
    for st_ms, en_ms in speech_runs:
        f_start = min(len(frame_dbs) - 1, st_ms // frame_ms)
        f_end = min(len(frame_dbs), max(f_start + 1, en_ms // frame_ms))
        avg_db = sum(frame_dbs[f_start:f_end]) / max(1, f_end - f_start)
        speech_windows.append(
            AudioActivityWindow(
                start_ms=st_ms,
                end_ms=min(duration_ms, en_ms),
                kind="speech",
                rms_dbfs=round(avg_db, 2),
            )
        )

    silence_windows: list[AudioActivityWindow] = []
    cursor = 0
    for sw in speech_windows:
        if sw.start_ms - cursor >= min_silence_ms:
            f_start = min(len(frame_dbs) - 1, cursor // frame_ms)
            f_end = min(len(frame_dbs), max(f_start + 1, sw.start_ms // frame_ms))
            avg_db = sum(frame_dbs[f_start:f_end]) / max(1, f_end - f_start)
            silence_windows.append(
                AudioActivityWindow(
                    start_ms=cursor,
                    end_ms=sw.start_ms,
                    kind="silence",
                    rms_dbfs=round(avg_db, 2),
                )
            )
        cursor = max(cursor, sw.end_ms)
    if duration_ms - cursor >= min_silence_ms:
        f_start = min(len(frame_dbs) - 1, cursor // frame_ms)
        avg_db = sum(frame_dbs[f_start:]) / max(1, len(frame_dbs) - f_start)
        silence_windows.append(
            AudioActivityWindow(
                start_ms=cursor,
                end_ms=duration_ms,
                kind="silence",
                rms_dbfs=round(avg_db, 2),
            )
        )

    return AudioAnalysisReport(
        duration_ms=duration_ms,
        noise_floor_dbfs=round(noise_floor, 2),
        speech_threshold_dbfs=round(speech_thresh, 2),
        speech_windows=speech_windows,
        silence_windows=silence_windows,
    )


def align_segment_bounds_to_speech(
    raw_start_ms: int,
    raw_end_ms: int,
    report: AudioAnalysisReport,
    *,
    search_margin_ms: int = 700,
) -> tuple[int, int]:
    """Tighten coarse ASR segment bounds against overlapping detected speech activity."""
    if not report.speech_windows:
        return max(0, raw_start_ms), max(raw_start_ms + 250, raw_end_ms)

    win_lo = max(0, raw_start_ms - search_margin_ms)
    win_hi = raw_end_ms + search_margin_ms
    overlapping = [
        sw for sw in report.speech_windows if sw.end_ms > win_lo and sw.start_ms < win_hi
    ]
    if not overlapping:
        return max(0, raw_start_ms), max(raw_start_ms + 250, raw_end_ms)

    # Trim dead leading silence inside [raw_start_ms, first_speech_start] and slack trailing silence
    first_speech_start = overlapping[0].start_ms
    last_speech_end = overlapping[-1].end_ms
    aligned_start = raw_start_ms
    if raw_start_ms < first_speech_start <= raw_start_ms + search_margin_ms and first_speech_start < raw_end_ms - 250:
        aligned_start = first_speech_start
    elif 0 <= raw_start_ms - first_speech_start <= 220:
        aligned_start = first_speech_start

    aligned_end = raw_end_ms
    if raw_end_ms > last_speech_end >= aligned_start + 250 and raw_end_ms - last_speech_end <= search_margin_ms:
        aligned_end = last_speech_end

    aligned_start = max(0, aligned_start)
    aligned_end = max(aligned_start + 250, aligned_end)
    if report.duration_ms > 0:
        aligned_end = min(report.duration_ms, aligned_end)
        aligned_start = min(aligned_start, max(0, aligned_end - 200))
    return aligned_start, aligned_end


def trim_wav_silence(
    wav_path: Path,
    output_path: Path | None = None,
    *,
    threshold_db: float = -45.0,
    pad_ms: int = 20,
) -> tuple[Path, int]:
    """Trim leading and trailing digital silence from a PCM16 WAV clip; returns `(path, trimmed_lead_ms)`."""
    if not wav_path.exists():
        return wav_path, 0
    with wave.open(str(wav_path), "rb") as wf:
        params = wf.getparams()
        raw = wf.readframes(params.nframes)
    if params.sampwidth != 2 or not raw or params.framerate <= 0:
        return wav_path, 0

    total_samples = len(raw) // 2
    samples = struct.unpack(f"<{total_samples}h", raw)
    channels = max(1, params.nchannels)
    frame_step = max(channels, int(params.framerate * 0.01) * channels)
    thresh_amp = int(32768.0 * (10.0 ** (threshold_db / 20.0)))

    first_active = 0
    last_active = len(samples)
    found_active = False
    for off in range(0, len(samples), frame_step):
        chunk = samples[off : off + frame_step]
        if any(abs(s) >= thresh_amp for s in chunk):
            first_active = off
            found_active = True
            break
    if not found_active:
        return wav_path, 0

    for off in range(len(samples), 0, -frame_step):
        start = max(0, off - frame_step)
        chunk = samples[start:off]
        if any(abs(s) >= thresh_amp for s in chunk):
            last_active = off
            break

    pad_samples = int(params.framerate * (pad_ms / 1000.0)) * channels
    trim_start = max(0, first_active - pad_samples)
    trim_end = min(len(samples), max(trim_start + frame_step, last_active + pad_samples))
    if trim_start == 0 and trim_end == len(samples):
        return wav_path, 0

    trimmed_bytes = struct.pack(f"<{trim_end - trim_start}h", *samples[trim_start:trim_end])
    target = output_path or wav_path
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), "wb") as out_wf:
        out_wf.setparams(params)
        out_wf.writeframes(trimmed_bytes)
    trimmed_lead_ms = int((trim_start / channels) / params.framerate * 1000)
    return target, trimmed_lead_ms
