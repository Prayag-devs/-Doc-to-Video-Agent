"""FFmpeg audio timeline exporter and audio-video MP4 muxer."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .audio_analyzer import trim_wav_silence
from .tts_engine import measure_wav_duration_ms


@dataclass(frozen=True)
class MediaProbeInfo:
    """Probed container and stream metadata for a video/audio file."""

    duration_ms: int = 0
    width: int | None = None
    height: int | None = None
    vcodec: str | None = None
    acodec: str | None = None
    has_audio: bool = False


class FFmpegMuxError(RuntimeError):
    """Raised when FFmpeg invocation fails, surfacing captured stderr."""

    def __init__(self, message: str, *, stderr: str = "") -> None:
        self.stderr = stderr
        super().__init__(f"{message}: {stderr}".strip(": "))


def _run_ffmpeg(cmd: list[str]) -> None:
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise FFmpegMuxError("ffmpeg executable was not found on PATH.") from exc
    except subprocess.CalledProcessError as exc:
        raise FFmpegMuxError(
            f"ffmpeg exited with status {exc.returncode}",
            stderr=(exc.stderr or "").strip(),
        ) from exc


def _build_audio_mix_filter(
    events: Sequence[tuple[int, Path]],
    *,
    input_offset: int,
    tempo_factors: Sequence[float] | None = None,
) -> tuple[list[str], str]:
    """Return FFmpeg input flags and filter_complex graph for 1..N delayed WAV inputs."""
    input_args: list[str] = []
    filter_parts: list[str] = []
    labels: list[str] = []

    for idx, (start_ms, wav_path) in enumerate(events):
        if not wav_path.exists():
            raise FileNotFoundError(f"Audio clip not found: {wav_path}")
        stream_idx = input_offset + idx
        delay = max(0, int(start_ms))
        label = f"a{idx}"
        input_args.extend(["-i", str(wav_path)])
        tempo = tempo_factors[idx] if tempo_factors and idx < len(tempo_factors) else 1.0
        if tempo > 1.04:
            clamped = min(1.5, max(1.04, float(tempo)))
            filter_parts.append(f"[{stream_idx}:a]atempo={clamped:.3f},adelay={delay}:all=1[{label}]")
        else:
            filter_parts.append(f"[{stream_idx}:a]adelay={delay}:all=1[{label}]")
        labels.append(f"[{label}]")

    if len(events) == 1:
        filter_parts[0] = filter_parts[0].replace("[a0]", "[aout]")
        return input_args, ";".join(filter_parts)

    mix_inputs = "".join(labels)
    filter_parts.append(f"{mix_inputs}amix=inputs={len(events)}:duration=longest:normalize=0[aout]")
    return input_args, ";".join(filter_parts)


def export_timeline_audio(
    events: Sequence[tuple[int, Path]],
    output_path: Path,
    *,
    tempo_factors: Sequence[float] | None = None,
    background_music_path: Path | None = None,
    background_music_volume: float = 0.14,
    total_duration_ms: int = 0,
) -> Path:
    """Render timestamped `(start_ms, wav_path)` events into a single `.wav` or `.mp3` track."""
    if not events:
        raise ValueError("export_timeline_audio requires at least one (start_ms, wav_path) event.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    input_args, filter_complex = _build_audio_mix_filter(
        events,
        input_offset=0,
        tempo_factors=tempo_factors,
    )
    out_label = "[aout]"
    if background_music_path is not None and background_music_path.exists():
        bgm_idx = len(events)
        vol = max(0.02, min(0.6, float(background_music_volume)))
        dur_sec = max(1.0, (total_duration_ms / 1000.0) if total_duration_ms > 0 else 60.0)
        fade_in_d = min(0.6, dur_sec * 0.15)
        fade_out_d = min(1.0, max(0.2, dur_sec * 0.15))
        fade_out_st = max(0.0, dur_sec - fade_out_d)
        input_args.extend(["-stream_loop", "-1", "-i", str(background_music_path)])
        filter_complex = (
            f"{filter_complex};"
            f"[{bgm_idx}:a]atrim=0:{dur_sec:.2f},asetpts=PTS-STARTPTS,volume={vol:.2f},"
            f"afade=t=in:st=0:d={fade_in_d:.2f},afade=t=out:st={fade_out_st:.2f}:d={fade_out_d:.2f}[bgm];"
            "[aout][bgm]amix=inputs=2:duration=first:normalize=0[afinal]"
        )
        out_label = "[afinal]"

    cmd = ["ffmpeg", "-y", *input_args, "-filter_complex", filter_complex, "-map", out_label]
    if output_path.suffix.lower() == ".mp3":
        cmd.extend(["-c:a", "libmp3lame", "-q:a", "2"])
    else:
        cmd.extend(["-c:a", "pcm_s16le"])
    cmd.append(str(output_path))

    _run_ffmpeg(cmd)
    return output_path


def mux_audio_with_video(
    video_path: Path,
    events: list[tuple[int, Path]],
    output_mp4: Path,
) -> Path:
    """Mux raw `.webm`/`.mp4` video with timestamped WAV narration clips into an `.mp4`."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    if not events:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]
        _run_ffmpeg(cmd)
        return output_mp4

    input_args, filter_complex = _build_audio_mix_filter(events, input_offset=1)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        *input_args,
        "-filter_complex",
        filter_complex,
        "-map",
        "0:v",
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    _run_ffmpeg(cmd)
    return output_mp4


def probe_media_info(media_path: Path) -> MediaProbeInfo:
    """Inspect video/audio codecs, dimensions, and duration via `ffprobe`."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin or not media_path.exists():
        return MediaProbeInfo()
    try:
        res = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(media_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(res.stdout or "{}")
    except Exception:
        return MediaProbeInfo()

    fmt = payload.get("format") or {}
    dur_str = fmt.get("duration")
    duration_ms = max(0, int(float(dur_str) * 1000.0)) if dur_str is not None else 0

    width: int | None = None
    height: int | None = None
    vcodec: str | None = None
    acodec: str | None = None
    has_audio = False
    for stream in payload.get("streams") or []:
        if not isinstance(stream, dict):
            continue
        ctype = stream.get("codec_type")
        if ctype == "video" and vcodec is None:
            vcodec = str(stream.get("codec_name") or "") or None
            if stream.get("width") is not None:
                width = int(stream["width"])
            if stream.get("height") is not None:
                height = int(stream["height"])
        elif ctype == "audio" and not has_audio:
            has_audio = True
            acodec = str(stream.get("codec_name") or "") or None
            if duration_ms == 0 and stream.get("duration") is not None:
                duration_ms = max(0, int(float(stream["duration"]) * 1000.0))

    return MediaProbeInfo(
        duration_ms=duration_ms,
        width=width,
        height=height,
        vcodec=vcodec,
        acodec=acodec,
        has_audio=has_audio,
    )


def probe_video_duration_ms(video_path: Path) -> int | None:
    """Probe media duration in milliseconds using ffprobe when available."""
    if not video_path.exists() or not shutil.which("ffprobe"):
        return None
    info = probe_media_info(video_path)
    return info.duration_ms if (info.vcodec or info.has_audio or info.duration_ms > 0) else None


def extract_audio_for_stt(
    video_path: Path,
    output_wav: Path,
    *,
    sample_rate: int = 16_000,
) -> Path:
    """Extract mono PCM 16kHz WAV audio from `video_path` without modifying video."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    info = probe_media_info(video_path)
    if not info.has_audio:
        raise FFmpegMuxError("Uploaded video does not contain an audio stream to transcribe.")
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ]
    )
    return output_wav


def split_audio_chunks(
    audio_path: Path,
    chunk_dir: Path,
    *,
    max_chunk_bytes: int = 18 * 1024 * 1024,
    chunk_seconds: int = 600,
) -> list[tuple[int, Path]]:
    """Convert `audio_path` to compact MP3 chunk(s) under `max_chunk_bytes`, preserving `(offset_ms, path)`."""
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    single_mp3 = chunk_dir / "chunk_000.mp3"
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(audio_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "64k",
            str(single_mp3),
        ]
    )
    if single_mp3.stat().st_size <= max_chunk_bytes:
        return [(0, single_mp3)]

    single_mp3.unlink(missing_ok=True)
    pattern = chunk_dir / "chunk_%03d.mp3"
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(audio_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "64k",
            "-f",
            "segment",
            "-segment_time",
            str(max(30, chunk_seconds)),
            "-reset_timestamps",
            "1",
            str(pattern),
        ]
    )
    chunks: list[tuple[int, Path]] = []
    offset_ms = 0
    for chunk_file in sorted(chunk_dir.glob("chunk_*.mp3")):
        chunks.append((offset_ms, chunk_file))
        dur = probe_video_duration_ms(chunk_file) or (chunk_seconds * 1000)
        offset_ms += dur
    return chunks


def fit_segment_tempos(
    timed_clips: Sequence[tuple[int, int, Path]],
    *,
    video_duration_ms: int = 0,
    max_atempo: float = 1.25,
    trim_silence: bool = True,
) -> tuple[list[tuple[int, Path]], list[float]]:
    """Trim leading/trailing clip silence and compute gentle `atempo` factors to stay synchronized."""
    events: list[tuple[int, Path]] = []
    tempos: list[float] = []
    total = len(timed_clips)
    for idx, (start_ms, end_ms, wav_path) in enumerate(timed_clips):
        effective_path = wav_path
        if trim_silence and wav_path.exists():
            trim_target = wav_path.parent / "_trimmed" / wav_path.name
            effective_path, _ = trim_wav_silence(wav_path, trim_target)
        events.append((start_ms, effective_path))
        next_start = (
            timed_clips[idx + 1][0]
            if idx + 1 < total
            else max(end_ms, video_duration_ms)
        )
        window_ms = max(end_ms - start_ms, next_start - start_ms)
        if window_ms <= 0 or max_atempo <= 1.0:
            tempos.append(1.0)
            continue
        clip_ms = measure_wav_duration_ms(effective_path)
        if clip_ms > window_ms:
            tempos.append(min(max_atempo, clip_ms / window_ms))
        else:
            tempos.append(1.0)
    return events, tempos


def replace_video_audio_copy(
    video_path: Path,
    events: Sequence[tuple[int, Path]],
    output_path: Path,
    *,
    tempo_factors: Sequence[float] | None = None,
    audio_mode: Literal["replace", "mix_duck"] = "replace",
    background_music_path: Path | None = None,
    background_music_volume: float = 0.14,
) -> Path:
    """Replace or duck-mix `video_path` audio using `-c:v copy` (never re-encoding video frames)."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if not events:
        raise ValueError("replace_video_audio_copy requires at least one audio clip event.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    probe = probe_media_info(video_path)
    input_args, mix_graph = _build_audio_mix_filter(
        events,
        input_offset=1,
        tempo_factors=tempo_factors,
    )

    has_bgm = background_music_path is not None and background_music_path.exists()
    bgm_idx = 1 + len(events)
    bgm_filter = ""
    if has_bgm:
        assert background_music_path is not None
        vol = max(0.02, min(0.6, float(background_music_volume)))
        dur_sec = max(1.0, (probe.duration_ms / 1000.0) if probe.duration_ms > 0 else 60.0)
        fade_in_d = min(0.6, dur_sec * 0.15)
        fade_out_d = min(1.0, max(0.2, dur_sec * 0.15))
        fade_out_st = max(0.0, dur_sec - fade_out_d)
        input_args.extend(["-stream_loop", "-1", "-i", str(background_music_path)])
        bgm_filter = (
            f"[{bgm_idx}:a]atrim=0:{dur_sec:.2f},asetpts=PTS-STARTPTS,volume={vol:.2f},"
            f"afade=t=in:st=0:d={fade_in_d:.2f},afade=t=out:st={fade_out_st:.2f}:d={fade_out_d:.2f}[bgm]"
        )

    if audio_mode == "mix_duck" and probe.has_audio:
        if has_bgm:
            filter_complex = (
                f"{mix_graph};[0:a]volume=0.18[origduck];{bgm_filter};"
                "[origduck][aout]amix=inputs=2:duration=first:normalize=0,apad[avoice];"
                "[avoice][bgm]amix=inputs=2:duration=second:normalize=0[afinal]"
            )
        else:
            filter_complex = (
                f"{mix_graph};[0:a]volume=0.18[origduck];"
                "[origduck][aout]amix=inputs=2:duration=first:normalize=0,apad[afinal]"
            )
    elif has_bgm:
        filter_complex = (
            f"{mix_graph};{bgm_filter};"
            "[aout]apad[apadded];"
            "[bgm][apadded]amix=inputs=2:duration=first:normalize=0[afinal]"
        )
    else:
        filter_complex = f"{mix_graph};[aout]apad[afinal]"

    suffix = output_path.suffix.lower()
    audio_codec = ["-c:a", "libopus", "-b:a", "128k"] if suffix == ".webm" else ["-c:a", "aac", "-b:a", "192k"]
    faststart_args = ["-movflags", "+faststart"] if suffix in {".mp4", ".mov", ".m4v"} else []

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        *input_args,
        "-filter_complex",
        filter_complex,
        "-map",
        "0:v:0",
        "-map",
        "[afinal]",
        "-c:v",
        "copy",
        *audio_codec,
        "-shortest",
        *faststart_args,
        str(output_path),
    ]
    _run_ffmpeg(cmd)
    return output_path


def concat_videos(video_paths: Sequence[Path], output_path: Path) -> Path:
    """Concatenate 1..N chapter video segments cleanly into a single `.mp4` or `.webm` file."""
    existing = [p for p in video_paths if p.exists()]
    if not existing:
        raise ValueError("concat_videos requires at least one existing video segment.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(existing) == 1 and existing[0].suffix.lower() == output_path.suffix.lower():
        if existing[0].resolve() != output_path.resolve():
            shutil.copy2(existing[0], output_path)
        return output_path

    input_args: list[str] = []
    concat_inputs: list[str] = []
    for idx, seg in enumerate(existing):
        input_args.extend(["-i", str(seg)])
        concat_inputs.append(f"[{idx}:v]")

    filter_complex = f"{''.join(concat_inputs)}concat=n={len(existing)}:v=1:a=0[vout]"
    cmd = ["ffmpeg", "-y", *input_args, "-filter_complex", filter_complex, "-map", "[vout]"]
    if output_path.suffix.lower() == ".mp4":
        cmd.extend(["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    else:
        cmd.extend(["-c:v", "libvpx", "-b:v", "2M", "-deadline", "realtime"])
    cmd.append(str(output_path))
    _run_ffmpeg(cmd)
    return output_path
