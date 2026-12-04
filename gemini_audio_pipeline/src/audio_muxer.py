"""FFmpeg audio timeline exporter and audio-video MP4 muxer."""

from __future__ import annotations

import subprocess
from pathlib import Path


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
    events: list[tuple[int, Path]],
    *,
    input_offset: int,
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
        filter_parts.append(f"[{stream_idx}:a]adelay={delay}:all=1[{label}]")
        labels.append(f"[{label}]")

    if len(events) == 1:
        filter_parts[0] = filter_parts[0].replace("[a0]", "[aout]")
        return input_args, ";".join(filter_parts)

    mix_inputs = "".join(labels)
    filter_parts.append(f"{mix_inputs}amix=inputs={len(events)}:duration=longest:normalize=0[aout]")
    return input_args, ";".join(filter_parts)


def export_timeline_audio(events: list[tuple[int, Path]], output_path: Path) -> Path:
    """Render timestamped `(start_ms, wav_path)` events into a single `.wav` or `.mp3` track."""
    if not events:
        raise ValueError("export_timeline_audio requires at least one (start_ms, wav_path) event.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    input_args, filter_complex = _build_audio_mix_filter(events, input_offset=0)

    cmd = ["ffmpeg", "-y", *input_args, "-filter_complex", filter_complex, "-map", "[aout]"]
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
