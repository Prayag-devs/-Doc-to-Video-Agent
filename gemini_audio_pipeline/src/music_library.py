"""Local background audio directory scanner, license inspector, and FFmpeg/WAV helpers."""

from __future__ import annotations

import json
import math
import re
import shutil
import struct
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

DEFAULT_LOCAL_MUSIC_DIR = Path(r"C:\Users\praya\Downloads\NCM")
SUPPORTED_AUDIO_EXTENSIONS = frozenset({".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"})

LicenseStatus = Literal["verified_commercial", "non_commercial", "unverified"]


@dataclass(frozen=True)
class BackgroundMusicTrack:
    """Background music track entry discovered locally or from catalog with explicit license state."""

    id: str
    name: str
    genre: str
    mood: str
    duration_sec: int
    bpm: int
    license_name: str
    commercial_use_allowed: bool
    attribution_required: bool
    attribution_text: str
    description: str
    file_path: Path | None = None
    source_kind: Literal["local_dir", "generative_cc0"] = "generative_cc0"
    license_status: LicenseStatus = "verified_commercial"
    license_notes: str = ""
    artist: str | None = None
    tags: dict[str, str] | None = None


_TRACK_CHORDS: dict[str, tuple[tuple[float, ...], float, float]] = {
    "warm-horizon": ((220.0, 277.18, 329.63, 246.94), 0.16, 0.20),
    "clean-momentum": ((261.63, 329.63, 392.00, 293.66), 0.17, 0.35),
    "minimal-clarity": ((196.00, 246.94, 293.66, 220.00), 0.15, 0.14),
    "quiet-telemetry": ((246.94, 293.66, 369.99, 329.63), 0.16, 0.30),
    "studio-warmth": ((174.61, 220.00, 261.63, 196.00), 0.17, 0.18),
}

COPYRIGHT_SAFE_MUSIC_CATALOG: tuple[BackgroundMusicTrack, ...] = (
    BackgroundMusicTrack(
        id="warm-horizon",
        name="Warm Horizon",
        genre="Ambient Electronic",
        mood="Calm & Focused",
        duration_sec=24,
        bpm=84,
        license_name="CC0 1.0 Universal (Public Domain Generative)",
        commercial_use_allowed=True,
        attribution_required=False,
        attribution_text="No attribution required — original royalty-free generative audio (CC0 1.0).",
        description="Soft atmospheric synth pad designed for software walkthroughs and product tutorials.",
        license_status="verified_commercial",
        license_notes="Built-in CC0 1.0 generative audio.",
    ),
    BackgroundMusicTrack(
        id="clean-momentum",
        name="Clean Momentum",
        genre="Modern Corporate",
        mood="Upbeat & Professional",
        duration_sec=24,
        bpm=108,
        license_name="CC0 1.0 Universal (Public Domain Generative)",
        commercial_use_allowed=True,
        attribution_required=False,
        attribution_text="No attribution required — original royalty-free generative audio (CC0 1.0).",
        description="Gentle rhythmic major chord progression ideal for feature announcements and executive demos.",
        license_status="verified_commercial",
        license_notes="Built-in CC0 1.0 generative audio.",
    ),
    BackgroundMusicTrack(
        id="minimal-clarity",
        name="Minimal Clarity",
        genre="Minimal Lo-Fi Pad",
        mood="Gentle & Explanatory",
        duration_sec=24,
        bpm=76,
        license_name="CC0 1.0 Universal (Public Domain Generative)",
        commercial_use_allowed=True,
        attribution_required=False,
        attribution_text="No attribution required — original royalty-free generative audio (CC0 1.0).",
        description="Low-distraction harmonic bed engineered to sit cleanly under technical narration.",
        license_status="verified_commercial",
        license_notes="Built-in CC0 1.0 generative audio.",
    ),
    BackgroundMusicTrack(
        id="quiet-telemetry",
        name="Quiet Telemetry",
        genre="Tech Ambient",
        mood="Modern & Confident",
        duration_sec=24,
        bpm=114,
        license_name="CC0 1.0 Universal (Public Domain Generative)",
        commercial_use_allowed=True,
        attribution_required=False,
        attribution_text="No attribution required — original royalty-free generative audio (CC0 1.0).",
        description="Subtle pulsed synth chords tailored for engineering workflows and dashboard tours.",
        license_status="verified_commercial",
        license_notes="Built-in CC0 1.0 generative audio.",
    ),
    BackgroundMusicTrack(
        id="studio-warmth",
        name="Acoustic Warmth",
        genre="Warm Chord Pad",
        mood="Welcoming & Clear",
        duration_sec=24,
        bpm=90,
        license_name="CC0 1.0 Universal (Public Domain Generative)",
        commercial_use_allowed=True,
        attribution_required=False,
        attribution_text="No attribution required — original royalty-free generative audio (CC0 1.0).",
        description="Warm tonal progression suitable for onboarding guides and customer training.",
        license_status="verified_commercial",
        license_notes="Built-in CC0 1.0 generative audio.",
    ),
)


def _ffprobe_audio_file(path: Path) -> tuple[int, dict[str, str]]:
    """Return `(duration_sec, lowercase_tags)` for a local audio file via ffprobe."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin or not path.exists():
        return 0, {}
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
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(res.stdout or "{}")
    except Exception:
        return 0, {}

    fmt = payload.get("format") or {}
    dur_val = fmt.get("duration")
    dur_sec = max(0, round(float(dur_val))) if dur_val is not None else 0
    tags_raw = fmt.get("tags") or {}
    tags: dict[str, str] = {}
    if isinstance(tags_raw, dict):
        for k, v in tags_raw.items():
            if v is not None:
                tags[str(k).strip().lower()] = str(v).strip()
    return dur_sec, tags


def _load_sidecar_licenses(music_dir: Path) -> dict[str, dict[str, object]]:
    """Load optional `licenses.json` or `*.license.json` manifests inside the music folder."""
    manifest: dict[str, dict[str, object]] = {}
    manifest_file = music_dir / "licenses.json"
    if manifest_file.is_file():
        try:
            raw = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key, val in raw.items():
                    if isinstance(val, dict):
                        manifest[str(key).lower()] = val
        except Exception:
            pass
    for lic_file in music_dir.glob("*.license.json"):
        try:
            raw = json.loads(lic_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                stem_key = lic_file.name.removesuffix(".license.json").lower()
                manifest[stem_key] = raw
        except Exception:
            pass
    return manifest


def _infer_mood_and_genre(stem: str, tags: dict[str, str]) -> tuple[str, str, int]:
    low = f"{stem} {tags.get('genre', '')} {tags.get('comment', '')}".lower()
    if "soft" in low or "calm" in low or "ambient" in low:
        genre = tags.get("genre") or "Soft Presentation Ambient"
        mood = "Calm & Non-Intrusive"
        bpm = 84
    elif "corporate" in low or "upbeat" in low:
        genre = tags.get("genre") or "Corporate Presentation"
        mood = "Upbeat & Professional"
        bpm = 108
    elif "background" in low:
        genre = tags.get("genre") or "Presentation Background"
        mood = "Steady & Balanced"
        bpm = 96
    else:
        genre = tags.get("genre") or "Presentation Instrumental"
        mood = "Clean & Professional"
        bpm = 96
    return genre, mood, bpm


def _evaluate_license(
    path: Path,
    tags: dict[str, str],
    sidecar: dict[str, object] | None,
) -> tuple[LicenseStatus, bool, bool, str, str, str]:
    """Never assume local files are copyright-free without embedded tags or sidecar license manifest."""
    if sidecar:
        lic_name = str(sidecar.get("license_name") or sidecar.get("license") or "Declared Local License")
        comm = bool(sidecar.get("commercial_use_allowed", False))
        attr_req = bool(sidecar.get("attribution_required", False))
        attr_txt = str(sidecar.get("attribution_text") or "")
        low_lic = lic_name.lower()
        if any(k in low_lic for k in ("non-commercial", "noncommercial", "nc", "personal only")):
            return (
                "non_commercial",
                False,
                True,
                lic_name,
                attr_txt or f"Restricted: {lic_name} (commercial use disabled).",
                "Sidecar manifest restricts commercial use.",
            )
        if comm:
            return (
                "verified_commercial",
                True,
                attr_req,
                lic_name,
                attr_txt or ("Attribution required per license manifest." if attr_req else "No attribution required."),
                "Verified via local license manifest.",
            )

    lic_blob = " ".join(
        tags.get(k, "") for k in ("license", "copyright", "comment", "description", "terms")
    ).strip()
    low_blob = f"{path.stem} {lic_blob}".lower()

    if any(k in low_blob for k in ("non-commercial", "noncommercial", "cc-by-nc", "personal-use")):
        return (
            "non_commercial",
            False,
            True,
            lic_blob or "Non-Commercial License",
            "Restricted: License forbids commercial use without separate permission.",
            "Track contains non-commercial marker.",
        )

    if any(
        k in lic_blob.lower()
        for k in ("cc0", "public domain", "pixabay", "royalty-free", "commercial allowed", "cc-by 4.0")
    ):
        attr_req = "cc-by" in lic_blob.lower() and "cc0" not in lic_blob.lower()
        return (
            "verified_commercial",
            True,
            attr_req,
            lic_blob,
            "Attribution required (CC-BY)." if attr_req else "Commercial use permitted per embedded metadata.",
            "Verified via embedded audio metadata.",
        )

    return (
        "unverified",
        False,
        True,
        "Unverified Local File License (Missing Metadata)",
        f"License not embedded in {path.name}. Verify commercial/distribution rights before commercial use.",
        "No license/copyright tags embedded in MP3; commercial use blocked unless license manifest verifies rights.",
    )


def _safe_track_id(path: Path) -> str:
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", path.stem).strip("._").lower()
    return f"local-{clean}" if clean else "local-track"


def scan_local_audio_directory(music_dir: Path | None = None) -> list[BackgroundMusicTrack]:
    """Scan a local directory (default C:\\Users\\praya\\Downloads\\NCM) for audio files and probe metadata."""
    target_dir = Path(music_dir) if music_dir is not None else DEFAULT_LOCAL_MUSIC_DIR
    if not target_dir.exists() or not target_dir.is_dir():
        return []

    sidecars = _load_sidecar_licenses(target_dir)
    tracks: list[BackgroundMusicTrack] = []
    for path in sorted(target_dir.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            continue
        dur_sec, tags = _ffprobe_audio_file(path)
        sidecar = sidecars.get(path.name.lower()) or sidecars.get(path.stem.lower())
        lic_status, comm_ok, attr_req, lic_name, attr_txt, lic_notes = _evaluate_license(path, tags, sidecar)

        raw_title = tags.get("title") or re.sub(r"[-_]+", " ", path.stem).strip()
        clean_title = raw_title.title() if raw_title.islower() else raw_title
        artist = tags.get("artist") or (path.stem.split("-")[0].replace("_", " ").title() if "-" in path.stem else None)
        genre, mood, bpm = _infer_mood_and_genre(path.stem, tags)
        desc = f"Local track ({path.name}) from {target_dir}. {lic_notes}".strip()

        tracks.append(
            BackgroundMusicTrack(
                id=_safe_track_id(path),
                name=clean_title,
                genre=genre,
                mood=mood,
                duration_sec=dur_sec,
                bpm=bpm,
                license_name=lic_name,
                commercial_use_allowed=comm_ok,
                attribution_required=attr_req,
                attribution_text=attr_txt,
                description=desc,
                file_path=path.resolve(),
                source_kind="local_dir",
                license_status=lic_status,
                license_notes=lic_notes,
                artist=artist,
                tags=tags or None,
            )
        )
    return tracks


def get_music_track(
    track_id: str,
    *,
    music_dir: Path | None = None,
) -> BackgroundMusicTrack | None:
    """Look up a track in the local directory first, then fall back to built-in catalog."""
    clean = track_id.strip()
    for local_item in scan_local_audio_directory(music_dir):
        if local_item.id == clean or (local_item.file_path and local_item.file_path.name == clean):
            return local_item
    for item in COPYRIGHT_SAFE_MUSIC_CATALOG:
        if item.id == clean:
            return item
    return None


def render_music_track_wav(
    track_id: str,
    output_path: Path,
    *,
    duration_sec: float | None = None,
    sample_rate: int = 22050,
    music_dir: Path | None = None,
) -> Path:
    """Return existing local audio file or synthesize a built-in CC0 ambient WAV track."""
    track = get_music_track(track_id, music_dir=music_dir)
    if track is None:
        raise ValueError(f"Unknown music track: {track_id!r}")
    if track.file_path is not None and track.file_path.exists():
        return track.file_path

    roots, gain, pulse_depth = _TRACK_CHORDS[track.id]
    dur_s = max(2.0, float(duration_sec if duration_sec is not None else track.duration_sec))
    total_samples = int(dur_s * sample_rate)
    bar_samples = max(1, total_samples // len(roots))
    fade_samples = min(total_samples // 6, int(0.35 * sample_rate))
    beat_hz = track.bpm / 60.0

    pcm: list[int] = []
    two_pi = 2.0 * math.pi
    for idx in range(total_samples):
        t = idx / sample_rate
        chord_idx = min(len(roots) - 1, idx // bar_samples)
        chord_pos = (idx % bar_samples) / bar_samples
        root = roots[chord_idx]

        bar_env = math.sin(math.pi * chord_pos) ** 0.35
        pulse = (1.0 - pulse_depth) + pulse_depth * (0.5 + 0.5 * math.sin(two_pi * beat_hz * t))
        sig = (
            0.55 * math.sin(two_pi * root * t)
            + 0.28 * math.sin(two_pi * (root * 1.498) * t)
            + 0.17 * math.sin(two_pi * (root * 2.0) * t)
        )

        fade = 1.0
        if idx < fade_samples:
            fade = idx / max(1, fade_samples)
        elif idx > total_samples - fade_samples:
            fade = max(0.0, (total_samples - idx) / max(1, fade_samples))

        val = int(max(-32767, min(32767, sig * bar_env * pulse * fade * gain * 32767.0)))
        pcm.append(val)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))
    return output_path
