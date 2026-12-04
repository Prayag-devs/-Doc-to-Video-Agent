"""Artifact storage interface and local disk implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from app.models.run import ArtifactInfo, ArtifactKind


class ArtifactNotFoundError(FileNotFoundError):
    """Raised when a requested artifact does not exist or escapes its run root."""


class ArtifactStorage(ABC):
    """Abstract artifact persistence interface."""

    @abstractmethod
    def run_dir(self, run_id: str) -> Path:
        """Return directory reserved for `run_id` artifacts."""

    @abstractmethod
    def save_bytes(self, run_id: str, rel_path: str, data: bytes) -> Path:
        """Write raw bytes to `rel_path` inside `run_id` artifact root."""

    @abstractmethod
    def resolve_path(self, run_id: str, rel_path: str) -> Path:
        """Safely resolve `rel_path` inside `run_id` artifact root."""

    @abstractmethod
    def list_artifacts(self, run_id: str) -> list[ArtifactInfo]:
        """Enumerate artifacts present on disk for `run_id`."""


class LocalArtifactStorage(ArtifactStorage):
    """Disk-backed artifact storage under `root_dir/<run_id>/`."""

    def __init__(self, root_dir: Path) -> None:
        self._root = root_dir.resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    def run_dir(self, run_id: str) -> Path:
        safe_id = _sanitize_segment(run_id)
        target = (self._root / safe_id).resolve()
        if not target.is_relative_to(self._root):
            raise ArtifactNotFoundError("Invalid run_id path.")
        target.mkdir(parents=True, exist_ok=True)
        return target

    def save_bytes(self, run_id: str, rel_path: str, data: bytes) -> Path:
        dest = self._resolve_unvalidated(run_id, rel_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return dest

    def resolve_path(self, run_id: str, rel_path: str) -> Path:
        candidate = self._resolve_unvalidated(run_id, rel_path)
        if not candidate.exists() or not candidate.is_file():
            raise ArtifactNotFoundError(f"Artifact {rel_path!r} not found for run {run_id!r}.")
        return candidate

    def list_artifacts(self, run_id: str) -> list[ArtifactInfo]:
        base = self.run_dir(run_id)
        items: list[ArtifactInfo] = []
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(base).as_posix()
            kind = _classify_artifact(rel)
            if kind is None:
                continue
            items.append(
                ArtifactInfo(
                    name=path.name,
                    kind=kind,
                    path=rel,
                    url=f"/runs/{run_id}/artifacts/{rel}",
                    size_bytes=path.stat().st_size,
                )
            )
        return items

    def _resolve_unvalidated(self, run_id: str, rel_path: str) -> Path:
        base = self.run_dir(run_id)
        clean_rel = rel_path.lstrip("/\\")
        target = (base / clean_rel).resolve()
        if not target.is_relative_to(base):
            raise ArtifactNotFoundError("Artifact path traversal rejected.")
        return target


def _sanitize_segment(seg: str) -> str:
    cleaned = "".join(c for c in seg if c.isalnum() or c in {"-", "_"})
    if not cleaned:
        raise ArtifactNotFoundError("Empty run identifier.")
    return cleaned


def _classify_artifact(rel: str) -> ArtifactKind | None:
    lower = rel.lower()
    if lower.startswith("_tts_clips/"):
        return None
    if lower.endswith(".webm"):
        return "video_webm"
    if lower.endswith(".mp4"):
        return "video_mp4"
    if lower.endswith(".mp3"):
        return "audio_mp3"
    if lower.endswith(".wav"):
        return "audio_wav"
    if lower.endswith("timestamps.json") or lower.endswith(".srt"):
        return "timestamps"
    if lower.endswith(".png") or lower.endswith(".jpg") or lower.endswith(".jpeg"):
        return "screenshot"
    if lower.endswith("storyboard.json"):
        return "storyboard"
    if lower.endswith("_report.json"):
        return "report"
    if lower.endswith("trace.json"):
        return "trace"
    return None
