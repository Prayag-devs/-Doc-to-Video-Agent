"""Original vs Edited comparison layer and anomaly detection engine for Edit Video Mode."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Literal

from gemini_audio_pipeline import AudioAnalysisReport

from app.models.video_edit import (
    ComparisonAnomaly,
    MediaMetadata,
    TranscriptSegment,
    VideoEditComparisonReport,
    VideoEditOptions,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_TERMINAL_RE = re.compile(r"[.!?…][\"')\]]*$")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta | tb))


def _overlap_ms(a_st: int, a_en: int, b_st: int, b_en: int) -> int:
    return max(0, min(a_en, b_en) - max(a_st, b_st))


def build_comparison_and_anomalies(
    *,
    original_segments: Sequence[TranscriptSegment],
    edited_segments: Sequence[TranscriptSegment],
    original_media: MediaMetadata,
    options: VideoEditOptions,
    edited_media: MediaMetadata | None = None,
    original_audio_report: AudioAnalysisReport | None = None,
    edited_audio_report: AudioAnalysisReport | None = None,
    audio_track_name: str | None = None,
    existing_report: VideoEditComparisonReport | None = None,
) -> VideoEditComparisonReport:
    """Compare original vs AI-edited audio/video/transcripts and detect sync or content anomalies."""
    orig_ordered = sorted(original_segments, key=lambda s: (s.start_ms, s.index))
    edit_ordered = sorted(edited_segments, key=lambda s: (s.start_ms, s.index))
    prev_statuses = (
        {a.id: a.status for a in existing_report.anomalies}
        if existing_report is not None
        else {}
    )
    anomalies: list[ComparisonAnomaly] = []

    orig_dur = original_media.duration_ms
    edit_dur = edited_media.duration_ms if (edited_media and edited_media.duration_ms > 0) else orig_dur

    # 1. Video/Audio duration & stream preservation
    if edited_media is not None and orig_dur > 0 and edit_dur > 0:
        dur_diff = abs(edit_dur - orig_dur)
        if dur_diff > 600:
            anomalies.append(
                ComparisonAnomaly(
                    id="anom-dur-mismatch",
                    kind="duration_mismatch",
                    severity="critical",
                    title="Unexpected video duration difference",
                    description=(
                        f"Edited media duration ({edit_dur / 1000:.2f}s) differs from original "
                        f"({orig_dur / 1000:.2f}s) by {dur_diff}ms."
                    ),
                    timestamp_ms=0,
                    end_ms=edit_dur,
                    original_content=f"{orig_dur / 1000:.2f}s",
                    edited_content=f"{edit_dur / 1000:.2f}s",
                    suggested_correction="Re-render audio with Auto-fit timestamps enabled cleanly.",
                )
            )
        else:
            anomalies.append(
                ComparisonAnomaly(
                    id="val-duration-ok",
                    kind="validated_section",
                    severity="validated",
                    title="Video duration & stream preserved",
                    description=f"Original ({orig_dur / 1000:.1f}s) matches edited output ({edit_dur / 1000:.1f}s).",
                    timestamp_ms=0,
                    end_ms=edit_dur,
                    status="approved",
                )
            )
        if edit_ordered and not edited_media.has_audio:
            anomalies.append(
                ComparisonAnomaly(
                    id="anom-missing-audio-stream",
                    kind="audio_video_desync",
                    severity="critical",
                    title="Edited video missing audio stream",
                    description="Transcript narration exists, but the rendered video has no audio track.",
                    timestamp_ms=0,
                    end_ms=edit_dur,
                    original_content=f"has_audio={original_media.has_audio}",
                    edited_content="has_audio=False",
                    suggested_correction="Re-run Replace Audio & Export Video.",
                )
            )

    if edited_audio_report is not None and edit_ordered and not edited_audio_report.speech_windows:
        anomalies.append(
            ComparisonAnomaly(
                id="anom-silent-render",
                kind="audio_video_desync",
                severity="critical",
                title="Rendered audio track appears silent",
                description="Rendered audio stream contains no detectable speech activity.",
                timestamp_ms=edit_ordered[0].start_ms,
                end_ms=edit_ordered[-1].end_ms,
                edited_content="0 speech windows",
                suggested_correction="Check TTS voice/API configuration and re-render.",
            )
        )

    # 2. Missing original sentences + Sentence order changes
    mapped_orig_positions: list[tuple[int, int, TranscriptSegment]] = []
    missing_count = 0
    for o_idx, o_seg in enumerate(orig_ordered):
        o_txt = (o_seg.raw_text or o_seg.edited_text).strip()
        if not o_txt:
            continue
        matched_idx = -1
        for e_idx, e_seg in enumerate(edit_ordered):
            if o_seg.id in (e_seg.source_segment_ids or []) or e_seg.id == o_seg.id:
                matched_idx = e_idx
                break
            if not e_seg.is_ai_generated and _jaccard(o_txt, e_seg.edited_text or e_seg.raw_text) >= 0.35:
                matched_idx = e_idx
                break
        if matched_idx < 0:
            missing_count += 1
            anomalies.append(
                ComparisonAnomaly(
                    id=f"anom-missing-{o_seg.id}",
                    kind="missing_sentence",
                    severity="critical",
                    title=f"Missing original sentence (Original #{o_seg.index})",
                    description=(
                        f"Original speech from {o_seg.start_ms / 1000:.1f}s-{o_seg.end_ms / 1000:.1f}s "
                        "is missing from the AI-edited transcript."
                    ),
                    timestamp_ms=o_seg.start_ms,
                    end_ms=o_seg.end_ms,
                    original_content=o_txt,
                    edited_content="(missing in edited transcript)",
                    suggested_correction="Restore this sentence back into the AI-edited transcript.",
                    related_segment_ids=[o_seg.id],
                    auto_fixable=True,
                )
            )
        else:
            mapped_orig_positions.append((matched_idx, o_idx, o_seg))
            e_seg = edit_ordered[matched_idx]
            drift = abs(e_seg.start_ms - o_seg.start_ms)
            if not options.tighten_pauses and drift > 2000 and len(e_seg.source_segment_ids or []) <= 1:
                anomalies.append(
                    ComparisonAnomaly(
                        id=f"anom-drift-{e_seg.id}",
                        kind="audio_video_desync",
                        severity="warning",
                        title=f"Timestamp drift on Segment {e_seg.index} ({drift}ms)",
                        description=(
                            f"Edited start {e_seg.start_ms / 1000:.1f}s drifted {drift / 1000:.1f}s "
                            f"from original {o_seg.start_ms / 1000:.1f}s."
                        ),
                        timestamp_ms=e_seg.start_ms,
                        end_ms=e_seg.end_ms,
                        original_content=f"{o_seg.start_ms / 1000:.1f}s-{o_seg.end_ms / 1000:.1f}s: {o_txt}",
                        edited_content=f"{e_seg.start_ms / 1000:.1f}s-{e_seg.end_ms / 1000:.1f}s: {e_seg.edited_text}",
                        suggested_correction=f"Align Segment {e_seg.index} start back toward {o_seg.start_ms}ms.",
                        related_segment_ids=[e_seg.id],
                        auto_fixable=True,
                    )
                )

    mapped_orig_positions.sort(key=lambda item: item[0])
    order_ok = True
    for i in range(len(mapped_orig_positions) - 1):
        _, prev_o_idx, prev_o = mapped_orig_positions[i]
        curr_e_idx, curr_o_idx, curr_o = mapped_orig_positions[i + 1]
        if curr_o_idx < prev_o_idx:
            order_ok = False
            curr_e = edit_ordered[curr_e_idx]
            anomalies.append(
                ComparisonAnomaly(
                    id=f"anom-order-{curr_e.id}",
                    kind="sentence_order_change",
                    severity="warning",
                    title=f"Sentence order changed near Segment {curr_e.index}",
                    description=(
                        f"Original #{curr_o.index} appears after Original #{prev_o.index} "
                        "in the edited transcript."
                    ),
                    timestamp_ms=curr_e.start_ms,
                    end_ms=curr_e.end_ms,
                    original_content=f"Original #{prev_o.index} -> #{curr_o.index}",
                    edited_content=f"Segment {curr_e.index}: {curr_e.edited_text}",
                    suggested_correction="Review timestamp ordering to match video events.",
                    related_segment_ids=[curr_e.id],
                )
            )
    if missing_count == 0 and order_ok and edit_ordered:
        anomalies.append(
            ComparisonAnomaly(
                id="val-transcript-coverage",
                kind="validated_section",
                severity="validated",
                title="Transcript coverage & sentence order validated",
                description=f"All {len(orig_ordered)} original segment(s) preserved in chronological order.",
                timestamp_ms=0,
                end_ms=edit_dur,
                status="approved",
            )
        )

    # 3. Overlaps, duplicates, abrupt transitions, unintended silences, and bad AI insertions
    seen_texts: dict[str, TranscriptSegment] = {}
    overlap_found = False
    for idx, seg in enumerate(edit_ordered):
        txt = seg.edited_text.strip()
        norm_key = " ".join(_TOKEN_RE.findall(txt.lower()))
        if norm_key and norm_key in seen_texts and len(norm_key) >= 12:
            prior = seen_texts[norm_key]
            anomalies.append(
                ComparisonAnomaly(
                    id=f"anom-dup-{seg.id}",
                    kind="duplicated_sentence",
                    severity="critical",
                    title=f"Duplicated sentence in Segment {seg.index}",
                    description=f"Segment {seg.index} repeats Segment {prior.index}.",
                    timestamp_ms=seg.start_ms,
                    end_ms=seg.end_ms,
                    original_content=prior.edited_text,
                    edited_content=txt,
                    suggested_correction=f"Remove duplicate Segment {seg.index}.",
                    related_segment_ids=[prior.id, seg.id],
                    auto_fixable=True,
                )
            )
        elif norm_key:
            seen_texts[norm_key] = seg

        if (seg.end_ms - seg.start_ms) < 350 and idx < len(edit_ordered) - 1:
            anomalies.append(
                ComparisonAnomaly(
                    id=f"anom-short-{seg.id}",
                    kind="abrupt_transition",
                    severity="warning",
                    title=f"Abrupt short transition in Segment {seg.index}",
                    description=f"Duration is only {seg.end_ms - seg.start_ms}ms.",
                    timestamp_ms=seg.start_ms,
                    end_ms=seg.end_ms,
                    edited_content=txt,
                    suggested_correction="Merge with neighboring segment or extend timing.",
                    related_segment_ids=[seg.id],
                )
            )

        if idx < len(edit_ordered) - 1:
            nxt = edit_ordered[idx + 1]
            if nxt.start_ms < seg.end_ms:
                overlap_found = True
                anomalies.append(
                    ComparisonAnomaly(
                        id=f"anom-overlap-{seg.id}-{nxt.id}",
                        kind="audio_overlap",
                        severity="critical",
                        title=f"Audio overlap between Segment {seg.index} & {nxt.index}",
                        description=(
                            f"Segment {seg.index} ends at {seg.end_ms / 1000:.2f}s after "
                            f"Segment {nxt.index} starts at {nxt.start_ms / 1000:.2f}s."
                        ),
                        timestamp_ms=nxt.start_ms,
                        end_ms=seg.end_ms,
                        original_content=f"{seg.start_ms / 1000:.2f}s-{seg.end_ms / 1000:.2f}s",
                        edited_content=f"Overlaps Segment {nxt.index} ({nxt.start_ms / 1000:.2f}s)",
                        suggested_correction=f"Shift Segment {nxt.index} start or trim Segment {seg.index} end cleanly.",
                        related_segment_ids=[seg.id, nxt.id],
                        auto_fixable=True,
                    )
                )
            else:
                gap = nxt.start_ms - seg.end_ms
                if gap > 1050 and txt and not _TERMINAL_RE.search(txt):
                    anomalies.append(
                        ComparisonAnomaly(
                            id=f"anom-abrupt-split-{seg.id}",
                            kind="abrupt_transition",
                            severity="warning",
                            title=f"Abrupt pause inside incomplete sentence (Segment {seg.index})",
                            description=f"Segment {seg.index} ends without punctuation before a {gap / 1000:.1f}s pause.",
                            timestamp_ms=seg.end_ms,
                            end_ms=nxt.start_ms,
                            edited_content=f"{txt} ... {nxt.edited_text}",
                            suggested_correction="Add closing punctuation or merge segments.",
                            related_segment_ids=[seg.id, nxt.id],
                            auto_fixable=True,
                        )
                    )
                elif gap >= 2600:
                    had_orig_speech = bool(
                        original_audio_report
                        and any(
                            _overlap_ms(seg.end_ms, nxt.start_ms, sw.start_ms, sw.end_ms) >= 500
                            for sw in original_audio_report.speech_windows
                        )
                    )
                    if had_orig_speech:
                        anomalies.append(
                            ComparisonAnomaly(
                                id=f"anom-silence-{seg.id}-{nxt.id}",
                                kind="unintended_silence",
                                severity="warning",
                                title=f"Unintended silence ({gap / 1000:.1f}s) over original speech",
                                description=(
                                    f"Edited timeline is silent between {seg.end_ms / 1000:.1f}s and "
                                    f"{nxt.start_ms / 1000:.1f}s where original audio had speech."
                                ),
                                timestamp_ms=seg.end_ms,
                                end_ms=nxt.start_ms,
                                original_content="Original speech present",
                                edited_content="(no narration in edited timeline)",
                                suggested_correction="Review original transcript or fill gap cleanly.",
                                related_segment_ids=[seg.id, nxt.id],
                            )
                        )

        if seg.is_ai_generated:
            words_cnt = len(txt.split())
            win_sec = max(0.5, (seg.end_ms - seg.start_ms) / 1000.0)
            orig_overlap = sum(
                _overlap_ms(seg.start_ms, seg.end_ms, o.start_ms, o.end_ms) for o in orig_ordered
            )
            if orig_overlap >= 250:
                anomalies.append(
                    ComparisonAnomaly(
                        id=f"anom-ai-overlap-{seg.id}",
                        kind="incorrect_ai_narration",
                        severity="critical",
                        title=f"AI narration overlaps original speech (Segment {seg.index})",
                        description=(
                            f"Inserted AI segment {seg.index} overlaps original speech by {orig_overlap}ms."
                        ),
                        timestamp_ms=seg.start_ms,
                        end_ms=seg.end_ms,
                        edited_content=txt,
                        suggested_correction="Adjust timestamps to fit strictly within the silent gap or remove insertion.",
                        related_segment_ids=[seg.id],
                        auto_fixable=True,
                    )
                )
            elif (words_cnt / win_sec) > 3.6:
                anomalies.append(
                    ComparisonAnomaly(
                        id=f"anom-ai-dense-{seg.id}",
                        kind="incorrect_ai_narration",
                        severity="warning",
                        title=f"AI narration too dense for gap window (Segment {seg.index})",
                        description=(
                            f"{words_cnt} words inside {win_sec:.1f}s ({words_cnt / win_sec:.1f} w/s) may sound rushed."
                        ),
                        timestamp_ms=seg.start_ms,
                        end_ms=seg.end_ms,
                        edited_content=txt,
                        suggested_correction="Shorten AI narration text to <= 2.5 words/sec for natural pacing.",
                        related_segment_ids=[seg.id],
                    )
                )
            elif idx > 0 and _jaccard(txt, edit_ordered[idx - 1].edited_text) >= 0.60:
                anomalies.append(
                    ComparisonAnomaly(
                        id=f"anom-ai-rep-{seg.id}",
                        kind="incorrect_ai_narration",
                        severity="warning",
                        title=f"AI narration repeats adjacent segment (Segment {seg.index})",
                        description="Inserted AI sentence closely mirrors the preceding sentence.",
                        timestamp_ms=seg.start_ms,
                        end_ms=seg.end_ms,
                        original_content=edit_ordered[idx - 1].edited_text,
                        edited_content=txt,
                        suggested_correction="Regenerate or rephrase with distinct contextual commentary.",
                        related_segment_ids=[edit_ordered[idx - 1].id, seg.id],
                    )
                )

    if not overlap_found and edit_ordered:
        anomalies.append(
            ComparisonAnomaly(
                id="val-no-overlaps",
                kind="validated_section",
                severity="validated",
                title="Zero audio timeline overlaps detected",
                description="All narration segments occupy non-overlapping timeline windows.",
                timestamp_ms=0,
                end_ms=edit_dur,
                status="approved",
            )
        )

    final_anomalies: list[ComparisonAnomaly] = []
    for item in anomalies:
        st = prev_statuses.get(item.id, item.status)
        final_anomalies.append(item.model_copy(update={"status": st}))

    final_anomalies.sort(
        key=lambda a: (0 if a.severity == "critical" else 1 if a.severity == "warning" else 2, a.timestamp_ms)
    )

    crit_cnt = sum(1 for a in final_anomalies if a.severity == "critical" and a.status == "open")
    warn_cnt = sum(1 for a in final_anomalies if a.severity == "warning" and a.status == "open")
    val_cnt = sum(1 for a in final_anomalies if a.severity == "validated")
    overall: Literal["validated", "warnings", "critical"] = (
        "critical" if crit_cnt > 0 else ("warnings" if warn_cnt > 0 else "validated")
    )

    summary = (
        f"Compared {len(orig_ordered)} original vs {len(edit_ordered)} edited segment(s): "
        f"{crit_cnt} critical, {warn_cnt} warning(s), {val_cnt} validated check(s)."
    )

    return VideoEditComparisonReport(
        overall_status=overall,
        summary=summary,
        original_duration_ms=orig_dur,
        edited_duration_ms=edit_dur,
        original_segment_count=len(orig_ordered),
        edited_segment_count=len(edit_ordered),
        original_word_count=sum(len((s.raw_text or "").split()) for s in orig_ordered),
        edited_word_count=sum(len((s.edited_text or "").split()) for s in edit_ordered),
        ai_added_segments=sum(1 for s in edit_ordered if s.is_ai_generated),
        audio_track_name=audio_track_name,
        critical_count=crit_cnt,
        warning_count=warn_cnt,
        validated_count=val_cnt,
        anomalies=final_anomalies,
        checked_at=datetime.now(UTC),
    )


def apply_anomaly_correction(
    anomaly: ComparisonAnomaly,
    edited_segments: Sequence[TranscriptSegment],
    original_segments: Sequence[TranscriptSegment],
) -> list[TranscriptSegment]:
    """Deterministically apply user-approved correction for an anomaly without touching original segments."""
    segs = [s.model_copy() for s in sorted(edited_segments, key=lambda s: (s.start_ms, s.index))]
    if anomaly.kind == "missing_sentence" and anomaly.related_segment_ids:
        orig_map = {s.id: s for s in original_segments}
        for oid in anomaly.related_segment_ids:
            o = orig_map.get(oid)
            if o is not None and not any(s.id == o.id for s in segs):
                segs.append(
                    o.model_copy(
                        update={
                            "edited_text": o.raw_text or o.edited_text,
                            "origin": "original_asr",
                            "source_segment_ids": [o.id],
                        }
                    )
                )
    elif anomaly.kind == "audio_overlap":
        for i in range(len(segs) - 1):
            if segs[i + 1].start_ms < segs[i].end_ms:
                mid = max(segs[i].start_ms + 250, min(segs[i].end_ms, segs[i + 1].start_ms))
                segs[i] = segs[i].model_copy(update={"end_ms": mid})
                segs[i + 1] = segs[i + 1].model_copy(
                    update={"start_ms": mid, "end_ms": max(mid + 250, segs[i + 1].end_ms)}
                )
    elif anomaly.kind == "duplicated_sentence" and len(anomaly.related_segment_ids) >= 2:
        drop_id = anomaly.related_segment_ids[-1]
        segs = [s for s in segs if s.id != drop_id]
    elif anomaly.kind == "incorrect_ai_narration" and anomaly.related_segment_ids:
        bad_id = anomaly.related_segment_ids[0]
        # Trim inside available gap between original neighbors or remove if no gap space
        orig_ord = sorted(original_segments, key=lambda s: (s.start_ms, s.index))
        updated: list[TranscriptSegment] = []
        for s in segs:
            if s.id != bad_id:
                updated.append(s)
                continue
            st, en = s.start_ms, s.end_ms
            for o in orig_ord:
                if _overlap_ms(st, en, o.start_ms, o.end_ms) > 0:
                    if o.start_ms - st >= 600:
                        en = o.start_ms
                    elif en - o.end_ms >= 600:
                        st = o.end_ms
                    else:
                        st, en = 0, 0
                        break
            if en - st >= 600:
                updated.append(s.model_copy(update={"start_ms": st, "end_ms": en}))
        segs = updated
    elif anomaly.kind == "abrupt_transition" and anomaly.related_segment_ids:
        tid = anomaly.related_segment_ids[0]
        for i, s in enumerate(segs):
            if s.id == tid:
                txt = s.edited_text.strip()
                if txt and not _TERMINAL_RE.search(txt):
                    segs[i] = s.model_copy(update={"edited_text": txt + "."})
    elif anomaly.kind == "audio_video_desync" and anomaly.related_segment_ids:
        tid = anomaly.related_segment_ids[0]
        orig_map = {s.id: s for s in original_segments}
        for i, s in enumerate(segs):
            if s.id == tid and s.id in orig_map:
                o = orig_map[s.id]
                segs[i] = s.model_copy(update={"start_ms": o.start_ms, "end_ms": o.end_ms})

    segs.sort(key=lambda s: (s.start_ms, s.index))
    return [s.model_copy(update={"index": idx}) for idx, s in enumerate(segs, start=1)]
