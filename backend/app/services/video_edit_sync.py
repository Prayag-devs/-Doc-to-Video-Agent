"""Pure & AI-assisted transcript synchronization, sentence continuity, gap detection, and edit proposals."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from gemini_audio_pipeline import (
    COPYRIGHT_SAFE_MUSIC_CATALOG,
    AudioAnalysisReport,
    BackgroundMusicTrack,
    align_segment_bounds_to_speech,
)
from pydantic import BaseModel, Field

from app.models.video_edit import (
    AiAudioSelectionResult,
    AudioTimelineIssue,
    TranscriptSegment,
    VideoEditAiPromptRequest,
    VideoEditFillGapsRequest,
    VideoEditOptions,
    VideoEditProposal,
    VideoEditProposalOperation,
)
from app.services.openai_client import OpenAIResponsesClient

_TERMINAL_PUNCT_RE = re.compile(r"[.!?…][\"')\]]*$")
_CONTINUATION_TAIL_RE = re.compile(
    r"(?:,|—|-|\b(?:and|or|but|so|because|to|of|for|the|a|an|in|on|with|that|which|when|where|while|into|from|then|is|are|was|were))\s*$",
    re.IGNORECASE,
)


def align_segments_with_audio(
    segments: Sequence[TranscriptSegment],
    report: AudioAnalysisReport | None,
    *,
    duration_ms: int = 0,
) -> list[TranscriptSegment]:
    """Align ASR segment bounds to word timings + measured WAV speech energy without overlaps."""
    if not segments:
        return []

    aligned: list[TranscriptSegment] = []
    ordered = sorted(segments, key=lambda s: (s.start_ms, s.index))
    for idx, seg in enumerate(ordered, start=1):
        st_ms = max(0, seg.start_ms)
        en_ms = max(st_ms + 250, seg.end_ms)

        if seg.words:
            w_start = max(0, seg.words[0].start_ms)
            w_end = max(w_start + 250, seg.words[-1].end_ms)
            if w_start > st_ms and w_start - st_ms <= 800:
                st_ms = w_start
            if w_end < en_ms and en_ms - w_end <= 800:
                en_ms = w_end

        if report is not None and report.speech_windows:
            st_ms, en_ms = align_segment_bounds_to_speech(st_ms, en_ms, report)

        if duration_ms > 0:
            en_ms = min(duration_ms, en_ms)
            st_ms = min(st_ms, max(0, en_ms - 250))

        # Snap tiny artificial micro-gaps (< 140ms) only when they overlap or abut awkwardly
        if aligned and st_ms < aligned[-1].end_ms:
            prev_end = aligned[-1].end_ms
            if prev_end <= en_ms - 250:
                st_ms = prev_end
            else:
                # Re-balance midpoint cleanly so both keep valid durations
                mid = (aligned[-1].start_ms + en_ms) // 2
                aligned[-1] = aligned[-1].model_copy(update={"end_ms": max(aligned[-1].start_ms + 250, mid)})
                st_ms = aligned[-1].end_ms
                en_ms = max(st_ms + 250, en_ms)

        aligned.append(
            seg.model_copy(
                update={
                    "index": idx,
                    "start_ms": st_ms,
                    "end_ms": max(st_ms + 250, en_ms),
                }
            )
        )
    return aligned


def _should_bridge_segments(curr: TranscriptSegment, nxt: TranscriptSegment, *, max_bridge_gap_ms: int) -> bool:
    """Return True when two adjacent ASR segments belong to one continuous spoken sentence."""
    gap_ms = nxt.start_ms - curr.end_ms
    if gap_ms > max_bridge_gap_ms:
        return False

    curr_txt = curr.raw_text.strip()
    nxt_txt = nxt.raw_text.strip()
    if not curr_txt or not nxt_txt:
        return False

    has_terminal = bool(_TERMINAL_PUNCT_RE.search(curr_txt))
    nxt_starts_lower = nxt_txt[0].islower() or nxt_txt[0] in {",", ";", ")"}
    ends_continuation = bool(_CONTINUATION_TAIL_RE.search(curr_txt))

    if not has_terminal:
        return True
    if ends_continuation and gap_ms <= 500:
        return True
    return bool(nxt_starts_lower and gap_ms <= 650)


def _join_segment_text(left: str, right: str) -> str:
    l_clean = left.strip()
    r_clean = right.strip()
    if not l_clean:
        return r_clean
    if not r_clean:
        return l_clean
    if r_clean[0] in {",", ".", "!", "?", ";", ":"}:
        return f"{l_clean}{r_clean}"
    return f"{l_clean} {r_clean}"


def merge_broken_sentences(
    segments: Sequence[TranscriptSegment],
    *,
    max_bridge_gap_ms: int = 850,
) -> list[TranscriptSegment]:
    """Combine mid-sentence ASR splits into continuous, naturally punctuated segments."""
    if not segments:
        return []

    ordered = sorted(segments, key=lambda s: (s.start_ms, s.index))
    merged: list[TranscriptSegment] = []
    buf: list[TranscriptSegment] = [ordered[0]]

    def _flush(group: list[TranscriptSegment], next_idx: int) -> TranscriptSegment:
        if len(group) == 1:
            g = group[0]
            src_ids = list(g.source_segment_ids) if g.source_segment_ids else [g.id]
            return g.model_copy(update={"index": next_idx, "source_segment_ids": src_ids})

        raw_joined = group[0].raw_text.strip()
        edited_joined = group[0].edited_text.strip() or group[0].raw_text.strip()
        words = list(group[0].words)
        src_ids = list(group[0].source_segment_ids) if group[0].source_segment_ids else [group[0].id]
        for item in group[1:]:
            raw_joined = _join_segment_text(raw_joined, item.raw_text)
            edited_joined = _join_segment_text(edited_joined, item.edited_text or item.raw_text)
            words.extend(item.words)
            src_ids.extend(item.source_segment_ids or [item.id])

        return TranscriptSegment(
            id=group[0].id,
            index=next_idx,
            start_ms=group[0].start_ms,
            end_ms=max(group[0].start_ms + 250, group[-1].end_ms),
            raw_text=raw_joined,
            edited_text=edited_joined,
            speaker=group[0].speaker,
            words=words,
            origin="merged_sentence",
            is_ai_generated=any(g.is_ai_generated for g in group),
            source_segment_ids=list(dict.fromkeys(src_ids)),
            provenance_note="Merged continuous sentence fragments across minor ASR boundary.",
        )

    for cand in ordered[1:]:
        if _should_bridge_segments(buf[-1], cand, max_bridge_gap_ms=max_bridge_gap_ms):
            buf.append(cand)
        else:
            merged.append(_flush(buf, len(merged) + 1))
            buf = [cand]
    merged.append(_flush(buf, len(merged) + 1))
    return merged


def _overlap_ms(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def detect_audio_timeline_issues(
    segments: Sequence[TranscriptSegment],
    report: AudioAnalysisReport | None,
    *,
    duration_ms: int = 0,
) -> list[AudioTimelineIssue]:
    """Identify silence, long pauses, un-transcribed speech, and audio-transcript mismatches."""
    issues: list[AudioTimelineIssue] = []
    ordered = sorted(segments, key=lambda s: (s.start_ms, s.index))
    total_ms = max(duration_ms, report.duration_ms if report else 0, ordered[-1].end_ms if ordered else 0)

    # 1. Check audio waveform windows against transcript timestamps when waveform report is present
    if report is not None and report.duration_ms > 0:
        for idx, sw in enumerate(report.speech_windows, start=1):
            sw_dur = sw.end_ms - sw.start_ms
            if sw_dur < 550:
                continue
            covered = sum(_overlap_ms(sw.start_ms, sw.end_ms, seg.start_ms, seg.end_ms) for seg in ordered)
            if (covered / max(1, sw_dur)) < 0.25:
                issues.append(
                    AudioTimelineIssue(
                        id=f"issue-speech-{idx}",
                        kind="speech_without_transcript",
                        severity="high",
                        start_ms=sw.start_ms,
                        end_ms=sw.end_ms,
                        duration_ms=sw_dur,
                        title="Audio detected without transcript",
                        description=(
                            f"Spoken audio ({sw.rms_dbfs:.1f} dBFS) detected between "
                            f"{sw.start_ms / 1000:.1f}s and {sw.end_ms / 1000:.1f}s with no transcript coverage."
                        ),
                        suggested_action="Review audio at this timestamp and add missing words or AI narration.",
                    )
                )

        if report.speech_windows:
            for seg in ordered:
                seg_dur = seg.end_ms - seg.start_ms
                if seg_dur < 900:
                    continue
                speech_ov = sum(
                    _overlap_ms(seg.start_ms, seg.end_ms, sw.start_ms, sw.end_ms)
                    for sw in report.speech_windows
                )
                if speech_ov == 0:
                    issues.append(
                        AudioTimelineIssue(
                            id=f"issue-noaud-{seg.id}",
                            kind="transcript_without_audio",
                            severity="high",
                            start_ms=seg.start_ms,
                            end_ms=seg.end_ms,
                            duration_ms=seg_dur,
                            title=f"Transcript without matching source audio (Segment {seg.index})",
                            description=(
                                f"Segment {seg.index} spans {seg.start_ms / 1000:.1f}s-{seg.end_ms / 1000:.1f}s, "
                                "but no speech energy was detected in that window."
                            ),
                            related_segment_ids=[seg.id],
                            suggested_action="Adjust segment start/end timing or verify alignment with video.",
                        )
                    )

        for idx, sil in enumerate(report.silence_windows, start=1):
            sil_dur = sil.end_ms - sil.start_ms
            if sil_dur < 2400:
                continue
            covered = sum(_overlap_ms(sil.start_ms, sil.end_ms, seg.start_ms, seg.end_ms) for seg in ordered)
            if (covered / max(1, sil_dur)) < 0.20:
                issues.append(
                    AudioTimelineIssue(
                        id=f"issue-silence-{idx}",
                        kind="silent_section",
                        severity="warning",
                        start_ms=sil.start_ms,
                        end_ms=sil.end_ms,
                        duration_ms=sil_dur,
                        title=f"Silent section ({sil_dur / 1000:.1f}s)",
                        description=(
                            f"Sustained silence ({sil_dur / 1000:.1f}s) from "
                            f"{sil.start_ms / 1000:.1f}s to {sil.end_ms / 1000:.1f}s."
                        ),
                        suggested_action="Leave natural silence, tighten pauses, or request contextual AI narration.",
                    )
                )

    # 2. Detect large inter-segment pauses & unclosed sentence gaps
    for idx in range(len(ordered) - 1):
        curr = ordered[idx]
        nxt = ordered[idx + 1]
        gap_ms = nxt.start_ms - curr.end_ms
        if gap_ms < 1200:
            continue

        already_covered = any(
            _overlap_ms(curr.end_ms, nxt.start_ms, iss.start_ms, iss.end_ms) >= gap_ms * 0.7
            for iss in issues
        )
        if already_covered:
            continue

        broken_flow = not _TERMINAL_PUNCT_RE.search(curr.edited_text.strip() or curr.raw_text.strip())
        if gap_ms >= 1800 or broken_flow:
            title = (
                f"Large gap interrupting sentence ({gap_ms / 1000:.1f}s)"
                if broken_flow
                else f"Long pause between Segment {curr.index} & {nxt.index} ({gap_ms / 1000:.1f}s)"
            )
            issues.append(
                AudioTimelineIssue(
                    id=f"issue-gap-{curr.index}-{nxt.index}",
                    kind="large_gap" if (broken_flow or gap_ms >= 2200) else "long_pause",
                    severity="high" if broken_flow else "warning",
                    start_ms=curr.end_ms,
                    end_ms=nxt.start_ms,
                    duration_ms=gap_ms,
                    title=title,
                    description=(
                        f"{gap_ms / 1000:.1f}s gap between Segment {curr.index} and Segment {nxt.index}."
                    ),
                    related_segment_ids=[curr.id, nxt.id],
                    suggested_action="Tighten pause or add a smooth transition / explanatory sentence.",
                )
            )

    # 3. Trailing silent tail if long & uncovered by waveform issues
    if ordered and total_ms - ordered[-1].end_ms >= 2800:
        tail_st = ordered[-1].end_ms
        tail_dur = total_ms - tail_st
        already = any(_overlap_ms(tail_st, total_ms, i.start_ms, i.end_ms) >= tail_dur * 0.6 for i in issues)
        if not already:
            issues.append(
                AudioTimelineIssue(
                    id=f"issue-tail-{ordered[-1].index}",
                    kind="silent_section",
                    severity="warning",
                    start_ms=tail_st,
                    end_ms=total_ms,
                    duration_ms=tail_dur,
                    title=f"Silent ending section ({tail_dur / 1000:.1f}s)",
                    description=f"Silent trailing window of {tail_dur / 1000:.1f}s at the end of the video.",
                    related_segment_ids=[ordered[-1].id],
                    suggested_action="Optionally add closing AI narration for the silent ending.",
                )
            )

    issues.sort(key=lambda item: (item.start_ms, item.end_ms))
    return issues


def tighten_unnecessary_pauses(
    segments: Sequence[TranscriptSegment],
    *,
    max_pause_ms: int = 450,
    duration_ms: int = 0,
) -> list[TranscriptSegment]:
    """Tighten excessive silent pauses between narration segments while preserving order and duration limits."""
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: (s.start_ms, s.index))
    result: list[TranscriptSegment] = [ordered[0].model_copy(update={"index": 1})]
    for idx, seg in enumerate(ordered[1:], start=2):
        prev_end = result[-1].end_ms
        seg_dur = max(400, seg.end_ms - seg.start_ms)
        gap = seg.start_ms - prev_end
        new_start = seg.start_ms
        if gap > max_pause_ms:
            new_start = prev_end + max_pause_ms
        new_end = new_start + seg_dur
        if duration_ms > 0 and new_end > duration_ms:
            new_end = duration_ms
            new_start = min(new_start, max(prev_end, new_end - 350))
        result.append(
            seg.model_copy(
                update={
                    "index": idx,
                    "start_ms": max(prev_end, new_start),
                    "end_ms": max(new_start + 250, new_end),
                }
            )
        )
    return result


class _AiEditOpOutput(BaseModel):
    action: str
    target_segment_ids: list[str] = Field(default_factory=list)
    start_ms: int | None = None
    end_ms: int | None = None
    new_text: str | None = None
    music_track_id: str | None = None
    tighten_pauses: bool = False
    rationale: str = ""
    is_ai_generated: bool = False


class _AiPromptPlanOutput(BaseModel):
    summary: str
    operations: list[_AiEditOpOutput] = Field(default_factory=list)


def _match_requested_music_track(
    prompt: str,
    tracks: Sequence[BackgroundMusicTrack] | None = None,
) -> str:
    catalog = list(tracks) if tracks else list(COPYRIGHT_SAFE_MUSIC_CATALOG)
    low = prompt.lower()
    for track in catalog:
        if track.id in low or track.name.lower() in low:
            return str(track.id)
    if any(k in low for k in ("upbeat", "energetic", "momentum", "corporate")):
        corp = next((t for t in catalog if "corporate" in t.genre.lower() or "upbeat" in t.mood.lower()), None)
        if corp:
            return str(corp.id)
    if any(k in low for k in ("calm", "focus", "ambient", "quiet", "soft")):
        soft = next((t for t in catalog if "soft" in t.genre.lower() or "calm" in t.mood.lower() or "ambient" in t.genre.lower()), None)
        if soft:
            return str(soft.id)
    return str(catalog[0].id)


def _contextual_summary_from_segments(
    before_seg: TranscriptSegment | None,
    after_seg: TranscriptSegment | None,
    *,
    window_ms: int,
    mode: str,
    prompt: str,
) -> str:
    """Create grounded contextual narration strictly derived from surrounding transcript context."""
    max_words = max(6, min(22, int((max(1000, window_ms) / 1000.0) * 2.4)))
    before_txt = (before_seg.edited_text if before_seg else "").strip()
    after_txt = (after_seg.edited_text if after_seg else "").strip()

    if "explain" in prompt.lower() or "issue" in prompt.lower():
        topic = (before_txt or after_txt or "this workflow step").rstrip(".!?")
        cand = f"Notice how {topic[:90].lower()} affects the result before we proceed to the next step."
    elif mode == "fill_gap" or "silent" in prompt.lower() or "missing" in prompt.lower():
        if before_txt and after_txt:
            cand = "While the screen updates here, notice how the previous action leads smoothly into the next step."
        elif before_txt:
            cand = "Let's take a brief moment to review the updated screen before continuing."
        else:
            cand = "Here, we begin the walkthrough by reviewing the main screen state."
    else:
        cand = "Let's also note this step clearly so viewers can follow the transition effortlessly."

    words = cand.split()
    if len(words) > max_words:
        cand = " ".join(words[:max_words]).rstrip(",;") + "."
    return cand


def _apply_operations_to_state(
    *,
    operations: Sequence[_AiEditOpOutput],
    current_segments: Sequence[TranscriptSegment],
    current_options: VideoEditOptions,
    duration_ms: int,
) -> tuple[list[TranscriptSegment], VideoEditOptions, list[VideoEditProposalOperation], bool]:
    """Deterministically materialize proposed AI operations into previewable segments & options."""
    segs = [s.model_copy() for s in current_segments]
    next_opts = current_options.model_copy()
    op_previews: list[VideoEditProposalOperation] = []
    has_ai_gen = False

    for idx, op in enumerate(operations, start=1):
        op_id = f"op-{idx}"
        act = op.action.strip().lower()

        if act == "set_music" or op.music_track_id:
            tid = op.music_track_id or COPYRIGHT_SAFE_MUSIC_CATALOG[0].id
            next_opts = next_opts.model_copy(update={"background_music_id": tid})
            op_previews.append(
                VideoEditProposalOperation(
                    op_id=op_id,
                    action="set_music",
                    music_track_id=tid,
                    rationale=op.rationale or f"Attach copyright-safe track '{tid}'.",
                )
            )

        elif act == "trim_pauses" or op.tighten_pauses:
            segs = tighten_unnecessary_pauses(segs, duration_ms=duration_ms)
            next_opts = next_opts.model_copy(update={"tighten_pauses": True})
            op_previews.append(
                VideoEditProposalOperation(
                    op_id=op_id,
                    action="trim_pauses",
                    target_segment_ids=[s.id for s in segs],
                    rationale=op.rationale or "Tighten excessive pauses between narration segments.",
                )
            )

        elif act == "merge_segments":
            tids = list(op.target_segment_ids)
            matches = [i for i, s in enumerate(segs) if s.id in tids]
            if len(matches) >= 2:
                first_i, last_i = matches[0], matches[-1]
                group = segs[first_i : last_i + 1]
                before_join = " / ".join(g.edited_text for g in group)
                merged_txt = (op.new_text or "").strip() or " ".join(
                    g.edited_text.strip() for g in group if g.edited_text.strip()
                )
                src_ids: list[str] = []
                for g in group:
                    src_ids.extend(g.source_segment_ids or [g.id])
                merged_seg = TranscriptSegment(
                    id=group[0].id,
                    index=group[0].index,
                    start_ms=group[0].start_ms,
                    end_ms=group[-1].end_ms,
                    raw_text=" ".join(g.raw_text.strip() for g in group),
                    edited_text=merged_txt,
                    speaker=group[0].speaker,
                    origin="merged_sentence",
                    is_ai_generated=any(g.is_ai_generated for g in group),
                    source_segment_ids=list(dict.fromkeys(src_ids)),
                    provenance_note="Merged segments to preserve natural sentence continuity.",
                )
                segs = [*segs[:first_i], merged_seg, *segs[last_i + 1 :]]
                op_previews.append(
                    VideoEditProposalOperation(
                        op_id=op_id,
                        action="merge_segments",
                        target_segment_ids=[g.id for g in group],
                        start_ms=merged_seg.start_ms,
                        end_ms=merged_seg.end_ms,
                        before_text=before_join,
                        after_text=merged_txt,
                        rationale=op.rationale or "Merge split segments into a continuous sentence.",
                    )
                )

        elif act == "insert_segment":
            st_ms = max(0, op.start_ms if op.start_ms is not None else 0)
            en_ms = max(st_ms + 1000, op.end_ms if op.end_ms is not None else st_ms + 2500)
            if duration_ms > 0:
                en_ms = min(duration_ms, en_ms)
                st_ms = min(st_ms, max(0, en_ms - 500))
            txt = (op.new_text or "").strip()
            if txt:
                new_id = f"ai-gen-{uuid.uuid4().hex[:6]}"
                new_seg = TranscriptSegment(
                    id=new_id,
                    index=len(segs) + 1,
                    start_ms=st_ms,
                    end_ms=en_ms,
                    raw_text="",
                    edited_text=txt,
                    origin="ai_generated",
                    is_ai_generated=True,
                    source_segment_ids=[],
                    provenance_note="AI-generated contextual addition (not spoken in original audio).",
                )
                segs.append(new_seg)
                segs.sort(key=lambda s: (s.start_ms, s.index))
                has_ai_gen = True
                op_previews.append(
                    VideoEditProposalOperation(
                        op_id=op_id,
                        action="insert_segment",
                        target_segment_ids=[new_id],
                        start_ms=st_ms,
                        end_ms=en_ms,
                        before_text="(silent / uncovered video window)",
                        after_text=txt,
                        rationale=op.rationale or "Contextual AI narration suggested for uncovered window.",
                        is_ai_generated=True,
                    )
                )

        elif act in {"update_segment", "adjust_timing"}:
            target_id_set = set(op.target_segment_ids)
            for s_idx, s in enumerate(segs):
                if s.id not in target_id_set:
                    continue
                before_t = s.edited_text
                after_t = (op.new_text or "").strip() or before_t
                new_st = op.start_ms if op.start_ms is not None else s.start_ms
                new_en = op.end_ms if op.end_ms is not None else s.end_ms
                is_gen = bool(op.is_ai_generated) or s.is_ai_generated
                has_ai_gen = has_ai_gen or is_gen
                segs[s_idx] = s.model_copy(
                    update={
                        "start_ms": max(0, new_st),
                        "end_ms": max(new_st + 250, new_en),
                        "edited_text": after_t,
                        "origin": "ai_generated" if is_gen else ("ai_polished" if after_t != before_t else s.origin),
                        "is_ai_generated": is_gen,
                        "provenance_note": (
                            op.rationale
                            or ("AI-generated addition (not in original audio)." if is_gen else "AI prompt adjustment.")
                        ),
                    }
                )
                op_previews.append(
                    VideoEditProposalOperation(
                        op_id=op_id,
                        action="adjust_timing" if act == "adjust_timing" else "update_segment",
                        target_segment_ids=[s.id],
                        start_ms=segs[s_idx].start_ms,
                        end_ms=segs[s_idx].end_ms,
                        before_text=before_t,
                        after_text=after_t,
                        rationale=op.rationale or "Updated targeted transcript segment.",
                        is_ai_generated=is_gen,
                    )
                )

    reindexed = [s.model_copy(update={"index": idx}) for idx, s in enumerate(segs, start=1)]
    return reindexed, next_opts, op_previews, has_ai_gen


async def generate_ai_edit_proposal(
    *,
    req: VideoEditAiPromptRequest,
    ai_segments: Sequence[TranscriptSegment],
    original_segments: Sequence[TranscriptSegment],
    timeline_issues: Sequence[AudioTimelineIssue],
    current_options: VideoEditOptions,
    duration_ms: int,
    openai_client: OpenAIResponsesClient | None,
    model: str | None,
    available_tracks: Sequence[BackgroundMusicTrack] | None = None,
) -> VideoEditProposal:
    """Create a previewable AI proposal targeting only requested sections or background music."""
    target_issue = next((i for i in timeline_issues if i.id == req.selected_issue_id), None)
    if target_issue is None and req.playhead_ms is not None:
        target_issue = next(
            (i for i in timeline_issues if i.start_ms <= req.playhead_ms <= i.end_ms),
            None,
        )

    selected_segs = [s for s in ai_segments if s.id in set(req.selected_segment_ids)]
    if not selected_segs and req.playhead_ms is not None and ai_segments:
        playhead = req.playhead_ms
        nearest = min(
            ai_segments,
            key=lambda s: (0 if s.start_ms <= playhead <= s.end_ms else min(abs(s.start_ms - playhead), abs(s.end_ms - playhead))),
        )
        selected_segs = [nearest]

    summary = ""
    raw_ops: list[_AiEditOpOutput] = []

    if openai_client is not None and model:
        instructions = (
            "You are an AI video narration and transcript editor. Interpret the user's natural-language "
            "instruction strictly within the context of this video transcript, detected gaps/issues, and music catalog. "
            "RULES: "
            "1. Only emit operations affecting the requested segments, silent section, pause tightening, or background music — NEVER modify unrelated segments. "
            "2. Allowed operation `action` values: `update_segment`, `merge_segments`, `insert_segment`, `adjust_timing`, `trim_pauses`, `set_music`. "
            "3. When suggesting narration for a silent/missing section (`insert_segment`), base it on surrounding context, stay within ~2.4 words/sec of the window duration, and mark `is_ai_generated=true`. Never invent facts or metrics or claim it was spoken in the original audio. "
            "4. For background music requests, choose a matching `music_track_id` strictly from the supplied catalog IDs."
        )
        ctx_payload = {
            "user_prompt": req.prompt,
            "mode": req.mode,
            "playhead_ms": req.playhead_ms,
            "selected_segment_ids": [s.id for s in selected_segs],
            "target_issue": target_issue.model_dump(mode="json") if target_issue else None,
            "duration_ms": duration_ms,
            "ai_segments": [
                {"id": s.id, "index": s.index, "start_ms": s.start_ms, "end_ms": s.end_ms, "text": s.edited_text}
                for s in ai_segments
            ],
            "original_segments": [
                {"id": s.id, "start_ms": s.start_ms, "end_ms": s.end_ms, "raw_text": s.raw_text}
                for s in original_segments
            ],
            "timeline_issues": [i.model_dump(mode="json") for i in timeline_issues[:10]],
            "music_catalog": [
                {"id": t.id, "name": t.name, "genre": t.genre, "mood": t.mood}
                for t in (available_tracks or COPYRIGHT_SAFE_MUSIC_CATALOG)
            ],
        }
        parsed = await openai_client.parse_structured(
            model=model,
            instructions=instructions,
            input_items=json.dumps(ctx_payload),
            response_model=_AiPromptPlanOutput,
            reasoning_effort="low",
        )
        summary = parsed.summary.strip()
        raw_ops = list(parsed.operations)
    else:
        low = req.prompt.lower()
        if any(k in low for k in ("music", "bgm", "soundtrack", "background track")):
            track_id = _match_requested_music_track(req.prompt, available_tracks)
            raw_ops.append(
                _AiEditOpOutput(
                    action="set_music",
                    music_track_id=track_id,
                    rationale=f"Recommended copyright-safe CC0 track '{track_id}' based on your prompt.",
                )
            )
            summary = f"Attach copyright-safe background music ({track_id})."
        elif any(k in low for k in ("pause", "pauses", "gaps", "gap")) and any(
            k in low for k in ("remove", "trim", "tighten", "reduce", "shorten", "fix")
        ):
            raw_ops.append(
                _AiEditOpOutput(
                    action="trim_pauses",
                    tighten_pauses=True,
                    rationale="Compress excessive pauses between narration segments while preserving flow.",
                )
            )
            summary = "Tighten excessive silent gaps across narration segments."
        elif req.mode == "fill_gap" or any(
            k in low for k in ("silent", "silence", "add narration", "missing", "explanatory", "explain")
        ):
            win_start = target_issue.start_ms if target_issue else (req.playhead_ms or 0)
            win_end = target_issue.end_ms if target_issue else min(duration_ms or win_start + 3000, win_start + 3000)
            if win_end - win_start < 1000:
                win_end = min(duration_ms or win_start + 2500, win_start + 2500)
            before_seg = next((s for s in reversed(ai_segments) if s.end_ms <= win_start + 200), selected_segs[0] if selected_segs else None)
            after_seg = next((s for s in ai_segments if s.start_ms >= win_end - 200), None)
            suggested_text = _contextual_summary_from_segments(
                before_seg,
                after_seg,
                window_ms=win_end - win_start,
                mode=req.mode,
                prompt=req.prompt,
            )
            raw_ops.append(
                _AiEditOpOutput(
                    action="insert_segment",
                    start_ms=win_start,
                    end_ms=win_end,
                    new_text=suggested_text,
                    rationale="Contextual AI narration tailored to surrounding segments (not in original audio).",
                    is_ai_generated=True,
                )
            )
            summary = f"Propose contextual AI narration at {win_start / 1000:.1f}s-{win_end / 1000:.1f}s."
        elif "transition" in low or req.mode == "continuity" or "merge" in low:
            pair = selected_segs[:2] if len(selected_segs) >= 2 else list(ai_segments[:2])
            if len(pair) >= 2:
                joined = (
                    pair[0].edited_text.rstrip(". ") + ", and then " + pair[1].edited_text[0].lower() + pair[1].edited_text[1:]
                    if pair[1].edited_text
                    else pair[0].edited_text
                )
                raw_ops.append(
                    _AiEditOpOutput(
                        action="merge_segments",
                        target_segment_ids=[pair[0].id, pair[1].id],
                        new_text=joined,
                        rationale="Smooth transition between adjacent segments without an abrupt pause.",
                    )
                )
                summary = f"Merge & smooth transition across Segment {pair[0].index} and Segment {pair[1].index}."
        elif selected_segs:
            target = selected_segs[0]
            updated = target.edited_text.strip()
            if updated and updated[-1] not in ".!?":
                updated += "."
            updated = f"{updated} (Refined for clarity.)" if "explain" in low or "improve" in low else updated
            raw_ops.append(
                _AiEditOpOutput(
                    action="update_segment",
                    target_segment_ids=[target.id],
                    new_text=updated,
                    rationale="Targeted adjustment scoped only to selected section.",
                )
            )
            summary = f"Adjust Segment {target.index} per prompt instructions."
        else:
            if ai_segments:
                target = ai_segments[0]
                raw_ops.append(
                    _AiEditOpOutput(
                        action="update_segment",
                        target_segment_ids=[target.id],
                        new_text=target.edited_text.rstrip(".") + " with clearer flow.",
                        rationale="Targeted flow refinement without modifying other sections.",
                    )
                )
                summary = "Propose narration flow refinement."

    proposed_segs, proposed_opts, op_previews, has_ai_gen = _apply_operations_to_state(
        operations=raw_ops,
        current_segments=ai_segments,
        current_options=current_options,
        duration_ms=duration_ms,
    )

    return VideoEditProposal(
        id=f"prop-{uuid.uuid4().hex[:10]}",
        prompt=req.prompt,
        summary=summary or "Proposed targeted AI edit.",
        status="pending",
        is_ai_generated_content=has_ai_gen,
        operations=op_previews,
        proposed_segments=proposed_segs,
        proposed_options=proposed_opts if proposed_opts != current_options else None,
        created_at=datetime.now(UTC),
    )


class _AiTrackChoiceOutput(BaseModel):
    track_id: str
    reason: str
    recommended_volume: float = 0.14


class _AiGapFillEntry(BaseModel):
    issue_id: str
    narration_text: str
    rationale: str = ""


class _AiGapFillOutput(BaseModel):
    summary: str
    entries: list[_AiGapFillEntry] = Field(default_factory=list)


async def select_best_local_audio_track(
    *,
    tracks: Sequence[BackgroundMusicTrack],
    ai_segments: Sequence[TranscriptSegment],
    original_segments: Sequence[TranscriptSegment],
    duration_ms: int,
    commercial_use: bool,
    preference_note: str | None,
    openai_client: OpenAIResponsesClient | None,
    model: str | None,
) -> AiAudioSelectionResult:
    """Analyze video pacing/topic and pick the best track from scanned local audio files."""
    if not tracks:
        return AiAudioSelectionResult(
            selected_track_id=None,
            selected_track_name=None,
            reason="No audio tracks found in the configured local music directory.",
            license_status="unverified",
            commercial_use_permitted=False,
            license_warning="Add audio files to C:\\Users\\praya\\Downloads\\NCM to enable background music selection.",
            selected_at=datetime.now(UTC),
        )

    eligible = (
        [t for t in tracks if t.commercial_use_allowed and t.license_status == "verified_commercial"]
        if commercial_use
        else [t for t in tracks if t.license_status != "non_commercial"] or list(tracks)
    )
    if commercial_use and not eligible:
        return AiAudioSelectionResult(
            selected_track_id=None,
            selected_track_name=None,
            reason="No tracks in the local directory have verified commercial license metadata.",
            license_status="unverified",
            commercial_use_permitted=False,
            license_warning=(
                "Commercial use requires verified license rights. Current files in C:\\Users\\praya\\Downloads\\NCM "
                "have no embedded license tags or licenses.json manifest permitting commercial distribution."
            ),
            selected_at=datetime.now(UTC),
        )

    all_text = " ".join(s.edited_text or s.raw_text for s in (ai_segments or original_segments))
    word_count = len(all_text.split())
    dur_s = max(1.0, (duration_ms or 10_000) / 1000.0)
    words_per_sec = word_count / dur_s
    # Duck music lower when dialogue pacing is dense
    base_vol = 0.11 if words_per_sec >= 2.3 else 0.15

    chosen: BackgroundMusicTrack = eligible[0]
    reason = ""
    rec_vol = base_vol

    if openai_client is not None and model:
        instructions = (
            "Select the single most suitable background music track ID from the supplied local files "
            "for this video's topic, mood, pacing, and duration. Never pick a track not listed in `tracks`. "
            "Choose a low, non-intrusive `recommended_volume` between 0.08 and 0.18 so spoken dialogue stays clear."
        )
        ctx = {
            "video_duration_sec": round(dur_s, 1),
            "speech_words_per_sec": round(words_per_sec, 2),
            "transcript_excerpt": all_text[:1800],
            "preference_note": preference_note or "",
            "tracks": [
                {
                    "id": t.id,
                    "name": t.name,
                    "artist": t.artist,
                    "genre": t.genre,
                    "mood": t.mood,
                    "duration_sec": t.duration_sec,
                    "license_status": t.license_status,
                }
                for t in eligible
            ],
        }
        parsed = await openai_client.parse_structured(
            model=model,
            instructions=instructions,
            input_items=json.dumps(ctx),
            response_model=_AiTrackChoiceOutput,
            reasoning_effort="low",
        )
        match = next((t for t in eligible if t.id == parsed.track_id), None)
        if match is not None:
            chosen = match
        reason = parsed.reason.strip()
        rec_vol = max(0.06, min(0.24, float(parsed.recommended_volume)))
    else:
        pref_low = (preference_note or "").lower()
        target_dur_s = dur_s

        def _score_track(t: BackgroundMusicTrack) -> float:
            sc = 0.0
            blob = f"{t.name} {t.genre} {t.mood} {t.artist or ''}".lower()
            if pref_low:
                for tok in re.findall(r"[a-z]{3,}", pref_low):
                    if tok in blob:
                        sc += 3.0
            # Soft ambient preferred when dense instructional speech; corporate upbeat for lighter pacing
            if words_per_sec >= 2.0 and any(k in blob for k in ("soft", "calm", "ambient")):
                sc += 2.5
            elif words_per_sec < 2.0 and any(k in blob for k in ("corporate", "upbeat", "background", "presentation")):
                sc += 2.0
            if t.duration_sec >= target_dur_s:
                sc += 1.5 - min(1.0, abs(t.duration_sec - target_dur_s) / 240.0)
            return sc

        chosen = max(eligible, key=_score_track)
        reason = (
            f"Selected '{chosen.name}' ({chosen.mood}, {chosen.duration_sec}s) to complement "
            f"{word_count}-word narration ({words_per_sec:.1f} w/s) without overpowering speech."
        )

    track_ms = chosen.duration_sec * 1000
    loop_req = track_ms > 0 and duration_ms > track_ms
    trim_req = track_ms > 0 and duration_ms < track_ms
    lic_warn: str | None = None
    if chosen.license_status != "verified_commercial":
        lic_warn = (
            f"License unverified for '{chosen.name}' ({chosen.license_notes}). "
            "Verify usage/commercial permissions before publishing externally."
        )

    return AiAudioSelectionResult(
        selected_track_id=chosen.id,
        selected_track_name=chosen.name,
        reason=reason,
        recommended_volume=round(rec_vol, 2),
        loop_required=loop_req,
        trim_required=trim_req,
        fade_applied=True,
        license_status=chosen.license_status,
        commercial_use_permitted=chosen.commercial_use_allowed,
        license_warning=lic_warn,
        selected_at=datetime.now(UTC),
    )


def select_fillable_gaps(
    timeline_issues: Sequence[AudioTimelineIssue],
    *,
    requested_ids: Sequence[str] = (),
    max_gaps: int = 3,
) -> list[AudioTimelineIssue]:
    """Distinguish intentional brief pauses from genuine missing-narration or un-transcribed gaps."""
    req_set = set(requested_ids)
    candidates: list[AudioTimelineIssue] = []
    for iss in timeline_issues:
        if iss.resolved:
            continue
        if req_set and iss.id not in req_set:
            continue
        if (
            iss.kind == "speech_without_transcript"
            or (iss.kind == "silent_section" and iss.duration_ms >= 2200)
            or (iss.kind == "large_gap" and (iss.duration_ms >= 2000 or iss.severity == "high"))
        ):
            candidates.append(iss)

    candidates.sort(key=lambda i: (0 if i.severity == "high" else 1, i.start_ms))
    return candidates[: max(1, max_gaps)]


async def generate_gap_fill_proposal(
    *,
    req: VideoEditFillGapsRequest,
    ai_segments: Sequence[TranscriptSegment],
    original_segments: Sequence[TranscriptSegment],
    timeline_issues: Sequence[AudioTimelineIssue],
    duration_ms: int,
    style_hint: str | None,
    openai_client: OpenAIResponsesClient | None,
    model: str | None,
) -> VideoEditProposal:
    """Analyze before/after context around missing-narration gaps and propose previewable AI additions."""
    targets = select_fillable_gaps(
        timeline_issues,
        requested_ids=req.issue_ids,
        max_gaps=req.max_gaps,
    )
    if not targets:
        # Check if any silent uncovered gap >= 1800ms exists between segments or tail as fallback
        ordered = sorted(ai_segments, key=lambda s: (s.start_ms, s.index))
        inferred: list[AudioTimelineIssue] = []
        for idx in range(len(ordered) - 1):
            gap = ordered[idx + 1].start_ms - ordered[idx].end_ms
            if gap >= 1800:
                inferred.append(
                    AudioTimelineIssue(
                        id=f"fill-gap-{ordered[idx].index}-{ordered[idx + 1].index}",
                        kind="silent_section",
                        severity="warning",
                        start_ms=ordered[idx].end_ms,
                        end_ms=ordered[idx + 1].start_ms,
                        duration_ms=gap,
                        title=f"Gap between Segment {ordered[idx].index} and {ordered[idx + 1].index}",
                        description=f"{gap / 1000:.1f}s silent window.",
                    )
                )
        if not inferred and ordered and duration_ms - ordered[-1].end_ms >= 2200:
            st = ordered[-1].end_ms
            inferred.append(
                AudioTimelineIssue(
                    id=f"fill-gap-tail-{ordered[-1].index}",
                    kind="silent_section",
                    severity="warning",
                    start_ms=st,
                    end_ms=duration_ms,
                    duration_ms=duration_ms - st,
                    title="Trailing silent section",
                    description=f"{(duration_ms - st) / 1000:.1f}s ending silence.",
                )
            )
        targets = inferred[: req.max_gaps]

    if not targets:
        raise ValueError("No substantial missing-narration gaps or un-transcribed intervals detected to fill.")

    ordered_segs = sorted(ai_segments, key=lambda s: (s.start_ms, s.index))
    gap_lookup = {iss.id: iss for iss in targets}
    gap_contexts: list[dict[str, object]] = []
    for iss in targets:
        before_seg = next((s for s in reversed(ordered_segs) if s.end_ms <= iss.start_ms + 250), None)
        after_seg = next((s for s in ordered_segs if s.start_ms >= iss.end_ms - 250), None)
        max_words = max(5, min(20, int((max(1000, iss.duration_ms) / 1000.0) * 2.3)))
        gap_contexts.append(
            {
                "issue_id": iss.id,
                "kind": iss.kind,
                "start_ms": iss.start_ms,
                "end_ms": iss.end_ms,
                "duration_ms": iss.duration_ms,
                "max_words": max_words,
                "before_sentence": before_seg.edited_text if before_seg else "",
                "after_sentence": after_seg.edited_text if after_seg else "",
            }
        )

    entries_by_id: dict[str, tuple[str, str]] = {}
    summary = ""
    if openai_client is not None and model:
        instructions = (
            "Generate concise, engaging contextual narration ONLY for the provided true timeline gaps. "
            "RULES: 1. Maintain topic & narrative continuity with `before_sentence` and `after_sentence`. "
            "2. Never repeat phrasing from `before_sentence` or `after_sentence`. "
            "3. Match the requested tone (`style_hint`). "
            "4. Stay strictly under `max_words` so synthesized speech fits cleanly without overlapping adjacent audio. "
            "5. NEVER invent specific metrics, counts, or factual claims not grounded in transcript context."
        )
        payload = {
            "style_hint": style_hint or "clear, conversational, professional walkthrough",
            "custom_instruction": req.custom_instruction or "",
            "full_transcript_summary": " ".join(s.edited_text for s in ordered_segs)[:1600],
            "original_transcript": " ".join(s.raw_text for s in original_segments)[:1600],
            "gaps": gap_contexts,
        }
        parsed = await openai_client.parse_structured(
            model=model,
            instructions=instructions,
            input_items=json.dumps(payload),
            response_model=_AiGapFillOutput,
            reasoning_effort="low",
        )
        summary = parsed.summary.strip()
        for ent in parsed.entries:
            if ent.narration_text.strip():
                entries_by_id[ent.issue_id] = (ent.narration_text.strip(), ent.rationale.strip())
    else:
        prior_used: set[str] = set()
        for iss in targets:
            before_ref = next((s for s in reversed(ordered_segs) if s.end_ms <= iss.start_ms + 250), None)
            after_ref = next((s for s in ordered_segs if s.start_ms >= iss.end_ms - 250), None)
            cand = _contextual_summary_from_segments(
                before_ref,
                after_ref,
                window_ms=iss.duration_ms,
                mode="fill_gap",
                prompt=req.custom_instruction or "Fill silent section naturally without repetition.",
            )
            if cand in prior_used:
                cand = "Next, notice the interface transition preparing for the upcoming action."
            prior_used.add(cand)
            entries_by_id[iss.id] = (
                cand,
                f"Contextual bridge sized for {iss.duration_ms / 1000:.1f}s gap without overlapping surrounding speech.",
            )
        summary = f"Generated {len(entries_by_id)} contextual narration suggestion(s) for review."

    raw_ops: list[_AiEditOpOutput] = []
    for iss_id, (txt, rat) in entries_by_id.items():
        iss_obj = gap_lookup.get(iss_id)
        if iss_obj is None:
            continue
        raw_ops.append(
            _AiEditOpOutput(
                action="insert_segment",
                start_ms=iss_obj.start_ms,
                end_ms=iss_obj.end_ms,
                new_text=txt,
                rationale=rat,
                is_ai_generated=True,
            )
        )

    proposed_segs, _, op_previews, _ = _apply_operations_to_state(
        operations=raw_ops,
        current_segments=ordered_segs,
        current_options=VideoEditOptions(),
        duration_ms=duration_ms,
    )

    return VideoEditProposal(
        id=f"prop-{uuid.uuid4().hex[:10]}",
        prompt=req.custom_instruction or "Fill Gaps with AI",
        summary=summary or f"Proposed narration for {len(op_previews)} detected timeline gap(s).",
        status="pending",
        is_ai_generated_content=True,
        operations=op_previews,
        proposed_segments=proposed_segs,
        proposed_options=None,
        created_at=datetime.now(UTC),
    )
