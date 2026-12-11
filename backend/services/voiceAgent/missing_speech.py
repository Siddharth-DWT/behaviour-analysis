# backend/services/voiceAgent/missing_speech.py
"""
Find speech a transcription service left out, and fill it in from another one.

AssemblyAI's universal-3-5-pro stops writing after about 250 characters per
30-second chunk, so fast Hindi lost a third of a recording without any error.
A stretch counts as missing when no word covers it and a voice detector hears
someone speak there; a recording with no words at all is always tried again.
Only used for recordings that ask for it (recover_missing_speech).
"""
from __future__ import annotations

import logging
from collections import defaultdict
from typing import Callable, Optional

import numpy as np

from shared.utils.transcript_split import split_long_segments

logger = logging.getLogger("nexus.voice.missing_speech")

MIN_GAP_MS = 3_000          # shorter pauses are ordinary
MIN_SPEECH_MS = 2_000       # this much of the gap must be somebody speaking
Span = tuple[int, int]


def _word_spans(segments: list[dict]) -> list[Span]:
    """When words were heard; a segment without word times counts as a whole."""
    spans = []
    for seg in segments:
        words = [w for w in seg.get("words") or [] if w.get("start") is not None and w.get("end") is not None]
        spans += [(int(w["start"] * 1000), int(w["end"] * 1000)) for w in words] or [(seg["start_ms"], seg["end_ms"])]
    return sorted(spans)


def _gaps(segments: list[dict], duration_ms: int) -> list[Span]:
    gaps, heard_until = [], 0
    for start, end in [*_word_spans(segments), (duration_ms, duration_ms)]:
        if start - heard_until >= MIN_GAP_MS:
            gaps.append((heard_until, start))
        heard_until = max(heard_until, end)
    return gaps


def _speech(audio: np.ndarray, rate: int) -> list[Span]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    found = get_speech_timestamps(
        audio.astype(np.float32), VadOptions(min_silence_duration_ms=500, speech_pad_ms=100), sampling_rate=rate)
    return [(int(s["start"] * 1000 / rate), int(s["end"] * 1000 / rate)) for s in found]


def _overlap(a: Span, b: Span) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def missing_stretches(segments: list[dict], audio: np.ndarray, rate: int) -> list[Span]:
    duration_ms = int(len(audio) * 1000 / rate)
    if not segments:
        return [(0, duration_ms)]
    gaps = _gaps(segments, duration_ms)
    speech = _speech(audio, rate) if gaps else []
    return [gap for gap in gaps if sum(_overlap(gap, s) for s in speech) >= MIN_SPEECH_MS]


def _speaker_names(segments: list[dict], other: list[dict]) -> dict[str, str]:
    """The other service's speaker labels in this transcript's labels, matched by who spoke at the same time."""
    shared: dict[str, dict[str, int]] = {}
    for seg in other:
        times = shared.setdefault(seg["speaker"], defaultdict(int))
        for mine in segments:
            times[mine["speaker"]] += _overlap(
                (seg["start_ms"], seg["end_ms"]), (mine["start_ms"], mine["end_ms"]))
    used = [int(s["speaker"].rsplit("_", 1)[-1]) for s in segments if s["speaker"].rsplit("_", 1)[-1].isdigit()]
    next_label = max(used, default=-1) + 1
    names = {}
    for label, times in shared.items():
        best = max(times, key=times.get) if times else None
        if best is None or not times[best]:
            best, next_label = f"Speaker_{next_label}", next_label + 1
        names[label] = best
    return names


def _piece(segment: dict, words: list[dict], **changes) -> dict:
    return {
        **segment, "words": words, "text": " ".join(str(w["word"]).strip() for w in words),
        "start_ms": int(words[0]["start"] * 1000), "end_ms": int(words[-1]["end"] * 1000), **changes,
    }


def _cut(segment: dict, stretches: list[Span]) -> list[dict]:
    """A segment running across a missing stretch, as the part before it and the part after it."""
    words = segment.get("words") or []
    if [str(w.get("word", "")).strip() for w in words] != (segment.get("text") or "").split():
        return [segment]
    pieces = [[]]
    for word in words:
        if pieces[-1] and any(pieces[-1][-1]["end"] * 1000 <= a + 1 and b <= word["start"] * 1000 + 1 for a, b in stretches):
            pieces.append([])
        pieces[-1].append(word)
    return [segment] if len(pieces) == 1 else [_piece(segment, p) for p in pieces]


def fill_in(
    segments: list[dict], audio: np.ndarray, rate: int, transcribe_again: Callable[[], list[dict]],
) -> tuple[list[dict], Optional[list[dict]]]:
    """
    (segments, None) when nothing is missing or nothing was found, otherwise the
    completed segments and the recovered stretches [{start_ms, end_ms}].
    """
    stretches = missing_stretches(segments, audio, rate)
    if not stretches:
        return segments, None
    logger.info("no words for %d stretch(es), %.0f s in all; asking another service",
                len(stretches), sum(b - a for a, b in stretches) / 1000)

    other = transcribe_again()
    names = _speaker_names(segments, other)
    found = []
    for seg in other:
        for a, b in stretches:
            words = [w for w in seg.get("words") or [] if a <= (w["start"] + w["end"]) * 500 < b]
            if words:
                piece = _piece(seg, words, speaker=names[seg["speaker"]])
                # The two services time a word slightly differently; stay out of the lines around the gap.
                found.append({**piece, "start_ms": max(piece["start_ms"], a), "end_ms": min(piece["end_ms"], b)})
    if not found:
        return segments, None

    recovered = [
        {"start_ms": min(s["start_ms"] for s in part), "end_ms": max(s["end_ms"] for s in part)}
        for a, b in stretches if (part := [s for s in found if a <= (s["start_ms"] + s["end_ms"]) / 2 < b])
    ]
    complete = [piece for seg in segments for piece in _cut(seg, stretches)] + split_long_segments(found)
    return sorted(complete, key=lambda s: s["start_ms"]), recovered
