# services/fusion_agent/sliding_window.py
"""
Sliding-window evaluation of the pairwise fusion rules across a whole session.

The pairwise rules compare signals that co-occur within ~10 s. Evaluating them
once over a speaker's "last 10 s" (or over the whole session as one window)
either misses every pattern before the final seconds or stamps the result with
the full-session span. Here the rules run over 10 s windows stepped by 5 s, and
consecutive windows that fire the same signal_type are merged into one signal
spanning the run, so the output is time-local and not duplicated per window.

DSA: each stream is sorted by start once (O(n log n)); a window's candidates are
found with two bisects — starts in [w0 - max_duration, w1) — then filtered by
end > w0, so a window touches only signals that can overlap it.
"""
from __future__ import annotations

import bisect
from typing import Callable, Optional

from shared.utils.signal_runs import merge_runs

WINDOW_MS = 10_000
HOP_MS = 5_000


def _to_int(val) -> int:
    try:
        return int(float(val)) if val is not None else 0
    except (TypeError, ValueError):
        return 0


class _IntervalIndex:
    """Signals sorted by start with an overlap query for [w0, w1)."""

    def __init__(self, signals: list[dict]) -> None:
        self._sigs = sorted(signals, key=lambda s: _to_int(s.get("window_start_ms")))
        self._starts = [_to_int(s.get("window_start_ms")) for s in self._sigs]
        self._max_dur = max(
            (_to_int(s.get("window_end_ms")) - _to_int(s.get("window_start_ms")) for s in self._sigs),
            default=0,
        )

    def overlapping(self, w0: int, w1: int) -> list[dict]:
        lo = bisect.bisect_left(self._starts, w0 - self._max_dur)
        hi = bisect.bisect_left(self._starts, w1)
        return [s for s in self._sigs[lo:hi] if _to_int(s.get("window_end_ms")) > w0]


class SlidingWindowEvaluator:
    """
    Runs `evaluate(window_streams, w0, w1) -> list[signal]` over sliding windows
    and merges consecutive same-type firings. `window_streams` maps each stream
    name to its signals overlapping [w0, w1). `evaluate` must stamp the window
    bounds it is given onto the signals it returns.

    A window is evaluated only when one of the `trigger` streams has a signal in
    it (pairwise rules need audio-side input; video-only people pass "video").
    """

    def __init__(self, window_ms: int = WINDOW_MS, hop_ms: int = HOP_MS) -> None:
        self._window_ms = window_ms
        self._hop_ms = hop_ms

    def run(
        self,
        evaluate: Callable[[dict[str, list[dict]], int, int], list[dict]],
        streams: dict[str, list[dict]],
        trigger: tuple[str, ...] = ("voice", "language"),
    ) -> list[dict]:
        everything = [s for sigs in streams.values() for s in sigs]
        if not everything:
            return []
        indexes = {name: _IntervalIndex(sigs) for name, sigs in streams.items()}
        span_start = min(_to_int(s.get("window_start_ms")) for s in everything)
        span_end = max(_to_int(s.get("window_end_ms")) for s in everything)

        fired: list[dict] = []
        w0 = (span_start // self._hop_ms) * self._hop_ms
        while w0 < max(span_end, span_start + 1):
            w1 = w0 + self._window_ms
            window = {name: idx.overlapping(w0, w1) for name, idx in indexes.items()}
            if any(window.get(name) for name in trigger):
                fired.extend(evaluate(window, w0, w1))
            w0 += self._hop_ms
        # Windows overlap by 50%, so firings in adjacent windows overlap in time;
        # a negative gap merges only those (windows two hops apart stay separate).
        return merge_runs(
            fired, gap_ms=-1, key=lambda s: s.get("signal_type", ""), use_event_times=False,
        )


def run_pairwise(
    rule_engine,
    speaker_id: str,
    voice: list[dict],
    language: list[dict],
    video: list[dict],
    content_type: str,
    profile: Optional[object],
    conversation: Optional[list[dict]] = None,
    video_only: bool = False,
) -> list[dict]:
    """Bind FusionRuleEngine.evaluate to the evaluator for one speaker."""
    def _evaluate(win: dict[str, list[dict]], w0: int, w1: int) -> list[dict]:
        return rule_engine.evaluate(
            speaker_id=speaker_id,
            voice_signals=win["voice"],
            language_signals=win["language"],
            video_signals=win["video"],
            conversation_signals=win["conversation"],
            window_start_ms=w0,
            window_end_ms=w1,
            content_type=content_type,
            profile=profile,
        )

    streams = {"voice": voice, "language": language, "video": video, "conversation": conversation or []}
    return SlidingWindowEvaluator().run(
        _evaluate, streams, trigger=("video",) if video_only else ("voice", "language"),
    )


def run_compound(
    compound_engine,
    speaker_id: str,
    voice: list[dict],
    language: list[dict],
    video: list[dict],
    conversation: list[dict],
    fusion: list[dict],
    profile: Optional[object],
) -> list[dict]:
    """
    Bind CompoundPatternEngine.evaluate to the same 10 s / 5 s windows as the
    pairwise rules. The engine stamps each pattern with the window it is given,
    so a session-wide context signal (body mirroring, conversation balance) can
    contribute to a window but never stretches a compound across the call.
    """
    def _evaluate(win: dict[str, list[dict]], w0: int, w1: int) -> list[dict]:
        if sum(len(v) for v in win.values()) < 3:
            return []
        return compound_engine.evaluate(
            speaker_id=speaker_id,
            voice_signals=win["voice"],
            language_signals=win["language"],
            video_signals=win["video"],
            fusion_signals=win["fusion"],
            conversation_signals=win["conversation"],
            window_start_ms=w0,
            window_end_ms=w1,
            profile=profile,
        )

    streams = {
        "voice": voice, "language": language, "video": video,
        "conversation": conversation, "fusion": fusion,
    }
    return SlidingWindowEvaluator().run(_evaluate, streams)
