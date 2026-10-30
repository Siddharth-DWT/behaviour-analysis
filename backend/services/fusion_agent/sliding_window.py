# services/fusion_agent/sliding_window.py
"""
Sliding-window evaluation of the pairwise fusion rules across a whole session.

The pairwise rules compare signals that co-occur within ~10 s. Evaluating them
once over a speaker's "last 10 s" (or over the whole session as one window)
either misses every pattern before the final seconds or stamps the result with
the full-session span. Here the rules run over 10 s windows stepped by 5 s, and
consecutive windows that fire the same signal_type are merged into one signal
spanning the run, so the output is time-local and not duplicated per window.

DSA: each agent's signals are sorted by start once (O(n log n)); a window's
candidates are found with two bisects — starts in [w0 - max_duration, w1) — then
filtered by end > w0, so a window touches only signals that can overlap it.
"""
from __future__ import annotations

import bisect
from typing import Callable, Optional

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
    Runs `evaluate(voice, language, video, w0, w1) -> list[signal]` over sliding
    windows and merges consecutive same-type firings. `evaluate` must stamp the
    window bounds it is given onto the signals it returns.
    """

    def __init__(self, window_ms: int = WINDOW_MS, hop_ms: int = HOP_MS) -> None:
        self._window_ms = window_ms
        self._hop_ms = hop_ms

    def run(
        self,
        evaluate: Callable[[list[dict], list[dict], list[dict], int, int], list[dict]],
        voice: list[dict],
        language: list[dict],
        video: list[dict],
        require_audio: bool = True,
    ) -> list[dict]:
        everything = voice + language + video
        if not everything:
            return []
        idx_voice, idx_lang, idx_video = _IntervalIndex(voice), _IntervalIndex(language), _IntervalIndex(video)
        span_start = min(_to_int(s.get("window_start_ms")) for s in everything)
        span_end = max(_to_int(s.get("window_end_ms")) for s in everything)

        merged: list[dict] = []
        # signal_type → (index into merged, window index it last fired in)
        open_runs: dict[str, tuple[int, int]] = {}
        w_idx = 0
        w0 = (span_start // self._hop_ms) * self._hop_ms
        while w0 < max(span_end, span_start + 1):
            w1 = w0 + self._window_ms
            v, l, vid = idx_voice.overlapping(w0, w1), idx_lang.overlapping(w0, w1), idx_video.overlapping(w0, w1)
            has_input = (v or l) if require_audio else (v or l or vid)
            if has_input:
                for sig in evaluate(v, l, vid, w0, w1):
                    st = sig.get("signal_type", "")
                    run = open_runs.get(st)
                    if run is not None and run[1] == w_idx - 1:
                        prev = merged[run[0]]
                        prev["window_end_ms"] = max(_to_int(prev.get("window_end_ms")), _to_int(sig.get("window_end_ms")))
                        if (sig.get("confidence") or 0) > (prev.get("confidence") or 0):
                            # Keep the strongest window's evidence, but the run's span.
                            start = prev["window_start_ms"]
                            merged[run[0]] = {**sig, "window_start_ms": start,
                                              "window_end_ms": prev["window_end_ms"]}
                        open_runs[st] = (run[0], w_idx)
                    else:
                        merged.append(dict(sig))
                        open_runs[st] = (len(merged) - 1, w_idx)
            w0 += self._hop_ms
            w_idx += 1
        return merged


def run_pairwise(
    rule_engine,
    speaker_id: str,
    voice: list[dict],
    language: list[dict],
    video: list[dict],
    content_type: str,
    profile: Optional[object],
    require_audio: bool = True,
) -> list[dict]:
    """Convenience wrapper binding FusionRuleEngine.evaluate to the evaluator."""
    def _evaluate(v, l, vid, w0, w1):
        return rule_engine.evaluate(
            speaker_id=speaker_id,
            voice_signals=v,
            language_signals=l,
            video_signals=vid,
            window_start_ms=w0,
            window_end_ms=w1,
            content_type=content_type,
            profile=profile,
        )

    return SlidingWindowEvaluator().run(_evaluate, voice, language, video, require_audio=require_audio)
