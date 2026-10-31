# shared/utils/signal_runs.py
"""
Signal timing helpers shared by the fusion evaluator, the video overlay burn,
the signal APIs and (mirrored in TypeScript) the dashboard player.

Persisted signals stay one per analysis window so every engine that counts or
buckets them sees unchanged input. Two pieces of metadata carry the timing a
viewer needs:

  event_start_ms / event_end_ms — when the action actually happened inside the
      window (first/last frame or word that showed it). Absent when the signal
      is a window-level judgement (an average over the window).
  scope — "session" for signals that describe a long stretch or the whole call
      (rapport over the session, conversation balance); "moment" otherwise.
      Session-scope signals are summaries, never live on-screen labels.

merge_runs() collapses consecutive repeats into one display run.
"""
from __future__ import annotations

from typing import Callable, Hashable, Iterable, Optional

SESSION_SCOPE_MIN_SPAN_MS = 120_000
DEFAULT_RUN_GAP_MS = 400

# Producers that describe the whole call (or a long trend) whatever the span:
# temporal trajectories, conversation-level statistics, cross-speaker synchrony
# and interrogation session summaries.
SESSION_SCOPE_TYPES: frozenset[str] = frozenset({
    "stress_trajectory", "engagement_decay", "rapport_evolution", "behavioral_shift",
    "adaptation_pattern", "fatigue_detection", "stress_recovery", "escalation_ladder",
    "conflict_score", "conversation_balance", "conversation_engagement", "dominance_score",
    "interruption_pattern", "rapport_indicator", "response_latency_pattern", "turn_taking_pattern",
    "body_mirroring", "gaze_synchrony",
    "denial_weakening", "false_confession_risk", "interrogator_technique",
})


def _to_int(val) -> int:
    try:
        return int(float(val)) if val is not None else 0
    except (TypeError, ValueError):
        return 0


def _meta(sig: dict) -> dict:
    meta = sig.get("metadata")
    return meta if isinstance(meta, dict) else {}


def event_span(sig: dict) -> tuple[int, int]:
    """(start, end) of the action itself, falling back to the analysis window."""
    meta = _meta(sig)
    start = meta.get("event_start_ms")
    end = meta.get("event_end_ms")
    if start is not None and end is not None:
        return _to_int(start), max(_to_int(end), _to_int(start))
    w0 = _to_int(sig.get("window_start_ms"))
    return w0, max(_to_int(sig.get("window_end_ms")), w0)


def scope_of(sig: dict, session_types: frozenset[str] = SESSION_SCOPE_TYPES) -> str:
    """
    Explicit metadata.scope wins; then session-level producer types; otherwise
    any span over two minutes is session scope.
    """
    scope = _meta(sig).get("scope")
    if scope in ("session", "moment"):
        return scope
    if sig.get("signal_type") in session_types:
        return "session"
    span = _to_int(sig.get("window_end_ms")) - _to_int(sig.get("window_start_ms"))
    return "session" if span > SESSION_SCOPE_MIN_SPAN_MS else "moment"


def tag_scope(signals: Iterable[dict], session_types: frozenset[str] = SESSION_SCOPE_TYPES) -> None:
    """Stamp metadata.scope on each signal in place (metadata created if absent)."""
    for sig in signals:
        meta = sig.get("metadata")
        if not isinstance(meta, dict):
            meta = {}
            sig["metadata"] = meta
        meta["scope"] = scope_of(sig, session_types)


def _default_key(sig: dict) -> Hashable:
    return (sig.get("speaker_id"), sig.get("signal_type"), sig.get("value_text"))


def merge_runs(
    signals: Iterable[dict],
    gap_ms: int = DEFAULT_RUN_GAP_MS,
    key: Optional[Callable[[dict], Hashable]] = None,
    use_event_times: bool = True,
) -> list[dict]:
    """
    Merge consecutive signals that share `key` into one run.

    Two signals join when the next one starts no more than `gap_ms` after the
    run ends (a negative gap demands a real overlap — used for 50%-overlapping
    sliding windows, where back-to-back but non-overlapping windows stay apart).
    The run keeps the strongest member's fields and evidence, the earliest
    start and the latest end. Inputs are not mutated.

    O(n log n): one sort by (key, start), one linear pass.
    """
    key_fn = key or _default_key
    span = event_span if use_event_times else (
        lambda s: (_to_int(s.get("window_start_ms")), _to_int(s.get("window_end_ms")))
    )
    ordered = sorted(signals, key=lambda s: (repr(key_fn(s)), span(s)[0]))

    runs: list[dict] = []
    run_bounds: list[tuple[int, int]] = []      # merge axis (event or window times)
    window_bounds: list[tuple[int, int]] = []   # analysis-window extent of the run
    has_event: list[bool] = []
    last_key: object = object()
    for sig in ordered:
        k = key_fn(sig)
        s0, s1 = span(sig)
        w0, w1 = _to_int(sig.get("window_start_ms")), _to_int(sig.get("window_end_ms"))
        sig_has_event = use_event_times and "event_start_ms" in _meta(sig)
        if runs and k == last_key and s0 - run_bounds[-1][1] <= gap_ms:
            if (sig.get("confidence") or 0) > (runs[-1].get("confidence") or 0):
                runs[-1] = dict(sig)
            run_bounds[-1] = (run_bounds[-1][0], max(run_bounds[-1][1], s1))
            window_bounds[-1] = (min(window_bounds[-1][0], w0), max(window_bounds[-1][1], w1))
            has_event[-1] = has_event[-1] or sig_has_event
        else:
            runs.append(dict(sig))
            run_bounds.append((s0, s1))
            window_bounds.append((w0, w1))
            has_event.append(sig_has_event)
            last_key = k

    for run, (r0, r1), (w0, w1), evt in zip(runs, run_bounds, window_bounds, has_event):
        run["window_start_ms"], run["window_end_ms"] = w0, w1
        if evt:
            run["metadata"] = {**_meta(run), "event_start_ms": r0, "event_end_ms": r1}
    runs.sort(key=lambda s: span(s)[0])
    return runs
