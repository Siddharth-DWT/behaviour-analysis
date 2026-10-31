// Signal timing for playback — mirrors backend/shared/utils/signal_runs.py so the
// player, the burned overlay and the merged API view agree on what is shown when.
//
//   eventSpan  — when the action itself happened (metadata.event_start_ms /
//                event_end_ms), falling back to the analysis window.
//   scopeOf    — "session" signals summarise a long stretch or the whole call;
//                they are listed in a summary, never shown as live labels.
//   mergeRuns  — consecutive repeats of one label become one run.
import type { VideoSignal } from "../api/client";

export const SESSION_SCOPE_MIN_SPAN_MS = 120_000;
export const DEFAULT_RUN_GAP_MS = 400;

const num = (v: unknown): number | null => {
  const n = typeof v === "number" ? v : typeof v === "string" ? Number(v) : NaN;
  return Number.isFinite(n) ? n : null;
};

export function eventSpan(s: VideoSignal): [number, number] {
  const start = num(s.metadata?.event_start_ms);
  const end = num(s.metadata?.event_end_ms);
  if (start != null && end != null) return [start, Math.max(start, end)];
  const w0 = Number(s.start_ms ?? 0);
  return [w0, Math.max(w0, Number(s.end_ms ?? w0))];
}

export function scopeOf(s: VideoSignal): "session" | "moment" {
  const scope = s.metadata?.scope;
  if (scope === "session" || scope === "moment") return scope;
  const span = Number(s.end_ms ?? 0) - Number(s.start_ms ?? 0);
  return span > SESSION_SCOPE_MIN_SPAN_MS ? "session" : "moment";
}

const runKey = (s: VideoSignal) => `${s.speaker_id ?? ""}::${s.signal_type}::${s.value_text ?? ""}`;

/**
 * Merge consecutive same-label signals (gap ≤ gapMs) into one run that keeps the
 * strongest member's fields and the run's full span. Inputs are not mutated.
 * O(n log n): one sort, one pass.
 */
export function mergeRuns(signals: VideoSignal[], gapMs = DEFAULT_RUN_GAP_MS): VideoSignal[] {
  const ordered = [...signals].sort((a, b) => {
    const k = runKey(a).localeCompare(runKey(b));
    return k !== 0 ? k : eventSpan(a)[0] - eventSpan(b)[0];
  });
  const runs: { sig: VideoSignal; key: string; r0: number; r1: number; w0: number; w1: number; evt: boolean }[] = [];
  for (const s of ordered) {
    const key = runKey(s);
    const [s0, s1] = eventSpan(s);
    const hasEvt = s.metadata?.event_start_ms != null;
    const last = runs[runs.length - 1];
    if (last && last.key === key && s0 - last.r1 <= gapMs) {
      if ((s.confidence ?? 0) > (last.sig.confidence ?? 0)) last.sig = s;
      last.r1 = Math.max(last.r1, s1);
      last.w0 = Math.min(last.w0, Number(s.start_ms));
      last.w1 = Math.max(last.w1, Number(s.end_ms));
      last.evt = last.evt || hasEvt;
    } else {
      runs.push({ sig: s, key, r0: s0, r1: s1, w0: Number(s.start_ms), w1: Number(s.end_ms), evt: hasEvt });
    }
  }
  return runs
    .map(({ sig, r0, r1, w0, w1, evt }) => ({
      ...sig,
      start_ms: w0,
      end_ms: w1,
      metadata: evt ? { ...(sig.metadata ?? {}), event_start_ms: r0, event_end_ms: r1 } : sig.metadata,
    }))
    .sort((a, b) => eventSpan(a)[0] - eventSpan(b)[0]);
}
