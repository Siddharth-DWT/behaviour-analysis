"""
Turn NEXUS responses into results small enough to read in a chat.

A half-hour call produces thousands of signals; returned raw they would fill
Claude's context (and pass its tool-result limit), so signals are grouped by
speaker and label, with the strongest moments kept as timestamps.
"""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Iterable, Optional

MIN_CONFIDENCE = 0.20          # the dashboard hides weaker readings too
MAX_GROUPS_PER_SPEAKER = 25
MAX_TRANSCRIPT_CHARS = 40_000  # under Claude Code's 50,000-character inline limit
STRONGEST_MOMENTS = 3
SESSION_WIDE_MS = 120_000      # same cut-off as the backend's "session scope"

# Plain wording for labels whose internal name claims more than was measured.
# Same wording as the dashboard (signalDisplayConfig.ts).
MEANINGS: dict[str, str] = {
    "vocal_stress_score": "vocal arousal: pitch, loudness and pace versus this person's normal; not stress as such",
    "tone_classification": "how the voice sounded, not what the person felt",
    "energy_level:depressed": "quieter than this person's normal; nothing to do with mood",
    "energy_level": "loudness versus this person's normal",
    "speech_rate_anomaly:rate_depressed": "slower than this person's normal",
    "speech_rate_anomaly:rate_elevated": "faster than this person's normal",
    "monotone_flag": "little pitch variation",
    "strategic_pause": "a pause within the person's turn; whether it was deliberate isn't known",
    "emotional_intensity:suppressed": "few emotional words; not evidence of hiding emotion",
    "power_language_score": "direct wording versus hedging",
    "facial_emotion:angry": "brows lowered",
    "facial_emotion:sad": "lip corners down",
    "facial_emotion:happy": "smiling",
    "facial_emotion:surprised": "eyes widened",
    "facial_emotion:disgusted": "nose wrinkled",
    "facial_emotion:fearful": "eyes widened, inner brows raised",
    "facial_emotion:contempt": "one-sided lip raise",
    "facial_stress": "brow and face tension",
    "self_touch": "touched their face or body; not evidence of anxiety",
    "body_fidgeting": "restless movement; not evidence of anxiety",
    "hidden_disagreement": "head and body movement differed",
    "tone_face_masking": "voice and face differed; not evidence of hiding anything",
    "stress_suppression": "voice and face differed; not evidence of hiding anything",
    "emotional_suppression": "voice and face differed; not evidence of hiding anything",
    "false_confidence": "hedged wording while looking away",
    "deception_cluster": "several inconsistencies; exploratory, not evidence of lying",
}


def clock(ms: Optional[float]) -> str:
    total = int(ms or 0) // 1000
    hours, rest = divmod(total, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


def number(value: object) -> Optional[float]:
    try:
        return round(float(value), 2)                  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def speaker_name(signal: dict, names: dict[str, str]) -> str:
    """Display name; a pair signal ("Speaker_0__Speaker_1") names both people."""
    label = signal.get("speaker_label") or "whole session"
    return " & ".join(names.get(part, part) for part in label.split("__"))


def meaning(signal_type: str, label: str) -> Optional[str]:
    return MEANINGS.get(f"{signal_type}:{label}") or MEANINGS.get(signal_type)


def _span(signal: dict) -> tuple[int, int]:
    start = int(signal.get("window_start_ms") or 0)
    return start, max(int(signal.get("window_end_ms") or 0), start)


def _confidence(signal: dict) -> float:
    return number(signal.get("confidence")) or 0.0


def summarise(signals: Iterable[dict], names: dict[str, str]) -> dict[str, list[dict]]:
    """{speaker: [{signal, label, times, …}]}, most frequent first."""
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for s in signals:
        if s.get("signal_type") == "presence_detected" or _confidence(s) < MIN_CONFIDENCE:
            continue
        groups[(speaker_name(s, names), s.get("signal_type") or "", s.get("value_text") or "")].append(s)

    by_speaker: dict[str, list[dict]] = defaultdict(list)
    for (speaker, signal_type, label), members in groups.items():
        values = [v for v in (number(m.get("value")) for m in members) if v is not None]
        entry = {
            "signal": signal_type,
            "label": label,
            "times": len(members),
            "average_confidence": round(sum(map(_confidence, members)) / len(members), 2),
        }
        if explanation := meaning(signal_type, label):
            entry["meaning"] = explanation
        if values:
            entry["average_value"] = round(sum(values) / len(values), 2)
        spans = [_span(m) for m in members]
        if all(end - start > SESSION_WIDE_MS for start, end in spans):
            entry["covers"] = "a long stretch of the recording"
        else:
            strongest = sorted(members, key=_confidence, reverse=True)[:STRONGEST_MOMENTS]
            entry["strongest_at"] = [clock(t) for t in sorted(_span(m)[0] for m in strongest)]
        by_speaker[speaker].append(entry)

    result = {}
    for speaker, entries in sorted(by_speaker.items()):
        entries.sort(key=lambda e: e["times"], reverse=True)
        result[speaker] = entries[:MAX_GROUPS_PER_SPEAKER]
        if len(entries) > MAX_GROUPS_PER_SPEAKER:
            result[speaker].append({"not_shown": f"{len(entries) - MAX_GROUPS_PER_SPEAKER} less frequent labels"})
    return result


def moments(
    signals: Iterable[dict], names: dict[str, str], *, signal_type: str = "", speaker: str = "",
    start_minute: float = 0, end_minute: Optional[float] = None, limit: int = 50,
) -> dict:
    """Individual signals in time order, filtered."""
    wanted = speaker.strip().lower()
    start_ms = start_minute * 60_000
    end_ms = float("inf") if end_minute is None else end_minute * 60_000
    matches = []
    for s in signals:
        begins, ends = _span(s)
        name = speaker_name(s, names)
        if (
            _confidence(s) < MIN_CONFIDENCE
            or s.get("signal_type") == "presence_detected"
            or (signal_type and s.get("signal_type") != signal_type)
            or (wanted and wanted not in (name.lower(), (s.get("speaker_label") or "").lower()))
            or ends < start_ms or begins > end_ms
        ):
            continue
        item = {
            "from": clock(begins), "to": clock(ends), "speaker": name,
            "signal": s.get("signal_type"), "label": s.get("value_text") or "",
            "value": number(s.get("value")), "confidence": _confidence(s),
        }
        if explanation := meaning(item["signal"] or "", item["label"]):
            item["meaning"] = explanation
        matches.append((begins, item))
    matches.sort(key=lambda m: m[0])
    result = {"found": len(matches), "moments": [item for _, item in matches[:limit]]}
    if len(matches) > limit:
        result["more"] = f"{len(matches) - limit} more. Continue from minute {matches[limit][0] / 60_000:.1f}."
    return result


def transcript_page(segments: list[dict], names: dict[str, str], start_segment: int = 0) -> dict:
    """Readable transcript from `start_segment`, stopping at the size limit."""
    lines: list[str] = []
    size, index = 0, start_segment
    while index < len(segments):
        seg = segments[index]
        line = f"[{clock(seg.get('start_ms'))}] {speaker_name(seg, names)}: {(seg.get('text') or '').strip()}"
        if lines and size + len(line) > MAX_TRANSCRIPT_CHARS:
            break
        lines.append(line)
        size += len(line) + 1
        index += 1
    page = {"segments_total": len(segments), "transcript": "\n".join(lines)}
    if index < len(segments):
        page["next_start_segment"] = index
    return page


# Report fields for the dashboard's charts or for debugging — megabytes, not prose.
_REPORT_INTERNALS = frozenset({"signal_graph", "key_paths", "graph_analytics", "raw_response", "guard_edits"})


def readable_report(report: dict) -> dict:
    content = report.get("content", report)
    if isinstance(content, str):                       # the API returns the JSON column as text
        content = json.loads(content)
    return {k: v for k, v in content.items() if k not in _REPORT_INTERNALS and v not in (None, "", [], {})}
