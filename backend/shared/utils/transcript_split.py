"""
Split long stretches by one speaker into pieces with their own timestamps.

Transcription services start a new segment when the speaker changes, so a
narrator's six minutes came back as one block with one timestamp, scored as a
single statement. The word times are there; only they say where to cut.
"""
from __future__ import annotations

MAX_PIECE_MS = 30_000
_SENTENCE_END = (".", "?", "!", "…", "।", "。", "？", "！")
_CLOSING = "\"'”’)]»"


def _ms(words: list[dict]) -> float:
    return (words[-1]["end"] - words[0]["start"]) * 1000


def _break_sentence(words: list[dict], max_ms: int) -> list[list[dict]]:
    """Cut a sentence that is too long by itself at its longest pause, away from the edges."""
    if _ms(words) <= max_ms or len(words) < 4:
        return [words]
    middle = range(max(1, len(words) // 4), max(2, len(words) * 3 // 4))
    cut = max(middle, key=lambda i: words[i]["start"] - words[i - 1]["end"])
    return _break_sentence(words[:cut], max_ms) + _break_sentence(words[cut:], max_ms)


def _pieces(words: list[dict], max_ms: int) -> list[list[dict]]:
    sentences, current = [], []
    for word in words:
        current.append(word)
        if word["word"].rstrip(_CLOSING).endswith(_SENTENCE_END):
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)

    pieces: list[list[dict]] = []
    for part in (p for sentence in sentences for p in _break_sentence(sentence, max_ms)):
        if pieces and _ms(pieces[-1] + part) <= max_ms:
            pieces[-1] = pieces[-1] + part
        else:
            pieces.append(part)
    return pieces


def split_long_segments(segments: list[dict], max_ms: int = MAX_PIECE_MS) -> list[dict]:
    """
    Segments longer than `max_ms` cut at sentence ends. Shorter ones, and any
    whose words don't match its text (translated, or without word times), are
    returned unchanged. No word is added, lost or reordered.
    """
    result = []
    for segment in segments:
        words = [w for w in segment.get("words") or [] if str(w.get("word", "")).strip()]
        text = (segment.get("text") or "").split()
        if (
            segment.get("end_ms", 0) - segment.get("start_ms", 0) <= max_ms
            or [str(w["word"]).strip() for w in words] != text
            or any(w.get("start") is None or w.get("end") is None for w in words)
        ):
            result.append(segment)
            continue
        pieces = _pieces(words, max_ms)
        for i, piece in enumerate(pieces):
            result.append({
                **segment,
                # The outer edges stay as the service gave them.
                "start_ms": segment["start_ms"] if i == 0 else int(piece[0]["start"] * 1000),
                "end_ms": segment["end_ms"] if i == len(pieces) - 1 else int(piece[-1]["end"] * 1000),
                "text": " ".join(str(w["word"]).strip() for w in piece),
                "words": piece,
            })
    return result
