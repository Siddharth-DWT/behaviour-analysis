"""
One definition of a competitive interruption, shared by the Voice and
Conversation agents.

Overlap alone is not interruption: ~40% of speaker changes overlap and about
half of overlaps exceed 470 ms (Heldner & Edlund 2010, Spoken Dutch Corpus).
Terminal overlaps, continuers ("mm hm") and talk alongside a speaker who keeps
going are not competitive in the first instance (Schegloff 2000). A takeover
means the overlapped speaker stops while the newcomer carries on.
"""

INTERRUPTION_MIN_OVERLAP_MS: int = 500
BACKCHANNEL_MAX_WORDS: int = 2


def is_interruption(
    prev: dict,
    curr: dict,
    min_overlap_ms: int = INTERRUPTION_MIN_OVERLAP_MS,
    backchannel_max_words: int = BACKCHANNEL_MAX_WORDS,
) -> bool:
    """
    True when `curr` (a later segment/turn by another speaker) takes the floor
    from `prev`: it starts more than `min_overlap_ms` before `prev` ends, `prev`
    stops before `curr` does, and `curr` is more than a backchannel.
    Both need speaker, start_ms, end_ms; `curr` may carry text.
    """
    if prev.get("speaker") == curr.get("speaker"):
        return False
    overlap_ms = prev["end_ms"] - curr["start_ms"]
    if overlap_ms <= min_overlap_ms:
        return False
    if prev["end_ms"] >= curr["end_ms"]:
        return False
    return len((curr.get("text") or "").split()) > backchannel_max_words
