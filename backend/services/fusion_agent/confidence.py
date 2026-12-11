"""
Fusion confidence policy — one place for the evidence-based limits every
fusion output (pairwise rule or compound state) obeys.

Research:
  D'Mello & Kory 2015 — across 90 multimodal affect detectors, fusion beat the
      best single channel by a median 6.6 %, and by only 4.59 % on natural
      (non-acted) data. A fused output is therefore at most a few points more
      confident than the strongest input behind it.
  Hartwig & Bond 2014 — lie-detection accuracy is unrelated to the number of
      cues combined (Q(1) = .33, n.s.); best case ≈ 68 % with known ground truth.
  Bond & DePaulo 2006 — unaided lie–truth judgement 54 %.
  Luke 2019 — published deception-cue effects cannot be told apart from false
      positives.
"""
from typing import Iterable, Optional

# Most a fused output may exceed its strongest input (D'Mello & Kory 2015, natural data).
FUSION_GAIN: float = 0.05

# Global ceiling for any fusion output (CLAUDE.md design principle 5).
GLOBAL_CAP: float = 0.85

# Ceiling for outputs that imply concealment / masking / credibility.
DECEPTION_CAP: float = 0.50

# Facial-emotion readings below this confidence are not used as fusion
# evidence (same bar as the report's dominant-emotion summary).
EMOTION_MIN_CONFIDENCE: float = 0.35


def strongest(inputs: Iterable[Optional[dict]]) -> Optional[float]:
    """Highest confidence among the input signals, or None when there are none."""
    confs = [float(s.get("confidence") or 0.0) for s in inputs if s]
    return max(confs) if confs else None


def bounded(confidence: float, inputs: Iterable[Optional[dict]], cap: float = GLOBAL_CAP) -> float:
    """
    Clamp a fused confidence to min(cap, GLOBAL_CAP, strongest input + FUSION_GAIN).
    With no inputs the input bound is not applied.
    """
    limit = min(cap, GLOBAL_CAP)
    top = strongest(inputs)
    if top is not None:
        limit = min(limit, top + FUSION_GAIN)
    return max(0.0, min(confidence, limit))


def usable_emotion(signal: dict) -> bool:
    """A facial-emotion reading confident enough to count as fusion evidence."""
    return float(signal.get("confidence") or 0.0) >= EMOTION_MIN_CONFIDENCE
