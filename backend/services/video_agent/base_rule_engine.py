"""
Base class for all Video Agent rule engines.
Provides the Signal factory (_make_signal) shared by Facial, Gaze, and Body engines.
"""
from abc import ABC, abstractmethod
from typing import Optional

from shared.models.signals import Signal


class BaseVideoRuleEngine(ABC):
    """
    Abstract base for Facial / Gaze / Body rule engines.

    OOP: abstract method enforces evaluate() contract; _make_signal is the
    single factory for all Signal creation — keeps confidence cap (0.85)
    and agent name injection in one place.
    """

    AGENT_NAME: str = "video"

    # signal_type → WindowFeatures.event_spans key. Signals of these types are
    # stamped with metadata.event_start_ms/event_end_ms (the frames that showed
    # the action); window-average judgements (emotion, attention, posture) are
    # not listed and keep window timing only.
    EVENT_KEYS: dict[str, str] = {
        "self_touch":           "hand_near_face",
        "face_region_touch":    "hand_near_face",
        "arms_crossed":         "arms_crossed",
        "finger_steepling":     "steepling",
        "head_supported":       "head_supported",
        "hands_clasped":        "hands_clasped",
        "gaze_direction_shift": "gaze_away",
        "head_nod":             "head_nod",
        "head_shake":           "head_shake",
    }

    @abstractmethod
    def evaluate(
        self,
        windows_by_speaker: dict,
        baselines: dict,
        session_id: str = "",
        meeting_type: str = "general",
        video_quality: Optional[object] = None,
    ) -> list[dict]:
        """
        Run all rules for every speaker.

        Args:
            windows_by_speaker: {speaker_id: list[WindowFeatures]}
            baselines:          {speaker_id: (FacialBaseline, BodyBaseline, GazeBaseline)}
            session_id:         for logging
            meeting_type:       "sales" | "interview" | "general"
            video_quality:      VideoQuality from the extractor, or None

        Returns:
            list of Signal.to_dict()
        """

    @staticmethod
    def _face_quality_mult(face_box_area: float, video_quality: Optional[object]) -> float:
        """
        Per-face confidence multiplier for quality-adaptive tracking.

        Only active in the PRISTINE tier (≥1440p sharp video), where the tracker
        admits faces down to 90px instead of the standard 153px. Blendshape and
        gaze predictions are less reliable in that newly admitted band, so
        confidence ramps from 0.6 at the admission gate (min_track_area) to 1.0 at
        the standard gate (quality_mult_ceiling_area). For every other tier the
        ceiling equals the gate, so the range is empty and this returns 1.0, as it
        does when video_quality is None.
        """
        if video_quality is None:
            return 1.0
        min_area = getattr(video_quality, "min_track_area", 0.0)
        ceiling = getattr(video_quality, "quality_mult_ceiling_area", min_area)
        if ceiling <= min_area or face_box_area >= ceiling:
            return 1.0
        if face_box_area <= min_area:
            return 0.6
        t = (face_box_area - min_area) / (ceiling - min_area)
        return round(0.6 + 0.4 * max(0.0, min(1.0, t)), 4)

    # Windows further apart than this mean the face left the frame (camera off,
    # layout switch) — multi-window rules must not build one run across it.
    PRESENCE_GAP_MS: int = 4_000

    # Screenshare thumbnails (~70–90 px faces): only coarse cues are trustworthy —
    # head movement, gaze direction, broad expression — at reduced confidence.
    # Blink, micro-expressions, lip and body/hand rules need detail the tile lacks.
    THUMBNAIL_WINDOW_PCT: float = 0.5
    THUMBNAIL_CONF_MULT: float = 0.6
    THUMBNAIL_ALLOWED: frozenset[str] = frozenset({
        "facial_emotion", "smile_type", "valence_arousal",
        "head_nod", "head_shake",
        "gaze_direction_shift", "screen_contact", "sustained_distraction",
    })

    @classmethod
    def is_thumbnail_window(cls, w) -> bool:
        return (getattr(w, "thumbnail_pct", 0.0) or 0.0) >= cls.THUMBNAIL_WINDOW_PCT

    @classmethod
    def apply_thumbnail_policy(cls, signals: list[dict]) -> list[dict]:
        """Drop signal types a thumbnail cannot support. O(n)."""
        return [
            s for s in signals
            if not (s.get("metadata") or {}).get("thumbnail")
            or s.get("signal_type") in cls.THUMBNAIL_ALLOWED
        ]

    @classmethod
    def _split_at_gaps(cls, windows) -> list[list]:
        """Split time-ordered windows into runs with no presence gap. O(W)."""
        runs: list[list] = []
        for w in windows:
            if runs and w.window_start_ms - runs[-1][-1].window_end_ms <= cls.PRESENCE_GAP_MS:
                runs[-1].append(w)
            else:
                runs.append([w])
        return runs

    # ── Interpersonal synchrony against chance ────────────────────────────────
    # Two people who each lean / look away often will "co-occur" by coincidence.
    # Validated synchrony methods compare the observed coupling with surrogate
    # pairings that keep each person's own rhythm but break the alignment
    # (Schwartz et al. 2022: 5 s segments shuffled 50×). Here: circular shifts
    # of the second person's events, at least SYNC_MIN_SHIFT_MS apart.
    SYNC_SURROGATES: int = 50
    SYNC_MIN_SHIFT_MS: int = 30_000
    SYNC_PERCENTILE: float = 0.95

    @staticmethod
    def count_matches(events_a: list[tuple], events_b: list[tuple], align_ms: int) -> int:
        """
        Number of A events with a same-tag B event within ±align_ms.
        Events are (start_ms, end_ms, tag), each list sorted by start.
        O(A + B) with an advancing pointer.
        """
        matched, ptr = 0, 0
        for a0, a1, tag in events_a:
            while ptr < len(events_b) and events_b[ptr][1] < a0 - align_ms:
                ptr += 1
            for b0, _b1, b_tag in events_b[ptr:]:
                if b0 > a1 + align_ms:
                    break
                if b_tag == tag:
                    matched += 1
                    break
        return matched

    @classmethod
    def chance_matches(
        cls, events_a: list[tuple], events_b: list[tuple], align_ms: int,
        span: tuple[int, int],
    ) -> Optional[list[int]]:
        """
        Match counts for SYNC_SURROGATES circular shifts of B over `span`.
        None when the span is too short for shifts that break real alignment.
        Seeded, so results are reproducible.
        """
        import random
        t0, t1 = span
        dur = t1 - t0
        if dur < 3 * cls.SYNC_MIN_SHIFT_MS or not events_b:
            return None
        rng = random.Random(len(events_a) * 7919 + len(events_b))
        counts = []
        for _ in range(cls.SYNC_SURROGATES):
            shift = rng.randint(cls.SYNC_MIN_SHIFT_MS, dur - cls.SYNC_MIN_SHIFT_MS)
            shifted = sorted(
                (t0 + (b0 - t0 + shift) % dur, t0 + (b0 - t0 + shift) % dur + (b1 - b0), tag)
                for b0, b1, tag in events_b
            )
            counts.append(cls.count_matches(events_a, shifted, align_ms))
        return counts

    @classmethod
    def beats_chance(cls, observed: int, surrogate_counts: Optional[list[int]]) -> bool:
        """Observed count above the SYNC_PERCENTILE of the surrogate counts."""
        if not surrogate_counts:
            return False
        ranked = sorted(surrogate_counts)
        return observed > ranked[min(len(ranked) - 1, int(cls.SYNC_PERCENTILE * len(ranked)))]

    @staticmethod
    def _coords_for(windows) -> dict:
        """
        Face position metadata averaged over the windows a signal is built from.

        Multi-window and cross-speaker rules emit outside the per-window loop, so
        `_current_w` is not their window; they pass this as metadata instead
        (explicit metadata wins over the _current_w auto-injection).
        Returns {} when no window has a face position.
        """
        placed = [
            w for w in windows
            if (getattr(w, "face_centre_x", 0.0) or 0.0) > 0
            or (getattr(w, "face_centre_y", 0.0) or 0.0) > 0
        ]
        if not placed:
            return {}
        n = len(placed)
        coords = {
            "face_centre_x": round(sum(w.face_centre_x for w in placed) / n, 3),
            "face_centre_y": round(sum(w.face_centre_y for w in placed) / n, 3),
        }
        areas = [w.face_box_area_mean for w in placed if (w.face_box_area_mean or 0) > 0]
        if areas:
            coords["face_box_area"] = round(sum(areas) / len(areas), 4)
        rates = [w.face_detection_rate for w in placed if (w.face_detection_rate or 0) > 0]
        if rates:
            coords["face_detection_rate"] = round(sum(rates) / len(rates), 3)
        return coords

    def _make_signal(
        self,
        rule_id: str,
        signal_type: str,
        speaker_id: str,
        value: float,
        value_text: str,
        confidence: float,
        window_start_ms: int,
        window_end_ms: int,
        metadata: Optional[dict] = None,
    ) -> dict:
        """Create a Signal dict with confidence hard-capped at 0.85."""
        w = getattr(self, "_current_w", None)
        area = (getattr(w, "face_box_area_mean", 0.0) or 0.0) if w is not None else 0.0
        rate = (getattr(w, "face_detection_rate", 0.0) or 0.0) if w is not None else 0.0

        base_meta: dict = {"rule_id": rule_id}
        if metadata:
            base_meta.update(metadata)
        # Auto-inject face grid position from the current window if available.
        # Set self._current_w = w in each rule engine's per-window loop and reset it
        # to None after the loop; rules built from several windows pass
        # _coords_for(windows) in metadata instead.
        if w is not None:
            cx = round(getattr(w, "face_centre_x", 0.0), 3)
            cy = round(getattr(w, "face_centre_y", 0.0), 3)
            if cx > 0 or cy > 0:
                base_meta.setdefault("face_centre_x", cx)
                base_meta.setdefault("face_centre_y", cy)
            if area > 0:
                base_meta.setdefault("face_box_area", round(area, 4))
            if rate > 0:
                base_meta.setdefault("face_detection_rate", round(rate, 3))
            span = (getattr(w, "event_spans", None) or {}).get(self.EVENT_KEYS.get(signal_type, ""))
            if span:
                base_meta.setdefault("event_start_ms", int(span[0]))
                base_meta.setdefault("event_end_ms", int(span[1]))
            if self.is_thumbnail_window(w):
                base_meta["thumbnail"] = True
                confidence *= self.THUMBNAIL_CONF_MULT
        capped_confidence = round(min(confidence, 0.85), 4)

        return Signal(
            agent=self.AGENT_NAME,
            speaker_id=speaker_id,
            signal_type=signal_type,
            value=round(value, 4),
            value_text=value_text,
            confidence=capped_confidence,
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
            metadata=base_meta,
        ).to_dict()
