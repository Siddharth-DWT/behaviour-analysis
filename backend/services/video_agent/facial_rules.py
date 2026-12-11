"""
Facial Rule Engine — Phase 2B
Implements FACE-EMO-01, FACE-SMILE-01, FACE-STRESS-01, FACE-ENG-01, FACE-VA-01.
FACE-MICRO-01 is disabled (requires high-FPS video for reliable sub-200ms detection).

Research anchors:
  Ekman & Friesen 1978  — FACS action units / 6 basic emotions
  Ekman 2009            — Duchenne marker: orbicularis oculi (cheek squint)
  Westphal et al. 2015  — Automatic blendshape-to-AU mapping
"""
import logging
import math
from dataclasses import replace
from typing import Optional

import numpy as np

from .base_rule_engine import BaseVideoRuleEngine
from .feature_extractor import WindowFeatures
from .calibration import FacialBaseline, BodyBaseline, GazeBaseline

logger = logging.getLogger("nexus.video.facial_rules")

# ── Blendshape → emotion groupings (MediaPipe 52 canonical names) ──────────────
EMOTION_BLENDSHAPES: dict[str, dict[str, float]] = {
    "happy":    {"mouthSmileLeft": 0.6, "mouthSmileRight": 0.6, "cheekSquintLeft": 0.4, "cheekSquintRight": 0.4},
    "sad":      {"mouthFrownLeft": 0.5, "mouthFrownRight": 0.5, "browInnerUp": 0.3, "eyeSquintLeft": 0.2, "eyeSquintRight": 0.2},
    "angry":    {"browDownLeft": 0.6, "browDownRight": 0.6, "eyeWideLeft": 0.25, "eyeWideRight": 0.25, "jawForward": 0.20, "noseSneerLeft": 0.20, "noseSneerRight": 0.20, "mouthPressLeft": 0.10},
    "surprised":{"eyeWideLeft": 0.5, "eyeWideRight": 0.5, "jawOpen": 0.3, "browInnerUp": 0.2},
    "disgusted":{"noseSneerLeft": 0.5, "noseSneerRight": 0.5, "mouthShrugUpper": 0.3, "browDownLeft": 0.2},
    "contempt": {"mouthLeft": 0.6, "cheekSquintLeft": 0.3, "mouthDimpleLeft": 0.1},
    "fearful":  {"eyeWideLeft": 0.4, "eyeWideRight": 0.4, "browInnerUp": 0.4, "mouthStretchLeft": 0.2},
}

# Per-emotion delta overrides — emotions whose blendshapes overlap with normal
# video-call expressions (concentration, squinting, screen glare) need higher
# thresholds to avoid false positives.
EMOTION_DELTA_OVERRIDES: dict[str, float] = {
    "angry":     0.15,   # browDown fires on concentration / squinting
    "disgusted": 0.14,   # noseSneer fires on screen glare
    "contempt":  0.14,   # mouthLeft fires on asymmetric talking
    "sad":       0.10,   # mouthFrown fires on neutral resting face
    "fearful":   0.10,   # eyeWide fires on attentive listening
}

# Confidence caps per emotion, ordered by how well the configuration tracks the
# emotion's intensity (Durán & Fernández-Dols 2021: disgust r=.45, sadness .36,
# happiness .32, anger .18; surprise and fear not different from zero). Even the
# full prototype co-occurs with its emotion only ~13% of the time, so no
# configuration is read as an emotion with more than 0.50. Disgust stays low
# because noseSneer also fires on glare; contempt was never validated.
EMOTION_CONF_CAPS: dict[str, float] = {
    "happy":     0.50,
    "sad":       0.45,
    "disgusted": 0.35,
    "angry":     0.30,
    "fearful":   0.25,
    "surprised": 0.25,
    "contempt":  0.20,
}

# Share of each template's weight carried by mouth/jaw blendshapes. Speech moves
# the lower face, and expression recognition is less accurate on talking faces,
# so while the person speaks a reading keeps (1 - SPEAKING_DISCOUNT × share).
_LOWER_FACE_PREFIXES = ("mouth", "jaw")
SPEAKING_DISCOUNT: float = 0.5
LOWER_FACE_SHARE: dict[str, float] = {
    emotion: sum(w for k, w in weights.items() if k.startswith(_LOWER_FACE_PREFIXES)) / sum(weights.values())
    for emotion, weights in EMOTION_BLENDSHAPES.items()
}

# Stress blendshapes with weights (Ekman: AU4 = brow lowerer, AU17 = chin raiser)
STRESS_INDICATORS: dict[str, float] = {
    "browDownLeft":   1.0,
    "browDownRight":  1.0,
    "mouthPressLeft": 1.2,
    "mouthPressRight":1.2,
    "jawForward":     0.5,
    "jawLeft":        0.4,   # lateral jaw deviation = clenching/grinding tension
    "jawRight":       0.4,
    "eyeSquintLeft":  0.8,
    "eyeSquintRight": 0.8,
    "noseSneerLeft":  0.4,
    "noseSneerRight": 0.4,
}
# Facial region of each stress indicator (left/right count as one region).
_REGION_PREFIXES = ("brow", "mouth", "jaw", "eye", "nose")
STRESS_REGION: dict[str, str] = {
    key: next(p for p in _REGION_PREFIXES if key.startswith(p)) for key in STRESS_INDICATORS
}


def _weighted_blend_score(bs_mean: dict[str, float], weights: dict[str, float]) -> float:
    """Weighted average of blendshape values present in the window."""
    total_w = total_score = 0.0
    for key, w in weights.items():
        v = bs_mean.get(key, 0.0)
        total_score += v * w
        total_w += w
    return total_score / total_w if total_w > 0 else 0.0


_UPPER_FACE_PREFIXES = ("brow", "eye")


def _lower_face(bs: dict[str, float]) -> dict[str, float]:
    """Blendshapes without brow/eye channels (unreliable away from the neutral head pitch)."""
    return {k: v for k, v in bs.items() if not k.startswith(_UPPER_FACE_PREFIXES)}


def _blendshape_delta(current: dict[str, float], baseline: dict[str, float], key: str) -> float:
    """Deviation of a blendshape from its neutral baseline value."""
    return current.get(key, 0.0) - baseline.get(key, 0.0)


class FacialRuleEngine(BaseVideoRuleEngine):
    """
    Runs facial expression rules across all speakers.

    DSA: processes speakers sequentially, windows sequentially — O(S × W).
    Stateless between calls; all state lives in WindowFeatures + FacialBaseline.
    """

    AGENT_NAME = "video"

    # Thresholds (overridable via rule_config in Phase 3)
    EMOTION_DELTA_THRESHOLD  = 0.12   # min blendshape delta above neutral to fire (was 0.08)
    SMILE_DUCHENNE_THRESHOLD = 0.08   # min mouthSmile delta for Duchenne candidacy (was 0.05)
    CHEEK_DUCHENNE_THRESHOLD = 0.07   # min cheekSquint delta to confirm Duchenne (was 0.05)
    SMILE_SOCIAL_THRESHOLD   = 0.12   # higher bar for social smile (no eye crinkling) (was 0.08)
    # MediaPipe's cheekSquint stays at 0.000 even in broad grins (real call: all
    # 39 smiles ever stored, and stills of full smiles), so below this output
    # eye constriction is unmeasured — not absent.
    CHEEK_MIN_OUTPUT         = 0.01
    # Brow/eye blendshapes are compared with a neutral face at the person's
    # resting head pitch. Pitched further away, the mesh reads geometry as
    # expression: looking down at a desk (pitch +7-11° vs facing the camera)
    # read browDown 0.7-0.8 / eyeSquint 0.6-0.8 with no visible frown.
    HEAD_PITCH_LIMIT_DEG     = 8.0
    STRESS_THRESHOLD         = 0.35   # weighted stress score above which rule fires
    STRESS_HIGH_THRESHOLD    = 0.55
    STRESS_MIN_REGIONS       = 2      # tension must show in ≥2 regions (brow, mouth, jaw, eyes, nose)
    STRESS_REGION_MIN_DELTA  = 0.05   # an indicator this far above neutral marks its region
    ENGAGEMENT_HIGH          = 0.70   # combined score → high engagement (was 0.60)
    ENGAGEMENT_LOW           = 0.20   # combined score → low engagement
    ENGAGEMENT_Z             = 1.5    # …and this many spreads past the person's own median
    ENGAGEMENT_NORM_MIN_WINDOWS = 20  # fewer windows → absolute bands only
    ENGAGEMENT_MIN_SPREAD    = 0.02
    _eng_norm: Optional[tuple[float, float]] = None   # (median, spread) of the current speaker
    MIN_FACE_RATE            = 0.30   # skip window if face detected < 30% of frames
    MIN_SIGNAL_CONFIDENCE    = 0.18   # discard signals below this before storage

    def evaluate(
        self,
        windows_by_speaker: dict,
        baselines: dict,
        session_id: str = "",
        meeting_type: str = "general",
        video_quality: Optional[object] = None,
    ) -> list[dict]:
        signals: list[dict] = []
        for speaker_id, windows in windows_by_speaker.items():
            windows = sorted(windows, key=lambda x: x.window_start_ms)
            facial_bl, _, _ = baselines.get(
                speaker_id,
                (FacialBaseline(speaker_id=speaker_id), None, None),
            )
            cal_conf = facial_bl.calibration_confidence
            self._eng_norm = self._engagement_norm(
                [w for w in windows if w.face_detection_rate >= self.MIN_FACE_RATE
                 and w.blendshapes_mean and self._pose_ok(w, facial_bl)],
                facial_bl,
            )
            lower_face_bl = replace(
                facial_bl, blendshapes_neutral=_lower_face(facial_bl.blendshapes_neutral),
            )
            pose_limited = 0

            prev_w: Optional[WindowFeatures] = None
            for w in windows:
                if w.face_detection_rate < self.MIN_FACE_RATE:
                    prev_w = w
                    continue
                if not w.blendshapes_mean:
                    prev_w = w
                    continue

                self._current_w = w
                conf_mult = cal_conf * w.face_detection_rate

                # F-2: Skin tone confidence modifier (Buolamwini & Gebru 2018).
                # Lower face luminance → lower blendshape accuracy → reduce confidence.
                face_lum = getattr(w, "face_luminance", 0.5)
                if face_lum < 0.35:
                    conf_mult *= 0.85

                # Quality-adaptive: small faces admitted by the PRISTINE tier have
                # noisier blendshapes (no-op in every other tier).
                conf_mult *= self._face_quality_mult(w.face_box_area_mean, video_quality)

                # Head pitched away from the neutral pose: judge the face on
                # mouth/jaw/nose/cheek only.
                ew, ebl = w, facial_bl
                pose_ok = self._pose_ok(w, facial_bl)
                if not pose_ok:
                    ew = replace(w, blendshapes_mean=_lower_face(w.blendshapes_mean))
                    ebl = lower_face_bl
                    pose_limited += 1
                self._current_w = ew

                window_signals: list[dict] = []
                window_signals += self._rule_emotion(ew, ebl, speaker_id, conf_mult)
                window_signals += self._rule_smile(ew, ebl, speaker_id, conf_mult, prev_w)
                window_signals += self._rule_laughter(ew, ebl, speaker_id, conf_mult)
                window_signals += self._rule_stress(ew, ebl, speaker_id, conf_mult)
                if pose_ok:   # brow activity is one of its five factors
                    window_signals += self._rule_engagement(ew, ebl, speaker_id, conf_mult)
                window_signals += self._rule_valence_arousal(ew, ebl, speaker_id, conf_mult)
                window_signals += self._rule_lip_pursing(ew, ebl, speaker_id, conf_mult)

                signals += [
                    s for s in window_signals
                    if s is not None and s.get("confidence", 0) >= self.MIN_SIGNAL_CONFIDENCE
                ]
                prev_w = w
            if pose_limited:
                logger.info(
                    f"[{session_id}] {speaker_id}: {pose_limited} windows judged without brow/eye "
                    f"(head pitch > {self.HEAD_PITCH_LIMIT_DEG:.0f}° from neutral "
                    f"{facial_bl.head_pitch_mean:.1f}°)"
                )

        self._current_w = None
        self._eng_norm = None
        logger.info(f"[{session_id}] FacialRuleEngine: {len(signals)} signals")
        return signals

    def _pose_ok(self, w: WindowFeatures, bl: FacialBaseline) -> bool:
        """Head pitch close enough to the neutral face's for brow/eye comparisons."""
        return abs(w.head_pitch_mean - bl.head_pitch_mean) <= self.HEAD_PITCH_LIMIT_DEG

    # ── FACE-EMO-01 ───────────────────────────────────────────────────────────
    def _rule_emotion(
        self,
        w: WindowFeatures,
        bl: FacialBaseline,
        speaker_id: str,
        conf_mult: float,
    ) -> list[dict]:
        """
        Dominant emotion detection via blendshape-to-AU mapping.
        Fires when any emotion score exceeds EMOTION_DELTA_THRESHOLD above neutral.
        """
        scores: dict[str, float] = {}
        for emotion, weights in EMOTION_BLENDSHAPES.items():
            raw = _weighted_blend_score(w.blendshapes_mean, weights)
            baseline_raw = _weighted_blend_score(bl.blendshapes_neutral, weights)
            delta = raw - baseline_raw
            min_delta = EMOTION_DELTA_OVERRIDES.get(emotion, self.EMOTION_DELTA_THRESHOLD)
            if delta > min_delta:
                scores[emotion] = delta

        if not scores:
            return []

        dominant = max(scores, key=lambda e: scores[e])
        intensity = min(scores[dominant], 1.0)
        cap = EMOTION_CONF_CAPS.get(dominant, 0.20)
        confidence = min(intensity * conf_mult, cap)
        # After the cap: talking lowers the ceiling too, not just weak readings.
        if getattr(w, "is_speaking", False):
            confidence *= 1.0 - SPEAKING_DISCOUNT * LOWER_FACE_SHARE.get(dominant, 0.0)

        return [self._make_signal(
            rule_id="FACE-EMO-01",
            signal_type="facial_emotion",
            speaker_id=speaker_id,
            value=round(intensity, 4),
            value_text=dominant,
            confidence=confidence,
            window_start_ms=w.window_start_ms,
            window_end_ms=w.window_end_ms,
            metadata={
                "emotion_scores": {e: round(s, 4) for e, s in scores.items()},
                "face_detection_rate": w.face_detection_rate,
                "is_speaking": bool(getattr(w, "is_speaking", False)),
            },
        )]

    # ── FACE-SMILE-01 ─────────────────────────────────────────────────────────
    def _rule_smile(
        self,
        w: WindowFeatures,
        bl: FacialBaseline,
        speaker_id: str,
        conf_mult: float,
        prev_window: Optional[WindowFeatures] = None,
    ) -> list[dict]:
        """
        Smile with vs without eye constriction (AU6 proxy: cheekSquint).
        The "duchenne" label means only that the eyes crinkle — a stronger
        smile, NOT a more genuine one: posed smiles show it about as often as
        spontaneous ones (Krumhuber & Manstead 2009) and it adds little about
        felt enjoyment beyond intensity (Girard et al. 2021). Symmetry is kept
        as descriptive metadata only (no posed/spontaneous difference — Schmidt
        et al. 2006). Onset speed is not measured: onsets last ~0.6 s, which
        consecutive 2 s window means cannot resolve.
        """
        smile_left  = _blendshape_delta(w.blendshapes_mean, bl.blendshapes_neutral, "mouthSmileLeft")
        smile_right = _blendshape_delta(w.blendshapes_mean, bl.blendshapes_neutral, "mouthSmileRight")
        smile_delta = (smile_left + smile_right) / 2.0

        cheek_delta = (
            _blendshape_delta(w.blendshapes_mean, bl.blendshapes_neutral, "cheekSquintLeft")
            + _blendshape_delta(w.blendshapes_mean, bl.blendshapes_neutral, "cheekSquintRight")
        ) / 2.0

        if smile_delta < self.SMILE_DUCHENNE_THRESHOLD:
            return []

        asymmetry = abs(smile_left - smile_right) / max(smile_delta, 0.05)
        cheek_output = max(
            w.blendshapes_mean.get("cheekSquintLeft", 0.0), w.blendshapes_mean.get("cheekSquintRight", 0.0),
        )
        measured = cheek_output >= self.CHEEK_MIN_OUTPUT
        eye_constriction: Optional[bool] = cheek_delta >= self.CHEEK_DUCHENNE_THRESHOLD if measured else None

        if eye_constriction:
            smile_type = "duchenne"
            confidence = min(smile_delta * 0.8 * conf_mult, 0.65)
        elif smile_delta >= self.SMILE_SOCIAL_THRESHOLD:
            # "social" claims no eye constriction — only when it was measurable
            smile_type = "social" if measured else "smile"
            confidence = min(smile_delta * 0.5 * conf_mult, 0.60)
        else:
            return []

        return [self._make_signal(
            rule_id="FACE-SMILE-01",
            signal_type="smile_type",
            speaker_id=speaker_id,
            value=round(smile_delta, 4),
            value_text=smile_type,
            confidence=confidence,
            window_start_ms=w.window_start_ms,
            window_end_ms=w.window_end_ms,
            metadata={
                "smile_delta":        round(smile_delta, 4),
                "cheek_delta":        round(cheek_delta, 4),
                "asymmetry":          round(asymmetry, 3),
                "eye_constriction":   eye_constriction,
            },
        )]

    # ── FACE-STRESS-01 ────────────────────────────────────────────────────────
    def _rule_stress(
        self,
        w: WindowFeatures,
        bl: FacialBaseline,
        speaker_id: str,
        conf_mult: float,
    ) -> list[dict]:
        """
        Facial stress via weighted brow/jaw/eye tension indicators: the weighted
        mean delta-from-baseline of the indicators that rose, only when tension
        shows in at least STRESS_MIN_REGIONS facial regions. One region alone
        (lowered brows are also concentration and effort — AU4 is not specific)
        used to score as full stress.
        """
        stress_score = 0.0
        weight_sum = 0.0
        indicator_hits: dict[str, float] = {}
        regions: set[str] = set()

        for key, weight in STRESS_INDICATORS.items():
            delta = _blendshape_delta(w.blendshapes_mean, bl.blendshapes_neutral, key)
            if delta > 0:
                stress_score += delta * weight
                weight_sum += weight
                indicator_hits[key] = round(delta, 4)
                if delta >= self.STRESS_REGION_MIN_DELTA:
                    regions.add(STRESS_REGION[key])

        if weight_sum == 0 or len(regions) < self.STRESS_MIN_REGIONS:
            return []

        normalised = stress_score / weight_sum
        if normalised < self.STRESS_THRESHOLD:
            return []

        label = "high_facial_stress" if normalised >= self.STRESS_HIGH_THRESHOLD else "moderate_facial_stress"
        # AU23/24 (lip tightening) have F1 ≈ 40-55% in webcam conditions — cap lowered
        # from 0.55 to 0.38 per RESEARCH.md (FACE-STRESS-01 note)
        confidence = min(normalised * conf_mult, 0.38)

        return [self._make_signal(
            rule_id="FACE-STRESS-01",
            signal_type="facial_stress",
            speaker_id=speaker_id,
            value=round(normalised, 4),
            value_text=label,
            confidence=confidence,
            window_start_ms=w.window_start_ms,
            window_end_ms=w.window_end_ms,
            metadata={"indicators": indicator_hits},
        )]

    # ── FACE-ENG-01 ───────────────────────────────────────────────────────────
    def _rule_engagement(
        self,
        w: WindowFeatures,
        bl: FacialBaseline,
        speaker_id: str,
        conf_mult: float,
    ) -> list[dict]:
        """
        5-factor engagement composite (F-5, Whitehill 2014) — see
        _engagement_factors. A window is low / high only when it is past the
        absolute band AND unusual for this person (beyond their own median ±
        ENGAGEMENT_Z spread, set per speaker in evaluate()). Several factors
        measure distance from the person's normal, so on their own they label
        a person's ordinary behaviour "low engagement".
        """
        factors = self._engagement_factors(w, bl)
        combined = factors["combined"]
        centre, spread = self._eng_norm or (None, None)

        if combined >= self.ENGAGEMENT_HIGH and (
            centre is None or combined >= centre + self.ENGAGEMENT_Z * spread
        ):
            label = "high_engagement"
            confidence = min(combined * conf_mult, 0.65)
        elif combined <= self.ENGAGEMENT_LOW and (
            centre is None or combined <= centre - self.ENGAGEMENT_Z * spread
        ):
            label = "low_engagement"
            confidence = min((1.0 - combined) * conf_mult * 0.7, 0.55)
        else:
            return []

        return [self._make_signal(
            rule_id="FACE-ENG-01",
            signal_type="facial_engagement",
            speaker_id=speaker_id,
            value=round(combined, 4),
            value_text=label,
            confidence=confidence,
            window_start_ms=w.window_start_ms,
            window_end_ms=w.window_end_ms,
            metadata={
                "f1_pose_variance":  round(factors["f1"], 4),
                "f2_expressivity":   round(factors["f2"], 4),
                "f3_smile":          round(factors["f3"], 4),
                "f4_brow_activity":  round(factors["f4"], 4),
                "f5_face_visible":   round(factors["f5"], 4),
                "person_median":     None if centre is None else round(centre, 4),
            },
        )]

    def _engagement_norm(self, windows: list[WindowFeatures], bl: FacialBaseline) -> Optional[tuple[float, float]]:
        """(median, MAD-σ) of this person's composites, or None with too few windows."""
        values = [self._engagement_factors(w, bl)["combined"] for w in windows]
        if len(values) < self.ENGAGEMENT_NORM_MIN_WINDOWS:
            return None
        arr = np.asarray(values, dtype=np.float64)
        centre = float(np.median(arr))
        spread = max(1.4826 * float(np.median(np.abs(arr - centre))), self.ENGAGEMENT_MIN_SPREAD)
        return centre, spread

    def _engagement_factors(self, w: WindowFeatures, bl: FacialBaseline) -> dict:
        """
          F1 head-pose variance (0.30) — proxy for AU activity / animated response
          F2 blendshape expressivity (0.25) — overall facial animation
          F3 smile presence (0.20) — mouthSmile mean as smile-frequency proxy
          F4 brow movement (0.15) — browDown/browInnerUp delta from neutral
          F5 face visible % (0.10) — proxy for screen-facing orientation
        """
        # F1: head-pose variance normalised to 0-1 (max meaningful delta ≈ 30°²)
        pose_var_delta = w.head_pose_variance - bl.head_pose_variance_baseline
        f1_pose = max(0.0, min(abs(pose_var_delta) / 30.0, 1.0))

        # F2: blendshape expressivity (std across all blendshapes)
        f2_express = (
            sum(w.blendshapes_std.values()) / len(w.blendshapes_std)
            if w.blendshapes_std else 0.0
        )

        # F3: smile presence (0.3 mean = 1.0 normalised)
        smile_mean = (
            w.blendshapes_mean.get("mouthSmileLeft", 0.0)
            + w.blendshapes_mean.get("mouthSmileRight", 0.0)
        ) / 2.0
        f3_smile = min(smile_mean / 0.3, 1.0)

        # F4: brow activity delta from neutral (more brow movement = more reactive)
        # browOuterUpLeft/Right captures "interested/curious" raise; browInnerUp captures concern
        brow_activity = (
            abs(_blendshape_delta(w.blendshapes_mean, bl.blendshapes_neutral, "browDownLeft"))
            + abs(_blendshape_delta(w.blendshapes_mean, bl.blendshapes_neutral, "browDownRight"))
            + abs(_blendshape_delta(w.blendshapes_mean, bl.blendshapes_neutral, "browInnerUp"))
            + abs(_blendshape_delta(w.blendshapes_mean, bl.blendshapes_neutral, "browOuterUpLeft"))
            + abs(_blendshape_delta(w.blendshapes_mean, bl.blendshapes_neutral, "browOuterUpRight"))
        ) / 5.0
        f4_brow = min(brow_activity / 0.15, 1.0)

        # F5: face detection rate as screen-facing proxy
        f5_visible = w.face_detection_rate

        combined = (
            0.30 * f1_pose
            + 0.25 * f2_express
            + 0.20 * f3_smile
            + 0.15 * f4_brow
            + 0.10 * f5_visible
        )
        return {"f1": f1_pose, "f2": f2_express, "f3": f3_smile,
                "f4": f4_brow, "f5": f5_visible, "combined": combined}

    # ── FACE-VA-01 ────────────────────────────────────────────────────────────
    def _rule_valence_arousal(
        self,
        w: WindowFeatures,
        bl: FacialBaseline,
        speaker_id: str,
        conf_mult: float,
    ) -> list[dict]:
        """
        2D valence–arousal space classification.
        Valence:  mouthSmile - mouthFrown - browDown (positive to negative)
        Arousal:  eyeWide + jawOpen (low to high energy)
        """
        def delta(key: str) -> float:
            return _blendshape_delta(w.blendshapes_mean, bl.blendshapes_neutral, key)

        valence = (
            (delta("mouthSmileLeft") + delta("mouthSmileRight")) / 2.0
            - (delta("mouthFrownLeft") + delta("mouthFrownRight")) / 2.0
            - (delta("browDownLeft") + delta("browDownRight")) / 2.0
        )
        arousal = (
            (delta("eyeWideLeft") + delta("eyeWideRight")) / 2.0
            + delta("jawOpen") * 0.5
        )

        valence = max(-1.0, min(valence, 1.0))
        arousal = max(0.0, min(arousal, 1.0))

        if abs(valence) < 0.10 and arousal < 0.08:
            return []

        if valence > 0.05:
            v_label = "positive"
        elif valence < -0.05:
            v_label = "negative"
        else:
            v_label = "neutral"

        if arousal > 0.25:
            a_label = "high"
        elif arousal > 0.10:
            a_label = "moderate"
        else:
            a_label = "low"

        label = f"{v_label}_{a_label}"
        magnitude = math.sqrt(valence ** 2 + arousal ** 2)
        confidence = min(magnitude * 0.6 * conf_mult, 0.65)

        return [self._make_signal(
            rule_id="FACE-VA-01",
            signal_type="valence_arousal",
            speaker_id=speaker_id,
            value=round(valence, 4),
            value_text=label,
            confidence=confidence,
            window_start_ms=w.window_start_ms,
            window_end_ms=w.window_end_ms,
            metadata={
                "valence": round(valence, 4),
                "arousal": round(arousal, 4),
            },
        )]

    # ── FACE-LIPS-01: Lip pursing ─────────────────────────────────────────────
    def _rule_lip_pursing(
        self,
        w: WindowFeatures,
        bl: FacialBaseline,
        speaker_id: str,
        conf_mult: float,
    ) -> list[dict]:
        """
        FACE-LIPS-01: Elevated mouthPucker while NOT speaking and NOT smiling.
        Only meaningful when lips are pursed during listening — during speech it
        is normal articulation. Pease 2004: pursed lips often signal disagreement
        the speaker is not voicing.
        """
        mouth_pucker = w.blendshapes_mean.get("mouthPucker", 0.0)
        mouth_smile = (
            w.blendshapes_mean.get("mouthSmileLeft", 0.0)
            + w.blendshapes_mean.get("mouthSmileRight", 0.0)
        ) / 2.0

        baseline_pucker = bl.blendshapes_neutral.get("mouthPucker", 0.05)
        delta = mouth_pucker - baseline_pucker

        if delta < 0.18:
            return []
        if mouth_pucker < 0.22:
            return []
        pucker_std = w.blendshapes_std.get("mouthPucker", 0.0)
        if pucker_std > 0.08:
            return []
        if mouth_smile > 0.15:
            return []
        if getattr(w, "is_speaking", True):
            return []

        confidence = min(delta * 2.0 * conf_mult, 0.45)
        return [self._make_signal(
            rule_id="FACE-LIPS-01",
            signal_type="lip_pursing",
            speaker_id=speaker_id,
            value=round(delta, 4),
            value_text="suppressed_disagreement",
            confidence=confidence,
            window_start_ms=w.window_start_ms,
            window_end_ms=w.window_end_ms,
            metadata={
                "mouth_pucker": round(mouth_pucker, 4),
                "baseline_pucker": round(baseline_pucker, 4),
                "delta": round(delta, 4),
                "is_listening": not getattr(w, "is_speaking", True),
            },
        )]

    # ── FACE-LAUGH-01: Laughter detection ────────────────────────────────────
    def _rule_laughter(
        self,
        w: WindowFeatures,
        bl: FacialBaseline,
        speaker_id: str,
        conf_mult: float,
    ) -> list[dict]:
        """
        FACE-LAUGH-01: Laughter via rapid jawOpen oscillation + smile + eye crinkle.
        At 5 fps each frame is 200ms — true micro-laughter bursts are unresolvable, but
        sustained laughter within a 2s window leaves high jawOpen std (oscillating jaw)
        combined with elevated smile and cheekSquint (Duchenne eye crinkle = genuine).
        Ekman 2003: genuine amusement requires both AU6 (cheekSquint) and AU12 (mouthSmile).
        """
        if not getattr(w, "is_speaking", True):
            return []

        bs      = w.blendshapes_mean
        bs_std  = w.blendshapes_std
        bl_bs   = bl.blendshapes_neutral

        jaw_std  = bs_std.get("jawOpen", 0.0)
        jaw_mean = bs.get("jawOpen", 0.0)

        # Oscillating jaw (std > 0.06) + open jaw (mean > 0.08) = laugh-like movement
        if jaw_std < 0.06 or jaw_mean < 0.08:
            return []

        smile_mean  = (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)) / 2.0
        smile_base  = (bl_bs.get("mouthSmileLeft", 0.0) + bl_bs.get("mouthSmileRight", 0.0)) / 2.0
        smile_delta = smile_mean - smile_base
        if smile_delta < 0.10:
            return []

        cheek_delta = (
            (bs.get("cheekSquintLeft",  0.0) - bl_bs.get("cheekSquintLeft",  0.0)) +
            (bs.get("cheekSquintRight", 0.0) - bl_bs.get("cheekSquintRight", 0.0))
        ) / 2.0

        # Eye constriction marks intensity, not sincerity (see _rule_smile);
        # the label key is kept for compatibility.
        is_genuine = cheek_delta >= self.CHEEK_DUCHENNE_THRESHOLD
        label      = "genuine_laughter" if is_genuine else "open_mouth_smile"
        cap        = 0.65 if is_genuine else 0.50
        confidence = min((jaw_std * 0.5 + smile_delta * 0.5) * conf_mult, cap)

        return [self._make_signal(
            rule_id="FACE-LAUGH-01",
            signal_type="laughter",
            speaker_id=speaker_id,
            value=round(jaw_std, 4),
            value_text=label,
            confidence=confidence,
            window_start_ms=w.window_start_ms,
            window_end_ms=w.window_end_ms,
            metadata={
                "jaw_open_std":  round(jaw_std, 4),
                "jaw_open_mean": round(jaw_mean, 4),
                "smile_delta":   round(smile_delta, 4),
                "cheek_delta":   round(cheek_delta, 4),
                "is_genuine":    is_genuine,
            },
        )]
