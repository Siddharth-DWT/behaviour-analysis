# services/voiceAgent/calibration.py
"""
NEXUS Voice Agent - Calibration Module
Implements VOICE-CAL-01: Per-Speaker Baseline Calibration.

Research basis:
  - Goldman-Eisler (1968): articulation rate is stable within individuals
  - Laukka et al. (2011): speaker adaptation dramatically improves emotion classification
  - All stress/emotion research uses within-subject comparisons, not absolute thresholds

Two baseline modes:
  "session" (uploaded recordings) — median and robust spread over ALL of the
      speaker's windows. The whole call is available, and the opening minute
      (greetings, small talk) is quieter and slower than the rest of a meeting:
      a first-90-s baseline made 80% of later windows read as aggressive /
      nervous. With the session median a window is flagged only when it is
      unusual for this speaker over the call.
  "opening" (future live calls) — the first N windows, median-based.
Rule detections are deviations from the baseline, judged in units of the
speaker's own spread (z-scores) on top of the research % thresholds.
"""
import numpy as np
from typing import Optional
import logging

from shared.models.signals import SpeakerBaseline

logger = logging.getLogger("nexus.voice.calibration")

# How many feature windows to use for calibration
# With 5s windows and 2.5s hop, 180s of speech ≈ 72 windows
CALIBRATION_MIN_WINDOWS = 5    # Minimum windows needed
CALIBRATION_TARGET_WINDOWS = 36  # ~90 seconds of speech at 2.5s hop ("opening" mode)
MAD_TO_SIGMA = 1.4826            # MAD → σ for normally distributed data
OCTAVE_RATIO = 2.0               # f0 > 2× or < ½× the median = pitch-tracker octave error


def _robust(values: list[float]) -> tuple[float, float]:
    """(median, 1.4826·MAD) — resistant to the outlier windows rules look for."""
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    return med, float(MAD_TO_SIGMA * np.median(np.abs(arr - med)))


def _sparse(values: list[float]) -> tuple[float, float]:
    """(mean, σ) for count-like features that are 0 in most windows (median would be 0)."""
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr))


class CalibrationModule:
    """
    Builds per-speaker baselines — the speaker's typical value and spread for
    each acoustic feature. All analysis is expressed as deviation from it.
    """

    def build_baseline(
        self,
        speaker_id: str,
        session_id: str,
        features_list: list[dict],
        max_windows: int = CALIBRATION_TARGET_WINDOWS,
        transcript_speech_sec: float = 0.0,
        mode: str = "session",
    ) -> SpeakerBaseline:
        """
        Build a speaker baseline.

        Args:
            speaker_id: Speaker identifier
            session_id: Session identifier
            features_list: List of feature dicts from VoiceFeatureExtractor
            max_windows: Windows used in "opening" mode
            transcript_speech_sec: Total speaking time from transcript segments.
                Used as a floor for speech_seconds so that calibration confidence
                isn't penalised by short windows skipped during feature extraction.
            mode: "session" — all windows (uploaded recordings);
                  "opening" — first max_windows windows (live calls).

        Returns:
            SpeakerBaseline with typical values, spreads and confidence
        """
        cal_features = features_list if mode == "session" else features_list[:max_windows]
        
        if len(cal_features) == 0:
            logger.warning(f"No calibration data for {speaker_id}")
            baseline = SpeakerBaseline(speaker_id=speaker_id, session_id=session_id)
            baseline.calibration_confidence = 0.1
            return baseline

        if len(cal_features) < CALIBRATION_MIN_WINDOWS:
            logger.warning(
                f"Limited data for {speaker_id}: "
                f"{len(cal_features)} windows (ideal {CALIBRATION_MIN_WINDOWS}) — "
                f"using available data with reduced confidence"
            )
            # Continue below — use whatever data is available, confidence will be low
        
        baseline = SpeakerBaseline(speaker_id=speaker_id, session_id=session_id)

        # ── Pitch baseline ──
        # Pitch-tracker octave errors (f0 doubled/halved) are dropped before the
        # statistics; they produced "+339% pitch" windows.
        voiced = [f for f in cal_features if f.get("f0_mean", 0) > 0]
        if voiced:
            f0_med = float(np.median([f["f0_mean"] for f in voiced]))
            voiced = [
                f for f in voiced
                if f0_med / OCTAVE_RATIO <= f["f0_mean"] <= f0_med * OCTAVE_RATIO
            ]
            baseline.f0_mean, baseline.f0_std = _robust([f["f0_mean"] for f in voiced])
            baseline.f0_variance, baseline.f0_variance_std = _robust(
                [f["f0_variance"] for f in voiced if f.get("f0_variance", 0) > 0]
            )

        # ── Speech rate baseline ──
        baseline.speech_rate_wpm, baseline.speech_rate_std = _robust(
            [f["speech_rate_wpm"] for f in cal_features if f.get("speech_rate_wpm", 0) > 30]
        )

        # ── Energy baseline ──
        baseline.energy_rms_db, baseline.energy_rms_std = _robust(
            [f["energy_rms_db"] for f in cal_features if f.get("energy_rms_db", 0) != 0]
        )
        baseline.energy_dynamic_range_db, baseline.energy_range_std = _robust(
            [f["energy_dynamic_range_db"] for f in cal_features if f.get("energy_dynamic_range_db", 0) > 0]
        )

        # ── Voice quality baselines ──
        baseline.jitter_pct, baseline.jitter_std = _robust(
            [f["jitter_local_pct"] for f in cal_features if f.get("jitter_local_pct", 0) > 0]
        )
        baseline.shimmer_pct, baseline.shimmer_std = _robust(
            [f["shimmer_local_pct"] for f in cal_features if f.get("shimmer_local_pct", 0) > 0]
        )
        baseline.hnr_db, baseline.hnr_std = _robust(
            [f["hnr_db"] for f in cal_features if f.get("hnr_db", 0) != 0]
        )

        # ── Filler rate + pause ratio (sparse: mean/σ, a median would be 0) ──
        baseline.filler_rate_pct, baseline.filler_rate_std = _sparse(
            [f["filler_rate_pct"] for f in cal_features if "filler_rate_pct" in f]
        )
        baseline.pause_ratio_pct, baseline.pause_ratio_std = _sparse(
            [f["pause_ratio"] for f in cal_features if "pause_ratio" in f]
        )

        # ── Compute speaking time and calibration confidence ──
        # Use transcript-derived speaking time as floor so that short windows
        # skipped by the feature extractor (<300ms) don't undercount speech.
        total_speaking = sum(f.get("speaking_time_sec", 0) for f in cal_features)
        baseline.speech_seconds = max(total_speaking, transcript_speech_sec)
        baseline.sample_count = len(cal_features)
        baseline.update_confidence()
        
        logger.info(
            f"Baseline ({mode}) for {speaker_id}: "
            f"F0={baseline.f0_mean:.1f}±{baseline.f0_std:.1f}Hz, "
            f"rate={baseline.speech_rate_wpm:.0f}wpm, "
            f"energy={baseline.energy_rms_db:.1f}dB, "
            f"jitter={baseline.jitter_pct:.2f}%, "
            f"fillers={baseline.filler_rate_pct:.2f}%, "
            f"from {baseline.speech_seconds:.0f}s speech → "
            f"confidence={baseline.calibration_confidence:.2f}"
        )
        
        return baseline
    
    @staticmethod
    def compute_delta(current_value: float, baseline_value: float) -> float:
        """
        Compute percentage deviation from baseline.
        Returns: (current - baseline) / baseline as a fraction.
        E.g., 0.15 means 15% above baseline.
        """
        if baseline_value == 0:
            return 0.0
        return (current_value - baseline_value) / abs(baseline_value)
    
    @staticmethod
    def compute_sigma(current_value: float, baseline_mean: float, baseline_std: float) -> float:
        """
        Compute how many standard deviations from baseline.
        Returns: number of standard deviations (signed).
        """
        if baseline_std == 0:
            return 0.0
        return (current_value - baseline_mean) / baseline_std
    
    @staticmethod
    def normalise_delta_to_01(delta: float, max_delta: float = 1.0) -> float:
        """
        Normalise a delta value to 0-1 range.
        0 = no change from baseline
        1 = max_delta or more deviation
        """
        return min(abs(delta) / max_delta, 1.0)
