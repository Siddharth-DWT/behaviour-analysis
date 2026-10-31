"""
Batch III — whole-session robust voice baseline and speaker-relative (z) gates.
"""
import numpy as np
import pytest

from services.voiceAgent.calibration import CalibrationModule
from services.voiceAgent.rules import VoiceRuleEngine
from shared.models.signals import SpeakerBaseline

RNG = np.random.default_rng(7)


def _window(f0=120.0, energy=-22.0, rate=160.0, f0_var=400.0, jitter=1.0):
    return {"f0_mean": f0, "f0_variance": f0_var, "energy_rms_db": energy,
            "speech_rate_wpm": rate, "jitter_local_pct": jitter, "shimmer_local_pct": 4.0,
            "hnr_db": 12.0, "filler_rate_pct": 0.0, "pause_ratio": 0.1,
            "energy_dynamic_range_db": 20.0, "speaking_time_sec": 4.0}


def _call(n_quiet=36, n_main=300):
    """A meeting whose first ~90 s (greetings) is 6 dB quieter and slower than the rest."""
    quiet = [_window(energy=-28 + RNG.normal(0, 1), rate=120 + RNG.normal(0, 10)) for _ in range(n_quiet)]
    main = [_window(energy=-22 + RNG.normal(0, 2), rate=165 + RNG.normal(0, 25),
                    f0=120 + RNG.normal(0, 10), f0_var=400 * RNG.lognormal(0, 0.4)) for _ in range(n_main)]
    return quiet + main


def test_session_baseline_is_the_whole_call_not_the_greetings():
    feats = _call()
    session = CalibrationModule().build_baseline("Speaker_0", "s", feats)
    opening = CalibrationModule().build_baseline("Speaker_0", "s", feats, mode="opening")
    assert session.energy_rms_db == pytest.approx(-22, abs=1.0)
    assert opening.energy_rms_db == pytest.approx(-28, abs=1.0)
    assert session.energy_rms_std == pytest.approx(2.2, abs=1.0)


def test_octave_errors_do_not_enter_the_pitch_baseline_or_fire_pitch_rules():
    feats = [_window(f0=120 + RNG.normal(0, 5)) for _ in range(60)] + [_window(f0=250.0)] * 6
    b = CalibrationModule().build_baseline("Speaker_0", "s", feats)
    assert b.f0_mean == pytest.approx(120, abs=3) and b.f0_std < 10
    assert VoiceRuleEngine()._rule_pitch_01(_window(f0=250.0), b) is None


def test_ordinary_windows_of_a_loud_fast_meeting_are_not_aggressive():
    feats = _call()
    eng = VoiceRuleEngine()
    b_session = CalibrationModule().build_baseline("Speaker_0", "s", feats)
    b_opening = CalibrationModule().build_baseline("Speaker_0", "s", feats, mode="opening")
    main = feats[36:]
    agg_session = sum(1 for w in main if eng._rule_tone_aggressive(w, b_session))
    agg_opening = sum(1 for w in main if eng._rule_tone_aggressive(w, b_opening))
    assert agg_session / len(main) < 0.05
    assert agg_opening > agg_session            # the old greetings baseline flags far more


def test_a_genuinely_unusual_window_still_fires():
    b = CalibrationModule().build_baseline("Speaker_0", "s", _call())
    loud_fast = _window(energy=b.energy_rms_db + 4 * b.energy_rms_std,
                        rate=b.speech_rate_wpm * 1.6, f0=120)
    assert VoiceRuleEngine()._rule_tone_aggressive(loud_fast, b) is not None


def test_cue_must_be_unusual_for_this_speaker():
    b = SpeakerBaseline(speaker_id="Speaker_0")
    b.f0_mean, b.f0_std = 120.0, 10.0
    b.speech_rate_wpm, b.speech_rate_std = 160.0, 40.0        # a naturally variable talker
    w = _window(rate=200.0)                                   # +25% but only 1.0σ
    assert VoiceRuleEngine()._rule_rate_01(w, b) is None
    w = _window(rate=230.0)                                   # +44%, 1.75σ
    assert VoiceRuleEngine()._rule_rate_01(w, b)["classification"] == "rate_elevated"


def test_unknown_spread_falls_back_to_research_thresholds():
    b = SpeakerBaseline(speaker_id="Speaker_0")
    b.f0_mean, b.f0_std = 120.0, 10.0
    b.speech_rate_wpm = 160.0                                  # no rate spread known
    assert VoiceRuleEngine()._rule_rate_01(_window(rate=200.0), b) is not None   # +25% ≥ 20%


def test_jitter_judged_against_the_speaker_not_an_absolute_2_percent():
    feats = [_window(jitter=3.0 + RNG.normal(0, 0.3)) for _ in range(80)]   # compressed-call jitter
    b = CalibrationModule().build_baseline("Speaker_0", "s", feats)
    eng = VoiceRuleEngine()
    nervous = sum(1 for w in feats if (eng._rule_tone(w, b) or {}).get("tone") == "nervous")
    assert nervous == 0
