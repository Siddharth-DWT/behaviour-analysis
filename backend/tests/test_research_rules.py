"""
Research-driven rule corrections (rules_research_full_2026-10-31.json): fused
confidence bounded by its inputs, no single weak cue becomes concealment,
prosody-only arousal, speaker-relative tone, pair-relative reply gaps,
interruption ≠ overlap, expression (not emotion) wording, speaking-aware face
and head rules, synchrony against chance, whole-session video baselines.
"""
import numpy as np
import pytest

from services.conversation_agent.feature_extractor import ConversationFeatureExtractor
from services.conversation_agent.rules import ConversationRuleEngine
from services.fusion_agent.compound_patterns import CompoundPatternEngine
from services.fusion_agent.confidence import DECEPTION_CAP, FUSION_GAIN, bounded
from services.fusion_agent.narrative import _expression, _relative_arousal
from services.fusion_agent.rules import FusionRuleEngine
from services.video_agent.body_rules import BodyRuleEngine
from services.video_agent.calibration import BodyBaseline, FacialBaseline, VideoCalibrationModule
from services.video_agent.facial_rules import EMOTION_CONF_CAPS, FacialRuleEngine
from services.video_agent.feature_extractor import WindowFeatures
from services.voiceAgent.calibration import CalibrationModule
from services.voiceAgent.rules import VoiceRuleEngine
from shared.utils.interruptions import is_interruption

RNG = np.random.default_rng(11)


def _sig(agent, st, vt="", conf=0.5, value=0.5, start=0, end=10_000, rule_id=""):
    return {"agent": agent, "signal_type": st, "value_text": vt, "confidence": conf,
            "value": value, "window_start_ms": start, "window_end_ms": end,
            "metadata": {"rule_id": rule_id} if rule_id else {}}


# ── Fusion confidence policy ─────────────────────────────────────────────────

def test_fused_confidence_never_exceeds_strongest_input_plus_gain():
    inputs = [_sig("voice", "x", conf=0.40), _sig("video", "y", conf=0.30)]
    assert bounded(0.80, inputs) == pytest.approx(0.40 + FUSION_GAIN)
    assert bounded(0.20, inputs) == pytest.approx(0.20)                 # never raised
    assert bounded(0.80, inputs, cap=DECEPTION_CAP) == pytest.approx(0.45)
    assert bounded(0.80, [_sig("voice", "x", conf=0.9)], cap=DECEPTION_CAP) == DECEPTION_CAP


def test_weak_facial_emotion_cannot_produce_masking():
    # Session 4d13861e: an average voice tone + 0.20 "angry" (a concentrating brow)
    # produced "masking" and "forced positivity".
    tone = _sig("voice", "tone_classification", "confident", conf=0.55)
    weak_face = _sig("video", "facial_emotion", "angry", conf=0.20, rule_id="FACE-EMO-01")
    out = FusionRuleEngine().evaluate("Speaker_0", [tone], [], [weak_face], 0, 10_000)
    assert not [s for s in out if s["signal_type"] == "tone_face_masking"]
    assert not [s for s in out if s["value_text"] == "voice_positive_face_negative"]


def test_masking_is_no_surer_than_its_weaker_reading_and_capped():
    tone = _sig("voice", "tone_classification", "confident", conf=0.55)
    face = _sig("video", "facial_emotion", "sad", conf=0.40, rule_id="FACE-EMO-01")
    out = FusionRuleEngine().evaluate("Speaker_0", [tone], [], [face], 0, 10_000)
    masking = [s for s in out if s["signal_type"] == "tone_face_masking"]
    assert masking and masking[0]["confidence"] <= 0.40 + 1e-9


def test_every_pairwise_output_is_bounded_by_its_inputs():
    voice = [_sig("voice", "filler_detection", "filler_spike", conf=0.30, value=0.8)]
    video = [_sig("video", "gaze_direction_shift", "looking_away", conf=0.25, rule_id="GAZE-DIR-01"),
             _sig("video", "gaze_direction_shift", "looking_away", conf=0.25, rule_id="GAZE-DIR-01",
                  start=3000, end=5000)]
    out = FusionRuleEngine().evaluate("Speaker_0", voice, [], video, 0, 10_000)
    load = [s for s in out if s["signal_type"] == "cognitive_load"]
    assert load and load[0]["confidence"] <= 0.30 + FUSION_GAIN + 1e-9


def test_compound_state_does_not_gain_confidence_from_cue_count():
    sigs = [
        _sig("video", "body_lean", "forward_lean", conf=0.30, rule_id="BODY-LEAN-01"),
        _sig("video", "screen_contact", "sustained_eye_contact", conf=0.30, rule_id="GAZE-CONTACT-01"),
        _sig("video", "head_nod", conf=0.30, rule_id="BODY-HEAD-01"),
        _sig("voice", "tone_classification", "warm", conf=0.30),
        _sig("video", "attention_level", "high_attention", conf=0.30, rule_id="GAZE-ATT-01"),
    ]
    out = CompoundPatternEngine().evaluate("Speaker_0", [], [], sigs, [], 0, 10_000)
    eng = [s for s in out if s["signal_type"] == "genuine_engagement"]
    assert eng and eng[0]["confidence"] <= 0.30 + FUSION_GAIN + 1e-9


# ── Voice ────────────────────────────────────────────────────────────────────

def _window(f0=120.0, energy=-22.0, rate=160.0, f0_var=400.0, jitter=1.0, hnr=12.0, shimmer=4.0):
    return {"f0_mean": f0, "f0_variance": f0_var, "energy_rms_db": energy,
            "speech_rate_wpm": rate, "jitter_local_pct": jitter, "shimmer_local_pct": shimmer,
            "hnr_db": hnr, "filler_rate_pct": 0.0, "pause_ratio": 0.1,
            "energy_dynamic_range_db": 20.0, "speaking_time_sec": 4.0}


def _baseline():
    feats = [_window(f0=120 + RNG.normal(0, 8), energy=-22 + RNG.normal(0, 2),
                     rate=160 + RNG.normal(0, 20), f0_var=400 * RNG.lognormal(0, 0.3),
                     jitter=1.0 + RNG.normal(0, 0.2)) for _ in range(200)]
    return CalibrationModule().build_baseline("Speaker_0", "s", feats)


def test_arousal_score_ignores_voice_quality_proxies():
    eng, b = VoiceRuleEngine(), _baseline()
    plain = eng._rule_stress_01(_window(), b)["score"]
    noisy = eng._rule_stress_01(_window(jitter=5.0, hnr=2.0, shimmer=20.0), b)["score"]
    assert noisy == pytest.approx(plain)
    assert eng._rule_stress_01(_window(f0=150.0, energy=-16.0), b)["score"] > plain


def test_an_average_window_is_neither_confident_nor_warm():
    eng, b = VoiceRuleEngine(), _baseline()
    ordinary = _window(f0=b.f0_mean * 0.99, rate=b.speech_rate_wpm, f0_var=b.f0_variance)
    tone = eng._rule_tone(ordinary, b)
    assert tone["tone"] == "neutral"
    assert eng._rule_tone_warm(ordinary, b) is None


def test_confident_needs_a_positive_cue_and_is_capped():
    eng, b = VoiceRuleEngine(), _baseline()
    lively = _window(f0=b.f0_mean * 0.98, energy=b.energy_rms_db + 3 * b.energy_rms_std,
                     rate=b.speech_rate_wpm, f0_var=b.f0_variance * 2.5)
    tone = eng._rule_tone(lively, b)
    assert tone["tone"] == "confident"
    assert tone["confidence_raw"] <= VoiceRuleEngine.TONE_MAX_CONFIDENCE


# ── Interruptions ────────────────────────────────────────────────────────────

def _seg(spk, start, end, text="a full sentence of words"):
    return {"speaker": spk, "start_ms": start, "end_ms": end, "text": text}


def test_overlap_is_not_interruption_unless_the_floor_changes_hands():
    a = _seg("A", 0, 10_000)
    assert is_interruption(a, _seg("B", 8_000, 15_000))                 # A cut off, B carries on
    assert not is_interruption(a, _seg("B", 8_000, 9_500))              # A keeps talking through B
    assert not is_interruption(a, _seg("B", 8_000, 15_000, "mm hm"))    # continuer
    assert not is_interruption(a, _seg("B", 9_700, 15_000))             # 300 ms overlap — terminal


# ── Conversation reply gaps ──────────────────────────────────────────────────

def _dialogue(gap_ms, n=12, question=False):
    segs, t = [], 0
    for i in range(n):
        spk = "Speaker_0" if i % 2 == 0 else "Speaker_1"
        text = "what do you think about it?" if question and spk == "Speaker_0" else "that sounds fine to me"
        segs.append({"speaker": spk, "start_ms": t, "end_ms": t + 3000, "text": text})
        t += 3000 + gap_ms
    return segs


def _latency_label(segs):
    feats = ConversationFeatureExtractor().extract_all(segs)
    sig = ConversationRuleEngine()._rule_response_latency(feats["per_pair"], 0, 60_000)
    return sig[0]["value_text"], sig[0]


def test_typical_gaps_are_normal_and_long_gaps_are_delayed():
    label, sig = _latency_label(_dialogue(400))
    assert label == "normal" and sig["value"] == pytest.approx(400)
    assert _latency_label(_dialogue(1200))[0] == "delayed_responses"   # 1.2 s typical gap
    assert sig["confidence"] <= ConversationRuleEngine.LATENCY_MAX_CONFIDENCE


def test_no_latency_claim_when_the_transcript_has_no_gap_timing():
    # Session ffda8cc7: segments abut (gap exactly 0) — "highly engaged" was invented.
    feats = ConversationFeatureExtractor().extract_all(_dialogue(0))
    assert ConversationRuleEngine()._rule_response_latency(feats["per_pair"], 0, 60_000) == []


# ── Face ─────────────────────────────────────────────────────────────────────

def _face_window(bs, speaking=False):
    w = WindowFeatures(window_start_ms=0, window_end_ms=2000, frame_count=10)
    w.face_detection_rate = 1.0
    w.blendshapes_mean = bs
    w.is_speaking = speaking
    return w


def test_emotion_readings_are_capped_and_discounted_while_speaking():
    bl = FacialBaseline(speaker_id="Face_0", calibration_confidence=1.0)
    smile = {"mouthSmileLeft": 0.9, "mouthSmileRight": 0.9, "cheekSquintLeft": 0.6, "cheekSquintRight": 0.6}
    eng = FacialRuleEngine()
    listening = eng._rule_emotion(_face_window(smile), bl, "Face_0", 1.0)[0]
    speaking = eng._rule_emotion(_face_window(smile, speaking=True), bl, "Face_0", 1.0)[0]
    assert listening["confidence"] <= EMOTION_CONF_CAPS["happy"] <= 0.50
    assert speaking["confidence"] < listening["confidence"]
    assert EMOTION_CONF_CAPS["angry"] < EMOTION_CONF_CAPS["sad"] < EMOTION_CONF_CAPS["happy"]


def test_eye_crinkle_label_requires_the_crinkle():
    bl = FacialBaseline(speaker_id="Face_0", calibration_confidence=1.0)
    eng = FacialRuleEngine()
    smile = {"mouthSmileLeft": 0.5, "mouthSmileRight": 0.5}
    mouth_only = {**smile, "cheekSquintLeft": 0.03, "cheekSquintRight": 0.03}   # AU6 measured, absent
    crinkle = {**smile, "cheekSquintLeft": 0.3, "cheekSquintRight": 0.3}
    assert eng._rule_smile(_face_window(mouth_only), bl, "Face_0", 1.0)[0]["value_text"] == "social"
    assert eng._rule_smile(_face_window(crinkle), bl, "Face_0", 1.0)[0]["value_text"] == "duchenne"


def test_smile_without_cheek_output_is_not_called_social():
    # MediaPipe output cheekSquint 0.000 on every smile of a real call, broad
    # grins included: eye constriction is unmeasured, not absent.
    bl = FacialBaseline(speaker_id="Face_0", calibration_confidence=1.0)
    grin = {"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8, "cheekSquintLeft": 0.0, "cheekSquintRight": 0.0}
    sig = FacialRuleEngine()._rule_smile(_face_window(grin), bl, "Face_0", 1.0)[0]
    assert sig["value_text"] == "smile" and sig["metadata"]["eye_constriction"] is None


def test_head_pitched_down_does_not_read_as_lowered_brows():
    # Real call: talking while looking down at a desk read browDown 0.7-0.8 /
    # eyeSquint 0.6-0.8 ("angry" x13) with no visible frown.
    neutral = {"browDownLeft": 0.40, "browDownRight": 0.40, "eyeSquintLeft": 0.40, "eyeSquintRight": 0.40,
               "mouthSmileLeft": 0.0, "mouthSmileRight": 0.0}
    bl = FacialBaseline(speaker_id="F", calibration_confidence=1.0, blendshapes_neutral=neutral, head_pitch_mean=5.0)
    looking_down = {**neutral, "browDownLeft": 0.80, "browDownRight": 0.80, "eyeSquintLeft": 0.80,
                    "eyeSquintRight": 0.80}

    def emotions(pitch):
        w = _face_window(looking_down)
        w.head_pitch_mean = pitch
        sigs = FacialRuleEngine().evaluate({"F": [w]}, {"F": (bl, BodyBaseline(speaker_id="F"), None)})
        return [s["value_text"] for s in sigs if s["signal_type"] == "facial_emotion"]

    assert emotions(17.0) == []            # 12° below the neutral pose
    assert emotions(6.0) == ["angry"]      # same brows at the neutral pose still count


def test_frame_to_frame_jitter_is_not_a_nod():
    # Real call: 18 "reversals" of >= 3° in 1.8 s (10/s) while full-frame
    # pitch held 6.2-8.3°. Three cycles a second is the ceiling for a gesture.
    w = WindowFeatures(window_start_ms=0, window_end_ms=1800, frame_count=18)
    w.head_pitch_seq = [4.0, 8.0] * 9
    w.head_yaw_seq = [0.0] * 18
    w.head_seq_ts_ms = list(range(0, 1800, 100))
    w.is_speaking = False
    assert BodyRuleEngine()._rule_head_gesture(w, BodyBaseline(speaker_id="F"), "F", 1.0) == []
    w.window_end_ms, w.head_seq_ts_ms = 3600, list(range(0, 3600, 200))     # 5 reversals/s
    assert BodyRuleEngine()._rule_head_gesture(w, BodyBaseline(speaker_id="F"), "F", 1.0)


def test_head_angles_follow_the_face_axes():
    from services.video_agent.feature_extractor import VideoFeatureExtractor
    t = np.radians(15)
    nod = np.eye(4)
    nod[1:3, 1:3] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]          # about x
    turn = np.eye(4)
    turn[0, 0], turn[0, 2], turn[2, 0], turn[2, 2] = np.cos(t), np.sin(t), -np.sin(t), np.cos(t)  # about y
    assert VideoFeatureExtractor._matrix_to_euler(nod) == pytest.approx((15.0, 0.0, 0.0), abs=1e-6)
    assert VideoFeatureExtractor._matrix_to_euler(turn) == pytest.approx((0.0, 15.0, 0.0), abs=1e-6)


def _quiet_window(i, pose_var=4.0):
    w = _face_window({"mouthSmileLeft": 0.05, "mouthSmileRight": 0.05})
    w.window_start_ms, w.window_end_ms = i * 2000, (i + 1) * 2000
    w.head_pose_variance = pose_var
    w.blendshapes_std = {"mouthSmileLeft": 0.02}
    return w


def test_a_persons_ordinary_windows_are_not_low_engagement():
    # Composite ≈ 0.12 everywhere (below the 0.20 band) — that is this person's normal.
    bl = FacialBaseline(speaker_id="Face_0", calibration_confidence=1.0, head_pose_variance_baseline=4.0)
    wins = [_quiet_window(i) for i in range(60)]
    sigs = FacialRuleEngine().evaluate({"Face_0": wins}, {"Face_0": (bl, BodyBaseline(speaker_id="Face_0"), None)})
    assert not [s for s in sigs if s["value_text"] == "low_engagement"]


def test_expressions_are_worded_as_configurations():
    assert _expression("angry") == "brows lowered" and _expression("happy") == "smiling"


# ── Head gestures ────────────────────────────────────────────────────────────

def _nodding_window(speaking):
    w = WindowFeatures(window_start_ms=0, window_end_ms=2000, frame_count=10)
    w.head_pitch_seq = [0, 8, 0, 8, 0, 8, 0, 8, 0, 8]
    w.head_yaw_seq = [0.0] * 10
    w.head_seq_ts_ms = list(range(0, 2000, 200))
    w.is_speaking = speaking
    return w


def test_nods_count_only_while_listening():
    eng = BodyRuleEngine()
    assert eng._rule_head_gesture(_nodding_window(False), BodyBaseline(speaker_id="F"), "F", 1.0)
    assert not eng._rule_head_gesture(_nodding_window(True), BodyBaseline(speaker_id="F"), "F", 1.0)


# ── Video baseline ───────────────────────────────────────────────────────────

def _cal_window(i, spine, speaking=False, smile=0.0):
    w = WindowFeatures(window_start_ms=i * 2000, window_end_ms=(i + 1) * 2000, frame_count=10)
    w.face_detection_rate = w.body_detection_rate = 1.0
    w.spine_angle_mean = spine
    w.is_speaking = speaking
    w.blendshapes_mean = {"mouthSmileLeft": smile}
    return w


def test_session_baseline_uses_the_whole_session_robustly():
    # Opening 20 windows slumped (settling in), then upright for the rest.
    wins = [_cal_window(i, 15.0) for i in range(20)] + [_cal_window(i, 0.0) for i in range(20, 200)]
    _, session, _ = VideoCalibrationModule().build_all_baselines("F", "s", wins)
    _, opening, _ = VideoCalibrationModule().build_all_baselines("F", "s", wins, mode="opening")
    assert session.spine_angle_mean == pytest.approx(0.0)
    assert opening.spine_angle_mean == pytest.approx(15.0)


def test_facial_neutral_comes_from_listening_windows():
    # Talking moves the mouth (0.4 "smile" blendshape); listening is neutral.
    wins = [_cal_window(i, 0.0, speaking=i % 2 == 0, smile=0.4 if i % 2 == 0 else 0.0) for i in range(80)]
    facial, _, _ = VideoCalibrationModule().build_all_baselines("F", "s", wins)
    assert facial.blendshapes_neutral["mouthSmileLeft"] == pytest.approx(0.0)


# ── Report wording ───────────────────────────────────────────────────────────

def test_report_prompt_forbids_reading_states_from_self_touch_and_mismatch():
    from services.fusion_agent.narrative import _build_main_prompt
    system, _ = _build_main_prompt("ctx", "client_meeting")
    assert "not evidence of anxiety" in system and "do not infer a hidden state" in system
    assert "engagement signals" in system                                # meeting-type wording


# ── Formula audit fixes ──────────────────────────────────────────────────────

def test_balanced_call_without_interruptions_is_not_two_passive_people():
    # Session ffda8cc7: 54/46 talk split, no interruptions or monologues → both "passive".
    per_speaker = {
        "A": {"talk_time_ms": 536_000, "interruption_count": 0, "monologue_count": 0, "questions_asked": 7},
        "B": {"talk_time_ms": 464_000, "interruption_count": 0, "monologue_count": 0, "questions_asked": 11},
    }
    sigs = ConversationRuleEngine()._rule_dominance(per_speaker, {"total_turns": 67}, ["A", "B"], 29.0, 0, 1)
    assert {s["value_text"] for s in sigs} == {"balanced"}


def test_rapport_timing_term_is_neutral_without_gap_timing():
    feats = ConversationFeatureExtractor().extract_all(_dialogue(0))
    sig = ConversationRuleEngine()._rule_rapport(feats["per_speaker"], feats["per_pair"], feats["session"],
                                                 ["Speaker_0", "Speaker_1"], 1.0, 0, 1)[0]
    assert sig["metadata"]["latency_consistency"] == 0.5


def test_low_engagement_labels_count_as_decay_not_engagement():
    from services.fusion_agent.temporal_patterns import TemporalPatternEngine
    early = [_sig("video", "attention_level", "high_attention", conf=0.6, start=t, end=t + 2000)
             for t in range(0, 180_000, 20_000)]
    late = [_sig("video", "facial_engagement", "low_engagement", conf=0.6, start=t, end=t + 2000)
            for t in range(420_000, 600_000, 20_000)]
    out = TemporalPatternEngine()._t02_engagement_decay("A", early + late, 0, 600_000)
    assert out and out["value_text"] == "engagement_decaying"


def test_fewer_signals_later_is_not_engagement_decay():
    # Session ffda8cc7: ~190 readings early (on camera), ~10 late (screenshare), all
    # "high attention" late — the summed count read that as decay.
    from services.fusion_agent.temporal_patterns import TemporalPatternEngine
    early = [_sig("video", "attention_level", "high_attention", conf=0.6, start=t, end=t + 2000)
             for t in range(0, 180_000, 2_000)]
    late = [_sig("video", "attention_level", "high_attention", conf=0.6, start=t, end=t + 2000)
            for t in range(420_000, 600_000, 30_000)]
    assert TemporalPatternEngine()._t02_engagement_decay("A", early + late, 0, 600_000) is None


def test_fatigue_sees_slowed_speech_label():
    from services.fusion_agent.temporal_patterns import TemporalPatternEngine
    early = [_sig("voice", "speech_rate_anomaly", "rate_elevated", start=t, end=t + 5000) for t in range(0, 300_000, 30_000)]
    late = [_sig("voice", "speech_rate_anomaly", "rate_depressed", start=t, end=t + 5000) for t in range(450_000, 600_000, 30_000)]
    assert TemporalPatternEngine()._t06_fatigue_detection("A", early + late, 0, 600_000)


def test_facial_stress_needs_two_regions():
    bl = FacialBaseline(speaker_id="F", calibration_confidence=1.0)
    eng = FacialRuleEngine()
    brows_only = {"browDownLeft": 0.6, "browDownRight": 0.6}                       # concentration
    brows_and_lips = {**brows_only, "mouthPressLeft": 0.5, "mouthPressRight": 0.5}
    assert eng._rule_stress(_face_window(brows_only), bl, "F", 1.0) == []
    assert eng._rule_stress(_face_window(brows_and_lips), bl, "F", 1.0)


def test_loudness_cues_use_db_differences():
    eng = VoiceRuleEngine()
    for level in (-22.0, -47.0):        # the same +3 dB must count the same at any level
        b = _baseline()
        b.energy_rms_db = level
        assert eng._db_delta(_window(energy=level + 3.0), b) == pytest.approx(3.0)


def test_filler_counting_skips_verbs_and_noun_phrases():
    from services.voiceAgent.feature_extractor import VoiceFeatureExtractor
    seg = {"text": "um I like it and it is a kind of tool, you know", "start_ms": 0, "end_ms": 5000}
    out = VoiceFeatureExtractor()._count_fillers([seg])
    assert sorted(f["word"] for f in out["fillers_detected"]) == ["um", "you know"]
    # Real sentences from session ffda8cc7: comma-set-off "like" and "can be like" are fillers.
    for text in ("I'll share it with you, like, um, most probably tomorrow",
                 "Inbox can be like if we try to integrate it"):
        words = [f["word"] for f in VoiceFeatureExtractor()._count_fillers(
            [{"text": text, "start_ms": 0, "end_ms": 5000}])["fillers_detected"]]
        assert "like" in words, text
    verb = "some of it I really like, some of it I don't like, but"
    assert "like" not in [f["word"] for f in VoiceFeatureExtractor()._count_fillers(
        [{"text": verb, "start_ms": 0, "end_ms": 5000}])["fillers_detected"]]


def test_sentiment_fallback_parsing_and_neutral_band():
    from services.language_agent.feature_extractor import _parse_score_lines, _signed_strength
    assert _parse_score_lines("1. 0.5\n2. -0.3\n3) 0", 3) == [0.5, -0.3, 0.0]
    assert abs(_signed_strength({"label": "POSITIVE", "score": 0.6})) < 0.4      # weak → neutral band
    assert _signed_strength({"label": "NEGATIVE", "score": 0.99}) == pytest.approx(-0.98)


def _tone(seconds):
    sr = 16000
    return (0.1 * np.sin(2 * np.pi * 150 * np.arange(int(sr * seconds)) / sr)).astype(np.float32), sr


def test_speech_rate_follows_word_timing_within_a_long_turn():
    from services.voiceAgent.feature_extractor import VoiceFeatureExtractor
    # One 20 s turn: 40 words in the first 10 s, 10 words in the last 10 s.
    words = [{"word": "w", "start": i * 0.25, "end": i * 0.25 + 0.2} for i in range(40)]
    words += [{"word": "w", "start": 10.0 + i, "end": 10.0 + i + 0.2} for i in range(10)]
    seg = {"speaker": "A", "start_ms": 0, "end_ms": 20_000, "text": "w " * 50, "words": words}
    audio, sr = _tone(5)
    ext = VoiceFeatureExtractor()
    fast = ext._extract_features(audio, sr, [seg], 2500, 7500, rate_segments=[seg])
    slow = ext._extract_features(audio, sr, [seg], 12_500, 17_500, rate_segments=[seg])
    # Rate over the 10 s around each window (the window's own 5 s words too)
    assert fast["speech_rate_wpm"] == pytest.approx(240) and slow["speech_rate_wpm"] == pytest.approx(60)
    assert fast["word_count"] == 20 and fast["speaking_time_sec"] == pytest.approx(5.0)


def test_short_stretch_of_speech_has_no_rate():
    from services.voiceAgent.feature_extractor import VoiceFeatureExtractor
    # Real call: a lone 0.86 s segment of 5 words read 350 wpm. Under
    # MIN_RATE_SPEECH_SEC of speech nearby, the rate is not measured.
    words = [{"word": "w", "start": 105.4 + i * 0.17, "end": 105.5 + i * 0.17} for i in range(5)]
    seg = {"speaker": "A", "start_ms": 105_385, "end_ms": 106_242, "text": "w " * 5, "words": words}
    audio, sr = _tone(0.86)
    f = VoiceFeatureExtractor()._extract_features(audio, sr, [seg], 102_500, 107_500, rate_segments=[seg])
    assert f["speech_rate_wpm"] == 0.0 and f["word_count"] == 5


def test_unmeasured_rate_is_not_a_slowdown():
    # Rate 0 (not measured) used to enter the stress composite as a huge |z|
    # and every tone rule as a -100% rate change.
    b = _baseline()
    eng = VoiceRuleEngine()
    measured = _window(f0=b.f0_mean, rate=b.speech_rate_wpm, f0_var=b.f0_variance)
    unmeasured = {**measured, "speech_rate_wpm": 0.0}
    assert eng._rate_delta(unmeasured, b) == 0.0
    assert eng._z(unmeasured, b, "speech_rate_wpm") == 0.0 and eng._zg(unmeasured, b, "speech_rate_wpm") == 0.0


def test_arousal_comparison_is_decided_in_code():
    vs = {"per_speaker": {"A": {"avg_stress": 0.240}, "B": {"avg_stress": 0.238}}}
    assert _relative_arousal("A", vs) == "similar to other speakers"
    vs["per_speaker"]["A"]["avg_stress"] = 0.40
    assert _relative_arousal("A", vs).startswith("higher than other speakers")
