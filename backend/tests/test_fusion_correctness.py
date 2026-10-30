"""
Batch D — fusion correctness.
"""
from services.conversation_agent.rules import ConversationRuleEngine
from services.fusion_agent.rules import FusionRuleEngine
from services.fusion_agent.sliding_window import SlidingWindowEvaluator, run_pairwise
from services.fusion_agent.temporal_patterns import TemporalPatternEngine, _bucket_signals


def _sig(agent, st, vt, start, end=None, value=0.7, conf=0.7, spk="Speaker_0"):
    return {"agent": agent, "speaker_id": spk, "signal_type": st, "value_text": vt,
            "value": value, "confidence": conf, "window_start_ms": start,
            "window_end_ms": end if end is not None else start + 2000, "metadata": {}}


# ── D1 sliding windows ───────────────────────────────────────────────────────

def _session_with_event_at(t_ms, length_ms=30 * 60_000):
    # a calm voice signal every 10 s for 30 minutes, plus one masking event at t_ms
    voice = [_sig("voice", "vocal_stress_score", "low", t, value=0.2) for t in range(0, length_ms, 10_000)]
    voice.append(_sig("voice", "tone_classification", "confident", t_ms, conf=0.8))
    video = [_sig("video", "facial_emotion", "fearful", t_ms + 1000, conf=0.7)]
    return voice, video


def test_pattern_early_in_long_session_is_found_and_time_local():
    voice, video = _session_with_event_at(120_000)
    out = run_pairwise(FusionRuleEngine(), "Speaker_0", voice, [], video, "sales_call", None)
    masks = [s for s in out if s["signal_type"] == "tone_face_masking"]
    assert len(masks) == 1                                    # merged, not one per window
    assert 110_000 <= masks[0]["window_start_ms"] <= 120_000
    assert masks[0]["window_end_ms"] <= 135_000              # not the full 30-min span


def test_consecutive_windows_merge_with_max_confidence():
    calls = iter([0.4, 0.9, 0.5])

    def evaluate(win, w0, w1):
        return [{"signal_type": "x", "confidence": next(calls, 0.1),
                 "window_start_ms": w0, "window_end_ms": w1}]

    voice = [_sig("voice", "a", "", 0, 19_000)]
    out = SlidingWindowEvaluator().run(evaluate, {"voice": voice, "language": [], "video": []})
    assert len(out) == 1
    assert out[0]["confidence"] == 0.9
    assert out[0]["window_start_ms"] == 0 and out[0]["window_end_ms"] >= 19_000


def test_windows_without_audio_are_skipped_unless_video_only():
    seen = []

    def evaluate(win, w0, w1):
        seen.append(w0)
        return []

    streams = {"voice": [], "language": [], "video": [_sig("video", "body_lean", "forward_lean", 0)]}
    SlidingWindowEvaluator().run(evaluate, streams)
    assert seen == []
    SlidingWindowEvaluator().run(evaluate, streams, trigger=("video",))
    assert seen


# ── D2 T-08 / D3 buckets ─────────────────────────────────────────────────────

def test_calm_long_session_is_not_escalation():
    # calm stress scores everywhere (more windows later in the call), no conflict
    sigs = [_sig("voice", "vocal_stress_score", "low", t, value=0.25) for t in range(0, 600_000, 5_000)]
    sigs += [_sig("voice", "vocal_stress_score", "low", t, value=0.30) for t in range(400_000, 600_000, 2_000)]
    assert TemporalPatternEngine()._t08_escalation_ladder("Speaker_0", sigs, 0, 600_000) is None


def test_leading_empty_buckets_take_first_real_value():
    sigs = [_sig("voice", "vocal_stress_score", "", 80_000, 82_000, value=0.6)]
    buckets = _bucket_signals(sigs, "vocal_stress_score", 10, 0, 100_000)
    assert buckets[0] == 0.6 and buckets[-1] == 0.6


def test_all_empty_series_is_zeros():
    assert _bucket_signals([], "vocal_stress_score", 4, 0, 1000) == [0.0] * 4


# ── D4 FUSION-01 labels ──────────────────────────────────────────────────────

def test_fusion01_fires_on_facial_rules_labels():
    tone = _sig("voice", "tone_classification", "confident", 1000, conf=0.8)
    for emotion in ("fearful", "disgusted", "sad", "angry"):
        face = _sig("video", "facial_emotion", emotion, 2000, conf=0.7)
        assert FusionRuleEngine()._rule_fusion_01([tone], [face]) is not None, emotion


# ── D7 dominance ─────────────────────────────────────────────────────────────

def _dominance(n, talk_ms):
    speakers = [f"Speaker_{i}" for i in range(n)]
    per = {s: {"talk_time_ms": talk_ms[i], "interruption_count": 1, "monologue_count": 1,
               "questions_asked": 1} for i, s in enumerate(speakers)}
    out = ConversationRuleEngine()._rule_dominance(per, {}, speakers, 10.0, 0, 600_000)
    return {s["speaker_id"]: (s["value_text"], s["value"]) for s in out}


def test_four_equal_speakers_are_balanced():
    res = _dominance(4, [1000] * 4)
    assert {label for label, _ in res.values()} == {"balanced"}


def test_two_speaker_scores_unchanged():
    res = _dominance(2, [3000, 1000])
    # n=2: rescale factor n/2 = 1 → original formula
    expected0 = 0.5 * 0.75 + 0.15 * 0.5 + 0.25 * 0.5 + 0.1 * 0.5
    assert abs(res["Speaker_0"][1] - expected0) < 1e-6
