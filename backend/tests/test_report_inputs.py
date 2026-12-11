"""
Report accuracy — what the narrative LLM is told: confident emotions only,
when each person was on camera, objection resolution, display wording, and a
profile for every speaker.
"""
import asyncio
import json

import shared.utils.llm_client as llm
from pipeline.analysis_pipeline import _build_video_summary
from services.fusion_agent.narrative import _build_context, generate_session_narrative


def _emo(label, conf, spk="Speaker_0"):
    return {"speaker_id": spk, "signal_type": "facial_emotion", "value_text": label, "confidence": conf}


def _presence(start, spk="Speaker_0"):
    return {"speaker_id": spk, "signal_type": "presence_detected",
            "window_start_ms": start, "window_end_ms": start + 2000}


def test_low_confidence_emotions_are_not_a_dominant_emotion():
    # Session 6d6060ec: 18 "angry" at 0.20 + 3 "happy" at 0.33 → called "anger" in the report.
    summary = _build_video_summary([_emo("angry", 0.20)] * 18 + [_emo("happy", 0.33)] * 3)
    spk = summary["per_speaker"]["Speaker_0"]
    assert spk["dominant_emotion"] is None and spk["confident_emotion_windows"] == 0


def test_consistent_confident_emotion_is_reported():
    summary = _build_video_summary([_emo("happy", 0.6)] * 5 + [_emo("sad", 0.4)])
    spk = summary["per_speaker"]["Speaker_0"]
    assert spk["dominant_emotion"] == "happy" and round(spk["dominant_emotion_confidence"], 2) == 0.6


def test_on_camera_ranges_merge_presence_windows():
    presence = [_presence(t) for t in range(0, 600_000, 2000)] + [_presence(t) for t in range(1_704_000, 1_740_000, 2000)]
    summary = _build_video_summary([_emo("happy", 0.6)], presence)
    spk = summary["per_speaker"]["Speaker_0"]
    assert spk["on_camera_ranges_ms"] == [(0, 600_000), (1_704_000, 1_740_000)]


def _context(**overrides):
    args = dict(
        session_id="s", duration_seconds=1740, speakers=["Speaker_0", "Speaker_1"],
        voice_summary={"per_speaker": {"Speaker_0": {"avg_stress": 0.24}, "Speaker_1": {"avg_stress": 0.24}}},
        language_summary={"per_speaker": {"Speaker_0": {"buying_signal_count": 7, "objection_count": 4},
                                          "Speaker_1": {"buying_signal_count": 6, "objection_count": 2}}},
        fusion_signals=[], unified_states=[],
        entities={"objections": [{"speaker": "Speaker_0", "resolved": True, "text": "domain's fine"}]},
        video_summary=_build_video_summary(
            [_emo("angry", 0.2)] * 18, [_presence(t) for t in range(0, 600_000, 2000)]),
        meeting_type="client_meeting",
    )
    args.update(overrides)
    return _build_context(**args)


def test_context_tells_the_llm_when_and_how_sure():
    ctx = _context()
    assert "On camera: 0:00–10:00" in ctx
    assert "expression=unclear" in ctx and "Most frequent facial expression: unclear" in ctx
    assert "arousal_avg=0.24 (similar to other speakers)" in ctx
    assert "GAZE: on_screen=" in ctx                  # gaze/body shown for the on-camera speaker
    assert "extracted objections=1 (resolved 1)" in ctx
    assert "engagement signals=7" in ctx and "buying_signals" not in ctx
    assert "ON CAMERA: not tracked" in ctx          # Speaker_1 has no video summary here


def test_context_never_labels_vocal_arousal_as_stress():
    # Session 5f3a54af: arousal_avg said "similar" (0.233 vs 0.207) but an
    # "Average stress" block and "STRESS PEAKS" let the LLM write "higher stress".
    vs = {"per_speaker": {"Speaker_0": {"avg_stress": 0.233, "max_stress": 0.75},
                          "Speaker_1": {"avg_stress": 0.207, "max_stress": 0.40}},
          "stress_peaks": [{"speaker": "Speaker_0", "time_ms": 1_503_000, "stress_score": 0.75}]}
    ctx = _context(voice_summary=vs)
    assert "Average vocal arousal: 0.233 (similar to other speakers)" in ctx
    assert "VOCAL AROUSAL PEAKS" in ctx
    assert "stress" not in ctx.lower()


def _guard(similar=True):
    from services.fusion_agent.report_guard import build_report_guard
    return build_report_guard(("engagement signals", "concerns"), arousal_similar=similar)


def test_guard_enforces_rules_the_llm_broke():
    # Sentences the LLM wrote on sessions 5f3a54af / c106ffb3 despite the prompt rules.
    report = {
        "executive_summary": (
            "Language dynamics revealed several buying signals from both speakers. "
            "Notably, there was a cross-modal incongruence where Speaker_0's vocal confidence did not align "
            "with their facial expressions, suggesting uncertainty about the project specifics. "
            "The commitment to share the budget by the next day indicates positive momentum."
        ),
        "speaker_analyses": {
            "Speaker_0": {"role": "Client",
                          "body_language": "On camera, Speaker_0 showed frequent self-touch behaviors, "
                                           "indicating possible discomfort.",
                          "behavioral_profile": "Their facial expressions remained unclear, suggesting a lack "
                                                "of consistent confidence during discussions."},
            "Speaker_1": {"behavioral_profile": "Their consistent gaze on the screen and lower vocal arousal "
                                                "indicated confidence in the material presented. "
                                                "They often smiled."},
        },
        "raw_response": "buying signals",
    }
    guard = _guard()
    out = guard.clean(report)
    assert out["executive_summary"] == (
        "Language dynamics revealed several engagement signals from both speakers. "
        "Notably, there was a cross-modal incongruence where Speaker_0's vocal confidence did not align "
        "with their facial expressions. "
        "The commitment to share the budget by the next day indicates positive momentum."
    )
    s0 = out["speaker_analyses"]["Speaker_0"]
    assert s0["body_language"] == "On camera, Speaker_0 showed frequent self-touch behaviors."
    assert s0["behavioral_profile"] == "Their facial expressions remained unclear."
    assert out["speaker_analyses"]["Speaker_1"]["behavioral_profile"] == "They often smiled."
    assert out["raw_response"] == "buying signals" and s0["role"] == "Client"
    assert set(guard.edits) == {"j_buying_signals", "h_mismatch", "i_self_touch", "b_unclear_face",
                                "d_arousal_comparison"}


def test_guard_keeps_supported_statements():
    text = "Speaker_0 showed higher vocal arousal than Speaker_1, peaking at 25:03."
    assert _guard(similar=False)._clean_text(text) == text     # comparison computed as different
    assert _guard()._clean_text("Their face was unclear.") == "Their face was unclear."


def test_guard_session_a3531460_phrases():
    guard = _guard()
    assert guard._clean_text(
        "On camera, Speaker_0 showed frequent self-touch behaviors and nods, suggesting a complex emotional state."
    ) == "On camera, Speaker_0 showed frequent self-touch behaviors and nods."
    assert guard._clean_text(
        "Speaker_0 displayed signs of stress and emotional suppression, particularly when discussing email."
    ) == "Speaker_0 displayed signs of vocal arousal and voice/face mismatch, particularly when discussing email."
    quote = {"key_facts": [{"text": "we had some stress with buying signals", "type": "commitment"}]}
    assert guard.clean(quote) == quote                         # transcript quotes untouched


def test_every_speaker_gets_an_analysis(monkeypatch):
    async def fake_acomplete(**kwargs):
        return json.dumps({"executive_summary": "x", "speaker_analyses": {
            "Speaker_0": {"role": "Client", "behavioral_profile": "p", "voice_patterns": "",
                          "body_language": "", "key_moments": []}}})
    monkeypatch.setattr(llm, "acomplete", fake_acomplete)
    monkeypatch.setattr(llm, "is_configured", lambda: True)
    report = asyncio.run(generate_session_narrative(
        session_id="s", duration_seconds=60, speakers=["Speaker_0", "Speaker_1"],
        voice_summary={"per_speaker": {"Speaker_1": {"avg_stress": 0.3, "max_stress": 0.7}}},
        language_summary={"per_speaker": {}}, fusion_signals=[], unified_states=[],
        meeting_type="client_meeting",
    ))
    assert set(report["speaker_analyses"]) == {"Speaker_0", "Speaker_1"}
    assert report["speaker_analyses"]["Speaker_1"]["source"] == "rule_based"
    assert report["speaker_analyses"]["Speaker_0"]["role"] == "Client"
