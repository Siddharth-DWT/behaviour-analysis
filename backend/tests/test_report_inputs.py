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
    assert "emotion=unclear" in ctx and "Dominant facial emotion: unclear" in ctx
    assert "extracted objections=1 (resolved 1)" in ctx
    assert "engagement signals=7" in ctx and "buying_signals" not in ctx
    assert "ON CAMERA: not tracked" in ctx          # Speaker_1 has no video summary here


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
