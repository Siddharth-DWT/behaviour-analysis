"""
Batch G — voice ↔ video person sync.
"""
from pipeline.analysis_pipeline import _rekey_video_for_fusion
from services.fusion_agent.rules import FusionRuleEngine
from services.video_agent.feature_extractor import SpeakerFaceMapper, WindowFeatures


def _sig(agent, spk, st, vt="", value=0.7, conf=0.7, start=1000, end=3000, meta=None):
    return {
        "agent": agent, "speaker_id": spk, "signal_type": st, "value": value,
        "value_text": vt, "confidence": conf, "window_start_ms": start,
        "window_end_ms": end, "metadata": meta or {},
    }


def test_locked_face_signal_is_rekeyed_for_fusion_without_mutating_original():
    original = _sig("video", "Face_1", "facial_emotion", "contempt", meta={"face_centre_x": 0.3})
    unlinked = _sig("video", "Face_2", "attention_level", "high_attention")
    presence = _sig("video", "Face_1", "presence_detected", "present")
    out = _rekey_video_for_fusion([original, unlinked, presence], {"Face_1": "Speaker_0"})

    assert [s["speaker_id"] for s in out] == ["Speaker_0", "Face_2"]
    assert out[0]["metadata"]["face_label"] == "Face_1"
    assert out[0]["metadata"]["face_centre_x"] == 0.3
    # Persisted rows keep the Face_N label (dashboard overlay depends on it)
    assert original["speaker_id"] == "Face_1"
    assert "face_label" not in original["metadata"]


def test_fusion_01_fires_once_face_joins_the_speaker_bucket():
    tone = _sig("voice", "Speaker_0", "tone_classification", "confident", conf=0.8)
    face = _sig("video", "Face_1", "facial_emotion", "contempt", conf=0.7)
    engine = FusionRuleEngine()

    before = engine.evaluate("Speaker_0", [tone], [], video_signals=[])
    assert not any(s["signal_type"] == "tone_face_masking" for s in before)

    video = [s for s in _rekey_video_for_fusion([face], {"Face_1": "Speaker_0"})
             if s["speaker_id"] == "Speaker_0"]
    after = engine.evaluate("Speaker_0", [tone], [], video_signals=video)
    assert any(s["signal_type"] == "tone_face_masking" for s in after)


def test_video_only_person_can_still_get_physical_engagement():
    lean = _sig("video", "Face_2", "body_lean", "forward_lean", value=0.8)
    attn = _sig("video", "Face_2", "attention_level", "high_attention", value=0.9)
    out = FusionRuleEngine().evaluate("Face_2", [], [], video_signals=[lean, attn])
    assert any(s["signal_type"] == "physical_engagement" for s in out)


def _w(fi):
    return WindowFeatures(window_start_ms=0, window_end_ms=2000, face_index=fi, frame_count=10)


def test_tags_only_mapper_links_from_tags_and_ignores_overlap():
    mapper = SpeakerFaceMapper()
    mapper.set_active_tile_tags({1: "Speaker_1"})
    diar = [{"speaker": "Speaker_0", "start_ms": 0, "end_ms": 2000},
            {"speaker": "Speaker_1", "start_ms": 0, "end_ms": 2000}]
    _, scores, f2s = mapper.assign([_w(0), _w(1)], diar, lip_activity_map=None, tags_only=True)
    assert f2s == {1: "Speaker_1"}
    assert scores == {"Speaker_1": 1.0}


def test_mapper_export_is_one_to_one():
    mapper = SpeakerFaceMapper()
    mapper.set_active_tile_tags({0: "Speaker_0", 1: "Speaker_0"})
    diar = [{"speaker": "Speaker_0", "start_ms": 0, "end_ms": 2000}]
    _, _, f2s = mapper.assign([_w(0), _w(1)], diar, lip_activity_map=None, tags_only=True)
    assert len(set(f2s.values())) == len(f2s)
