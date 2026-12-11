"""
Batch E — rule-implementation gaps: gates, canonical names, output renames,
conversation signals in fusion, FUSION-02 consumers, talk-time thresholds.
"""
import asyncio

from agents.fusion_service import _create_alert  # noqa: E402
from pipeline.analysis_pipeline import AnalysisPipeline  # noqa: E402
from services.fusion_agent.compound_patterns import CompoundPatternEngine  # noqa: E402
from services.fusion_agent.fusion_engine import compute_unified_state  # noqa: E402
from services.fusion_agent.rules import FusionRuleEngine  # noqa: E402
from services.fusion_agent.temporal_patterns import TemporalPatternEngine  # noqa: E402
from services.voiceAgent.rules import VoiceRuleEngine  # noqa: E402
from shared.config.content_type_profile import PROFILES, ContentTypeProfile  # noqa: E402


def _sig(agent, st, vt="", start=1000, end=3000, value=0.7, conf=0.7, spk="Speaker_0"):
    return {"agent": agent, "speaker_id": spk, "signal_type": st, "value_text": vt,
            "value": value, "confidence": conf, "window_start_ms": start,
            "window_end_ms": end, "metadata": {}}


# ── E6 gates ─────────────────────────────────────────────────────────────────

def _compound_with_fake_c12():
    eng = CompoundPatternEngine()
    eng._c12_deception_cluster = lambda spk, sigs, ws, we: _sig("fusion", "deception_cluster", spk=spk)
    return eng


def test_deception_cluster_off_by_default():
    out = _compound_with_fake_c12().evaluate("Speaker_0", [], [], [], [], 0, 1000,
                                             profile=ContentTypeProfile("sales_call"))
    assert not any(s["signal_type"] == "deception_cluster" for s in out)


def test_deception_cluster_gated_for_interview_and_interrogation(monkeypatch):
    monkeypatch.setattr("services.fusion_agent.compound_patterns.DECEPTION_CLUSTER_ENABLED", True)
    for ct in ("interview", "interrogation_video"):
        out = _compound_with_fake_c12().evaluate("Speaker_0", [], [], [], [], 0, 1000,
                                                 profile=ContentTypeProfile(ct))
        assert not any(s["signal_type"] == "deception_cluster" for s in out), ct
    out = _compound_with_fake_c12().evaluate("Speaker_0", [], [], [], [], 0, 1000,
                                             profile=ContentTypeProfile("sales_call"))
    assert any(s["signal_type"] == "deception_cluster" for s in out)


def test_temporal_engine_honours_gates_and_t06_not_gated():
    eng = TemporalPatternEngine()
    eng._t06_fatigue_detection = lambda spk, sigs, ss, se: _sig("fusion", "fatigue_detection")
    for ct in ("internal", "podcast", "interrogation_video"):
        assert not ContentTypeProfile(ct).is_gated("TEMPORAL-06"), ct
    sigs = [_sig("voice", "vocal_stress_score", start=0, end=120_000)]
    out = eng.evaluate("Speaker_0", sigs, 0, 120_000, profile=ContentTypeProfile("internal"))
    assert any(s["signal_type"] == "fatigue_detection" for s in out)


# ── E4 output-boundary renames ───────────────────────────────────────────────

def test_rename_output_returns_copy_with_agent_policy():
    p = ContentTypeProfile("client_meeting")
    lang = _sig("language", "buying_signal", "normal")
    out = p.rename_output(lang)
    assert out["signal_type"] == "engagement_signal" and out["value_text"] == "deliberative"
    assert lang["signal_type"] == "buying_signal"                       # original untouched
    voice = p.rename_output(_sig("voice", "buying_signal", "normal"))
    assert voice["signal_type"] == "buying_signal" and voice["value_text"] == "deliberative"
    video = p.rename_output(_sig("video", "facial_emotion", "normal"))
    assert video["value_text"] == "normal"


def test_persist_stores_display_names(monkeypatch):
    import core.database as db
    captured = {}

    async def fake_insert(session_id, signals, speaker_map):
        captured["signals"] = signals
        return len(signals)

    monkeypatch.setattr(db, "insert_signals", fake_insert)

    class _Pool:
        async def execute(self, *a):
            return None

    canonical = [_sig("language", "objection_signal", "normal")]
    p = AnalysisPipeline.__new__(AnalysisPipeline)
    asyncio.run(p._persist_signals("00000000-0000-0000-0000-000000000001", canonical, {},
                                   "language", _Pool(), content_type="interview"))
    assert captured["signals"][0]["signal_type"] == "hesitation"
    assert canonical[0]["signal_type"] == "objection_signal"


def test_rename_maps_only_reference_emitted_names():
    phantom = {"purchase_intent_validation", "decision_readiness", "objection_formation",
               "buying_decision_sequence", "credibility_assessment", "tension_cluster",
               "momentum_shift", "conflict_score", "rapport_indicator"}
    for ct, cfg in PROFILES.items():
        assert not phantom & set(cfg.signal_renames), ct


# ── E2/E3 conversation signals in fusion ─────────────────────────────────────

def test_fusion11_uses_conversation_dominance():
    dom = _sig("conversation", "dominance_score", "dominant", value=0.8)
    gaze = [_sig("video", "sustained_distraction", "sustained_off_screen", start=t) for t in (1000, 4000, 7000)]
    out = FusionRuleEngine().evaluate("Speaker_0", [], [], video_signals=gaze, conversation_signals=[dom])
    assert any(s["signal_type"] == "dominance_anxiety" for s in out)


def test_fusion10_matches_delayed_latency_label_not_ms_value():
    face = _sig("video", "facial_stress", "elevated", value=0.6)
    normal = _sig("conversation", "response_latency_pattern", "normal", value=900.0)
    delayed = _sig("conversation", "response_latency_pattern", "delayed_responses", value=2500.0)
    eng = FusionRuleEngine()
    assert eng._rule_fusion_10([normal], [face]) is None
    res = eng._rule_fusion_10([delayed], [face])
    assert res is not None and res["evidence"]["max_latency_score"] <= 1.0


# ── E5 FUSION-02 consumers ───────────────────────────────────────────────────

def test_fusion02_creates_alert_and_lowers_authenticity():
    f02 = _sig("fusion", "stress_sentiment_incongruence", "credibility_concern", value=0.3, conf=0.6)
    assert _create_alert("s", "Speaker_0", f02, "sales_call") is not None
    state = compute_unified_state("Speaker_0", [], [], [f02])
    assert state.authenticity_score <= 0.3


# ── E6 talk time ─────────────────────────────────────────────────────────────

def test_talk_time_uses_profile_threshold():
    feats = {
        "Speaker_0": [{"speaking_time_sec": 58.0}],
        "Speaker_1": [{"speaking_time_sec": 42.0}],
    }
    fired = lambda ct: bool(VoiceRuleEngine._emit_talk_time_signals(feats, 100.0, ContentTypeProfile(ct)))  # noqa: E731
    assert fired("internal")          # 50% threshold → 58% is significant
    assert not fired("interview")     # 70% threshold
