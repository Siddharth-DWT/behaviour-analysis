"""
Batch I — event-accurate signal timing: compounds on sliding windows, action
onsets in metadata, session scope, display-time run merging.
"""
import asyncio

from pipeline.analysis_pipeline import AnalysisPipeline
from services.fusion_agent.sliding_window import run_compound
from services.language_agent.feature_extractor import LanguageFeatureExtractor
from services.video_agent.body_rules import BodyRuleEngine
from services.video_agent.calibration import GazeBaseline
from services.video_agent.feature_extractor import (
    FrameFeatures, LabelTimeline, WindowAggregator, WindowFeatures,
)
from services.video_agent.gaze_rules import GazeRuleEngine
from services.voiceAgent.feature_extractor import VoiceFeatureExtractor
from shared.utils.signal_runs import event_span, merge_runs, scope_of


def _sig(st, start, end, vt="", conf=0.5, spk="Speaker_0", agent="video", meta=None):
    return {"agent": agent, "speaker_id": spk, "signal_type": st, "value_text": vt,
            "value": 0.5, "confidence": conf, "window_start_ms": start,
            "window_end_ms": end, "metadata": dict(meta or {})}


# ── I1: compounds on sliding windows ─────────────────────────────────────────

class _OneShotCompound:
    """Fires 'test_compound' in every window that holds a video signal."""
    def evaluate(self, speaker_id, voice_signals, language_signals, video_signals,
                 fusion_signals, window_start_ms, window_end_ms, profile=None,
                 conversation_signals=None):
        if not [s for s in video_signals if s["signal_type"] == "self_touch"]:
            return []
        return [_sig("test_compound", window_start_ms, window_end_ms, agent="fusion")]


def test_compound_span_is_local_despite_session_wide_context():
    voice = [_sig("tone_classification", t, t + 2000, agent="voice") for t in range(0, 600_000, 2500)]
    video = [_sig("self_touch", 60_000, 62_000), _sig("body_mirroring", 5_400, 1_740_000)]
    convo = [_sig("conversation_balance", 65_760, 1_736_673, agent="conversation")]
    out = run_compound(_OneShotCompound(), "Speaker_0", voice, [], video, convo, [], None)
    assert len(out) == 1
    assert 50_000 <= out[0]["window_start_ms"] and out[0]["window_end_ms"] <= 75_000


# ── I2: video onsets ─────────────────────────────────────────────────────────

def _frame(ts, touch=False):
    f = FrameFeatures(timestamp_ms=ts, frame_idx=ts // 200)
    f.face_index, f.face_detected, f.face_box_area = 0, True, 0.05
    f.face_centre_x = f.face_centre_y = 0.5
    f.hand_near_face = touch
    return f


def test_window_records_when_the_hand_touched_the_face():
    frames = [_frame(t, touch=82_400 <= t <= 83_200) for t in range(82_000, 84_000, 200)]
    (w,) = WindowAggregator().aggregate(frames)
    assert w.event_spans["hand_near_face"] == (82_400, 83_200)


def test_make_signal_stamps_event_times_for_mapped_types_only():
    eng = BodyRuleEngine()
    w = WindowFeatures(window_start_ms=82_000, window_end_ms=84_000)
    w.event_spans = {"hand_near_face": (82_400, 83_200)}
    eng._current_w = w
    touch = eng._make_signal("BODY-TOUCH-01", "self_touch", "Face_1", 0.4, "x", 0.5, 82_000, 84_000)
    lean = eng._make_signal("BODY-LEAN-01", "body_lean", "Face_1", 0.4, "x", 0.5, 82_000, 84_000)
    assert (touch["metadata"]["event_start_ms"], touch["metadata"]["event_end_ms"]) == (82_400, 83_200)
    assert touch["window_start_ms"] == 82_000                     # persisted window unchanged
    assert "event_start_ms" not in lean["metadata"]


# ── I3/I4: voice + language onsets ───────────────────────────────────────────

def test_fillers_counted_once_at_their_word_time():
    seg = {"start_ms": 0, "end_ms": 9000, "text": "so um we sort of did it", "words": [
        {"word": "so", "start": 0.0}, {"word": "um", "start": 1.2}, {"word": "we", "start": 1.6},
        {"word": "sort", "start": 6.1}, {"word": "of", "start": 6.3},
        {"word": "did", "start": 6.6}, {"word": "it", "start": 6.9},
    ]}
    fe = VoiceFeatureExtractor()
    first = fe._count_fillers([seg], 0, 5000)
    second = fe._count_fillers([seg], 5000, 10_000)
    assert first["filler_count"] == 1 and first["filler_event_start_ms"] == 1200
    assert second["filler_count"] == 1 and second["filler_event_start_ms"] == 6100


def test_concat_offset_maps_back_across_segment_gaps():
    segs = [{"start_ms": 1000, "end_ms": 2000}, {"start_ms": 4000, "end_ms": 6000}]
    m = VoiceFeatureExtractor._concat_offset_to_abs_ms
    assert m(500, segs, 0, 5000) == 1500
    assert m(1500, segs, 0, 5000) == 4500


def test_phrase_located_inside_a_long_utterance():
    text = "intro words here and then we need to think about the price before we sign"
    words = [{"word": w, "start": i * 1.0, "end": i * 1.0 + 0.5} for i, w in enumerate(text.split())]
    seg = {"start_ms": 0, "end_ms": 20_000, "text": text, "words": words}
    pos = text.index("the price")
    matches = [{"category": "price", "matched_text": "the price", "position": pos}]
    LanguageFeatureExtractor._stamp_match_times(seg, text, matches)
    assert matches[0]["start_ms"] == 10_000 and matches[0]["end_ms"] == 11_500


# ── I5: scope + presence gaps ────────────────────────────────────────────────

def test_scope_by_producer_and_span():
    assert scope_of(_sig("body_mirroring", 0, 4000)) == "session"
    assert scope_of(_sig("self_touch", 0, 2000)) == "moment"
    assert scope_of(_sig("verbal_nonverbal_discordance", 5_400, 1_740_000, agent="fusion")) == "session"
    assert scope_of(_sig("x", 0, 999_999, meta={"scope": "moment"})) == "moment"


def test_eye_contact_blocks_do_not_bridge_camera_off():
    def win(t):
        w = WindowFeatures(window_start_ms=t, window_end_ms=t + 2000, frame_count=10)
        w.face_detection_rate, w.gaze_on_screen_pct = 1.0, 0.95
        w.face_centre_x = w.face_centre_y = 0.5
        return w
    windows = [win(t) for t in range(0, 20_000, 2000)] + [win(t) for t in range(70_000, 90_000, 2000)]
    sigs = GazeRuleEngine()._rule_screen_contact(windows, GazeBaseline(speaker_id="Face_1"), "Face_1")
    assert sigs
    assert all(s["window_end_ms"] <= 20_000 or s["window_start_ms"] >= 70_000 for s in sigs)


def test_persist_adds_scope_to_copies_and_keeps_one_row_per_window(monkeypatch):
    import core.database as db
    captured = {}

    async def fake_insert(session_id, signals, speaker_map):
        captured["signals"] = signals
        return len(signals)

    monkeypatch.setattr(db, "insert_signals", fake_insert)

    class _Pool:
        async def execute(self, *a):
            return None

    rows = [_sig("self_touch", t, t + 2000) for t in range(0, 10_000, 2000)]
    asyncio.run(AnalysisPipeline.__new__(AnalysisPipeline)._persist_signals(
        "00000000-0000-0000-0000-000000000001", rows, {}, "video", _Pool()))
    assert len(captured["signals"]) == 5
    assert all(s["metadata"]["scope"] == "moment" for s in captured["signals"])
    assert "scope" not in rows[0]["metadata"]


# ── I6: display-time merging ─────────────────────────────────────────────────

def test_merge_runs_joins_consecutive_repeats_by_event_time():
    a = _sig("self_touch", 82_000, 84_000, conf=0.4, meta={"event_start_ms": 82_400, "event_end_ms": 83_800})
    b = _sig("self_touch", 84_000, 86_000, conf=0.6, meta={"event_start_ms": 84_000, "event_end_ms": 85_600})
    c = _sig("self_touch", 90_000, 92_000, meta={"event_start_ms": 90_200, "event_end_ms": 91_000})
    other = _sig("self_touch", 84_000, 86_000, spk="Speaker_1")
    runs = merge_runs([a, b, c, other])
    mine = [r for r in runs if r["speaker_id"] == "Speaker_0"]
    assert len(mine) == 2 and len(runs) == 3
    assert event_span(mine[0]) == (82_400, 85_600) and mine[0]["confidence"] == 0.6
    assert (mine[0]["window_start_ms"], mine[0]["window_end_ms"]) == (82_000, 86_000)
    assert a["metadata"]["event_end_ms"] == 83_800                 # inputs untouched


def test_overlay_timeline_skips_session_scope_and_uses_event_time():
    sigs = [
        _sig("self_touch", 82_000, 84_000, meta={"event_start_ms": 82_400, "event_end_ms": 83_200}),
        _sig("verbal_nonverbal_discordance", 5_400, 1_740_000, agent="fusion"),
    ]
    tl = LabelTimeline(sigs)
    assert tl.active_at(82_100) == []
    assert [s["signal_type"] for s in tl.active_at(82_500)] == ["self_touch"]
    assert tl.active_at(83_500) == []
