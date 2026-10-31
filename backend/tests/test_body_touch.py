"""
Batch IV — video/accuracy fixes: self-touch, crossed arms, nod/shake, posture
transitions, blink on soft video, signal-graph export cap, LLM timeout.
"""
import asyncio
from types import SimpleNamespace as P

import pytest

import shared.utils.llm_client as llm
from services.fusion_agent.signal_graph import SignalGraph
from services.video_agent.body_rules import PostureStateMachine, _swing_reversals
from services.video_agent.feature_extractor import (
    FrameFeatures, VideoFeatureExtractor, WindowAggregator,
)
from services.video_agent.gaze_rules import GazeRuleEngine

FACE = [P(x=x, y=y) for x in (0.40, 0.60) for y in (0.20, 0.40)]   # face box x .40–.60, y .20–.40


def _hand(x, y, tips_dy=0.0):
    """21 hand landmarks: wrist at (x, y+0.08), fingertips around (x, y+tips_dy)."""
    lm = [P(x=x, y=y + 0.08) for _ in range(21)]
    for i in (4, 8, 12, 16, 20):
        lm[i] = P(x=x + (i - 12) * 0.004, y=y + tips_dy)
    return lm


# ── IV1: self-touch ──────────────────────────────────────────────────────────

def test_hand_on_chin_is_a_touch():
    assert VideoFeatureExtractor._check_hand_near_face_single([_hand(0.5, 0.42)], FACE)


def test_gesture_in_front_of_chest_is_not_a_touch():
    # 0.53 is inside the old 70%-below-chin pad (0.54) but far below the chin.
    assert not VideoFeatureExtractor._check_hand_near_face_single([_hand(0.5, 0.53)], FACE)


def test_wrist_or_palm_edge_alone_is_not_a_touch():
    hand = _hand(0.5, 0.60)
    hand[0] = P(x=0.5, y=0.38)                     # only the wrist reaches the face box
    assert not VideoFeatureExtractor._check_hand_near_face_single([hand], FACE)


def _touch_frame(ts, touch, velocity=0.0):
    f = FrameFeatures(timestamp_ms=ts, frame_idx=ts // 200)
    f.face_detected, f.hand_near_face, f.hand_velocity = True, touch, velocity
    return f


def test_single_frame_or_moving_hand_is_not_a_sustained_touch():
    lone = [_touch_frame(0, False), _touch_frame(200, True), _touch_frame(400, False)]
    assert WindowAggregator._stable_touch(lone) == [False, False, False]
    held = [_touch_frame(0, True), _touch_frame(200, True), _touch_frame(400, False)]
    assert WindowAggregator._stable_touch(held) == [True, True, False]
    sweeping = [_touch_frame(t, True, velocity=0.3) for t in (0, 200, 400)]
    assert WindowAggregator._stable_touch(sweeping) == [False, False, False]


# ── IV2: crossed arms ────────────────────────────────────────────────────────

def _pose(elbow_vis=0.9, elbow_y=0.75):
    lm = [P(x=0.5, y=0.5, visibility=0.9) for _ in range(33)]
    lm[11], lm[12] = P(x=0.65, y=0.6, visibility=0.9), P(x=0.35, y=0.6, visibility=0.9)   # shoulders
    lm[23], lm[24] = P(x=0.6, y=1.0, visibility=0.9), P(x=0.4, y=1.0, visibility=0.9)     # hips
    lm[15], lm[16] = P(x=0.55, y=0.75, visibility=0.9), P(x=0.45, y=0.75, visibility=0.9)  # wrists crossed
    lm[13], lm[14] = P(x=0.7, y=elbow_y, visibility=elbow_vis), P(x=0.3, y=elbow_y, visibility=elbow_vis)
    return lm


def test_crossed_arms_needs_visible_in_frame_elbows():
    assert VideoFeatureExtractor._detect_crossed_arms(_pose())
    assert not VideoFeatureExtractor._detect_crossed_arms(_pose(elbow_vis=0.3))   # cropped by webcam
    assert not VideoFeatureExtractor._detect_crossed_arms(_pose(elbow_y=1.2))     # extrapolated off-frame


def test_posture_shift_needs_two_windows():
    sm = PostureStateMachine()
    seq = [(0, "engaged"), (2000, "engaged"), (4000, "closed"), (6000, "engaged"),
           (8000, "closed"), (10_000, "closed")]
    out = [sm.update(t, s) for t, s in seq]
    fired = [o for o in out if o]
    assert len(fired) == 1
    assert fired[0]["label"] == "defensive_shift" and fired[0]["timestamp_ms"] == 8000


# ── IV3: nod / shake ─────────────────────────────────────────────────────────

def test_landmark_jitter_is_not_a_nod():
    jitter = [0.0, 1.5, -1.0, 1.2, -1.4, 0.8, -1.1, 1.5, -0.9, 1.0]
    assert _swing_reversals(jitter, list(range(0, 2000, 200)), 3.0)[0] == 0


def test_real_nod_counts_reversals_and_times_the_gesture():
    nod = [0.0, 4.0, 8.0, 3.0, -1.0, 4.0, 8.0, 3.0, 0.0, 0.0]
    count, t0, t1 = _swing_reversals(nod, list(range(0, 2000, 200)), 3.0)
    assert count >= 2 and t0 == 0 and t1 is not None and t1 > t0


# ── IV4 / IV6 / IV7 ──────────────────────────────────────────────────────────

def test_blink_rules_off_on_soft_video():
    assert not GazeRuleEngine.blink_reliable(P(sharpness_norm=0.0))
    assert GazeRuleEngine.blink_reliable(P(sharpness_norm=0.5))
    assert GazeRuleEngine.blink_reliable(None)


def test_acomplete_honours_timeout(monkeypatch):
    async def slow(*a, **k):
        await asyncio.sleep(1)
        return "late"
    monkeypatch.setattr(llm, "_acomplete_openai", slow)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(llm.acomplete("s", "u", model="gpt-4o-mini", timeout=0.05))


def test_signal_graph_export_keeps_each_nodes_strongest_edges():
    g = SignalGraph()
    g.nodes = {f"n{i}": {"id": f"n{i}", "type": "x"} for i in range(30)}
    g.edges = [{"source": f"n{i}", "target": f"n{j}", "weight": float(i + j), "relationship": "co"}
               for i in range(30) for j in range(i + 1, 30)]
    full, capped = g.to_json(), g.to_json(max_edges_per_node=3)
    assert full["stats"]["edge_count"] == len(g.edges) == 435
    assert capped["stats"]["exported_edge_count"] == len(capped["edges"]) <= 30 * 3
    top = max(g.edges, key=lambda e: e["weight"])
    assert top in capped["edges"]
