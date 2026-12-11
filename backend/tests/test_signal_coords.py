"""
Batch H — every video signal carries its own face's coordinates, and the
/video-signals merge only aliases session-locked faces.
"""
import pytest

from services.video_agent.body_rules import BodyRuleEngine
from services.video_agent.calibration import BodyBaseline, FacialBaseline, GazeBaseline
from services.video_agent.feature_extractor import WindowFeatures
from services.video_agent.gaze_rules import GazeRuleEngine

CX = {"Face_0": 0.2, "Face_1": 0.8}


def _win(i, cx, off_screen=True):
    w = WindowFeatures(window_start_ms=i * 2000, window_end_ms=(i + 1) * 2000, frame_count=10)
    w.face_centre_x, w.face_centre_y = cx, 0.5
    w.face_box_area_mean = 0.05
    w.face_detection_rate = 1.0
    w.body_detection_rate = 1.0
    w.gaze_on_screen_pct = 0.05 if off_screen else 0.9
    w.head_shoulder_dist_mean = 0.20          # baseline 0.30 → forward lean every window
    return w


def _windows():
    return {spk: [_win(i, cx) for i in range(12)] for spk, cx in CX.items()}


# Both people look away / lean at the same 4 irregular moments (evenly spaced
# episodes would realign under a circular shift and rightly count as chance).
SYNC_RUNS = (10, 33, 71, 104)


def _sync_win(i, cx):
    w = _win(i, cx, off_screen=any(r <= i < r + 4 for r in SYNC_RUNS))
    if not w.gaze_on_screen_pct < 0.3:
        w.head_shoulder_dist_mean = 0.30      # at baseline — no lean outside the episodes
    return w


def _sync_windows():
    """4 min where both people share 4 brief episodes — synchrony that beats chance."""
    return {spk: [_sync_win(i, cx) for i in range(120)] for spk, cx in CX.items()}


def _baselines():
    return {
        spk: (FacialBaseline(speaker_id=spk),
              BodyBaseline(speaker_id=spk, head_shoulder_dist_mean=0.30),
              GazeBaseline(speaker_id=spk))
        for spk in CX
    }


def _assert_own_coords(signals, types):
    seen = set()
    for s in signals:
        if s["signal_type"] in types:
            seen.add(s["signal_type"])
            assert s["metadata"]["face_centre_x"] == pytest.approx(CX[s["speaker_id"]]), s
    assert seen == set(types), f"expected {types}, got {seen}"


def test_multi_window_and_cross_speaker_gaze_signals_use_own_face():
    engine = GazeRuleEngine()
    sigs = engine.evaluate(_sync_windows(), _baselines())
    _assert_own_coords(sigs, {"screen_contact", "sustained_distraction", "gaze_synchrony"})
    assert engine._current_w is None


def test_body_mirroring_uses_each_members_face():
    engine = BodyRuleEngine()
    sigs = engine.evaluate(_sync_windows(), _baselines())
    _assert_own_coords(sigs, {"body_mirroring"})


def test_constant_behaviour_is_not_synchrony():
    # Both look away and lean in every window: co-occurrence is guaranteed by
    # chance, so neither synchrony rule may fire.
    gaze = GazeRuleEngine().evaluate(_windows(), _baselines())
    body = BodyRuleEngine().evaluate(_windows(), _baselines())
    assert not [s for s in gaze + body if s["signal_type"] in ("gaze_synchrony", "body_mirroring")]


def test_coords_for_ignores_windows_without_position():
    w0 = _win(0, 0.0)
    w0.face_centre_y = 0.0
    coords = GazeRuleEngine._coords_for([w0, _win(1, 0.4)])
    assert coords["face_centre_x"] == pytest.approx(0.4)
    assert GazeRuleEngine._coords_for([w0]) == {}


# ── /video-signals helpers ────────────────────────────────────────────────────

from api.sessions import _fill_grid_positions, _session_lock_aliases  # noqa: E402


def _row(spk, reg, method="", st="facial_emotion", start=0, pos=""):
    return {"speaker_id": spk, "registry_id": reg, "match_method": method,
            "signal_type": st, "start_ms": start, "metadata": {"grid_position": pos} if pos else {}}


def test_only_session_locked_face_is_aliased():
    rows = [
        _row("Speaker_0", "r1", "face_voice_fused"),
        _row("Face_1", "r1", "session_lip_sync_lock"),
        _row("Face_2", "r1", "face_embedding"),        # same identity, not locked
    ]
    assert _session_lock_aliases(rows) == {"Face_1": "Speaker_0"}


def test_two_faces_sharing_registry_without_lock_stay_separate():
    rows = [_row("Face_1", "r9", "face_embedding"), _row("Face_2", "r9", "face_embedding")]
    assert _session_lock_aliases(rows) == {}


def test_grid_position_fallback_uses_nearest_presence_in_time():
    sigs = [
        _row("Face_1", "", st="presence_detected", start=0, pos="top-left"),
        _row("Face_1", "", st="presence_detected", start=60_000, pos="bottom-right"),
        _row("Face_1", "", st="screen_contact", start=58_000),
    ]
    _fill_grid_positions(sigs)
    assert sigs[2]["metadata"]["grid_position"] == "bottom-right"
