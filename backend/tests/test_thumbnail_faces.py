"""
Batch II — screenshare thumbnail faces: admitted only in screenshare, reduced
rule set, occupant changes split the track, unconfirmed identity → presence only.
"""
import numpy as np
import pytest

from services.video_agent.base_rule_engine import BaseVideoRuleEngine
from services.video_agent.body_rules import BodyRuleEngine
from services.video_agent.feature_extractor import (
    UNTRACKED_FACE_INDEX, CentroidTracker, FrameFeatures, IdentityVerifier,
    TrackletSplitter, VideoFeatureExtractor, WindowFeatures,
)
from services.video_agent.main import VideoPipeline

MIN_TRACK = 0.0125          # DEGRADED tier gate
THUMB = 48 ** 2 / (1832 * 982)


def _ff(area, ts=0, cx=0.9, cy=0.1):
    f = FrameFeatures(timestamp_ms=ts, frame_idx=ts // 200)
    f.face_detected, f.face_box_area = True, area
    f.face_centre_x, f.face_centre_y = cx, cy
    return f


# ── II1: gate ────────────────────────────────────────────────────────────────

def test_thumbnail_admitted_only_during_screenshare():
    gate = VideoFeatureExtractor._apply_track_gate
    small = _ff(0.0035)                                   # ~80 px sidebar face
    assert gate([small], "screenshare", MIN_TRACK, THUMB, True) == [small] and small.thumbnail
    other = _ff(0.0035)
    assert gate([other], "solo", MIN_TRACK, THUMB, True) == []
    assert other.face_index == UNTRACKED_FACE_INDEX


def test_flag_off_keeps_todays_gate():
    small, big = _ff(0.0035), _ff(0.03, cx=0.5)
    tracked = VideoFeatureExtractor._apply_track_gate([small, big], "screenshare", MIN_TRACK, THUMB, False)
    assert tracked == [big] and not big.thumbnail
    assert small.face_index == UNTRACKED_FACE_INDEX


def test_face_below_thumbnail_floor_stays_untracked():
    speck = _ff(THUMB * 0.5)
    assert VideoFeatureExtractor._apply_track_gate([speck], "screenshare", MIN_TRACK, THUMB, True) == []


# ── II2: occupant changes ────────────────────────────────────────────────────

class _Face:
    def __init__(self, bbox, emb, score=0.9):
        self.bbox, self.embedding, self.det_score = np.array(bbox, float), np.array(emb, float), score


class _FakeArcFace:
    """Returns one centred face whose embedding is whoever occupies the tile now."""
    def __init__(self, occupant):
        self.occupant = occupant

    def get(self, img):
        h, w = img.shape[:2]
        return [_Face([w / 2 - 5, h / 2 - 5, w / 2 + 5, h / 2 + 5], self.occupant())]


GEOFF = np.eye(512)[0]
SID = np.eye(512)[1]


def test_occupant_change_in_thumbnail_splits_the_track():
    now = {"ts": 0}
    app = _FakeArcFace(lambda: GEOFF if now["ts"] < 20_000 else SID)
    verifier = IdentityVerifier(app, similarity_threshold=0.5)
    bgr = np.zeros((982, 1832, 3), np.uint8)
    frames = []
    for ts in range(0, 40_000, 200):
        now["ts"] = ts
        f = _ff(0.0035, ts=ts)
        f.face_index, f.thumbnail = 7, True
        frames.append(f)
        verifier.check_thumbnails(bgr, ts, [f], 1832, 982)
    events = verifier.swap_events
    assert len(events) == 1 and 20_000 <= events[0].timestamp_ms <= 22_000
    tracker = CentroidTracker()
    tracker._next_id = 50
    TrackletSplitter(tracker).split_tracks(frames, events)
    before = {f.face_index for f in frames if f.timestamp_ms < events[0].timestamp_ms}
    after = {f.face_index for f in frames if f.timestamp_ms >= events[0].timestamp_ms}
    assert before == {7} and after == {50}


def test_split_parts_merge_into_the_right_people():
    canonical = VideoFeatureExtractor._merge_tracks_by_embedding(
        {0: GEOFF, 1: SID, 7: GEOFF * 0.95 + SID * 0.05, 50: SID * 0.95 + GEOFF * 0.05},
        threshold=0.40,
        frame_counts={0: 500, 1: 400, 7: 100, 50: 90},
        track_face_heights={0: 0.18, 1: 0.32, 7: 0.06, 50: 0.06},
        track_centroids={0: (0.5, 0.5), 1: (0.5, 0.5), 7: (0.9, 0.1), 50: (0.9, 0.1)},
    )
    assert canonical[7] == 0 and canonical[50] == 1


def _sid_tracks(sim):
    """Session 6d6060ec: full-screen Siddharth (Face_65) vs his screenshare thumbnail (Face_83)."""
    full = np.eye(512)[1]
    thumb = sim * full + np.sqrt(1 - sim ** 2) * np.eye(512)[2]
    return dict(
        track_embeddings={65: full, 83: thumb},
        threshold=0.40,
        frame_counts={65: 900, 83: 2200},                 # the thumbnail has MORE frames
        track_face_heights={65: 0.298, 83: 0.059},
        track_centroids={65: (0.50, 0.50), 83: (0.90, 0.15)},
        merge_guard_h=0.0509,
    )


def test_thumbnail_merges_with_the_same_person_full_screen():
    merge = VideoFeatureExtractor._merge_tracks_by_embedding
    assert merge(**_sid_tracks(0.765))[83] == 83                       # old behaviour: 0.80 cross-tile bar
    out = merge(**_sid_tracks(0.765), thumbnail_tids={83})
    assert out[83] == 65 and out[65] == 65                              # full-size track anchors


def test_thumbnail_of_a_different_person_stays_separate():
    out = VideoFeatureExtractor._merge_tracks_by_embedding(**_sid_tracks(0.05), thumbnail_tids={83})
    assert out[83] == 83


def test_non_thumbnail_pairs_keep_the_cross_tile_guard():
    out = VideoFeatureExtractor._merge_tracks_by_embedding(**_sid_tracks(0.765), thumbnail_tids=set())
    assert out[83] == 83


def test_reset_references_keeps_recorded_swaps():
    verifier = IdentityVerifier(None)
    verifier._swap_events.append(object())
    verifier._track_embeddings[3] = GEOFF
    verifier.reset_references()
    assert verifier._track_embeddings == {} and len(verifier._swap_events) == 1


# ── II3: reduced rule set + presence only ────────────────────────────────────

def _thumb_window():
    w = WindowFeatures(window_start_ms=0, window_end_ms=2000)
    w.thumbnail_pct, w.face_index = 1.0, 9
    return w


def test_thumbnail_signals_lower_confidence_and_drop_fine_grained_types():
    eng = BodyRuleEngine()
    eng._current_w = _thumb_window()
    nod = eng._make_signal("BODY-HEAD-01", "head_nod", "Face_9", 1.0, "x", 0.5, 0, 2000)
    touch = eng._make_signal("BODY-TOUCH-01", "self_touch", "Face_9", 1.0, "x", 0.5, 0, 2000)
    assert nod["confidence"] == pytest.approx(0.3) and nod["metadata"]["thumbnail"] is True
    kept = BaseVideoRuleEngine.apply_thumbnail_policy([nod, touch])
    assert [s["signal_type"] for s in kept] == ["head_nod"]


def test_unconfirmed_thumbnail_person_is_presence_only():
    full = WindowFeatures(window_start_ms=0, window_end_ms=2000)
    full.face_index = 3
    windows = {"Face_3": [full], "Face_9": [_thumb_window()]}
    assert set(VideoPipeline._behaviour_windows(windows, embedded_tids=set())) == {"Face_3"}
    assert set(VideoPipeline._behaviour_windows(windows, embedded_tids={9})) == {"Face_3", "Face_9"}
