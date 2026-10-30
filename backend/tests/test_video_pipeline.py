"""
Batch F — video pipeline fixes, exercised with synthetic frames/windows/crops.
No MediaPipe / InsightFace / ONNX model is needed.
"""
import numpy as np
import pytest

from services.video_agent.feature_extractor import (
    UNTRACKED_FACE_INDEX,
    FaceEmbeddingExtractor,
    FrameFeatures,
    LightASDClassifier,
    SpeakerFaceMapper,
    VideoFeatureExtractor,
    VideoQuality,
    WindowAggregator,
    WindowFeatures,
)
from services.video_agent.calibration import observed_blink_rate
from services.video_agent.main import VideoPipeline


def _ff(ts, face_index, cx=0.5, cy=0.5, area=0.05, detected=True):
    ff = FrameFeatures(timestamp_ms=ts, frame_idx=ts // 200)
    ff.face_index = face_index
    ff.face_detected = detected
    ff.face_centre_x, ff.face_centre_y, ff.face_box_area = cx, cy, area
    return ff


# ── F0: quality tiers ─────────────────────────────────────────────────────────

def test_video_quality_default_reproduces_1080p_constants():
    vq = VideoQuality.default()
    assert vq.min_track_area == pytest.approx(0.02, abs=1e-3)
    assert vq.arcface_min_area == pytest.approx(0.005, abs=1e-4)
    assert vq.asd_min_area == pytest.approx(0.001, abs=1e-4)
    assert vq.merge_guard_h == pytest.approx(0.07, abs=1e-3)


def test_video_quality_720p_is_degraded_with_corrected_pixels():
    vq = VideoQuality.from_frame(1280, 720, 30.0)
    assert vq.face_tier_value == "DEGRADED"
    assert vq.min_track_area == pytest.approx((110 / 720) ** 2)
    assert vq.merge_guard_h == pytest.approx(50 / 720)


def test_quality_mult_only_penalises_pristine_band():
    from services.video_agent.base_rule_engine import BaseVideoRuleEngine
    std = VideoQuality.from_frame(1920, 1080, 30.0)
    assert BaseVideoRuleEngine._face_quality_mult(0.021, std) == 1.0
    pri = VideoQuality.from_frame(3840, 2160, 30.0, sharpness_norm=0.9)
    assert pri.face_tier_value == "PRISTINE"
    assert BaseVideoRuleEngine._face_quality_mult(pri.min_track_area, pri) == 0.6
    assert BaseVideoRuleEngine._face_quality_mult(pri.quality_mult_ceiling_area, pri) == 1.0


def test_same_tile_fallback_branch_now_merges():
    # Both tracks tiny (face_h 0.05 < guard) → floor 0.55; sim 0.45 is below the floor
    # but the tracks share a tile, so the position fallback must allow the merge.
    a = np.array([1.0, 0.0])
    b = np.array([0.45, np.sqrt(1 - 0.45 ** 2)])
    canonical = VideoFeatureExtractor._merge_tracks_by_embedding(
        {0: a, 1: b},
        threshold=0.45,
        frame_counts={0: 100, 1: 10},
        track_face_heights={0: 0.05, 1: 0.05},
        track_centroids={0: (0.30, 0.30), 1: (0.31, 0.30)},
    )
    assert canonical[1] == 0


# ── F0/F5: sentinel + aggregator ─────────────────────────────────────────────

def test_aggregator_skips_untracked_and_counts_detection_rate_against_expected():
    frames = [_ff(t, 0, cx=0.2) for t in range(0, 2000, 200)][:5]          # 5 of 10 expected
    frames += [_ff(t, UNTRACKED_FACE_INDEX, cx=0.9, area=0.004) for t in range(0, 2000, 200)]
    windows = WindowAggregator().aggregate(frames)
    assert [w.face_index for w in windows] == [0]
    assert windows[0].face_detection_rate == pytest.approx(0.5)
    assert windows[0].face_centre_x == pytest.approx(0.2)


def test_single_frame_window_keeps_real_centre():
    windows = WindowAggregator().aggregate([_ff(400, 3, cx=0.7, cy=0.4)])
    assert windows[0].face_centre_x == pytest.approx(0.7)
    assert windows[0].face_centre_y == pytest.approx(0.4)


def test_lip_activity_map_ignores_untracked_faces():
    frames = []
    for t in range(0, 2000, 200):
        f = _ff(t, UNTRACKED_FACE_INDEX)
        f.blendshapes = {"jawOpen": 0.5}
        frames.append(f)
    assert VideoFeatureExtractor.build_lip_activity_map(frames) == {}


# ── F1/F2: ASD alignment ─────────────────────────────────────────────────────

def test_asd_runs_split_on_gaps():
    crops = [(t, None) for t in (0, 40, 80, 5000, 5040)]
    runs = LightASDClassifier._split_runs(crops)
    assert [len(r) for r in runs] == [3, 2]


def test_asd_audio_indexed_at_each_crop_timestamp():
    clf = LightASDClassifier.__new__(LightASDClassifier)
    clf._sess = object()
    seen = {}

    def fake_onnx(audio_batch, vis_batch):
        seen["audio"] = audio_batch
        return np.zeros((1, vis_batch.shape[1]), dtype=np.float32)

    clf._run_onnx = fake_onnx
    fps = 25.0
    log_mel = np.tile(np.arange(10_000, dtype=np.float32), (13, 1))  # column value = column index
    gray = np.zeros((LightASDClassifier.CROP_SIZE, LightASDClassifier.CROP_SIZE), np.uint8)
    crops = [(0, gray), (40, gray), (10_000, gray)]                    # 10 s gap before the last
    clf._infer_chunk(crops, log_mel, fps)
    cols = seen["audio"][0, :, 0]
    assert list(cols[:4]) == [0, 1, 2, 3]
    assert list(cols[8:12]) == [1000, 1001, 1002, 1003]                # 10 s × 100 cols/s


def test_crop_face_roundtrips_through_infer_decode():
    bgr = np.full((200, 200, 3), 128, np.uint8)
    gray, enc = LightASDClassifier.crop_face(bgr, 10, 10, 50, 50)
    assert gray.shape == (50, 50) and enc.ndim == 1


# ── F3: ArcFace picks the centre face ────────────────────────────────────────

class _Face:
    def __init__(self, bbox, emb):
        self.bbox = np.array(bbox, dtype=np.float32)
        self.embedding = np.array(emb, dtype=np.float32)


def test_arcface_embeds_face_nearest_crop_centre_not_largest():
    ext = FaceEmbeddingExtractor.__new__(FaceEmbeddingExtractor)
    ext._available = True
    big_neighbour = _Face([0, 0, 120, 120], [1.0, 0.0])
    small_target = _Face([130, 130, 170, 170], [0.0, 1.0])

    class _App:
        def get(self, img):
            return [big_neighbour, small_target]

    ext._app = _App()
    crop = np.full((300, 300, 3), 100, np.uint8)
    res = ext.extract_from_crops({7: crop})
    assert res[7][0] == pytest.approx([0.0, 1.0])


# ── F6: position fallback ────────────────────────────────────────────────────

def test_position_fallback_merges_only_non_overlapping_same_place():
    frames = [_ff(t, 0, cx=0.3) for t in range(0, 1000, 200)]
    frames += [_ff(t, 5, cx=0.31) for t in range(2000, 3000, 200)]   # same place, later
    frames += [_ff(t, 6, cx=0.32) for t in range(0, 1000, 200)]      # same place, same time
    merged = VideoFeatureExtractor._merge_tracks_by_position(frames, {5, 6}, {0})
    assert merged == {5: 0}


# ── F7: grid clustering ──────────────────────────────────────────────────────

def _win(fi, cx, cy=0.5):
    return WindowFeatures(window_start_ms=0, window_end_ms=2000, face_index=fi,
                          face_centre_x=cx, face_centre_y=cy)


def test_grid_reindex_keeps_neighbouring_tiles_separate():
    windows = [_win(0, 0.305), _win(1, 0.495)]
    _, old_to_new, _ = VideoPipeline._reindex_by_position(windows)
    assert old_to_new[0] != old_to_new[1]


def test_grid_reindex_merges_jitter_unless_embeddings_disagree():
    windows = [_win(0, 0.29), _win(0, 0.30), _win(1, 0.31)]
    _, same, _ = VideoPipeline._reindex_by_position(windows)
    assert same[0] == same[1]
    windows = [_win(0, 0.29), _win(0, 0.30), _win(1, 0.31)]
    _, diff, _ = VideoPipeline._reindex_by_position(
        windows, track_embeddings={0: [1.0, 0.0], 1: [0.0, 1.0]},
    )
    assert diff[0] != diff[1]


# ── F8: mapper ───────────────────────────────────────────────────────────────

def _mwin(fi, s, e):
    return WindowFeatures(window_start_ms=s, window_end_ms=e, face_index=fi, frame_count=10)


def test_active_tile_cannot_reuse_a_linked_speaker():
    mapper = SpeakerFaceMapper()
    mapper.set_active_tile_tags({1: "Speaker_0"})
    windows = [_mwin(0, 0, 2000), _mwin(1, 0, 2000)]
    diar = [{"speaker": "Speaker_0", "start_ms": 0, "end_ms": 1000},
            {"speaker": "Speaker_1", "start_ms": 1000, "end_ms": 2000}]
    lip = {
        0: [(t, 0.8 if t < 1000 else 0.1) for t in range(0, 2000, 200)],
        1: [(t, 0.5) for t in range(0, 2000, 200)],
    }
    _, _, f2s = mapper.assign(windows, diar, lip_activity_map=lip)
    assert f2s.get(0) == "Speaker_0"
    assert f2s.get(1) != "Speaker_0"


def test_empty_asd_scores_fall_back_to_lip_sync():
    mapper = SpeakerFaceMapper()
    windows = [_mwin(0, 0, 2000), _mwin(1, 0, 2000)]
    diar = [{"speaker": "Speaker_0", "start_ms": 0, "end_ms": 1000},
            {"speaker": "Speaker_1", "start_ms": 1000, "end_ms": 2000}]
    lip = {
        0: [(t, 0.8 if t < 1000 else 0.1) for t in range(0, 2000, 200)],
        1: [(t, 0.1 if t < 1000 else 0.8) for t in range(0, 2000, 200)],
    }
    _, _, f2s = mapper.assign(windows, diar, lip_activity_map=lip, asd_scores={})
    assert f2s == {0: "Speaker_0", 1: "Speaker_1"}


def test_visibility_gate_rejects_mostly_absent_face():
    mapper = SpeakerFaceMapper()
    diar = [{"speaker": "Speaker_0", "start_ms": 0, "end_ms": 5000}]
    lip = {0: [(0, 0.9), (200, 0.9), (4000, 0.1)]}       # 2 of 25 expected samples
    _, assignment_scores = mapper._lip_sync_assignment([0], ["Speaker_0"], diar, lip)
    assert assignment_scores.get(0, 0.0) == 0.0   # segment gated out → no evidence


# ── F9: blink ────────────────────────────────────────────────────────────────

def test_blink_baseline_counts_zero_windows():
    wins = []
    for i in range(10):
        w = WindowFeatures(window_start_ms=i * 2000, window_end_ms=(i + 1) * 2000, frame_count=10)
        w.blink_count = 1 if i % 2 == 0 else 0
        wins.append(w)
    # 5 blinks over 100 frames @5fps = 20 s → 15 bpm (excluding zeros gave 30 bpm)
    assert observed_blink_rate(wins) == pytest.approx(15.0)


def test_blink_rate_none_when_too_little_face_time():
    w = WindowFeatures(window_start_ms=0, window_end_ms=2000, frame_count=10)
    assert observed_blink_rate([w]) is None
