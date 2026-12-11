from services.video_agent.feature_extractor import SpeakerFaceMapper, WindowFeatures


def _window(face_index: int, start_ms: int, end_ms: int) -> WindowFeatures:
    return WindowFeatures(
        window_start_ms=start_ms,
        window_end_ms=end_ms,
        face_index=face_index,
        frame_count=10,
    )


def test_time_overlap_assignment_is_not_exported_as_identity_link():
    mapper = SpeakerFaceMapper()
    windows = [
        _window(0, 0, 2000),
        _window(1, 0, 2000),
    ]
    diar_segments = [
        {"speaker": "Speaker_0", "start_ms": 0, "end_ms": 2000},
        {"speaker": "Speaker_1", "start_ms": 0, "end_ms": 2000},
    ]

    windows_by_face, lip_sync_scores, face_to_speaker = mapper.assign(
        windows, diar_segments, lip_activity_map=None
    )

    assert set(windows_by_face.keys()) == {"Face_0", "Face_1"}
    assert lip_sync_scores == {}
    assert face_to_speaker == {}


def test_weak_lip_sync_assignment_is_not_exported_as_identity_link():
    mapper = SpeakerFaceMapper()
    windows = [
        _window(0, 0, 2000),
        _window(1, 0, 2000),
    ]
    diar_segments = [
        {"speaker": "Speaker_0", "start_ms": 0, "end_ms": 1000},
        {"speaker": "Speaker_1", "start_ms": 1000, "end_ms": 2000},
    ]
    lip_activity_map = {
        0: [(250, 0.50), (1250, 0.49)],
        1: [(250, 0.49), (1250, 0.50)],
    }

    _, lip_sync_scores, face_to_speaker = mapper.assign(
        windows, diar_segments, lip_activity_map=lip_activity_map
    )

    assert lip_sync_scores == {}
    assert face_to_speaker == {}


def test_positive_lip_sync_assignment_is_exported_as_identity_link():
    mapper = SpeakerFaceMapper()
    windows = [
        _window(0, 0, 2000),
        _window(1, 0, 2000),
    ]
    diar_segments = [
        {"speaker": "Speaker_0", "start_ms": 0, "end_ms": 1000},
        {"speaker": "Speaker_1", "start_ms": 1000, "end_ms": 2000},
    ]
    # 5 fps samples (the extractor's TARGET_FPS) so each 1s segment passes the
    # mapper's visibility gate (≥ 50% of the expected samples present).
    lip_activity_map = {
        0: [(t, 0.80 if t < 1000 else 0.10) for t in range(0, 2000, 200)],
        1: [(t, 0.10 if t < 1000 else 0.80) for t in range(0, 2000, 200)],
    }

    _, lip_sync_scores, face_to_speaker = mapper.assign(
        windows, diar_segments, lip_activity_map=lip_activity_map
    )

    assert face_to_speaker == {0: "Speaker_0", 1: "Speaker_1"}
    assert lip_sync_scores["Speaker_0"] > 0
    assert lip_sync_scores["Speaker_1"] > 0


def _link(shown: dict[int, list[int]], said: dict[str, list[int]], **kw):
    """Links when each face is on screen, and each voice speaks, in the given seconds."""
    windows = [_window(face, t * 1000, (t + 1) * 1000) for face, times in shown.items() for t in times]
    segments = [{"speaker": v, "start_ms": t * 1000, "end_ms": (t + 1) * 1000} for v, times in said.items() for t in times]
    by_face, scores, links = SpeakerFaceMapper().assign(windows, segments, **kw)
    return links, scores, {w.is_speaking for ws in by_face.values() for w in ws}


def test_one_voice_is_not_pinned_on_one_of_several_faces_always_on_screen():
    both = {0: list(range(10)), 1: list(range(10))}
    moving = {0: [(t, 0.1) for t in range(0, 10000, 200)], 1: [(t, 0.9) for t in range(0, 10000, 200)]}
    for lips in (None, moving):                                # used to pick Face_0, though only Face_1's lips move
        assert _link(both, {"Speaker_0": list(range(10))}, lip_activity_map=lips) == ({}, {}, {False})


def test_a_view_that_switches_to_whoever_speaks_still_links_them():
    links, scores, _ = _link({0: [0, 1, 2, 3], 1: [4, 5, 6, 7]}, {"Speaker_0": [4, 5, 6, 7], "Speaker_1": [0, 1, 2, 3]})
    assert links == {0: "Speaker_1", 1: "Speaker_0"} and scores == {"Speaker_0": 1.0, "Speaker_1": 1.0}


def test_a_listener_shown_briefly_does_not_prevent_the_link():
    links, _, _ = _link({0: list(range(8)), 1: [3, 4]}, {"Speaker_0": list(range(8))})
    assert links == {0: "Speaker_0"}


def test_a_single_face_with_a_single_voice_is_linked():
    assert _link({0: [0, 1, 2]}, {"Speaker_0": [0, 1, 2]})[0] == {0: "Speaker_0"}
