"""
Analysis switches — transcript only / audio only / video only / everything.
Runs the real pipeline stages with stub agents and records which ones were called.
"""
import asyncio
import io
import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, UploadFile

import api._session_launch as launch
import core.database as database
from api import uploads
from pipeline.analysis_pipeline import AnalysisPipeline
from services.fusion_agent.narrative import _blank_unanalysed_fields, _build_context
from shared.models.analysis_scope import AnalysisScope

USER = {"id": "11111111-1111-1111-1111-111111111111", "role": "member", "org_id": "o", "email": "a@b.c"}
SEGMENTS = [
    {"speaker": "Speaker_0", "text": "hello there", "start_ms": 0, "end_ms": 1500},
    {"speaker": "Speaker_1", "text": "hi, good to see you", "start_ms": 1600, "end_ms": 3000},
]


def run(coro):
    return asyncio.run(coro)


# ── the switch rules ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("config, has_video, expected", [
    ({}, True, (True, True)),                                   # defaults unchanged
    ({}, False, (True, False)),
    (None, True, (True, True)),
    ({"run_behavioural": False}, True, (False, False)),         # old master switch
    ({"run_behavioural": False, "run_video": True}, True, (False, False)),
    ({"run_video": False}, True, (True, False)),                # audio only, video file
    ({"run_audio": False}, True, (False, True)),                # video only
    ({"run_audio": False, "run_video": False}, True, (False, False)),
    ({"run_audio": None, "run_video": None}, True, (True, True)),
])
def test_scope_from_config(config, has_video, expected):
    scope = AnalysisScope.from_config(config, has_video=has_video)
    assert (scope.audio, scope.video) == expected
    assert scope.transcript_only == (expected == (False, False))


# ── the pipeline honours them ────────────────────────────────────────────────

class _Repo:
    async def set_session_state(self, *a, **k):
        pass


class _Stub:
    """An agent that records its request and returns a fixed response."""

    def __init__(self, calls, name, response):
        self._calls, self._name, self._response = calls, name, response

    async def analyse(self, request=None, **kw):
        self._calls[self._name] = request if request is not None else kw
        return self._response


def _run_pipeline(monkeypatch, tmp_path, analysis_config, video=True, run_behavioural=True):
    async def nothing(*a, **k):
        return None

    async def speakers(session_id, rows):
        return {r["speaker_id"]: "id" for r in rows}

    for name in ("insert_transcript_segments", "save_report", "insert_alerts"):
        monkeypatch.setattr(database, name, nothing)
    monkeypatch.setattr(database, "upsert_speakers", speakers)

    calls: dict = {}
    voice_signal = {"speaker_id": "Speaker_0", "signal_type": "vocal_stress_score", "value": 0.4,
                    "confidence": 0.4, "window_start_ms": 0, "window_end_ms": 5000}
    p = AnalysisPipeline.__new__(AnalysisPipeline)
    p._redis_repo = _Repo()
    p._voice = _Stub(calls, "voice", {
        "duration_seconds": 3, "signals": [voice_signal], "summary": {},
        "speakers": [{"speaker_id": "Speaker_0"}, {"speaker_id": "Speaker_1"}],
        "transcript_segments": SEGMENTS,
    })
    p._language = _Stub(calls, "language", {"signals": [], "summary": {}})
    p._conversation = _Stub(calls, "conversation", {"signals": [], "summary": {}})
    p._video = _Stub(calls, "video", {"signals": []})
    p._fusion = _Stub(calls, "fusion", {"fusion_signals": [], "alerts": [], "summary": {}, "report": None})
    post: dict = {}

    async def post_process(**kw):
        post.update(kw)

    p._persist_signals = p._try_update_status = p._fire_webhook = nothing
    p._post_process = post_process

    media = tmp_path / ("a.mp4" if video else "a.wav")
    media.write_bytes(b"x")
    run(p._run_inner(
        session_id="s", file_path=str(media), video_path=str(media) if video else None,
        meeting_type="internal", num_speakers=None, pool=None, org_id="o", user_id="u",
        run_behavioural=run_behavioural, title="", transcription_config=None,
        analysis_config=analysis_config, user_email="", retain_media=True,
        callback_url=None, include_media_in_webhook=False,
    ))
    return calls, post


NO_ENTITIES = {"run_entity_extraction": False}


@pytest.mark.parametrize("switches, video, expected, voice_rules", [
    ({}, True, {"voice", "language", "conversation", "video", "fusion"}, True),
    ({"run_video": False}, True, {"voice", "language", "conversation", "fusion"}, True),
    ({"run_audio": False}, True, {"voice", "video", "fusion"}, False),
    ({"run_audio": False, "run_video": False}, True, {"voice"}, False),
    ({}, False, {"voice", "language", "conversation", "fusion"}, True),
])
def test_pipeline_runs_only_the_requested_agents(monkeypatch, tmp_path, switches, video, expected, voice_rules):
    calls, post = _run_pipeline(monkeypatch, tmp_path, {**NO_ENTITIES, **switches}, video=video)
    assert set(calls) == expected
    # The Voice Agent always runs (it is the transcriber); its rules follow run_audio.
    assert calls["voice"].analysis_config.run_behavioural is voice_rules
    assert post["run_behavioural"] == ("fusion" in expected)
    if "video" in calls:                       # speaking/listening needs the diarization
        assert [s["speaker"] for s in calls["video"]["diar_segments"]] == ["Speaker_0", "Speaker_1"]


def test_old_master_switch_is_still_transcript_only(monkeypatch, tmp_path):
    calls, _ = _run_pipeline(monkeypatch, tmp_path, NO_ENTITIES, run_behavioural=False)
    assert set(calls) == {"voice"}


def test_null_switches_do_not_fail_the_session(monkeypatch, tmp_path):
    calls, _ = _run_pipeline(monkeypatch, tmp_path, {"run_audio": None, "run_video": None})
    assert {"video", "conversation"} <= set(calls)


# ── the upload routes ────────────────────────────────────────────────────────

def _submit(monkeypatch, tmp_path, filename, analysis, **kw):
    created: dict = {}

    async def create_session(**k):
        created.update(k)
        return {"id": "s1"}

    async def ok(*a, **k):
        return None

    monkeypatch.setattr(launch, "create_session", create_session)
    monkeypatch.setattr(launch, "update_session_status", ok)
    monkeypatch.setattr(launch, "UPLOAD_DIR", tmp_path)
    tasks: list = []
    result = run(launch.create_session_and_dispatch(
        file=UploadFile(filename=filename, file=io.BytesIO(b"data")), title="", meeting_type="internal",
        config_dict={"analysis": analysis}, current_user=USER,
        pipeline=SimpleNamespace(run=None), pool=None,
        background_tasks=SimpleNamespace(add_task=lambda fn, **k: tasks.append(k)), **kw,
    ))
    return result, created, tasks[0]


def test_submit_reports_and_records_the_scope(monkeypatch, tmp_path):
    result, created, task = _submit(monkeypatch, tmp_path, "call.mp4", {"run_video": False}, from_api=True)
    expected = {"transcript": True, "audio_analysis": True, "video_analysis": False}
    assert result["analysis"] == expected
    assert created["upload_config"]["analysis_scope"] == expected
    assert created["session_type"] == "recording"
    assert "model_preference" not in task["transcription_config"]


def test_both_switches_off_is_a_transcript_session(monkeypatch, tmp_path):
    result, created, task = _submit(
        monkeypatch, tmp_path, "call.mp4", {"run_audio": False, "run_video": False}, from_api=True)
    assert created["session_type"] == "lightweight"
    assert task["transcription_config"]["model_preference"] == "parakeet"   # as run_behavioural=false


def test_video_only_on_an_audio_file_is_refused(monkeypatch, tmp_path):
    with pytest.raises(HTTPException) as e:
        _submit(monkeypatch, tmp_path, "call.mp3", {"run_audio": False})
    assert e.value.status_code == 400 and "video file" in e.value.detail
    assert list(tmp_path.iterdir()) == []                                  # nothing left on disk


def test_chunked_upload_refuses_it_before_any_chunk_is_sent():
    body = uploads.ChunkedUploadInitRequest(
        filename="call.mp3", file_size=5_000_000, config=json.dumps({"analysis": {"run_audio": False}}))
    with pytest.raises(HTTPException) as e:
        run(uploads.init_chunked_upload(body, USER))
    assert e.value.status_code == 400


# ── the report does not describe a channel that was off ──────────────────────

VOICE = {"per_speaker": {"Speaker_0": {"avg_stress": 0.2}}}
VIDEO = {"per_speaker": {"Speaker_0": {"avg_facial_engagement": 0.5}}}


def _context(voice, video):
    return _build_context("s", 60, ["Speaker_0"], voice, {}, [], [], video_summary=video, meeting_type="internal")


def test_context_names_the_missing_channel():
    video_only = _context({}, VIDEO)
    assert "VOICE, TONE AND KEYWORD ANALYSIS: NOT AVAILABLE" in video_only
    assert "=== VOICE ANALYSIS ===" not in video_only and "=== LANGUAGE ANALYSIS ===" not in video_only
    assert "VIDEO ANALYSIS: NOT AVAILABLE" in _context(VOICE, None)
    assert "CHANNELS NOT ANALYSED" not in _context(VOICE, VIDEO)


def test_fields_of_a_missing_channel_are_blanked():
    report = {"speaker_analyses": {"Speaker_0": {"voice_patterns": "calm, steady", "body_language": "leaned in"}}}
    _blank_unanalysed_fields(report, {}, VIDEO)
    assert report["speaker_analyses"]["Speaker_0"] == {"voice_patterns": "", "body_language": "leaned in"}
    _blank_unanalysed_fields(report, VOICE, None)
    assert report["speaker_analyses"]["Speaker_0"]["body_language"] == ""


def test_a_speaker_without_video_gets_no_body_language():
    # Seen on a real run: one face on camera, and the model described both people's gaze.
    report = {"speaker_analyses": {
        "Speaker_0": {"voice_patterns": "steady", "body_language": "leaned in"},
        "Sarah": {"voice_patterns": "steady", "body_language": "kept eye contact"},
        "Someone else": {"voice_patterns": "steady", "body_language": "nodded"},
    }}
    both = {"per_speaker": {"Speaker_0": {}, "Speaker_1": {}}}
    _blank_unanalysed_fields(report, both, VIDEO, {"Speaker_1": "Sarah"})
    bodies = {k: v["body_language"] for k, v in report["speaker_analyses"].items()}
    assert bodies == {"Speaker_0": "leaned in", "Sarah": "", "Someone else": "nodded"}
    assert all(v["voice_patterns"] == "steady" for v in report["speaker_analyses"].values())
