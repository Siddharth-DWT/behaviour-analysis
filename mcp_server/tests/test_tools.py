"""
The MCP tools, called by a real MCP client, against the backend's real upload,
session and /v1 routes, signed in with an API key. Only the database, key lookup
and analysis pipeline are faked.
"""
import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))
fastapi = pytest.importorskip("fastapi")

import api.sessions as sessions_api          # noqa: E402
import api.uploads as uploads_api            # noqa: E402
import api.upload_links as links_api         # noqa: E402
import api._session_launch as launch_api     # noqa: E402
import api.v1 as v1_api                      # noqa: E402
import core.database as database             # noqa: E402
import core.api_keys as api_keys             # noqa: E402
import core.rate_limit as rate_limit         # noqa: E402
from dependencies import get_db_pool, get_pipeline, get_redis_repo  # noqa: E402

from nexus_mcp import api as client_api, server  # noqa: E402

SID = "44444444-4444-4444-4444-444444444444"
USER = {"id": "11111111-1111-1111-1111-111111111111", "role": "member", "org_id": None, "email": "a@b.c"}


def _signal(agent, kind, label, start, end, conf=0.5, speaker="Speaker_0", value=0.4):
    return {"agent": agent, "signal_type": kind, "value_text": label, "value": value, "confidence": conf,
            "window_start_ms": start, "window_end_ms": end, "speaker_label": speaker,
            "speaker_id": speaker, "metadata": "{}"}


class Backend:
    """What the fake database holds and what reached the pipeline."""

    def __init__(self):
        self.session = {"id": SID, "user_id": USER["id"], "title": "Standup", "status": "completed",
                        "meeting_type": "internal", "duration_ms": 125_000, "speaker_count": 2}
        self.state = {"status": "completed", "current_step": "completed"}
        self.scope = {"transcript": True, "audio_analysis": True, "video_analysis": True}
        self.segments = [
            {"speaker_label": "Speaker_0", "start_ms": 0, "text": "Morning all"},
            {"speaker_label": "Speaker_1", "start_ms": 61_000, "text": "Hi"},
        ]
        self.signals = []
        self.report = None
        self.created = None
        self.job = None
        self.uploaded = None

    async def run(self, **job):              # stands in for AnalysisPipeline.run
        self.job, self.uploaded = job, Path(job["file_path"]).read_bytes()


class _Pool:
    """Answers the two SQL queries the routes make themselves."""

    def __init__(self, backend):
        self.b = backend

    async def fetch(self, sql, *args):
        if "has_thumbnail" in sql:
            return [{"speaker_label": "Speaker_0", "registry_id": None, "display_name": "Ana", "role": "",
                     "company": "", "match_method": "", "match_confidence": None, "has_thumbnail": False}]
        if "registry_name" in sql:
            return [{**s, "registry_name": None, "registry_id": None, "match_method": None}
                    for s in self.b.signals if s["agent"] in ("video", "fusion")]
        return []


@pytest.fixture
def backend(monkeypatch, tmp_path):
    b = Backend()

    async def get_session(session_id, org_id=None):
        return dict(b.session) if session_id == SID else None

    async def get_signals(session_id, agent=None, signal_type=None, limit=0, offset=0):
        return [dict(s) for s in b.signals if agent in (None, s["agent"])]

    async def create_session(**kw):
        b.created = kw
        return {"id": SID}

    def returning(attribute):
        async def read(*a, **k):
            return getattr(b, attribute) if attribute else None
        return read

    async def list_sessions(session_type=None, **kw):
        row = {"id": SID, "title": session_type or "full", "session_type": session_type or "recording",
               "created_at": "2026-12-02" if session_type else "2026-12-01", "duration_ms": 60_000}
        return [row], 1

    class Redis:
        data: dict = {}

        async def set(self, key, value, ex=None, nx=False):
            if nx and key in self.data:
                return None
            self.data[key] = value
            return True

        async def get(self, key):
            return self.data.get(key)

        async def delete(self, key):
            self.data.pop(key, None)

    async def active_user(user_id):
        return dict(USER)

    monkeypatch.setattr(links_api, "active_user", active_user)
    monkeypatch.setattr(links_api, "UPLOAD_DIR", tmp_path / "rec")
    monkeypatch.setattr(launch_api, "create_session", create_session)
    monkeypatch.setattr(launch_api, "update_session_status", returning(None))

    class Repo:
        client = Redis()

        async def get_session_state(self, session_id):
            return b.state

    async def resolve_api_key(key):
        return {**USER, "_api_key_id": "k1"} if key == "nxs_test" else None

    monkeypatch.setattr(api_keys, "resolve_api_key", resolve_api_key)
    monkeypatch.setattr(rate_limit, "enforce_rate_limit", returning(None))
    monkeypatch.setattr(database, "get_session", get_session)
    monkeypatch.setattr(v1_api, "get_signals", get_signals)
    monkeypatch.setattr(v1_api, "get_report", returning("report"))
    monkeypatch.setattr(v1_api, "get_session_scope", returning("scope"))
    monkeypatch.setattr(sessions_api, "get_transcript", returning("segments"))
    monkeypatch.setattr(sessions_api, "list_sessions", list_sessions)
    monkeypatch.setattr(uploads_api, "create_session", create_session)
    monkeypatch.setattr(uploads_api, "update_session_status", returning(None))
    monkeypatch.setattr(uploads_api, "UPLOAD_DIR", tmp_path / "rec")
    monkeypatch.setattr(uploads_api, "CHUNK_UPLOAD_DIR", tmp_path / "chunks")

    app = fastapi.FastAPI()
    app.include_router(sessions_api.router)
    app.include_router(uploads_api.router, prefix="/uploads")
    app.include_router(v1_api.router, prefix="/v1")
    app.include_router(links_api.owner_router, prefix="/v1")
    app.include_router(links_api.public_router, prefix="/u")
    b.app = app
    app.dependency_overrides.update({
        get_db_pool: lambda: _Pool(b),
        get_pipeline: lambda: b, get_redis_repo: lambda: Repo(),
    })
    monkeypatch.setattr(server, "client", lambda: nexus)
    nexus = client_api.NexusClient("http://nexus", lambda: {"Authorization": "Bearer nxs_test"}, transport=httpx.ASGITransport(app=app))
    return b


def call(name, **arguments):
    """Call a tool the way Claude does. Returns (is_error, parsed result or error text)."""
    async def go():
        async with create_connected_server_and_client_session(server.mcp._mcp_server) as session:
            result = await session.call_tool(name, arguments)
            text = result.content[0].text
            return result.isError, text if result.isError else json.loads(text)
    return asyncio.run(go())


def ok(name, **arguments):
    error, result = call(name, **arguments)
    assert not error, result
    return result


def start(path, transcript=False, audio=False, video=False, **more):
    return call("analyze_recording", recording=str(path), transcript=transcript,
                audio_analysis=audio, video_analysis=video, **more)


@pytest.fixture
def audio_file(tmp_path):
    f = tmp_path / "standup.mp3"
    f.write_bytes(b"\x01\x02" * 700_000)
    return f


# ── starting an analysis ─────────────────────────────────────────────────────

def test_the_three_choices_have_no_default():
    async def go():
        async with create_connected_server_and_client_session(server.mcp._mcp_server) as session:
            return {t.name: t for t in (await session.list_tools()).tools}
    tools = asyncio.run(go())
    schema = tools["analyze_recording"].inputSchema
    assert set(schema["required"]) == {"recording", "transcript", "audio_analysis", "video_analysis"}
    assert "ctx" not in schema["properties"]
    assert len(tools) == 9


def test_upload_arrives_intact_with_its_switches(backend, audio_file, monkeypatch):
    monkeypatch.setattr(client_api, "SMALL_CHUNK", 1024 * 1024)          # forces two chunks
    error, result = start(audio_file, transcript=True, audio=True, num_speakers=3, language="hi")
    assert not error, result
    assert backend.uploaded == audio_file.read_bytes()
    assert result["session_id"] == SID and "notes" not in result
    assert backend.job["num_speakers"] == 3 and backend.job["meeting_type"] == "internal"
    assert backend.job["transcription_config"] == {"language": "hi"}
    assert backend.job["analysis_config"] == {"run_behavioural": True, "run_audio": True, "run_video": False}
    assert backend.job["retain_media"] is False
    assert backend.created["upload_config"]["analysis_scope"]["audio_analysis"] is True


def test_expected_names_reach_the_transcriber(backend, audio_file):
    start(audio_file, transcript=True, key_terms=["ArcOne", " Damac ", ""])
    assert backend.job["transcription_config"] == {"key_terms": ["ArcOne", "Damac"]}


def test_transcript_only(backend, audio_file):
    start(audio_file, transcript=True)
    assert backend.job["run_behavioural"] is False
    assert backend.created["session_type"] == "lightweight"


def test_choosing_nothing_is_refused(backend, audio_file):
    error, message = start(audio_file)
    assert error and "at least one" in message and backend.job is None


def test_everything_on_an_audio_file_skips_video_and_says_so(backend, audio_file):
    error, result = start(audio_file, transcript=True, audio=True, video=True)
    assert not error and "skipped" in result["notes"][0]
    assert result["running"]["video_analysis"] is False


def test_video_only_on_an_audio_file_is_refused(backend, audio_file):
    error, message = start(audio_file, video=True)
    assert error and "audio file" in message and backend.job is None


def test_video_analysis_uploads_the_video(backend, tmp_path):
    f = tmp_path / "call.mp4"
    f.write_bytes(b"video bytes")
    error, result = start(f, video=True)
    assert not error and "notes" in result                                # transcript made but not asked for
    assert backend.job["video_path"] and backend.uploaded == b"video bytes"
    assert backend.job["analysis_config"]["run_audio"] is False


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("name, codec, sent_as", [
    ("call.mp4", "aac", ".m4a"), ("call.webm", "libopus", ".ogg"), ("call.mov", "aac", ".m4a")])
def test_without_video_analysis_only_the_sound_is_uploaded(backend, tmp_path, name, codec, sent_as):
    f = tmp_path / name
    video = ["-c:v", "libvpx"] if f.suffix == ".webm" else []
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=640x360:d=2", "-f", "lavfi",
                    "-i", "sine=d=2", *video, "-c:a", codec, str(f)], check=True)
    error, result = start(f, audio=True)
    assert not error, result
    assert backend.job["file_path"].endswith(sent_as) and backend.job["video_path"] is None
    assert 0 < len(backend.uploaded) < f.stat().st_size


def test_unreadable_video_is_uploaded_whole_when_the_sound_cannot_be_extracted(backend, tmp_path):
    f = tmp_path / "call.mp4"
    f.write_bytes(b"not really a video")
    error, _ = start(f, audio=True)
    assert not error and backend.uploaded == b"not really a video"
    assert backend.job["analysis_config"]["run_video"] is False          # the switch still holds


@pytest.mark.parametrize("name, expected", [("notes.txt", "isn't supported"), ("gone.mp3", "No file at")])
def test_bad_paths_are_explained(backend, tmp_path, name, expected):
    if name == "notes.txt":
        (tmp_path / name).write_text("x")
    error, message = start(tmp_path / name, transcript=True)
    assert error and expected in message


# ── files attached to a chat ─────────────────────────────────────────────────

def test_upload_link_from_claude_to_finished_recording(backend, monkeypatch):
    monkeypatch.setenv("NEXUS_API_URL", "http://nexus/")
    link = ok("get_upload_link", transcript=True, audio_analysis=False, video_analysis=False, title="Attached")
    assert link["upload_page"].startswith("http://nexus/u/") and link["upload_page"] in link["if_you_have_the_file"]
    assert ok("get_status", session_id=link["upload_id"])["status"] == "waiting for the file to be uploaded"

    async def send():                                                      # what `curl -T call.mp4 page/` does
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=backend.app)) as http:
            return await http.put(link["upload_page"] + "/call.mp4", content=b"the recording")
    assert asyncio.run(send()).status_code == 200
    assert backend.uploaded == b"the recording" and backend.job["title"] == "Attached"
    assert backend.job["run_behavioural"] is False and backend.job["user_id"] == USER["id"]

    done = ok("get_status", session_id=link["upload_id"])
    assert done["ready"] and done["session_id"] == SID


def test_upload_link_needs_a_choice(backend):
    error, message = call("get_upload_link", transcript=False, audio_analysis=False, video_analysis=False)
    assert error and "at least one" in message


# ── following it ─────────────────────────────────────────────────────────────

def test_status_while_running_failed_and_done(backend):
    backend.session["status"] = "processing"
    backend.state = {"status": "running", "current_step": "video"}
    assert ok("get_status", session_id=SID)["current_step"] == "video"
    error, message = call("get_transcript", session_id=SID)
    assert error and "still being processed" in message

    backend.session["status"] = "failed"
    backend.state = {"status": "failed", "current_step": "transcribing", "error": "no speech found"}
    assert ok("get_status", session_id=SID, wait_seconds=50)["reason"] == "no speech found"   # returns at once

    backend.session["status"], backend.state = "completed", None         # Redis state can expire
    done = ok("get_status", session_id=SID)
    assert done["ready"] and done["length"] == "2:05" and done["analysed"] == backend.scope


def test_recordings_list_includes_transcript_only_ones(backend):
    rows = ok("list_recordings")["recordings"]
    assert [r["transcript_only"] for r in rows] == [True, False]


def test_unknown_session(backend):
    error, message = call("get_status", session_id="55555555-5555-5555-5555-555555555555")
    assert error and "Check the session id" in message


# ── reading results ──────────────────────────────────────────────────────────

def test_transcript_uses_names_and_pages(backend, monkeypatch):
    result = ok("get_transcript", session_id=SID)
    assert result["transcript"] == "[0:00] Ana: Morning all\n[1:01] Speaker_1: Hi"
    assert "next_start_segment" not in result
    monkeypatch.setattr(server.summary, "MAX_TRANSCRIPT_CHARS", 10)
    assert ok("get_transcript", session_id=SID)["next_start_segment"] == 1
    assert ok("get_transcript", session_id=SID, start_segment=1)["transcript"] == "[1:01] Speaker_1: Hi"


def test_audio_summary(backend):
    backend.signals = [
        _signal("voice", "vocal_stress_score", "elevated", 0, 5000, 0.4),
        _signal("voice", "vocal_stress_score", "elevated", 60_000, 65_000, 0.6),
        _signal("voice", "filler_detection", "weak", 0, 5000, 0.1),
        _signal("conversation", "response_latency_pattern", "normal", 0, 900_000, 0.5, "Speaker_0__Speaker_1"),
        _signal("video", "head_nod", "nod", 0, 2000),
    ]
    result = ok("get_audio_analysis", session_id=SID)
    (arousal,) = result["voice"]["Ana"]                                   # weak reading left out
    assert arousal["times"] == 2 and arousal["average_confidence"] == 0.5
    assert arousal["strongest_at"] == ["0:00", "1:00"] and "not stress" in arousal["meaning"]
    assert list(result["conversation"]) == ["Ana & Speaker_1"]
    assert "covers" in result["conversation"]["Ana & Speaker_1"][0]
    assert "head_nod" not in json.dumps(result)


def test_video_summary_reports_expressions_not_feelings(backend):
    backend.signals = [_signal("video", "facial_emotion", "angry", 0, 2000, 0.3),
                       _signal("fusion", "voice_face_alignment", "congruent", 0, 2000)]
    result = ok("get_video_analysis", session_id=SID)
    (entry,) = result["video"]["Ana"]
    assert entry["meaning"] == "brows lowered"


@pytest.mark.parametrize("tool, channel", [("get_audio_analysis", "audio_analysis"),
                                           ("get_video_analysis", "video_analysis")])
def test_a_channel_that_was_off_is_not_reported_as_empty(backend, tool, channel):
    backend.scope[channel] = False
    error, message = call(tool, session_id=SID)
    assert error and "was not run" in message


def test_moments_filter_and_continue(backend):
    backend.signals = [_signal("voice", "filler_detection", "spike", m * 60_000, m * 60_000 + 5000)
                       for m in range(5)]
    result = ok("get_moments", session_id=SID, channel="audio", signal="filler_detection",
                speaker="ana", start_minute=1, limit=2)
    assert result["found"] == 4 and [m["from"] for m in result["moments"]] == ["1:00", "2:00"]
    assert "minute 3.0" in result["more"]


@pytest.mark.parametrize("as_text", [True, False])
def test_report_drops_chart_data(backend, as_text):
    content = {"executive_summary": "All fine.", "signal_graph": {"nodes": [1] * 999}, "raw_response": "x"}
    backend.report = {"content": json.dumps(content) if as_text else content}
    assert ok("get_report", session_id=SID)["report"] == {"executive_summary": "All fine."}


def test_no_report(backend):
    error, message = call("get_report", session_id=SID)
    assert error and "no report" in message.lower()


# ── the connection ───────────────────────────────────────────────────────────

def _client(handler):
    return client_api.NexusClient("http://nexus", lambda: {}, transport=httpx.MockTransport(handler))


@pytest.fixture
def no_sleep(monkeypatch):
    naps = []

    async def sleep(seconds):
        naps.append(seconds)
    monkeypatch.setattr(client_api.asyncio, "sleep", sleep)
    return naps


def test_rate_limit_is_waited_out(no_sleep):
    replies = iter([httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(200, json={"ok": 1})])
    assert asyncio.run(_client(lambda r: next(replies)).session("s")) == {"ok": 1}
    assert no_sleep == [7.0]


def test_starting_an_analysis_is_never_repeated_after_a_lost_reply(no_sleep, audio_file):
    completes = []

    def handler(request):
        if request.url.path.endswith("/complete"):
            completes.append(1)
            raise httpx.ReadTimeout("lost")
        return httpx.Response(200, json={"upload_id": "u", "total_chunks": 1, "chunk_size": 10_000_000})
    with pytest.raises(client_api.NexusError):
        asyncio.run(_client(handler).submit(audio_file, title="t", meeting_type="internal", config={}))
    assert len(completes) == 1


def test_bad_key_is_explained():
    with pytest.raises(client_api.NexusError, match="rejected the sign-in"):
        asyncio.run(_client(lambda r: httpx.Response(401, json={"detail": "x"})).session("s"))


def test_older_server_that_ignores_the_switches_is_reported(monkeypatch, tmp_path):
    def handler(request):
        if request.url.path.endswith("/init"):
            return httpx.Response(200, json={"upload_id": "u", "total_chunks": 1, "chunk_size": 99})
        return httpx.Response(200, json={"session_id": SID})             # no "analysis" in the reply
    old = _client(handler)
    monkeypatch.setattr(server, "client", lambda: old)
    f = tmp_path / "call.mp4"
    f.write_bytes(b"v")
    error, result = start(f, video=True)
    assert not error and any("older version" in n for n in result["notes"])


def test_missing_settings_are_explained(monkeypatch):
    monkeypatch.delenv("NEXUS_API_KEY", raising=False)
    server.client.cache_clear()
    error, message = call("list_recordings")
    assert error and "NEXUS_API_KEY" in message
