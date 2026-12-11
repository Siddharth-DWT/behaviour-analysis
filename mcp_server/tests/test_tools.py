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
import api.download_links as downloads_api   # noqa: E402
import api._session_launch as launch_api     # noqa: E402
import api.v1 as v1_api                      # noqa: E402
import core.database as database             # noqa: E402
import core.api_keys as api_keys             # noqa: E402
import core.rate_limit as rate_limit         # noqa: E402
from dependencies import get_db_pool, get_pipeline, get_redis_repo  # noqa: E402

from nexus_mcp import api as client_api, server, video_sites  # noqa: E402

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
        self.recovered = None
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

        async def expire(self, key, seconds):
            pass

    async def active_user(user_id):
        return dict(USER)

    monkeypatch.setattr(links_api, "active_user", active_user)
    monkeypatch.setattr(downloads_api, "active_user", active_user)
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
    monkeypatch.setattr(v1_api, "get_recovered_speech", returning("recovered"))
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
    app.include_router(downloads_api.owner_router, prefix="/v1")
    app.include_router(downloads_api.public_router, prefix="/d")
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


def start(path, transcript=False, audio=False, **more):
    return call("analyze_recording", recording=str(path), transcript=transcript,
                audio_analysis=audio, **more)


@pytest.fixture
def audio_file(tmp_path):
    f = tmp_path / "standup.mp3"
    f.write_bytes(b"\x01\x02" * 700_000)
    return f


# ── starting an analysis ─────────────────────────────────────────────────────

def test_the_choices_have_no_default_and_video_analysis_is_not_offered():
    async def go():
        async with create_connected_server_and_client_session(server.mcp._mcp_server) as session:
            return {t.name: t for t in (await session.list_tools()).tools}
    tools = asyncio.run(go())
    schema = tools["analyze_recording"].inputSchema
    assert set(schema["required"]) == {"recording", "transcript", "audio_analysis"}
    assert "ctx" not in schema["properties"]
    assert len(tools) == 10
    assert "video_analysis" not in json.dumps([t.model_dump(mode="json") for t in tools.values()])


def test_upload_arrives_intact_with_its_switches(backend, audio_file, monkeypatch):
    monkeypatch.setattr(client_api, "SMALL_CHUNK", 1024 * 1024)          # forces two chunks
    error, result = start(audio_file, transcript=True, audio=True, num_speakers=3, language="hi")
    assert not error, result
    assert backend.uploaded == audio_file.read_bytes()
    assert result["session_id"] == SID and "notes" not in result
    assert backend.job["num_speakers"] == 3 and backend.job["meeting_type"] == "internal"
    assert backend.job["transcription_config"] == {"recover_missing_speech": True, "language": "hi"}
    assert backend.job["analysis_config"] == {"run_behavioural": True, "run_audio": True, "run_video": False}
    assert backend.job["retain_media"] is False
    assert backend.created["upload_config"]["analysis_scope"]["audio_analysis"] is True


def test_expected_names_reach_the_transcriber(backend, audio_file):
    start(audio_file, transcript=True, key_terms=["ArcOne", " Damac ", ""])
    assert backend.job["transcription_config"] == {"recover_missing_speech": True, "key_terms": ["ArcOne", "Damac"]}


def test_transcript_only(backend, audio_file):
    start(audio_file, transcript=True)
    assert backend.job["run_behavioural"] is False
    assert backend.created["session_type"] == "lightweight"


def test_choosing_nothing_is_refused(backend, audio_file):
    error, message = start(audio_file)
    assert error and "at least one" in message and backend.job is None


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("name, codec, sent_as", [
    ("call.mp4", "aac", ".m4a"), ("call.webm", "libopus", ".ogg"), ("call.mov", "aac", ".m4a")])
def test_only_the_sound_of_a_video_is_uploaded(backend, tmp_path, name, codec, sent_as):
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
    link = ok("get_upload_link", transcript=True, audio_analysis=False, title="Attached")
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
    error, message = call("get_upload_link", transcript=False, audio_analysis=False)
    assert error and "at least one" in message


# ── video-site links, on the user's own computer ─────────────────────────────

YT = "https://youtu.be/abcdefghijk?si=tracking"


@pytest.fixture
def ytdlp(monkeypatch, tmp_path):
    """A stand-in for yt-dlp that records how it was called and does what `behave` says."""
    script, calls = tmp_path / "fake_ytdlp.py", tmp_path / "calls.json"

    def behave(code):
        script.write_text(
            "import json, sys, pathlib\n"
            f"json.dump(sys.argv[1:], open({str(calls)!r}, 'w'))\n"
            "folder = pathlib.Path(sys.argv[sys.argv.index('--paths') + 1])\n" + code, encoding="utf-8")
        return lambda: json.loads(calls.read_text())
    monkeypatch.setattr(video_sites, "_command", lambda: [sys.executable, str(script)])
    return behave


def test_the_audio_is_fetched_and_sent(backend, ytdlp):
    called = ytdlp("(folder / 'My film ₹5.m4a').write_bytes(b'sound only')")
    result = ok("analyze_video_link", url=YT, audio_analysis=False, key_terms=["ArcOne"])
    assert backend.uploaded == b"sound only" and backend.job["video_path"] is None
    assert result["title"] == "My film ₹5" == backend.job["title"]
    assert backend.job["run_behavioural"] is False
    assert backend.job["transcription_config"] == {"recover_missing_speech": True, "key_terms": ["ArcOne"]}
    arguments = called()
    assert arguments[-2:] == ["--", "https://www.youtube.com/watch?v=abcdefghijk"]
    assert arguments[arguments.index("--use-extractors") + 1] == "youtube"     # never "any web page"
    assert not any("cookie" in a for a in arguments)
    assert not Path(arguments[arguments.index("--paths") + 1]).exists()       # nothing left on this computer


def test_a_transcript_downloads_only_the_audio(backend, ytdlp):
    called = ytdlp("(folder / 'f.m4a').write_bytes(b'sound')")
    result = ok("analyze_video_link", url=YT, audio_analysis=True)
    formats = called()[called().index("--format") + 1]
    assert result["downloaded"] == "audio only" and "saved_video" not in result
    assert formats.startswith("ba") and "bv" not in formats


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_saving_the_video_keeps_it_and_sends_only_the_sound(backend, ytdlp, monkeypatch, tmp_path):
    (tmp_path / "Downloads").mkdir()
    (tmp_path / "Downloads" / "Film.mp4").write_bytes(b"mine already")
    monkeypatch.setattr(video_sites.Path, "home", staticmethod(lambda: tmp_path))
    source = tmp_path / "real.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=640x360:d=2", "-f", "lavfi", "-i",
                    "sine=d=2", "-c:a", "aac", str(source)], check=True)
    ytdlp(f"import shutil; shutil.copy({str(source)!r}, folder / 'Film.mp4')")
    result = ok("analyze_video_link", url=YT, user_confirmed_permission=True, audio_analysis=False,
                save_video=True)
    assert Path(result["saved_video"]).read_bytes() == source.read_bytes()
    assert Path(result["saved_video"]).name == "Film (2).mp4"                  # nothing overwritten
    assert (tmp_path / "Downloads" / "Film.mp4").read_bytes() == b"mine already"
    assert backend.job["file_path"].endswith(".m4a") and len(backend.uploaded) < source.stat().st_size


def test_saving_the_video_needs_the_users_word_first(backend, ytdlp):
    ytdlp("raise SystemExit('should not run')")
    error, message = call("analyze_video_link", url=YT, audio_analysis=False, save_video=True)
    assert error and "permission" in message and backend.job is None


@pytest.mark.parametrize("output, expected", [
    ("ERROR: [youtube] abcdefghijk: Sign in to confirm you're not a bot. Use --cookies", "not a bot"),
    ("ERROR: [youtube] abcdefghijk: Private video", "logged in or allowed"),
    ("ERROR: [twitter] 1: No video could be found in this tweet", "doesn't contain a video"),
    ("ERROR: [youtube] abcdefghijk: Video unavailable", "Video unavailable"),
])
def test_a_sites_refusals_are_passed_on(backend, ytdlp, output, expected):
    ytdlp(f"print({output!r}); sys.exit(1)")
    error, message = call("analyze_video_link", url=YT, audio_analysis=False)
    assert error and expected in message and "--cookies" not in message and backend.job is None


@pytest.mark.parametrize("url, expected", [
    ("https://youtube.com/playlist?list=PL123", "single YouTube video"),
    ("https://www.youtube.com/watch?v=--exec", "single YouTube video"),
    ("https://www.instagram.com/someone/", "single Instagram video"),
    ("https://fb.watch/AbC123/", "copy the address"),                          # only the server opens share links
    ("https://notyoutube.com/watch?v=abcdefghijk", "supported video site"), ("--exec=calc", "supported video site"),
    ("file:///c:/x", "supported video site"), ("https://youtube.com.evil.io/watch?v=abcdefghijk", "supported video site")])
def test_only_single_videos_on_known_sites(backend, ytdlp, url, expected):
    ytdlp("raise SystemExit('should not run')")
    error, message = call("analyze_video_link", url=url, audio_analysis=False)
    assert error and expected in message and backend.job is None


def test_a_fresh_winget_install_is_found_without_restarting(monkeypatch, tmp_path):
    monkeypatch.setattr(video_sites.shutil, "which", lambda name: None)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    with pytest.raises(client_api.NexusError, match="isn't installed"):
        video_sites._command()
    for name in ("yt-dlp", "deno"):
        folder = tmp_path / "Microsoft/WinGet/Packages" / f"Maker.{name}_x"
        folder.mkdir(parents=True)
        (folder / f"{name}.exe").write_bytes(b"")
    program, option, runtime = video_sites._command()
    assert program.endswith("yt-dlp.exe") and option == "--js-runtimes" and runtime.startswith("deno:")


@pytest.mark.parametrize("url, site, address", [
    ("https://m.youtube.com/live/abcdefghijk?x=1", "youtube", "https://www.youtube.com/watch?v=abcdefghijk"),
    ("https://www.facebook.com/page/videos/123/?ref=x", "facebook", "https://www.facebook.com/watch/?v=123"),
    ("https://www.instagram.com/reel/Cabc/?igsh=x", "Instagram", "https://www.instagram.com/reel/Cabc/"),
    ("https://twitter.com/someone/status/123?s=20", "twitter", "https://x.com/i/status/123")])
def test_each_site_gets_its_own_reader_and_the_plain_address(backend, ytdlp, url, site, address):
    called = ytdlp("(folder / 'f.m4a').write_bytes(b'sound')")
    ok("analyze_video_link", url=url, audio_analysis=False)
    assert called()[-1] == address and called()[called().index("--use-extractors") + 1].startswith(site)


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
    assert done["ready"] and done["length"] == "2:05" and "video_analysis" not in done["analysed"] and done["analysed"]["transcript"]


def test_recordings_list_includes_transcript_only_ones(backend):
    rows = ok("list_recordings")["recordings"]
    assert [r["transcript_only"] for r in rows] == [True, False]


def test_unknown_session(backend):
    error, message = call("get_status", session_id="55555555-5555-5555-5555-555555555555")
    assert error and "Check the session id" in message


def test_a_kept_file_gets_a_private_download_link(backend, monkeypatch, tmp_path):
    monkeypatch.setenv("NEXUS_API_URL", "http://nexus/")
    error, message = call("get_download_link", session_id=SID)
    assert error and "wasn't kept" in message
    film = tmp_path / "film.mp4"
    film.write_bytes(b"picture and sound")
    backend.session.update(media_url=str(film), title="Film")
    link = ok("get_download_link", session_id=SID)

    async def open_it():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=backend.app)) as http:
            return await http.get(link["download_link"])
    reply = asyncio.run(open_it())
    assert reply.content == b"picture and sound" and 'filename="Film.mp4"' in reply.headers["content-disposition"]
    assert link["download_link"].startswith("http://nexus/d/") and "3 days" in link["tell_the_user"]


# ── reading results ──────────────────────────────────────────────────────────

def test_transcript_uses_names_and_pages(backend, monkeypatch):
    result = ok("get_transcript", session_id=SID)
    assert result["transcript"] == "[0:00] Ana: Morning all\n[1:01] Speaker_1: Hi"
    assert "next_start_segment" not in result
    monkeypatch.setattr(server.summary, "MAX_TRANSCRIPT_CHARS", 10)
    assert ok("get_transcript", session_id=SID)["next_start_segment"] == 1
    assert ok("get_transcript", session_id=SID, start_segment=1)["transcript"] == "[1:01] Speaker_1: Hi"


def test_claude_says_when_another_model_found_the_speech(backend):
    assert "tell_the_user" not in ok("get_transcript", session_id=SID)             # otherwise nothing
    backend.recovered = {"service": "Deepgram", "stretches": [{"start_ms": 61_000, "end_ms": 70_000}]}
    result = ok("get_transcript", session_id=SID)
    assert result["transcript"] == "[0:00] Ana: Morning all\n[1:01] Speaker_1: Hi [Deepgram]"
    assert "AssemblyAI returned no speech at 1:01-1:10" in result["tell_the_user"]
    assert "tried another model (Deepgram)" in result["tell_the_user"]


def test_no_speech_is_said_plainly(backend):
    backend.segments = []
    result = ok("get_transcript", session_id=SID)
    assert result["note"] == "No speech was found in this recording." and "tell_the_user" not in result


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


@pytest.mark.parametrize("tool", ["get_audio_analysis", "get_moments"])
def test_an_analysis_that_was_off_is_not_reported_as_empty(backend, tool):
    backend.scope["audio_analysis"] = False
    error, message = call(tool, session_id=SID)
    assert error and "was not run" in message


def test_moments_filter_and_continue(backend):
    backend.signals = [_signal("voice", "filler_detection", "spike", m * 60_000, m * 60_000 + 5000)
                       for m in range(5)]
    result = ok("get_moments", session_id=SID, signal="filler_detection",
                speaker="ana", start_minute=1, limit=2)
    assert result["found"] == 4 and [m["from"] for m in result["moments"]] == ["1:00", "2:00"]
    assert "skip=2" in result["more"]
    rest = ok("get_moments", session_id=SID, signal="filler_detection", start_minute=1, limit=2, skip=2)
    assert [m["from"] for m in rest["moments"]] == ["3:00", "4:00"] and "more" not in rest


def test_moments_at_the_same_time_can_all_be_reached(backend):
    backend.signals = [_signal("voice", f"signal_{i}", "x", 0, 900_000) for i in range(5)]
    seen = [m["signal"] for skip in (0, 2, 4)
            for m in ok("get_moments", session_id=SID, limit=2, skip=skip)["moments"]]
    assert sorted(seen) == [f"signal_{i}" for i in range(5)]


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
    error, result = start(f, audio=True)
    assert not error and any("older version" in n for n in result["notes"])


def test_missing_settings_are_explained(monkeypatch):
    monkeypatch.delenv("NEXUS_API_KEY", raising=False)
    server.client.cache_clear()
    error, message = call("list_recordings")
    assert error and "NEXUS_API_KEY" in message
