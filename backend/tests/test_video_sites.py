"""
Video-site links on the server: only the sites that are on, only with the
person's confirmation, and only as much downloaded as the request needs.
"""
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

import api._session_launch as launch
from services import media_fetch, video_sites as vs
from shared.utils import video_links

LINK = "https://youtu.be/abcdefghijk?si=tracking"


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def world(monkeypatch, tmp_path):
    """The launcher with a stand-in yt-dlp that records its calls and does what `behave` says."""
    script, log = tmp_path / "fake.py", tmp_path / "calls.txt"
    w = SimpleNamespace(tasks=[], created=[], rec=tmp_path / "rec")

    def behave(info="NEXUS\\t120\\tnot_live\\tMy film", save="open(out, 'wb').write(b'media')", fail=""):
        script.write_text(
            "import json, sys, os\n"
            f"open({str(log)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
            f"fail = {fail!r}\n"
            "if fail: print(fail); sys.exit(1)\n"
            "if '--print' in sys.argv:\n"
            f"    print('{info}')\n"
            "else:\n"
            "    kind = 'm4a' if '--extract-audio' in sys.argv else 'mp4'\n"
            "    out = os.path.join(sys.argv[sys.argv.index('--paths') + 1], 'media.' + kind)\n"
            f"    {save}\n", encoding="utf-8")
    w.behave, w.calls = behave, lambda: [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    async def create_session(**kw):
        w.created.append(kw)
        return {"id": "s1"}

    async def ok(*a, **k):
        return None
    monkeypatch.setattr(vs, "_command", lambda: [sys.executable, str(script)])
    monkeypatch.setattr(launch, "create_session", create_session)
    monkeypatch.setattr(launch, "update_session_status", ok)
    monkeypatch.setattr(launch, "UPLOAD_DIR", w.rec)
    monkeypatch.delenv("VIDEO_SITES", raising=False)
    behave()

    def submit(url=LINK, analysis=None, rights=True, **kw):
        return run(launch.create_session_from_url(
            url=url, title="", meeting_type="internal", config_dict={"analysis": analysis or {}},
            current_user={"id": "u1", "role": "member"}, pipeline=SimpleNamespace(run=None), pool=None,
            background_tasks=SimpleNamespace(add_task=lambda fn, **k: w.tasks.append(k)),
            rights_confirmed=rights, **kw))
    w.submit = submit
    return w


TRANSCRIPT, AUDIO, VIDEO = {"run_behavioural": False}, {"run_video": False}, {"run_audio": False}


@pytest.mark.parametrize("analysis, suffix", [(TRANSCRIPT, ".m4a"), (AUDIO, ".m4a"), (VIDEO, ".mp4"), ({}, ".mp4")])
def test_only_what_is_needed_is_downloaded(world, analysis, suffix):
    result = world.submit(analysis=analysis)
    job = world.tasks[0]
    assert job["file_path"].endswith(suffix) and (job["video_path"] is not None) == (suffix == ".mp4")
    assert result["title"] == "My film" == world.created[0]["title"]
    run(job["fetch"]())
    assert open(job["file_path"], "rb").read() == b"media"
    assert [p.name for p in world.rec.iterdir()] == [job["file_path"].replace("\\", "/").split("/")[-1]]
    arguments = world.calls()[-1]
    assert ("--extract-audio" in arguments) == (suffix == ".m4a")
    assert arguments[-2:] == ["--", "https://www.youtube.com/watch?v=abcdefghijk"]
    assert arguments[arguments.index("--use-extractors") + 1] == "youtube"          # never "any web page"
    assert "--ignore-config" in arguments and not any("cookie" in a or "proxy" in a for a in arguments)


def test_the_video_can_be_kept_without_being_analysed(world):
    result = world.submit(analysis=TRANSCRIPT, save_video=True)
    job = world.tasks[0]
    assert job["file_path"].endswith(".mp4") and job["retain_media"] is True
    assert world.created[0]["media_url"] == job["file_path"]                         # what a download link gives
    assert result["analysis"]["video_analysis"] is False
    run(job["fetch"]())
    assert "--extract-audio" not in world.calls()[-1]
    assert "--no-mtime" in world.calls()[-1]                                         # kept files are deleted by age


def test_only_the_sound_is_fetched_and_dropped_when_the_video_is_not_wanted(world):
    world.submit(analysis=AUDIO)
    assert world.tasks[0]["retain_media"] is False and world.created[0]["media_url"] is None


@pytest.mark.parametrize("setting, on", [
    (None, {"youtube", "facebook", "instagram", "x"}), ("", {"youtube", "facebook", "instagram", "x"}),
    ("YouTube, x", {"youtube", "x"}), ("off", set())])
def test_all_sites_are_on_unless_the_setting_says_otherwise(world, monkeypatch, setting, on):
    if setting is not None:
        monkeypatch.setenv("VIDEO_SITES", setting)
    assert vs.enabled_sites() == on


def test_a_site_that_is_off_is_refused(world, monkeypatch):
    monkeypatch.setenv("VIDEO_SITES", "facebook")
    with pytest.raises(HTTPException) as e:
        world.submit()
    assert e.value.status_code == 400 and "upload the file itself" in e.value.detail
    assert world.calls() == [] and world.created == []


SAME_VIDEO = [
    ("youtube", "https://www.youtube.com/watch?v=abcdefghijk", [
        "https://www.youtube.com/watch?v=abcdefghijk&t=10&list=PL1", "https://m.youtube.com/shorts/abcdefghijk",
        "https://youtube.com/live/abcdefghijk?feature=share", "http://youtu.be/abcdefghijk"]),
    ("facebook", "https://www.facebook.com/watch/?v=123456", [
        "https://www.facebook.com/somepage/videos/123456/", "https://m.facebook.com/somepage/videos/a-title/123456",
        "https://www.facebook.com/watch/live/?v=123456&ref=x", "https://facebook.com/video.php?v=123456"]),
    ("facebook", "https://www.facebook.com/reel/123456", ["https://www.facebook.com/reel/123456/?s=abc"]),
    ("instagram", "https://www.instagram.com/reel/Cabc-_1/", [
        "https://www.instagram.com/reel/Cabc-_1/?igsh=xyz", "https://instagram.com/reels/Cabc-_1",
        "https://www.instagram.com/someone/reel/Cabc-_1/"]),
    ("x", "https://x.com/i/status/123456", [
        "https://twitter.com/someone/status/123456?s=20", "https://x.com/someone/status/123456/video/1",
        "https://mobile.twitter.com/i/web/status/123456"]),
]


@pytest.mark.parametrize("key, address, link", [(k, a, link) for k, a, links in SAME_VIDEO for link in links])
def test_every_kind_of_link_becomes_the_plain_address(key, address, link):
    assert video_links.site_of(link).key == key and video_links.video_address(link) == address


@pytest.mark.parametrize("link", [
    "https://youtube.com.evil.io/watch?v=abcdefghijk", "https://notfacebook.com/reel/1", "https://evil.io/?u=x.com",
    "https://youtube.com@10.0.0.5/watch?v=abcdefghijk", "file:///etc/passwd", "http://169.254.169.254/x.com/a/status/1"])
def test_other_addresses_are_not_video_sites(link):
    assert vs.site_for(link) is None


@pytest.mark.parametrize("site, link", [
    ("YouTube", "https://youtube.com/playlist?list=PL1"), ("YouTube", "https://youtube.com/@channel"),
    ("YouTube", "https://www.youtube.com/watch?v=--exec=calc"), ("Facebook", "https://www.facebook.com/somepage"),
    ("Instagram", "https://www.instagram.com/someone/"), ("X", "https://x.com/someone")])
def test_only_single_videos(world, site, link):
    with pytest.raises(HTTPException, match=f"single {site} video"):
        world.submit(url=link)
    assert world.calls() == []


def _answering(monkeypatch, location):
    """Share links answer with a redirect to `location`."""
    asked = []

    def reply(request):
        asked.append(str(request.url))
        return httpx.Response(302, headers={"location": location}) if location else httpx.Response(200)
    real = httpx.AsyncClient
    monkeypatch.setattr(vs.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(reply), **kw))
    return asked


@pytest.mark.parametrize("location", [
    "https://www.facebook.com/reel/123456/?rdid=x",
    "https://www.facebook.com/login/?next=https%3A%2F%2Fwww.facebook.com%2Freel%2F123456%2F"])
def test_share_links_are_followed_to_the_video(world, monkeypatch, location):
    asked = _answering(monkeypatch, location)
    world.submit(url="https://www.facebook.com/share/v/AbC123/?mibextid=x", analysis=TRANSCRIPT)
    assert asked == ["https://www.facebook.com/share/v/AbC123/"]
    assert world.calls()[-1][-1] == "https://www.facebook.com/reel/123456"


@pytest.mark.parametrize("location", ["http://10.0.0.5/admin", "https://evil.io/reel/1", "https://x.com/a/status/1", ""])
def test_share_links_never_leave_their_site(world, monkeypatch, location):
    asked = _answering(monkeypatch, location)
    with pytest.raises(HTTPException, match="doesn't lead to a video"):
        world.submit(url="https://fb.watch/AbC123/")
    assert len(asked) == 1 and world.calls() == []


def test_the_backend_and_the_claude_tool_read_links_the_same_way():
    copy = Path(__file__).parents[2] / "mcp_server" / "nexus_mcp" / "video_links.py"
    if not copy.is_file():
        pytest.skip("only the backend is here")
    assert copy.read_text("utf-8") == Path(video_links.__file__).read_text("utf-8")


@pytest.mark.parametrize("keep", [{"save_video": True}, {"retain_media": True}])
def test_keeping_a_copy_needs_confirmation(world, keep):
    with pytest.raises(HTTPException) as e:
        world.submit(rights=False, analysis=TRANSCRIPT, **keep)
    assert e.value.status_code == 400 and "permission" in e.value.detail
    assert world.calls() == [] and world.created == []


def test_a_transcript_needs_none_and_leaves_no_copy(world):
    world.submit(rights=False, analysis=TRANSCRIPT)
    assert world.tasks[0]["retain_media"] is False and world.tasks[0]["file_path"].endswith(".m4a")


@pytest.mark.parametrize("info, reason", [
    ("NEXUS\\t20000\\tnot_live\\tLong", "longer than 3 hours"), ("NEXUS\\tNA\\tis_live\\tNow", "live stream")])
def test_unsuitable_videos_are_refused_before_a_session_exists(world, info, reason):
    world.behave(info=info)
    with pytest.raises(HTTPException, match=reason):
        world.submit()
    assert world.created == []


@pytest.mark.parametrize("output, reason", [
    ("ERROR: [youtube] abcdefghijk: Sign in to confirm you're not a bot. Use --cookies", "isn't a bot"),
    ("ERROR: [youtube] abcdefghijk: Private video", "logged in or allowed"),
    ("ERROR: [Instagram] Cabc: Instagram sent an empty media response", "logged in or allowed"),
    ("ERROR: [twitter] 1: No video could be found in this tweet", "doesn't contain a video"),
    ("ERROR: [youtube] abcdefghijk: Video unavailable", "Video unavailable")])
def test_a_sites_refusal_is_passed_on(world, output, reason):
    world.behave(fail=output)
    with pytest.raises(HTTPException) as e:
        world.submit()
    assert reason in e.value.detail and "--cookies" not in e.value.detail


def test_a_failed_download_leaves_nothing(world):
    world.submit(analysis=TRANSCRIPT)
    world.behave(save="pass")                                             # e.g. stopped by the size limit
    with pytest.raises(media_fetch.MediaFetchError, match="larger than 2 GB"):
        run(world.tasks[0]["fetch"]())
    assert list(world.rec.iterdir()) == []


def test_a_video_too_big_at_full_quality_is_fetched_smaller(world, monkeypatch):
    world.submit(analysis=TRANSCRIPT, save_video=True)
    monkeypatch.setattr(vs, "MAX_BYTES", 10)
    world.behave(save="open(out, 'wb').write(b'x' * (5 if 'res:480' in ' '.join(sys.argv) else 50))")
    run(world.tasks[0]["fetch"]())
    assert Path(world.tasks[0]["file_path"]).read_bytes() == b"xxxxx"
    assert [next(a for a in c if a.startswith("res:")).split(",")[0] for c in world.calls()[1:]] == ["res:1080", "res:480"]


def test_nothing_is_fetched_onto_a_full_disk(world, monkeypatch):
    world.submit(analysis=TRANSCRIPT)
    monkeypatch.setattr(vs.shutil, "disk_usage", lambda path: SimpleNamespace(free=10 ** 8))
    with pytest.raises(media_fetch.MediaFetchError, match="disk space"):
        run(world.tasks[0]["fetch"]())
    assert len(world.calls()) == 1 and list(world.rec.iterdir()) == []


@pytest.mark.parametrize("link", ["https://fb.watch/AbC/", "https://files.example/a.mp3"])
def test_a_link_that_never_answers_is_given_up_on(world, monkeypatch, link):
    async def never(*a):
        await asyncio.sleep(30)
    monkeypatch.setattr(vs, "find_video", never)
    monkeypatch.setattr(vs, "FIND_SECONDS", 0.05)
    monkeypatch.setattr(media_fetch, "probe", never)
    monkeypatch.setattr(launch, "PROBE_SECONDS", 0.05)
    with pytest.raises(HTTPException, match="too long to answer"):
        world.submit(url=link)


def test_one_download_at_a_time(world, monkeypatch, tmp_path):
    active, most = 0, 0

    async def slow(site, arguments, seconds):
        nonlocal active, most
        active += 1
        most = max(most, active)
        await asyncio.sleep(0.02)
        (tmp_path / "x").mkdir(exist_ok=True)
        open(arguments[arguments.index("--paths") + 1] + "/media.m4a", "wb").write(b"x")
        active -= 1
    monkeypatch.setattr(vs, "_run", slow)
    monkeypatch.setattr(vs, "_one_at_a_time", asyncio.Semaphore(1))

    found = vs.SiteVideo(site=video_links.SITES["youtube"], url=LINK, title="t")

    async def three():
        await asyncio.gather(*(vs.download(found, tmp_path / f"{i}.m4a", video=False) for i in range(3)))
    run(three())
    assert most == 1 and all((tmp_path / f"{i}.m4a").is_file() for i in range(3))
