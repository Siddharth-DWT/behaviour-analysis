"""
One-time upload links: the holder can add one recording to one account, and
nothing else.
"""
import asyncio
import json
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, HTTPException

import api._session_launch as launch
import api.upload_links as links
import core.auth as auth
from api import uploads
from dependencies import get_db_pool, get_pipeline, get_redis_repo

ANA = {"id": "11111111-1111-1111-1111-111111111111", "role": "member", "org_id": "o", "email": "ana@team.com"}
BOB = {"id": "22222222-2222-2222-2222-222222222222", "role": "member", "org_id": "o", "email": "bob@team.com"}


class FakeRedis:
    def __init__(self):
        self.data, self.ttl = {}, {}

    async def set(self, key, value, ex=None, nx=False):
        if nx and key in self.data:
            return None
        self.data[key], self.ttl[key] = value, ex
        return True

    async def get(self, key):
        return self.data.get(key)

    async def delete(self, key):
        self.data.pop(key, None)

    async def expire(self, key, seconds):
        self.ttl[key] = seconds


class Browser:
    """Plain calls to the app; background jobs have finished when a call returns."""

    def __init__(self, app):
        self._app = app

    def request(self, method, path, **kw):
        async def go():
            transport = httpx.ASGITransport(app=self._app, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://nexus") as http:
                return await http.request(method, path, **kw)
        return asyncio.run(go())

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def post(self, path, **kw):
        return self.request("POST", path, **kw)

    def put(self, path, **kw):
        return self.request("PUT", path, **kw)


@pytest.fixture
def world(monkeypatch, tmp_path):
    w = SimpleNamespace(redis=FakeRedis(), created=[], jobs=[], active={ANA["id"]: ANA, BOB["id"]: BOB}, fail_create=False)

    async def create_session(**kw):
        if w.fail_create:
            raise RuntimeError("db down")
        w.created.append(kw)
        return {"id": f"session-{len(w.created)}"}

    async def ok(*a, **k):
        return None

    async def active_user(user_id):
        if user_id not in w.active:
            raise HTTPException(403, "Account is deactivated")
        return dict(w.active[user_id])

    async def current_user(request):
        return {"ana": ANA, "bob": BOB}[request.headers["authorization"].split()[-1]]

    async def run(**job):
        w.jobs.append({**job, "bytes": open(job["file_path"], "rb").read()})

    for module in (launch, uploads):
        monkeypatch.setattr(module, "create_session", create_session)
        monkeypatch.setattr(module, "update_session_status", ok)
    for module in (launch, uploads, links):
        monkeypatch.setattr(module, "UPLOAD_DIR", tmp_path / "rec")
    monkeypatch.setattr(uploads, "CHUNK_UPLOAD_DIR", tmp_path / "chunks")
    monkeypatch.setattr(uploads, "MIN_CHUNK_SIZE", 4)
    monkeypatch.setattr(links, "active_user", active_user)
    monkeypatch.setattr(auth, "get_current_user", current_user)
    app = FastAPI()
    app.include_router(links.owner_router, prefix="/v1")
    app.include_router(links.public_router, prefix="/u")
    app.dependency_overrides.update({
        get_redis_repo: lambda: SimpleNamespace(client=w.redis), get_db_pool: lambda: None,
        get_pipeline: lambda: SimpleNamespace(run=run)})
    w.http = Browser(app)
    w.rec = tmp_path / "rec"
    return w


def _link(w, who="ana", **body):
    reply = w.http.post("/v1/upload-links", json=body, headers={"Authorization": f"Bearer {who}"})
    assert reply.status_code == 200, reply.text
    return reply.json()


def _status(w, link, who="ana"):
    return w.http.get(f"/v1/upload-links/{link['id']}", headers={"Authorization": f"Bearer {who}"})


def test_whole_file_arrives_in_the_askers_account_with_their_choices(world):
    link = _link(world, title="Standup", config={"analysis": {"run_behavioural": False}})
    assert _status(world, link).json()["session_id"] is None
    reply = world.http.put(f"{link['path']}/My call.mp4", content=b"sound and picture")
    assert reply.status_code == 200, reply.text
    (job,), (row,) = world.jobs, world.created
    assert job["bytes"] == b"sound and picture" and job["user_id"] == ANA["id"] and job["title"] == "Standup"
    assert job["run_behavioural"] is False and job["retain_media"] is False and row["media_url"] is None
    assert _status(world, link).json()["session_id"] == "session-1"


def test_the_page_can_send_it_in_pieces(world, monkeypatch):
    link, data = _link(world), b"0123456789" * 3
    monkeypatch.setattr(uploads, "MAX_CHUNK_SIZE", 8)
    job = world.http.post(f"{link['path']}/start", json={"filename": "a.mp3", "file_size": len(data)}).json()
    assert job["total_chunks"] == 4
    for i in range(4):
        piece = data[i * 8:(i + 1) * 8]
        assert world.http.post(f"{link['path']}/piece/{job['upload_id']}", data={"chunk_number": i},
                               files={"chunk": ("piece", piece)}).status_code == 200
    assert world.http.post(f"{link['path']}/finish/{job['upload_id']}").status_code == 200
    assert world.jobs[0]["bytes"] == data and world.jobs[0]["title"] == "a"


def _send_pieces(world, link, data=b"0123456789", size=4):
    job = world.http.post(f"{link['path']}/start",
                          json={"filename": "a.mp3", "file_size": len(data), "chunk_size": size}).json()
    for i in range(job["total_chunks"]):
        piece = data[i * job["chunk_size"]:(i + 1) * job["chunk_size"]]
        assert world.http.post(f"{link['path']}/piece/{job['upload_id']}", data={"chunk_number": i},
                               files={"chunk": ("piece", piece)}).status_code == 200
    return job


def test_a_slow_upload_keeps_its_link_alive_but_not_for_ever(world):
    link = _link(world)
    (key,) = world.redis.data
    world.redis.ttl[key] = 5                                                    # nearly expired when a piece arrives
    _send_pieces(world, link)
    assert world.redis.ttl[key] == links.LINK_MINUTES * 60
    record = json.loads(world.redis.data[key])
    for hours_ago, expected in ((links.UPLOAD_HOURS - 0.25, 15 * 60), (links.UPLOAD_HOURS + 1, 5)):
        made = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
        world.redis.ttl[key] = 5
        asyncio.run(links.LinkStore(world.redis).keep_alive(
            link["id"], {**record, "expires_at": (made + timedelta(minutes=links.LINK_MINUTES)).isoformat()}))
        assert abs(world.redis.ttl[key] - expected) <= 2


def test_joining_a_big_file_does_not_hold_up_everyone_else(world, monkeypatch, tmp_path):
    link = _link(world)
    job = _send_pieces(world, link)
    real, during = uploads._join_chunks, []

    def slow(*args):
        time.sleep(0.4)
        return real(*args)
    monkeypatch.setattr(uploads, "_join_chunks", slow)

    async def both():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=world.http._app), base_url="http://nexus") as http:
            finishing = asyncio.create_task(http.post(f"{link['path']}/finish/{job['upload_id']}"))
            await asyncio.sleep(0.05)
            started = time.monotonic()
            during.append((await http.get(f"{link['path']}/info")).status_code)
            during.append((await http.post(f"{link['path']}/finish/{job['upload_id']}")).status_code)
            return time.monotonic() - started, (await finishing).status_code
    waited, finished = asyncio.run(both())
    assert waited < 0.3 and during == [200, 410] and finished == 200             # what the page relies on
    assert len(world.jobs) == 1 and world.jobs[0]["bytes"] == b"0123456789"
    assert list((tmp_path / "chunks").iterdir()) == []
    assert world.http.get(f"{link['path']}/info").status_code == 410


def test_it_works_once(world):
    link = _link(world)
    assert world.http.put(f"{link['path']}/a.mp3", content=b"1").status_code == 200
    again = world.http.put(f"{link['path']}/b.mp3", content=b"2")
    assert again.status_code == 410 and "already been used" in again.json()["detail"]
    assert world.http.get(f"{link['path']}/info").status_code == 410 and len(world.jobs) == 1


def test_two_uploads_at_the_same_moment_start_one_analysis(world):
    link_id, store = _link(world)["id"], links.LinkStore(world.redis)
    link = links.Link(link_id, {"user_id": ANA["id"]}, ANA)
    started = []

    async def start():
        started.append(1)
        await asyncio.sleep(0.01)
        return {"session_id": "s"}

    async def race():
        return await asyncio.gather(*(links._once(store, link, start) for _ in range(3)), return_exceptions=True)
    results = asyncio.run(race())
    assert len(started) == 1 and sum(isinstance(r, HTTPException) for r in results) == 2


def test_a_failed_upload_leaves_the_link_usable_and_no_file_behind(world):
    link = _link(world)
    assert world.http.put(f"{link['path']}/a.mp3", content=b"").status_code == 400
    world.fail_create = True
    assert world.http.put(f"{link['path']}/a.mp3", content=b"x").status_code == 500
    assert list(world.rec.iterdir()) == []
    world.fail_create = False
    assert world.http.put(f"{link['path']}/a.mp3", content=b"x").status_code == 200


def test_guessed_and_expired_links_do_nothing(world):
    link = _link(world)
    assert all(t == links.LINK_MINUTES * 60 for t in world.redis.ttl.values())
    for path in ("/u/guess", f"/u/{link['id']}", f"{link['path']}x"):       # the id is not the key
        assert world.http.put(f"{path}/a.mp3", content=b"x").status_code == 404
    world.redis.data.clear()
    assert world.http.put(f"{link['path']}/a.mp3", content=b"x").status_code == 404
    assert world.jobs == []


def test_the_token_itself_is_not_stored(world):
    token = _link(world)["path"].split("/")[-1]
    assert len(token) >= 43 and token not in json.dumps(world.redis.data)


def test_only_the_owner_can_follow_it(world):
    link = _link(world, who="ana")
    assert _status(world, link, who="bob").status_code == 404


def test_a_deactivated_account_receives_nothing(world):
    link = _link(world)
    del world.active[ANA["id"]]
    assert world.http.put(f"{link['path']}/a.mp3", content=b"x").status_code == 403 and world.jobs == []


@pytest.mark.parametrize("name, config, message", [
    ("notes.pdf", {}, "Unsupported"), ("..%2F..%2Fetc%2Fx.mp3", {}, None),
    ("a.mp3", {"analysis": {"run_audio": False}}, "video file"),
])
def test_unsuitable_files_are_refused(world, name, config, message):
    link = _link(world, config=config)
    reply = world.http.put(f"{link['path']}/{name}", content=b"x")
    assert reply.status_code in (400, 404) and world.jobs == []
    assert message is None or message in reply.json()["detail"]


def test_the_size_limit_is_enforced_on_the_way_in(world, monkeypatch):
    monkeypatch.setattr(uploads, "MAX_UPLOAD_SIZE", 10)
    link = _link(world)
    assert world.http.put(f"{link['path']}/a.mp3", content=b"x" * 11).status_code == 413
    assert list(world.rec.iterdir()) == []


def test_the_page_is_locked_down_and_says_whose_account(world):
    link = _link(world, title="<img src=x>")
    page = world.http.get(link["path"])
    policy = page.headers["content-security-policy"]
    assert page.status_code == 200 and "default-src 'none'" in policy and "frame-ancestors 'none'" in policy
    assert page.headers["referrer-policy"] == "no-referrer" and page.headers["cache-control"] == "no-store"
    assert "{{nonce}}" not in page.text and link["path"].split("/")[-1] not in page.text and "<img" not in page.text
    assert world.http.get(f"{link['path']}/info").json()["account"] == "ana@team.com"
