"""
Private download links: they give one person's kept file to whoever holds the
link, and stop working as soon as that person could no longer get it themselves.
"""
import asyncio
import hashlib
from types import SimpleNamespace

import httpx
import pytest
import starlette.responses
from fastapi import FastAPI, HTTPException

from api import download_links as dl
from core import auth
from dependencies import get_redis_repo

OWNER = {"id": "u1", "role": "member", "email": "ana@team.com"}


@pytest.fixture
def world(monkeypatch, tmp_path):
    film = tmp_path / "film.mp4"
    film.write_bytes(bytes(range(256)) * 40)
    w = SimpleNamespace(
        film=film, user=dict(OWNER), active=True, stored={}, expiry={},
        session={"id": "s1", "user_id": "u1", "title": 'Who: "We" Are/Really', "status": "completed", "media_url": str(film)})

    class Redis:
        async def set(self, key, value, ex=None):
            w.stored[key], w.expiry[key] = value, ex

        async def get(self, key):
            return w.stored.get(key)

    async def accessible(session_id, user):
        if not w.session or session_id != "s1" or user["id"] != w.session["user_id"]:
            raise HTTPException(404, "Session not found")
        return w.session

    async def active(user_id):
        if not w.active:
            raise HTTPException(403, "Account is deactivated")
        return {**OWNER, "id": user_id}
    monkeypatch.setattr(dl, "get_accessible_session", accessible)
    monkeypatch.setattr(dl, "active_user", active)

    async def signed_in(request):
        return w.user
    monkeypatch.setattr(auth, "get_current_user", signed_in)
    app = FastAPI()
    app.include_router(dl.owner_router, prefix="/v1")
    app.include_router(dl.public_router, prefix="/d")
    app.dependency_overrides.update({
        get_redis_repo: lambda: SimpleNamespace(client=Redis())})

    def send(method, path, **kw):
        async def go():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://nexus") as http:
                return await http.request(method, path, **kw)
        return asyncio.run(go())
    w.send = send
    w.get = lambda path, **kw: send("GET", path, **kw)
    w.make = lambda: send("POST", "/v1/sessions/s1/download-link")
    return w


def test_the_link_downloads_the_file_under_its_title(world):
    made = world.make().json()
    assert made["size_bytes"] == 10240 and made["file_type"] == "mp4" and made["valid_hours"] == 24
    reply = world.get(made["path"])
    assert reply.status_code == 200 and reply.content == world.film.read_bytes()
    assert reply.headers["content-disposition"] == "attachment; filename*=utf-8''Who%20We%20Are%20Really.mp4"
    assert reply.headers["content-type"] == "video/mp4" and "no-store" in reply.headers["cache-control"]


@pytest.mark.skipif(not hasattr(starlette.responses, "RangeNotSatisfiable"), reason="needs starlette 0.39")
def test_an_interrupted_download_can_continue(world):
    reply = world.get(world.make().json()["path"], headers={"Range": "bytes=10000-"})
    assert world.get(world.make().json()["path"]).headers["accept-ranges"] == "bytes"
    assert reply.status_code == 206 and reply.content == world.film.read_bytes()[10000:]


def test_download_managers_can_look_first(world):
    reply = world.send("HEAD", world.make().json()["path"])
    assert reply.status_code == 200 and reply.headers["content-length"] == "10240" and reply.content == b""
    assert reply.headers["etag"]                                     # lets a browser check it is still the same file


def test_only_the_links_hash_is_stored_and_it_expires(world):
    token = world.make().json()["path"].removeprefix("/d/")
    (key, value), = world.stored.items()
    assert len(token) >= 43 and token not in key + value
    assert key.endswith(hashlib.sha256(token.encode()).hexdigest()) and world.expiry[key] == 24 * 3600
    world.stored.clear()
    assert world.get(f"/d/{token}").status_code == 404


def test_another_person_cannot_make_one(world):
    world.user = {**OWNER, "id": "u2"}
    assert world.make().status_code == 404 and world.stored == {}


@pytest.mark.parametrize("change, status", [
    (lambda w: w.film.unlink(), 410), (lambda w: w.session.update(media_url=None), 410),
    (lambda w: setattr(w, "session", None), 404), (lambda w: setattr(w, "active", False), 403)])
def test_a_link_stops_working_when_its_owner_loses_the_file(world, change, status):
    path = world.make().json()["path"]
    change(world)
    assert world.get(path).status_code == status


def test_nothing_to_download_is_explained(world):
    world.session["media_url"] = None
    assert "wasn't kept" in world.make().json()["detail"]
    world.session["status"] = "processing"
    assert world.make().status_code == 409 and world.stored == {}


def test_the_routes_are_in_the_real_app():
    import main
    paths = set(main.create_app().openapi()["paths"])
    assert {"/d/{token}", "/v1/sessions/{session_id}/download-link"} <= paths
