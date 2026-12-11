"""
What the hosted MCP server relies on: signing in on a person's behalf, and
fetching a recording from a link without opening anything private.
"""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

import api._session_launch as launch
import core.account_provisioning as provisioning
import core.auth as auth
import core.database as database
from pipeline.analysis_pipeline import AnalysisPipeline
from services import media_fetch

TOKEN = "nxm_" + "a" * 44
ROWS = {
    "ana@team.com": {"id": "u1", "email": "Ana@team.com", "full_name": "Ana", "role": "member", "org_id": None},
    "boss@team.com": {"id": "u2", "email": "boss@team.com", "full_name": "Boss", "role": "admin", "org_id": None},
    "eye@team.com": {"id": "u3", "email": "eye@team.com", "full_name": "Eye", "role": "viewer", "org_id": None},
}


def run(coro):
    return asyncio.run(coro)


# ── acting for a signed-in person ────────────────────────────────────────────

@pytest.fixture
def service(monkeypatch):
    class Pool:
        async def fetchrow(self, sql, email):
            assert "is_active" in sql and "is_verified" in sql
            return ROWS.get(email)

        async def fetchval(self, *a):
            raise AssertionError("no account may be created unless the list allows it")

    async def get_pool():
        return Pool()
    monkeypatch.setattr(database, "get_pool", get_pool)
    monkeypatch.setattr(auth, "MCP_SERVICE_TOKEN", TOKEN)
    monkeypatch.delenv("MCP_AUTO_CREATE_ACCOUNTS", raising=False)


def _request(token, email=None):
    headers = {"Authorization": f"Bearer {token}"}
    if email is not None:
        headers["X-Nexus-User-Email"] = email
    return SimpleNamespace(headers=headers, app=SimpleNamespace(state=SimpleNamespace()))


def test_the_person_is_found_by_email(service):
    user = run(auth.get_current_user(_request(TOKEN, " ANA@team.com ")))
    assert user["id"] == "u1" and user["role"] == "member"


def test_never_more_than_member(service):
    assert run(auth.get_current_user(_request(TOKEN, "boss@team.com")))["role"] == "member"
    assert run(auth.get_current_user(_request(TOKEN, "eye@team.com")))["role"] == "viewer"


@pytest.mark.parametrize("token, email, status", [
    ("nxm_" + "b" * 44, "ana@team.com", 401),          # wrong secret
    (TOKEN, None, 401), (TOKEN, "", 401),              # nobody named
    (TOKEN, "stranger@else.com", 403),                 # no NEXUS account
])
def test_refusals(service, token, email, status):
    with pytest.raises(HTTPException) as e:
        run(auth.get_current_user(_request(token, email)))
    assert e.value.status_code == status


@pytest.mark.parametrize("configured", ["", "nxm_short", "x" * 60])
def test_off_unless_a_proper_secret_is_set(service, monkeypatch, configured):
    monkeypatch.setattr(auth, "MCP_SERVICE_TOKEN", configured)
    with pytest.raises(HTTPException) as e:
        run(auth.get_current_user(_request(configured if configured.startswith("nxm_") else "nxm_", "ana@team.com")))
    assert e.value.status_code == 401


def test_naming_a_user_with_an_ordinary_key_changes_nothing(service, monkeypatch):
    import core.api_keys as api_keys

    async def resolve(key):
        return {"id": "owner", "role": "member", "_api_key_id": "k"}
    monkeypatch.setattr(api_keys, "resolve_api_key", resolve)
    assert run(auth.get_current_user(_request("nxs_key", "boss@team.com")))["id"] == "owner"


def test_it_cannot_mint_api_keys(service):
    with pytest.raises(HTTPException) as e:
        run(auth.require_interactive_user()(_request(TOKEN, "ana@team.com")))
    assert e.value.status_code == 403


# ── accounts made on first sign-in ───────────────────────────────────────────

@pytest.mark.parametrize("allowed, email, expected", [
    ("", "ana@team.com", False),                                    # off by default
    ("team.com", "ana@team.com", True), ("@Team.com ", "ana@team.com", True),
    ("other.com, ana@gmail.com", "ana@gmail.com", True),
    ("other.com, ana@gmail.com", "bob@gmail.com", False),           # an address, not its whole domain
    ("team.com", "ana@evil-team.com", False), ("team.com", "ana@team.com.evil.io", False),
    ("team.com", "ana@sub.team.com", False), ("*", "anyone@any.where", True),
])
def test_who_may_get_an_account(monkeypatch, allowed, email, expected):
    monkeypatch.setenv("MCP_AUTO_CREATE_ACCOUNTS", allowed)
    assert provisioning.may_create(email) is expected


@pytest.fixture
def accounts(monkeypatch):
    """A users table that behaves like the INSERT … ON CONFLICT statement."""
    users = {}

    class Pool:
        async def fetchrow(self, sql, email):
            u = users.get(email)
            await asyncio.sleep(0)
            return u if u and u["is_active"] and u["is_verified"] else None

        async def fetchval(self, sql, org_id, email, name):
            u = users.get(email)
            if u is None:
                users[email] = {"id": f"id-{email}", "email": email, "full_name": name, "role": "member",
                                "org_id": org_id, "is_active": True, "is_verified": True, "password_hash": None}
            elif u["is_active"] and not u["is_verified"]:
                u.update(is_verified=True, password_hash=None, role="member")
            else:
                return None
            return users[email]["id"]

    async def get_pool():
        return Pool()
    monkeypatch.setattr(database, "get_pool", get_pool)
    monkeypatch.setattr(auth, "MCP_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("MCP_AUTO_CREATE_ACCOUNTS", "team.com")
    return users


def _sign_in(email):
    return auth.get_current_user(_request(TOKEN, email))


def test_first_sign_in_creates_one_member_account(accounts):
    async def several_at_once():
        return await asyncio.gather(*(_sign_in("New.Person@team.com") for _ in range(4)))
    signed_in = run(several_at_once())
    assert {u["id"] for u in signed_in} == {"id-new.person@team.com"} and len(accounts) == 1
    assert signed_in[0]["role"] == "member" and signed_in[0]["full_name"] == "New Person"


def test_strangers_get_no_account(accounts):
    with pytest.raises(HTTPException) as e:
        run(_sign_in("new@else.com"))
    assert e.value.status_code == 403 and accounts == {}


def test_a_deactivated_person_stays_out(accounts):
    accounts["ex@team.com"] = {"id": "x", "is_active": False, "is_verified": True}
    with pytest.raises(HTTPException):
        run(_sign_in("ex@team.com"))


def test_a_password_someone_else_set_in_advance_stops_working(accounts):
    accounts["ana@team.com"] = {"id": "a", "email": "ana@team.com", "full_name": "A", "role": "admin", "org_id": None,
                                "is_active": True, "is_verified": False, "password_hash": "attacker's"}
    assert run(_sign_in("ana@team.com"))["id"] == "a"
    assert accounts["ana@team.com"]["password_hash"] is None and accounts["ana@team.com"]["role"] == "member"


@pytest.mark.parametrize("email", ["not-an-email", "a b@team.com", "x@team.com\nX-Admin: 1", "*"])
def test_malformed_addresses_are_refused(accounts, email):
    with pytest.raises(HTTPException) as e:
        run(_sign_in(email))
    assert e.value.status_code == 401 and accounts == {}


# ── links ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("shared, direct", [
    ("https://drive.google.com/file/d/1AbC_d-9/view?usp=sharing",
     "https://drive.usercontent.google.com/download?id=1AbC_d-9&export=download&confirm=t"),
    ("https://drive.google.com/open?id=1AbC",
     "https://drive.usercontent.google.com/download?id=1AbC&export=download&confirm=t"),
    ("https://www.dropbox.com/scl/fi/x/call.mp3?rlkey=k&dl=0",
     "https://www.dropbox.com/scl/fi/x/call.mp3?rlkey=k&dl=1"),
    ("https://files.example/call.mp3?sig=a%2Bb", "https://files.example/call.mp3?sig=a%2Bb"),
])
def test_share_links_become_direct_links(shared, direct):
    assert media_fetch.direct_link(shared) == direct


@pytest.mark.parametrize("url", [
    "https://127.0.0.1/a.mp3", "https://169.254.169.254/latest/a.mp3", "https://10.0.0.5/a.mp3",
    "https://[::1]/a.mp3", "https://localhost/a.mp3", "http://8.8.8.8/a.mp3", "file:///etc/a.mp3",
])
def test_private_and_insecure_links_are_refused(url):
    with pytest.raises(media_fetch.MediaFetchError):
        run(media_fetch.probe(url, launch.ALLOWED_SUFFIXES))


@pytest.fixture
def web(monkeypatch):
    """Serve canned replies by host; hosts ending .internal resolve to a private address."""
    replies = {}

    async def validate(url, label):
        host = httpx.URL(url).host
        if host.endswith(".internal"):
            raise HTTPException(422, f"{label} resolves to a disallowed (non-public) address")
        return ["93.184.216.34"]

    real = httpx.AsyncClient

    def client(**kw):
        return real(transport=httpx.MockTransport(lambda r: replies[r.headers["host"] + r.url.path]), **{
            k: v for k, v in kw.items() if k != "trust_env"})
    monkeypatch.setattr(media_fetch, "validate_public_url", validate)
    monkeypatch.setattr(media_fetch.httpx, "AsyncClient", client)
    return replies


def _probe(url):
    return run(media_fetch.probe(url, launch.ALLOWED_SUFFIXES))


def test_the_next_address_is_tried_when_one_is_unreachable(monkeypatch):
    tried, real = [], httpx.AsyncClient

    async def validate(url, label):
        return ["2606:50c0:8000::154", "185.199.108.133"]

    def answer(request):
        tried.append(request.url.host)
        if ":" in request.url.host:
            raise httpx.ConnectError("no route", request=request)
        return httpx.Response(200, content=b"x")
    monkeypatch.setattr(media_fetch, "validate_public_url", validate)
    monkeypatch.setattr(media_fetch.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(answer)))
    assert _probe("https://a.example/x.mp3").suffix == ".mp3"
    assert tried == ["2606:50c0:8000::154", "185.199.108.133"]


def test_a_redirect_to_a_private_address_is_refused(web):
    web["a.example/x.mp3"] = httpx.Response(302, headers={"location": "https://db.internal/x.mp3"})
    with pytest.raises(media_fetch.MediaFetchError, match="non-public"):
        _probe("https://a.example/x.mp3")


def test_a_redirect_down_to_http_is_refused(web):
    web["a.example/x.mp3"] = httpx.Response(302, headers={"location": "http://a.example/y.mp3"})
    with pytest.raises(media_fetch.MediaFetchError, match="https"):
        _probe("https://a.example/x.mp3")


def test_the_file_type_comes_from_the_name_then_the_content_type(web):
    web["a.example/d"] = httpx.Response(200, content=b"x", headers={
        "content-type": "application/octet-stream", "content-disposition": 'attachment; filename="../../Team call.MP4"'})
    media = _probe("https://a.example/d")
    assert (media.suffix, media.filename) == (".mp4", "Team call.MP4")
    web["a.example/e"] = httpx.Response(200, content=b"x", headers={"content-type": "audio/mpeg"})
    assert _probe("https://a.example/e").suffix == ".mp3"


@pytest.mark.parametrize("reply, message", [
    (httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}), "web page"),
    (httpx.Response(403), "HTTP 403"),
    (httpx.Response(200, headers={"content-type": "application/pdf"}), "supported recording"),
    (httpx.Response(200, headers={"content-type": "audio/mpeg", "content-length": str(3 * 1024 ** 3)}), "2 GB"),
])
def test_unusable_links_say_why(web, reply, message):
    web["a.example/f"] = reply
    with pytest.raises(media_fetch.MediaFetchError, match=message):
        _probe("https://a.example/f")


def test_download_enforces_the_size_itself(web, tmp_path):
    web["a.example/x.mp3"] = httpx.Response(200, content=b"x" * 5000)     # the header can lie or be absent
    target = tmp_path / "x.mp3"
    with pytest.raises(media_fetch.MediaFetchError, match="larger"):
        run(media_fetch.download("https://a.example/x.mp3", target, max_bytes=1000))
    assert not target.exists()
    run(media_fetch.download("https://a.example/x.mp3", target))
    assert target.read_bytes() == b"x" * 5000


# ── the job ──────────────────────────────────────────────────────────────────

def test_a_link_job_downloads_first_then_runs(web, monkeypatch, tmp_path):
    web["a.example/call.mp3"] = httpx.Response(200, content=b"sound")
    created, tasks = {}, []

    async def create_session(**k):
        created.update(k)
        return {"id": "s1"}

    async def ok(*a, **k):
        return None
    monkeypatch.setattr(launch, "create_session", create_session)
    monkeypatch.setattr(launch, "update_session_status", ok)
    monkeypatch.setattr(launch, "UPLOAD_DIR", tmp_path)
    result = run(launch.create_session_from_url(
        url="https://a.example/call.mp3", title="", meeting_type="internal", config_dict={},
        current_user={"id": "u1", "role": "member"}, pipeline=SimpleNamespace(run=None), pool=None,
        background_tasks=SimpleNamespace(add_task=lambda fn, **k: tasks.append(k))))
    assert result["title"] == "call" and created["user_id"] == "u1"
    assert result["analysis"]["video_analysis"] is False

    p = AnalysisPipeline.__new__(AnalysisPipeline)
    seen = []

    async def step(session_id, name, error=""):
        seen.append(name)

    async def inner(**kw):
        seen.append(open(kw["file_path"], "rb").read())
    p._set_step, p._run_inner = step, inner
    run(p.run(**tasks[0]))
    assert seen == ["downloading", b"sound"]


def test_a_failed_download_fails_the_session_with_its_reason(web, tmp_path):
    web["a.example/x.mp3"] = httpx.Response(404)
    p = AnalysisPipeline.__new__(AnalysisPipeline)
    failed = {}

    async def step(*a, **k):
        pass

    async def fail(**kw):
        failed.update(kw)
    p._set_step, p._fail_session = step, fail
    run(p.run(
        session_id="s", file_path=str(tmp_path / "x.mp3"), video_path=None, meeting_type="internal",
        num_speakers=None, pool=None, org_id="o", user_id="u",
        fetch=lambda: media_fetch.download("https://a.example/x.mp3", tmp_path / "x.mp3")))
    assert "HTTP 404" in failed["error"]
