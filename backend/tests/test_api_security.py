"""
Batch A — session access, chunked-upload limits, SSRF guard, webhook secrets.
"""
import asyncio
import io

import pytest
from fastapi import HTTPException, UploadFile

import core.auth as auth
import core.database as database
from api import uploads
from services import webhook_service as wh

OWNER = {"id": "11111111-1111-1111-1111-111111111111", "role": "member", "org_id": None}
OTHER = {"id": "22222222-2222-2222-2222-222222222222", "role": "member", "org_id": None}
ADMIN = {"id": "33333333-3333-3333-3333-333333333333", "role": "admin", "org_id": None}
SID = "44444444-4444-4444-4444-444444444444"


def run(coro):
    return asyncio.run(coro)


# ── A1 session access ────────────────────────────────────────────────────────

@pytest.fixture
def fake_session(monkeypatch):
    async def _get_session(session_id, org_id=database.DEV_ORG_ID):
        return {"id": session_id, "user_id": OWNER["id"]} if session_id == SID else None
    monkeypatch.setattr(database, "get_session", _get_session)


def test_owner_and_admin_can_access(fake_session):
    assert run(auth.get_accessible_session(SID, OWNER))["id"] == SID
    assert run(auth.get_accessible_session(SID, ADMIN))["id"] == SID


def test_other_member_gets_404_not_403(fake_session):
    with pytest.raises(HTTPException) as e:
        run(auth.get_accessible_session(SID, OTHER))
    assert e.value.status_code == 404


def test_malformed_and_missing_ids_are_404(fake_session):
    for sid in ("not-a-uuid", "55555555-5555-5555-5555-555555555555"):
        with pytest.raises(HTTPException) as e:
            run(auth.get_accessible_session(sid, OWNER))
        assert e.value.status_code == 404


def test_ownerless_legacy_session_is_admin_only():
    assert auth.can_access_session({"user_id": None}, ADMIN)
    assert not auth.can_access_session({"user_id": None}, OWNER)


# ── A2 chunked upload limits ─────────────────────────────────────────────────

@pytest.fixture
def upload_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "CHUNK_UPLOAD_DIR", tmp_path / "chunks")
    monkeypatch.setattr(uploads, "UPLOAD_DIR", tmp_path / "rec")
    uploads._upload_sessions.clear()
    return tmp_path


def _init(file_size, chunk_size):
    body = uploads.ChunkedUploadInitRequest(filename="a.mp4", file_size=file_size, chunk_size=chunk_size)
    return run(uploads.init_chunked_upload(body, current_user=OWNER))


def test_tiny_chunk_size_is_clamped(upload_dir):
    res = _init(5 * 1024 * 1024, 1)
    assert res["chunk_size"] == uploads.MIN_CHUNK_SIZE
    assert res["total_chunks"] == 5


def test_small_file_keeps_its_own_size_as_chunk(upload_dir):
    res = _init(1000, 1)
    assert res["chunk_size"] == 1000 and res["total_chunks"] == 1


def test_chunk_count_is_capped(upload_dir, monkeypatch):
    monkeypatch.setattr(uploads, "MAX_TOTAL_CHUNKS", 3)
    with pytest.raises(HTTPException) as e:
        _init(4 * 1024 * 1024, 1024 * 1024)
    assert e.value.status_code == 400


def _chunk(upload_id, n, size):
    up = UploadFile(file=io.BytesIO(b"x" * size), filename="c")
    return run(uploads.upload_chunk(upload_id, chunk_number=n, chunk=up, current_user=OWNER))


def test_oversized_and_wrong_last_chunk_rejected(upload_dir):
    mb = 1024 * 1024
    res = _init(2 * mb + 10, mb)
    uid = res["upload_id"]
    with pytest.raises(HTTPException):
        _chunk(uid, 0, mb + 5)                    # oversized non-last chunk
    _chunk(uid, 0, mb)
    with pytest.raises(HTTPException):
        _chunk(uid, 2, 11)                        # last chunk must be exactly 10 bytes
    assert _chunk(uid, 2, 10)["received"] == 2


def test_expired_uploads_are_purged(upload_dir):
    res = _init(1000, 1000)
    uploads._upload_sessions[res["upload_id"]]["created_at"] -= uploads.UPLOAD_EXPIRY_HOURS * 3600 + 1
    uploads._purge_expired_uploads()
    assert res["upload_id"] not in uploads._upload_sessions


# ── A3 SSRF ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("url", [
    "http://100.64.0.1/x", "http://100.100.100.200/latest", "http://127.0.0.1/",
    "http://169.254.169.254/", "http://[::ffff:127.0.0.1]/", "http://10.0.0.5/",
    "ftp://8.8.8.8/",
])
def test_non_public_targets_rejected(url):
    with pytest.raises(HTTPException) as e:
        run(wh.validate_callback_url(url))
    assert e.value.status_code == 422


def test_public_ip_accepted():
    assert run(wh.validate_callback_url("https://8.8.8.8/hook")) == ["8.8.8.8"]


def test_delivery_is_pinned_to_validated_ip():
    url, headers, ext = wh._pinned_request("https://hooks.example.com:8443/a?b=1", "93.184.216.34")
    assert url == "https://93.184.216.34:8443/a?b=1"
    assert headers == {"Host": "hooks.example.com:8443"}
    assert ext == {"sni_hostname": "hooks.example.com"}
    url6, _, _ = wh._pinned_request("http://h.example/", "2001:db8::1")
    assert url6 == "http://[2001:db8::1]/"


# ── A4 callback secrets ──────────────────────────────────────────────────────

def test_callback_secret_is_per_user_and_requires_global(monkeypatch):
    monkeypatch.setattr(wh, "WEBHOOK_SIGNING_SECRET", "global")
    a, b = wh.callback_secret_for_user("u1"), wh.callback_secret_for_user("u2")
    assert a and b and a != b and a.startswith("whcb_")
    monkeypatch.setattr(wh, "WEBHOOK_SIGNING_SECRET", "")
    assert wh.callback_secret_for_user("u1") is None


def test_unsigned_delivery_is_refused(monkeypatch):
    calls = []

    class _Pool:
        async def fetchrow(self, *a):
            return {"id": "d1"}

        async def execute(self, *a):
            calls.append(a)

    run(wh.deliver_webhook(
        session_id="", event="analysis.completed", payload={}, callback_url="https://8.8.8.8/",
        key_id=None, pool=_Pool(), secret=None,
    ))
    assert calls and calls[-1][5] == "signing secret not configured"


# ── A5 API keys can't reach interactive-only routes ──────────────────────────

def test_api_key_caller_is_rejected(monkeypatch):
    async def _user(request):
        return {**OWNER, "_api_key_id": "k1"}
    monkeypatch.setattr(auth, "get_current_user", _user)
    with pytest.raises(HTTPException) as e:
        run(auth.require_interactive_user()(None))
    assert e.value.status_code == 403
