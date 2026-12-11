# backend/api/download_links.py
"""
Private download links: how someone in a Claude chat gets a recording or video
that NEXUS kept, since Claude can't pass on a large file itself.

  POST /v1/sessions/{id}/download-link   signed in: make a link to my recording
  GET  /d/{token}                        no sign-in: the file

The token in the link is the permission: 256 random bits, 24 hours, one file.
Only its hash is stored, and the person's access is checked again on every
download, so deleting the recording or switching off the account ends it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from api.sessions import _VIDEO_MIME_TYPES
from core.auth import active_user, get_accessible_session, require_role
from dependencies import get_redis_repo

LINK_HOURS = 24

owner_router = APIRouter(tags=["download links"])     # mounted under /v1
public_router = APIRouter(tags=["download links"])    # mounted under /d


def _key(token: str) -> str:
    return "nexus:download-link:" + hashlib.sha256(token.encode()).hexdigest()


def _kept_file(session: dict) -> Path:
    path = Path(session.get("media_url") or "")
    if not session.get("media_url") or not path.is_file():
        raise HTTPException(
            410, "NEXUS doesn't have the file for this recording: it wasn't kept, or has been deleted since.")
    return path


@owner_router.post("/sessions/{session_id}/download-link")
async def create_download_link(
    session_id: str, current_user: dict = Depends(require_role("viewer")), redis_repo=Depends(get_redis_repo),
):
    """Make a link to the recording's file. `path` is relative to this server's public address."""
    session = await get_accessible_session(session_id, current_user)
    if session.get("status") == "processing":
        raise HTTPException(409, "This recording is still being processed. Try again when it is ready.")
    path = _kept_file(session)
    token = secrets.token_urlsafe(32)
    await redis_repo.client.set(
        _key(token), json.dumps({"session_id": session_id, "user_id": current_user["id"]}), ex=LINK_HOURS * 3600)
    return {
        "path": f"/d/{token}", "file_type": path.suffix.lstrip("."), "size_bytes": path.stat().st_size,
        "expires_at": (datetime.now(timezone.utc) + timedelta(hours=LINK_HOURS)).isoformat(),
        "valid_hours": LINK_HOURS, "file_kept_days": int(os.getenv("RECORDING_RETENTION_DAYS", "3")),
    }


@public_router.head("/{token}", include_in_schema=False)      # download managers look before they fetch
@public_router.get("/{token}")
async def download_file(token: str, redis_repo=Depends(get_redis_repo)):
    raw = await redis_repo.client.get(_key(token))
    if not raw:
        raise HTTPException(404, "This link has expired. Ask Claude for a new one.")
    link = json.loads(raw)
    session = await get_accessible_session(link["session_id"], await active_user(link["user_id"]))
    path = _kept_file(session)
    name = re.sub(r'[\x00-\x1f\\/:*?"<>|\s]+', " ", session.get("title") or "").strip(" .")[:120] or "recording"
    # FileResponse answers Range requests, so a download that breaks off can continue.
    return FileResponse(
        path, filename=name + path.suffix,                   # sent as a download, never opened as a page
        media_type=_VIDEO_MIME_TYPES.get(path.suffix.lower(), "application/octet-stream"),
        headers={
            "Cache-Control": "private, no-store", "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff", "X-Robots-Tag": "noindex",
        },
    )
