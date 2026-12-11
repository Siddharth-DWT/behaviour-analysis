# backend/api/upload_links.py
"""
One-time upload links: a private way to get a file into NEXUS from Claude, which
can't pass on a file attached to a chat and would otherwise need a public link.

  POST /v1/upload-links        signed in: make a link for my account
  GET  /v1/upload-links/{id}   signed in: has the file arrived?
  /u/{token}                   no sign-in: the page, and the upload itself

The token in the link is the permission: 256 random bits, 30 minutes, one
recording, always into the account of the person who asked for it. It can only
add a recording; it reads nothing. Only its hash is stored. An upload that has
started keeps its link alive, so a big file on a slow connection can finish.
"""
from __future__ import annotations

import hashlib
import json
import logging
import secrets
import uuid as _uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from api import uploads
from api._session_launch import ALLOWED_SUFFIXES, UPLOAD_DIR, _launch, resolve_scope
from core.auth import active_user, require_role
from dependencies import get_db_pool, get_pipeline, get_redis_repo
from shared.models.analysis_scope import AnalysisScope

logger = logging.getLogger("nexus.backend.upload_links")

LINK_MINUTES = 30                # to start the upload, and between two pieces of it
UPLOAD_HOURS = 6                 # for the whole upload
PAGE = Path(__file__).with_name("upload_page.html")

owner_router = APIRouter(tags=["upload links"])     # mounted under /v1
public_router = APIRouter(tags=["upload links"])    # mounted under /u


class UploadLinkIn(BaseModel):
    title: str = Field(default="", max_length=300)
    meeting_type: str = Field(default="internal", max_length=50)
    config: dict = Field(default_factory=dict)      # same object as /v1/analyze
    retain_media: bool = False


class LinkStore:
    """Links in Redis, under the first half of the token's hash; they disappear by themselves."""

    def __init__(self, redis):
        self._redis = redis

    @staticmethod
    def id_for(token: str) -> str:
        return "up_" + hashlib.sha256(token.encode()).hexdigest()[:32]

    @staticmethod
    def _key(link_id: str) -> str:
        return f"nexus:upload-link:{link_id}"

    async def create(self, record: dict) -> tuple[str, str]:
        token = secrets.token_urlsafe(32)
        link_id = self.id_for(token)
        await self._redis.set(self._key(link_id), json.dumps(record), ex=LINK_MINUTES * 60)
        return token, link_id

    async def get(self, link_id: str) -> Optional[dict]:
        raw = await self._redis.get(self._key(link_id))
        return json.loads(raw) if raw else None

    async def keep_alive(self, link_id: str, record: dict) -> None:
        """Another LINK_MINUTES for an upload that is still going, within UPLOAD_HOURS."""
        made = datetime.fromisoformat(record["expires_at"]) - timedelta(minutes=LINK_MINUTES)
        left = (made + timedelta(hours=UPLOAD_HOURS) - datetime.now(timezone.utc)).total_seconds()
        if left > 0:
            await self._redis.expire(self._key(link_id), int(min(left, LINK_MINUTES * 60)) or 1)

    async def claim(self, link_id: str) -> bool:
        """True for the one caller allowed to start the analysis."""
        return bool(await self._redis.set(self._key(link_id) + ":used", "1", nx=True, ex=LINK_MINUTES * 60))

    async def release(self, link_id: str) -> None:
        await self._redis.delete(self._key(link_id) + ":used")

    async def finish(self, link_id: str, record: dict, session_id: str) -> None:
        # Kept for a day so Claude can still find the recording; no longer usable.
        await self._redis.set(self._key(link_id), json.dumps({**record, "session_id": session_id}), ex=86400)


def get_store(redis_repo=Depends(get_redis_repo)) -> LinkStore:
    return LinkStore(redis_repo.client)


# ── for the person asking ────────────────────────────────────────────────────

@owner_router.post("/upload-links")
async def create_upload_link(
    body: UploadLinkIn,
    current_user: dict = Depends(require_role("member")),
    store: LinkStore = Depends(get_store),
):
    """Make a one-time link. `path` is relative to this server's public address."""
    expires = datetime.now(timezone.utc) + timedelta(minutes=LINK_MINUTES)
    token, link_id = await store.create({
        "user_id": current_user["id"], "title": body.title, "meeting_type": body.meeting_type,
        "config": {**body.config, "retain_media": body.retain_media}, "expires_at": expires.isoformat(),
    })
    return {"id": link_id, "path": f"/u/{token}", "expires_at": expires.isoformat(), "valid_minutes": LINK_MINUTES}


@owner_router.get("/upload-links/{link_id}")
async def upload_link_status(
    link_id: str,
    current_user: dict = Depends(require_role("viewer")),
    store: LinkStore = Depends(get_store),
):
    record = await store.get(link_id)
    if not record or record["user_id"] != current_user["id"]:
        raise HTTPException(404, "This upload link has expired. Ask for a new one.")
    return {"id": link_id, "session_id": record.get("session_id"), "expires_at": record["expires_at"]}


# ── for whoever holds the link ───────────────────────────────────────────────

class Link:
    """A usable link and the account it belongs to."""

    def __init__(self, link_id: str, record: dict, user: dict):
        self.id, self.record, self.user = link_id, record, user


async def open_link(token: str, store: LinkStore = Depends(get_store)) -> Link:
    link_id = LinkStore.id_for(token)
    record = await store.get(link_id)
    if not record:
        raise HTTPException(404, "This link has expired. Ask Claude for a new one.")
    if record.get("session_id"):
        raise HTTPException(410, "This link has already been used. Ask Claude for a new one.")
    # Checked again now: the account may have been switched off since.
    user = await active_user(record["user_id"])
    return Link(link_id, record, {**user, "role": "member"})


async def _once(store: LinkStore, link: Link, start) -> dict:
    """Run `start` for the first caller only; a failed start leaves the link usable."""
    if not await store.claim(link.id):
        raise HTTPException(410, "This link has already been used. Ask Claude for a new one.")
    try:
        result = await start()
    except BaseException:
        await store.release(link.id)
        raise
    await store.finish(link.id, link.record, result["session_id"])
    logger.info("[%s] recording received through an upload link", result["session_id"])
    return {"received": True, "title": result.get("title"), "analysis": result.get("analysis")}


@public_router.get("/{token}", response_class=HTMLResponse)
async def upload_page(token: str):
    # The page is the same for every token, so nothing from the URL ends up in it.
    nonce = secrets.token_urlsafe(16)
    return HTMLResponse(
        PAGE.read_text(encoding="utf-8").replace("{{nonce}}", nonce),
        headers={
            "Content-Security-Policy": (
                f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
                "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
            ),
            "Referrer-Policy": "no-referrer",           # the address is the key to the upload
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "X-Robots-Tag": "noindex",
        },
    )


@public_router.get("/{token}/info")
async def link_info(link: Link = Depends(open_link)):
    analysis = link.record["config"].get("analysis") or {}
    return {
        "account": link.user["email"], "title": link.record["title"], "expires_at": link.record["expires_at"],
        "allowed": sorted(ALLOWED_SUFFIXES), "max_bytes": uploads.MAX_UPLOAD_SIZE,
        "video_only": AnalysisScope.wants_only_video(analysis),
    }


class StartIn(BaseModel):
    filename: str = Field(..., min_length=1, max_length=300)
    file_size: int


@public_router.post("/{token}/start")
async def start_upload(body: StartIn, link: Link = Depends(open_link), store: LinkStore = Depends(get_store)):
    """The page sends big files in pieces, like the dashboard does."""
    await store.keep_alive(link.id, link.record)
    return await uploads.init_chunked_upload(
        uploads.ChunkedUploadInitRequest(
            filename=body.filename, file_size=body.file_size, chunk_size=20 * 1024 * 1024,
            meeting_type=link.record["meeting_type"], title=link.record["title"],
            config=json.dumps(link.record["config"]),
        ),
        current_user=link.user,
    )


@public_router.post("/{token}/piece/{upload_id}")
async def upload_piece(
    upload_id: str, chunk_number: int = Form(...), chunk: UploadFile = File(...), link: Link = Depends(open_link),
    store: LinkStore = Depends(get_store),
):
    await store.keep_alive(link.id, link.record)
    return await uploads.upload_chunk(
        upload_id=upload_id, chunk_number=chunk_number, chunk=chunk, current_user=link.user)


@public_router.post("/{token}/finish/{upload_id}")
async def finish_upload(
    upload_id: str, background_tasks: BackgroundTasks, link: Link = Depends(open_link),
    store: LinkStore = Depends(get_store), pool=Depends(get_db_pool), pipeline=Depends(get_pipeline),
):
    return await _once(store, link, lambda: uploads.complete_chunked_upload(
        upload_id=upload_id, background_tasks=background_tasks, current_user=link.user, pool=pool, pipeline=pipeline))


@public_router.put("/{token}/{filename}")
async def upload_whole(
    filename: str, request: Request, background_tasks: BackgroundTasks, link: Link = Depends(open_link),
    store: LinkStore = Depends(get_store), pool=Depends(get_db_pool), pipeline=Depends(get_pipeline),
):
    """The whole file in one request (curl -T), for when Claude uploads it itself."""
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(400, f"Unsupported file type: {suffix}. Allowed: {', '.join(sorted(ALLOWED_SUFFIXES))}")
    config = dict(link.record["config"])
    scope = resolve_scope(config.get("analysis") or {}, suffix)

    async def receive() -> dict:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        target = UPLOAD_DIR / f"{_uuid.uuid4()}{suffix}"
        try:
            size = 0
            with target.open("wb") as out:
                async for block in request.stream():
                    size += len(block)
                    if size > uploads.MAX_UPLOAD_SIZE:
                        raise HTTPException(413, "File too large. Maximum 2 GB.")
                    out.write(block)
            if size == 0:
                raise HTTPException(400, "The file is empty.")
            return await _launch(
                file_path=target, suffix=suffix, scope=scope, title=link.record["title"] or Path(filename).stem,
                meeting_type=link.record["meeting_type"], config_dict=config, current_user=link.user,
                pipeline=pipeline, pool=pool, background_tasks=background_tasks,
                retain_media=bool(config.get("retain_media")),
            )
        except BaseException:
            target.unlink(missing_ok=True)
            raise
    return await _once(store, link, receive)
