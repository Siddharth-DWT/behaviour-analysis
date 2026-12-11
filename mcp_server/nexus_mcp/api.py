"""Async client for the NEXUS backend."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import httpx

MB = 1024 * 1024
MAX_UPLOAD_BYTES = 2048 * MB
# API keys are limited to 60 requests a minute by default, so big files go up in
# big chunks (the server's ceiling is 50 MB).
SMALL_CHUNK, LARGE_CHUNK = 20 * MB, 50 * MB
LARGE_FILE = 500 * MB
MAX_ATTEMPTS = 4

ProgressFn = Callable[[int, int], Awaitable[None]]


class NexusError(Exception):
    """A failure worded for the person using Claude."""


def _retry_after(response: httpx.Response, default: float) -> float:
    try:
        return min(max(float(response.headers.get("Retry-After", "")), 1.0), 60.0)
    except ValueError:
        return default


class NexusClient:
    """`auth_headers` is called for every request, so one client can serve many signed-in people."""

    def __init__(
        self, base_url: str, auth_headers: Callable[[], dict[str, str]],
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self._auth_headers = auth_headers
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=httpx.Timeout(60.0, read=300.0, write=300.0),
            transport=transport,
        )

    async def _request(self, method: str, path: str, *, repeatable: bool = True, **kwargs) -> Any:
        """
        One API call as JSON. Waits out rate limits; also retries connection
        errors unless repeating the call could start a second analysis.
        """
        for attempt in range(1, MAX_ATTEMPTS + 1):
            last = attempt == MAX_ATTEMPTS
            try:
                response = await self._http.request(method, path, headers=self._auth_headers(), **kwargs)
            except httpx.HTTPError as exc:
                if last or not repeatable:
                    raise NexusError(f"Could not reach NEXUS at {self._http.base_url}: {exc or type(exc).__name__}")
                await asyncio.sleep(2 ** attempt)
                continue
            if response.status_code == 429 and not last:
                await asyncio.sleep(_retry_after(response, default=15.0))
                continue
            return self._parse(response)

    @staticmethod
    def _parse(response: httpx.Response) -> Any:
        if response.is_success:
            return response.json()
        try:
            body = response.json()
            detail = body.get("detail") if isinstance(body, dict) else None
        except ValueError:
            detail = None
        hints = {
            401: "NEXUS rejected the sign-in. If you use an API key, create a new one under Settings → API Tokens.",
            404: "Not found. Check the session id — you can only see your own recordings.",
            429: "NEXUS is rate-limiting this API key. Try again in a minute.",
        }
        raise NexusError(str(detail) if detail and response.status_code not in hints
                         else hints.get(response.status_code, f"NEXUS returned HTTP {response.status_code}"))

    # ── submit ───────────────────────────────────────────────────────────────

    async def submit(
        self, path: Path, *, title: str, meeting_type: str, config: dict,
        on_progress: Optional[ProgressFn] = None,
    ) -> dict:
        """Upload a recording in chunks and start the analysis. Returns the new session."""
        size = path.stat().st_size
        started = await self._request("POST", "/uploads/init", json={
            "filename": path.name, "file_size": size,
            "chunk_size": LARGE_CHUNK if size > LARGE_FILE else SMALL_CHUNK,
            "meeting_type": meeting_type, "title": title, "config": json.dumps(config),
        })
        upload_id, total = started["upload_id"], started["total_chunks"]
        with path.open("rb") as f:
            for number in range(total):
                data = await asyncio.to_thread(f.read, started["chunk_size"])
                await self._request(
                    "POST", f"/uploads/{upload_id}/chunk",
                    data={"chunk_number": str(number)},
                    files={"chunk": (f"chunk_{number}", data, "application/octet-stream")},
                )
                if on_progress:
                    await on_progress(number + 1, total)
        return await self._request("POST", f"/uploads/{upload_id}/complete", repeatable=False)

    async def submit_link(self, url: str, *, title: str, meeting_type: str, config: dict) -> dict:
        """Have NEXUS download the recording itself. Returns the new session."""
        return await self._request("POST", "/v1/analyze-url", repeatable=False, json={
            "url": url, "title": title, "meeting_type": meeting_type,
            "config": config, "retain_media": config.get("retain_media", False),
        })

    async def create_upload_link(self, *, title: str, meeting_type: str, config: dict) -> dict:
        return await self._request("POST", "/v1/upload-links", json={
            "title": title, "meeting_type": meeting_type, "config": config,
            "retain_media": config.get("retain_media", False),
        })

    async def upload_link(self, link_id: str) -> dict:
        return await self._request("GET", f"/v1/upload-links/{link_id}")

    # ── read ─────────────────────────────────────────────────────────────────

    async def session(self, session_id: str) -> dict:
        return await self._request("GET", f"/v1/sessions/{session_id}")

    async def progress(self, session_id: str) -> dict:
        return await self._request("GET", f"/sessions/{session_id}/progress")

    async def sessions(self, limit: int) -> list[dict]:
        """Newest first. The API lists transcript-only sessions separately, so ask for both."""
        full, transcripts = await asyncio.gather(
            self._request("GET", "/sessions", params={"limit": limit}),
            self._request("GET", "/sessions", params={"limit": limit, "session_type": "lightweight"}),
        )
        rows = full["sessions"] + transcripts["sessions"]
        return sorted(rows, key=lambda s: s.get("created_at") or "", reverse=True)[:limit]

    async def transcript(self, session_id: str) -> list[dict]:
        return (await self._request("GET", f"/sessions/{session_id}/transcript"))["segments"]

    async def speaker_names(self, session_id: str) -> dict[str, str]:
        """{Speaker_0: "Ana"} for people who have been named; labels without a name are left out."""
        rows = (await self._request("GET", f"/sessions/{session_id}/video-speakers"))["speakers"]
        return {r["speaker_label"]: r["display_name"] for r in rows
                if r.get("display_name") and r["display_name"] != r["speaker_label"]}

    async def signals(self, session_id: str, agent: str) -> list[dict]:
        """One agent's signals, consecutive repeats merged into runs."""
        body = await self._request(
            "GET", f"/v1/sessions/{session_id}/signals",
            params={"agent": agent, "merged": "true", "limit": 50000},
        )
        return body["signals"]

    async def video_signals(self, session_id: str) -> list[dict]:
        """
        Face, body and gaze signals. This endpoint (unlike /v1 signals) files a
        face under the Speaker_N it was matched to.
        """
        body = await self._request(
            "GET", f"/sessions/{session_id}/video-signals", params={"merged": "true"},
        )
        return [
            {**s, "speaker_label": s["speaker_id"], "window_start_ms": s["start_ms"], "window_end_ms": s["end_ms"]}
            for s in body["signals"] if s.get("agent") == "video"
        ]

    async def report(self, session_id: str) -> dict:
        return (await self._request("GET", f"/v1/sessions/{session_id}/report"))["report"]
