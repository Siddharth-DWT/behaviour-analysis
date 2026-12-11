# backend/services/media_fetch.py
"""
Fetch a recording from a link, for POST /v1/analyze-url.

The link comes from a user and is opened by this server, so every hop (the link
and each redirect) must be https and resolve only to public addresses, and the
connection goes to the address that was checked — the same SSRF defence as
webhook delivery (services/webhook_service.py).
"""
from __future__ import annotations

import re
import urllib.parse
from contextlib import asynccontextmanager
from dataclasses import dataclass
from email.message import Message
from pathlib import Path
from typing import AsyncIterator, Optional

import httpx
from fastapi import HTTPException

from services.webhook_service import _pinned_request, validate_public_url

MAX_REDIRECTS = 5
MAX_BYTES = 2 * 1024 * 1024 * 1024        # same ceiling as chunked uploads
TIMEOUT = httpx.Timeout(30.0, read=60.0)

_SUFFIX_BY_TYPE = {
    "audio/mpeg": ".mp3", "audio/mp3": ".mp3", "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/wave": ".wav",
    "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/flac": ".flac", "audio/x-flac": ".flac",
    "audio/ogg": ".ogg", "video/mp4": ".mp4", "video/webm": ".webm", "audio/webm": ".webm",
}
_DRIVE_FILE = re.compile(r"/file/d/([\w-]+)")


class MediaFetchError(Exception):
    """The recording could not be fetched; the message is shown to the user."""


@dataclass(frozen=True)
class RemoteMedia:
    url: str
    filename: str
    suffix: str


def direct_link(url: str) -> str:
    """Turn a Google Drive or Dropbox share page into the file behind it; other links are unchanged."""
    parsed = urllib.parse.urlparse(url.strip())
    query = urllib.parse.parse_qs(parsed.query)
    host = (parsed.hostname or "").lower()
    if host == "drive.google.com":
        match = _DRIVE_FILE.search(parsed.path)
        file_id = match.group(1) if match else (query.get("id") or [""])[0]
        if file_id:
            params = {"id": file_id, "export": "download", "confirm": "t"}
            if query.get("resourcekey"):
                params["resourcekey"] = query["resourcekey"][0]
            return "https://drive.usercontent.google.com/download?" + urllib.parse.urlencode(params)
    if host in ("dropbox.com", "www.dropbox.com"):
        query["dl"] = ["1"]
        return parsed._replace(query=urllib.parse.urlencode(query, doseq=True)).geturl()
    return url.strip()


async def _connect(client: httpx.AsyncClient, url: str, ips: list[str]) -> httpx.Response:
    """GET `url` from the first of its checked addresses that answers; hosts list
    several, and some may not be reachable from here (or need IPv6)."""
    for i, ip in enumerate(ips):
        pinned, headers, extensions = _pinned_request(url, ip)
        # identity: a compressed reply would make the size limit meaningless
        request = client.build_request(
            "GET", pinned, headers={**headers, "Accept-Encoding": "identity"}, extensions=extensions)
        try:
            return await client.send(request, stream=True)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            if i == len(ips) - 1:
                raise
    raise MediaFetchError("The link's address could not be found.")


@asynccontextmanager
async def _open(url: str) -> AsyncIterator[httpx.Response]:
    """GET `url` as a stream, following redirects one checked hop at a time."""
    async with httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=False, trust_env=False) as client:
        for _ in range(MAX_REDIRECTS + 1):
            if urllib.parse.urlparse(url).scheme != "https":
                raise MediaFetchError("The link must start with https://")
            try:
                ips = await validate_public_url(url, "The link")
            except HTTPException as exc:
                raise MediaFetchError(str(exc.detail)) from exc
            response = await _connect(client, url, ips)
            try:
                if response.is_redirect:
                    url = urllib.parse.urljoin(url, response.headers.get("location", ""))
                    continue
                if not response.is_success:
                    raise MediaFetchError(
                        f"The link returned HTTP {response.status_code}. "
                        "Make sure anyone with the link can download the file."
                    )
                if response.headers.get("content-type", "").lower().startswith("text/html"):
                    raise MediaFetchError(
                        "The link opens a web page, not a recording. Use a direct download link, "
                        "or a Google Drive or Dropbox link that anyone can open."
                    )
                yield response
                return
            finally:
                await response.aclose()
    raise MediaFetchError("The link redirects too many times.")


def _filename(response: httpx.Response, url: str) -> str:
    header = Message()
    header["content-disposition"] = response.headers.get("content-disposition", "")
    name = header.get_filename() or urllib.parse.unquote(urllib.parse.urlparse(url).path)
    return re.split(r"[\\/]", name)[-1]


async def probe(url: str, allowed_suffixes: set[str]) -> RemoteMedia:
    """Check a link before accepting the job: reachable, a supported recording, not too big."""
    url = direct_link(url)
    try:
        async with _open(url) as response:
            name = _filename(response, url)
            suffix = Path(name).suffix.lower()
            if suffix not in allowed_suffixes:
                content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
                suffix = _SUFFIX_BY_TYPE.get(content_type, suffix)
            if suffix not in allowed_suffixes:
                raise MediaFetchError(
                    f"The link isn't a supported recording. Allowed: {', '.join(sorted(allowed_suffixes))}"
                )
            length = response.headers.get("content-length", "")
            if length.isdigit() and int(length) > MAX_BYTES:
                raise MediaFetchError("The recording is larger than 2 GB.")
            return RemoteMedia(url=url, filename=name or f"recording{suffix}", suffix=suffix)
    except httpx.HTTPError as exc:
        raise MediaFetchError(f"The link could not be opened ({type(exc).__name__}).") from exc


async def download(url: str, target: Path, max_bytes: Optional[int] = None) -> None:
    """Save the recording to `target`; leaves no partial file behind on failure."""
    limit = MAX_BYTES if max_bytes is None else max_bytes
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        size = 0
        async with _open(url) as response:
            with target.open("wb") as out:
                async for block in response.aiter_bytes(1024 * 1024):
                    size += len(block)
                    if size > limit:
                        raise MediaFetchError("The recording is larger than 2 GB.")
                    out.write(block)
        if size == 0:
            raise MediaFetchError("The link returned an empty file.")
    except httpx.HTTPError as exc:
        target.unlink(missing_ok=True)
        raise MediaFetchError(f"The download was interrupted ({type(exc).__name__}).") from exc
    except BaseException:
        target.unlink(missing_ok=True)
        raise
