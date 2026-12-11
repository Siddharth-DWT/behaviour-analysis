# backend/services/video_sites.py
"""
Fetch a public video, or only its audio, from YouTube, Facebook, Instagram or X
for POST /v1/analyze-url.

VIDEO_SITES lists the sites that are on (all four unless set; "off" = none).
These sites' terms don't generally allow downloads without permission. For a
transcript the file is deleted afterwards; keeping a copy needs the person's
confirmation that the video is theirs or that they may. Who asked is logged. One download runs at a time. No sign-in,
cookies or tricks: when a site refuses, the job fails with its reason.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urljoin, urlparse

import httpx

from services.media_fetch import MAX_BYTES, MAX_REDIRECTS, MediaFetchError
from shared.utils.video_links import SITES, LinkError, Site, site_of, video_address

logger = logging.getLogger("nexus.backend.video_sites")

PROBE_SECONDS = 45
DOWNLOAD_SECONDS = 30 * 60
MAX_HOURS = 3
_one_at_a_time = asyncio.Semaphore(1)

# The formats are forced so the saved file always matches its name.
_AUDIO = ["--format", "ba[ext=m4a]/ba/b", "--extract-audio", "--audio-format", "m4a"]
_VIDEO = ["--format", "bv*+ba/b", "--merge-output-format", "mp4", "--remux-video", "mp4"]
_HEIGHTS = (1080, 480)          # the second is for videos too big at the first
FIND_SECONDS = 25               # the person is waiting, and Cloudflare gives up after about 2 minutes
_FREE_GB = {True: 6, False: 1}  # left on the disk before fetching a video / only its sound


def enabled_sites() -> frozenset[str]:
    """Keys of the sites that are on; a name that isn't a site (such as "off") adds nothing."""
    raw = os.getenv("VIDEO_SITES", "").strip().lower()
    return frozenset(SITES) if not raw else frozenset(SITES) & {name.strip() for name in raw.split(",")}


def site_for(url: str) -> Optional[Site]:
    """The video site a link belongs to, None for ordinary links; an error when that site is off."""
    site = site_of(url)
    if site and site.key not in enabled_sites():
        raise MediaFetchError(
            f"{site.label} links are switched off on this server. If it is your video, upload the file itself.")
    return site


async def find_video(site: Site, url: str) -> str:
    """The plain address of the video. Share links are opened, staying on that site, to see where they lead."""
    try:
        for _ in range(MAX_REDIRECTS + 1):
            if address := video_address(url):
                return address
            async with httpx.AsyncClient(timeout=20, follow_redirects=False, trust_env=False) as client:
                parsed = urlparse(url)
                reply = await client.get(
                    f"https://{parsed.hostname}{parsed.path}", headers={"User-Agent": "NEXUS/1.0"})
            url = urljoin(url, reply.headers.get("location", "")) if reply.is_redirect else ""
            if urlparse(url).path.startswith("/login"):
                url = (parse_qs(urlparse(url).query).get("next") or [""])[0]
            if site_of(url) is not site:
                break
    except LinkError as exc:
        raise MediaFetchError(str(exc)) from exc
    except httpx.HTTPError as exc:
        raise MediaFetchError(f"{site.label} didn't answer ({type(exc).__name__}). Try again later.") from exc
    raise MediaFetchError(
        f"This {site.label} share link doesn't lead to a video. Open it in a browser and copy the address from there.")


def _command() -> list[str]:
    program = shutil.which("yt-dlp")
    if not program:
        raise MediaFetchError("This server can't fetch videos yet: yt-dlp isn't installed. Deploy it again with deploy.sh.")
    return [program]


def _reason(site: Site, output: str) -> str:
    errors = [line.split("ERROR:", 1)[1].strip() for line in output.splitlines() if "ERROR:" in line]
    reason = re.sub(r"^\[[\w:]+\] [\w-]+: ", "", errors[-1]) if errors else "no reason was given"
    if "not a bot" in reason:
        return f"{site.label} asked for proof that this isn't a bot, so it stopped. Try later, or upload the file."
    if re.search(r"log ?in|logged|registered|cookies|private|accessible in your browser|empty media", reason, re.I):
        return f"{site.label} only shows this video to people who are logged in or allowed to see it. Upload the file."
    if "No suitable extractor" in reason or "No video" in reason:
        return f"This {site.label} post doesn't contain a video that can be fetched."
    return f"{site.label} didn't allow it: {reason[:250]}"


async def _run(site: Site, arguments: list[str], seconds: int) -> str:
    process = await asyncio.create_subprocess_exec(
        *_command(), "--ignore-config", "--no-playlist", "--playlist-items", "1", "--no-progress",
        # Kept files are deleted by age, so never give one the date the video was posted.
        "--no-mtime",
        "--use-extractors", site.extractors, *arguments,
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), seconds)
    except BaseException as exc:
        if process.returncode is None:
            process.kill()
            await process.wait()
        if isinstance(exc, asyncio.TimeoutError):
            raise MediaFetchError(f"{site.label} took too long to answer.") from exc
        raise
    text = output.decode("utf-8", errors="replace")
    if process.returncode != 0:
        raise MediaFetchError(_reason(site, text))
    return text


@dataclass(frozen=True)
class SiteVideo:
    site: Site
    url: str
    title: str


async def probe(site: Site, url: str) -> SiteVideo:
    """Check the video before accepting the job: it exists, isn't live and isn't too long."""
    try:
        link = await asyncio.wait_for(find_video(site, url), FIND_SECONDS)
    except asyncio.TimeoutError as exc:
        raise MediaFetchError(f"{site.label} took too long to answer.") from exc
    text = await _run(site, ["--skip-download", "--print", "NEXUS\t%(duration)s\t%(live_status)s\t%(title)s", "--", link],
                      PROBE_SECONDS)
    line = next((line for line in text.splitlines() if line.startswith("NEXUS\t")), "")
    _, duration, live, title = (line.split("\t", 3) + ["", "", "", ""])[:4]
    if live in ("is_live", "is_upcoming"):
        raise MediaFetchError("This is a live stream. Try again when it has finished.")
    if duration.replace(".", "", 1).isdigit() and float(duration) > MAX_HOURS * 3600:
        raise MediaFetchError(f"This video is longer than {MAX_HOURS} hours.")
    return SiteVideo(site=site, url=link, title=title.strip()[:300] or f"{site.label} video")


async def download(found: SiteVideo, target: Path, *, video: bool) -> None:
    """Save the video (.mp4) or its audio (.m4a) as `target`; nothing is left behind on failure."""
    async with _one_at_a_time:
        target.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(target.parent).free < _FREE_GB[video] * 1024 ** 3:
            logger.error("Not fetching %s: the disk is nearly full", found.url)
            raise MediaFetchError("The NEXUS server is nearly out of disk space. Ask whoever runs it to free some.")
        choices = [[*_VIDEO, "--format-sort", f"res:{h},vcodec:h264,acodec:aac"] for h in _HEIGHTS] if video else [_AUDIO]
        for wanted in choices:
            with tempfile.TemporaryDirectory(dir=target.parent, prefix="yt-") as folder:
                await _run(found.site, [*wanted, "--max-filesize", str(MAX_BYTES), "--paths", folder,
                                        "--output", "media.%(ext)s", "--", found.url], DOWNLOAD_SECONDS)
                result = Path(folder) / f"media{target.suffix}"
                if result.is_file() and 0 < result.stat().st_size <= MAX_BYTES:
                    result.replace(target)
                    return
        raise MediaFetchError("The video couldn't be downloaded, or is larger than 2 GB.")
