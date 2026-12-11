"""
Get a public video, or just its audio, from YouTube, Facebook, Instagram or X with
yt-dlp on the user's own computer.

The hosted server doesn't use this: there the NEXUS backend fetches the video. These
sites' terms don't generally allow downloads without permission, so this runs one
video at a time, and a copy is kept only after the user has said they may. When a
site refuses, it stops; it doesn't sign in, use cookies or try to look like something else.
"""
from __future__ import annotations

import asyncio
import os
import re
import shutil
from pathlib import Path

from nexus_mcp.api import NexusError
from nexus_mcp.video_links import LinkError, Site, site_of, video_address

TIMEOUT_MINUTES = 30
AUDIO = ["--format", "ba[ext=m4a]/ba/b"]
# H.264 up to 1080p: plays everywhere, and the analysis gains nothing from more.
VIDEO = ["--format", "bv*+ba/b", "--format-sort", "res:1080,vcodec:h264,acodec:aac", "--merge-output-format", "mp4"]
VIDEO_WITHOUT_FFMPEG = ["--format", "b[ext=mp4]"]      # the one ready-made file, lower quality
INSTALL = (
    "Install it once in a terminal, then restart Claude:\n"
    "winget install --source winget --id yt-dlp.yt-dlp\n"
    "winget install --source winget --id DenoLand.Deno\n"
    "(On a Mac: brew install yt-dlp deno)"
)


def check(link: str) -> Site:
    """The video site a link belongs to; a clear message when it isn't a usable video link."""
    site = site_of(link)
    try:
        video_address(link)
    except LinkError as exc:
        raise NexusError(str(exc)) from exc
    return site


def _find(name: str) -> str | None:
    """A program on the PATH, or where winget puts it: apps already open don't see a new install's PATH."""
    if found := shutil.which(name):
        return found
    packages = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    return next((str(p) for p in sorted(packages.glob(f"*{name}*/{name}.exe"))), None) if packages.is_dir() else None


def _command() -> list[str]:
    program = _find("yt-dlp")
    if not program:
        raise NexusError(f"yt-dlp isn't installed on this computer. {INSTALL}")
    deno = _find("deno")
    return [program, *(["--js-runtimes", f"deno:{deno}"] if deno else [])]


def _explain(site: Site, output: str) -> str:
    errors = [line.split("ERROR:", 1)[1].strip() for line in output.splitlines() if "ERROR:" in line]
    reason = re.sub(r"^\[[\w:]+\] [\w-]+: ", "", errors[-1])[:300] if errors else "no reason was given"
    if "not a bot" in reason:
        return (
            f"{site.label} asked for proof that you're not a bot, so the download was stopped. Wait a while and try "
            "again, or use the original file."
        )
    if re.search(r"log ?in|logged|registered|cookies|private|accessible in your browser|empty media", reason, re.I):
        return f"{site.label} only shows this video to people who are logged in or allowed to see it. Use the file itself."
    if "No suitable extractor" in reason or "No video" in reason:
        return f"This {site.label} post doesn't contain a video that can be downloaded."
    advice = "If this keeps happening, update it: winget upgrade --source winget --id yt-dlp.yt-dlp"
    if not _find("deno"):
        advice = "It also needs Deno: winget install --source winget --id DenoLand.Deno"
    return f"yt-dlp couldn't download it: {reason} {advice}"


async def download(url: str, folder: Path, *, video: bool) -> Path:
    """Save the video, or only its audio track, in `folder`."""
    site, address = check(url), video_address(url)
    if address is None:
        raise NexusError("Share links can't be opened here. Open the video in a browser and copy the address from there.")
    wanted = (VIDEO if _find("ffmpeg") else VIDEO_WITHOUT_FFMPEG) if video else AUDIO
    process = await asyncio.create_subprocess_exec(
        *_command(),
        "--ignore-config", "--no-playlist", "--playlist-items", "1", "--no-progress", "--max-filesize", "2G",
        "--use-extractors", site.extractors,
        *wanted, "--paths", str(folder), "--output", "%(title).80B.%(ext)s",
        "--", address,
        # This server speaks MCP on stdin/stdout, so the program must not touch either.
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), TIMEOUT_MINUTES * 60)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
        process.kill()
        await process.wait()
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise NexusError(f"The download took longer than {TIMEOUT_MINUTES} minutes and was stopped.") from exc
    files = [f for f in folder.iterdir() if f.suffix != ".part" and f.stat().st_size > 0]
    if process.returncode != 0 or len(files) != 1:
        raise NexusError(_explain(site, output.decode("utf-8", errors="replace")))
    return files[0]


def save_copy(file: Path) -> Path:
    """Copy `file` to the user's Downloads folder, never over an existing one."""
    downloads = Path.home() / "Downloads"
    folder = downloads if downloads.is_dir() else Path.home()
    target, number = folder / file.name, 1
    while target.exists():
        number += 1
        target = folder / f"{file.stem} ({number}){file.suffix}"
    shutil.copy2(file, target)
    return target
