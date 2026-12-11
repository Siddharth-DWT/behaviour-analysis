"""Local media checks, and pulling the audio track out of a video before upload."""
from __future__ import annotations

import asyncio
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from nexus_mcp.api import MAX_UPLOAD_BYTES, MB, NexusError

AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
VIDEO_SUFFIXES = {".mp4", ".webm"}                     # what the backend accepts
EXTRACTABLE = VIDEO_SUFFIXES | {".mov", ".mkv", ".avi"}


def find_recording(file_path: str) -> Path:
    path = Path(file_path.strip().strip('"')).expanduser()
    if not path.is_file():
        raise NexusError(f"No file at {path}. Give the full path to a recording on this computer.")
    if path.suffix.lower() not in AUDIO_SUFFIXES | EXTRACTABLE:
        raise NexusError(
            f"{path.suffix or 'This file type'} isn't supported. "
            f"Use {', '.join(sorted(AUDIO_SUFFIXES | VIDEO_SUFFIXES))}."
        )
    if path.stat().st_size == 0:
        raise NexusError(f"{path.name} is empty.")
    return path


def is_video(path: Path) -> bool:
    return path.suffix.lower() in EXTRACTABLE


async def _extract_audio(source: Path, folder: Path) -> Path | None:
    """
    The audio track as its own file, or None when ffmpeg can't do it. The stream
    is copied, not re-encoded, so pitch and loudness measurements are unaffected.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    target = folder / f"{source.stem}{'.ogg' if source.suffix.lower() == '.webm' else '.m4a'}"
    process = await asyncio.create_subprocess_exec(
        ffmpeg, "-v", "error", "-y", "-i", str(source), "-vn", "-map", "0:a:0", "-c:a", "copy", str(target),
        # This server speaks MCP on stdin/stdout — ffmpeg must not touch either.
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        code = await process.wait()
    except asyncio.CancelledError:
        process.kill()
        await process.wait()
        raise
    return target if code == 0 and target.is_file() and target.stat().st_size > 0 else None


@asynccontextmanager
async def upload_source(path: Path, *, needs_video: bool) -> AsyncIterator[Path]:
    """The file to upload: the original, or just its audio track when video isn't being analysed."""
    with tempfile.TemporaryDirectory(prefix="nexus-mcp-") as folder:
        source = path
        if is_video(path) and not needs_video:
            source = await _extract_audio(path, Path(folder)) or path
        if source.suffix.lower() not in AUDIO_SUFFIXES | VIDEO_SUFFIXES:
            raise NexusError(f"NEXUS can't take {source.suffix} files. Convert {path.name} to .mp4 first.")
        size = source.stat().st_size
        if size > MAX_UPLOAD_BYTES:
            raise NexusError(f"{source.name} is {size // MB} MB; the limit is {MAX_UPLOAD_BYTES // MB} MB.")
        yield source
