"""
The NEXUS tools.

Claude starts a recording with analyze_recording, which returns as soon as the
file is uploaded, then reads results with the get_* tools. An analysis takes
minutes, longer than a tool call may last.
"""
from __future__ import annotations

import asyncio
import functools
import logging
import os
import sys
import time
from typing import Annotated, Any, Awaitable, Callable, Literal, Optional

from mcp.server.fastmcp import Context
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from nexus_mcp import summary
from nexus_mcp.api import NexusError
from nexus_mcp.app import HOSTED, build_server, client
from nexus_mcp.media import find_recording, is_video, upload_source

INSTRUCTIONS = """\
NEXUS transcribes recordings and analyses how people spoke (audio) and looked (video).

Before calling analyze_recording, know which of the three the user wants: transcript, audio analysis,
video analysis. If they said "everything", turn all three on. If it isn't clear, ask. Video analysis takes
about as long as the recording itself; a transcript or audio analysis takes a few minutes.

analyze_recording returns a session_id at once. Use get_status to see when it is ready, then read the results.

Reporting results: these are probabilistic observations with a confidence (under 0.35 is weak), measured
against each person's own normal. Use the "meaning" text where there is one. Never present them as proof of
lying, hidden feelings or intent."""

MeetingType = Literal["internal", "client_meeting", "sales_call", "interview", "podcast", "interrogation_video"]
SessionId = Annotated[str, Field(description="The session_id from analyze_recording or list_recordings")]

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
POLL_SECONDS = 8
# Cloudflare, in front of the hosted server, drops a request after about 100 seconds.
MAX_WAIT_SECONDS = 60
# Results are saved before these last housekeeping steps, so they count as ready.
READY_STEPS = {"entity_extraction", "knowledge_graph", "completed"}
FINISHED = {"completed", "partial"}

mcp = build_server(INSTRUCTIONS)

# A hosted server can't see the user's files, and must never open a path on its own disk for them.
RECORDING_HELP = (
    "https link to the recording that anyone with the link can open: a direct download, Google Drive or Dropbox"
)
if not HOSTED:
    RECORDING_HELP = f"Full path to an audio or video file on the user's computer, or an {RECORDING_HELP}"


def tool(**options: Any) -> Callable:
    """mcp.tool(), with NEXUS failures shown to Claude as plain messages."""
    def register(fn: Callable[..., Awaitable[dict]]) -> Callable[..., Awaitable[dict]]:
        @functools.wraps(fn)
        async def safe(*args, **kwargs):
            try:
                return await fn(*args, **kwargs)
            except NexusError as exc:
                raise ToolError(str(exc)) from exc
        return mcp.tool(**options)(safe)
    return register


async def _ready_session(session_id: str, channel: str = "") -> dict:
    """The session, once finished; explains itself when results can't be read."""
    session = await client().session(session_id)
    status = session.get("status")
    if status == "failed":
        raise NexusError("This analysis failed. Call get_status for the reason.")
    if status not in FINISHED:
        raise NexusError("This recording is still being processed. Call get_status to follow it.")
    # None on older sessions and older servers: unknown, so don't block the read.
    if channel and (session.get("analysis") or {}).get(channel) is False:
        raise NexusError(
            f"{channel.replace('_', ' ').capitalize()} was not run for this recording. "
            "Run analyze_recording again with it turned on."
        )
    return session


def _result(session: dict, **content: Any) -> dict:
    result = {"session_id": session["session_id"], "title": session.get("title"), **content}
    if session.get("status") == "partial":
        result["warning"] = "Part of the analysis failed, so some results may be missing."
    return result


# ── start ────────────────────────────────────────────────────────────────────

@tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False))
async def analyze_recording(
    ctx: Context,
    recording: Annotated[str, Field(description=RECORDING_HELP)],
    transcript: Annotated[bool, Field(description="Does the user want the transcript?")],
    audio_analysis: Annotated[bool, Field(
        description="Does the user want voice, language and conversation analysis?")],
    video_analysis: Annotated[bool, Field(
        description="Does the user want face, body-language and gaze analysis? Video files only; slow")],
    title: Annotated[str, Field(description="Name for the recording; defaults to the file name")] = "",
    meeting_type: Annotated[MeetingType, Field(
        description="Sets speaker roles and what is extracted, not how behaviour is measured")] = "internal",
    num_speakers: Annotated[Optional[int], Field(ge=1, le=10, description="Number of speakers, if known")] = None,
    language: Annotated[Optional[str], Field(
        description='Spoken language as a code such as "en" or "hi"; leave out to detect it')] = None,
    keep_recording: Annotated[bool, Field(
        description="Keep the file on the NEXUS server for a few days so it can be played in the dashboard. "
                    "Off: deleted after the analysis")] = False,
) -> dict:
    """Upload a recording to NEXUS and start processing it. Returns a session_id without waiting for the result."""
    if not (transcript or audio_analysis or video_analysis):
        raise NexusError("Choose at least one of transcript, audio_analysis and video_analysis.")
    by_link = recording.strip().lower().startswith(("https://", "http://"))
    if HOSTED and not by_link:
        raise NexusError(
            "This NEXUS connection can't read files from a computer. Give a Google Drive, Dropbox or direct "
            "download link that anyone with the link can open, or upload the file in the NEXUS dashboard and ask "
            "for it here by name."
        )
    path = None if by_link else find_recording(recording)

    notes = []
    if path and video_analysis and not is_video(path):
        if not (transcript or audio_analysis):
            raise NexusError(f"{path.name} is an audio file, so there is no video to analyse.")
        video_analysis = False
        notes.append("Video analysis was skipped: this is an audio file.")

    analysis: dict[str, Any] = {
        "run_behavioural": audio_analysis or video_analysis,
        "run_audio": audio_analysis,
        "run_video": video_analysis,
    }
    config: dict[str, Any] = {"analysis": analysis, "retain_media": keep_recording}
    if num_speakers:
        config["num_speakers"] = num_speakers
    if language:
        config["transcription"] = {"language": language}

    async def progress(done: int, total: int) -> None:
        await ctx.report_progress(done, total, f"Uploading {path.name}")

    if path is None:
        sent_video = False
        started = await client().submit_link(
            recording.strip(), title=title, meeting_type=meeting_type, config=config,
        )
        # The server knows the file type; here it was only a link.
        if video_analysis and not (started.get("analysis") or {}).get("video_analysis"):
            video_analysis = False
            notes.append("Video analysis was skipped: the link is to an audio file.")
    else:
        # The switches need the matching backend. Audio-only doesn't when the audio
        # track is uploaded on its own, so it works against an older server too.
        async with upload_source(path, needs_video=video_analysis) as source:
            sent_video = is_video(source)
            started = await client().submit(
                source, title=title or path.stem, meeting_type=meeting_type, config=config, on_progress=progress,
            )
    if "analysis" not in started and sent_video and audio_analysis != video_analysis:
        notes.append(
            "This NEXUS server is an older version that ignores the audio/video switches, so it is running "
            "both. Update the server to use them."
        )

    result: dict[str, Any] = {
        "session_id": started["session_id"],
        "status": "processing",
        "running": {"transcript": True, "audio_analysis": audio_analysis, "video_analysis": video_analysis},
        "next": "Call get_status with this session_id until it is ready.",
    }
    if not transcript:
        notes.append("A transcript is still made because the analysis needs it; don't show it unless asked.")
    if notes:
        result["notes"] = notes
    return result


# ── follow ───────────────────────────────────────────────────────────────────

def _is_ready(progress: dict) -> bool:
    return progress.get("status") in FINISHED or progress.get("pipeline_step") in READY_STEPS


@tool(annotations=READ_ONLY)
async def get_status(
    session_id: SessionId,
    wait_seconds: Annotated[int, Field(
        ge=0, le=MAX_WAIT_SECONDS, description="Wait up to this long for it to finish before answering")] = 0,
) -> dict:
    """Check whether a recording has finished processing and what can be read."""
    deadline = time.monotonic() + wait_seconds
    progress = await client().progress(session_id)
    while not (_is_ready(progress) or progress.get("status") == "failed"):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        await asyncio.sleep(min(POLL_SECONDS, remaining))
        progress = await client().progress(session_id)

    session = await client().session(session_id)
    status = session.get("status")
    result: dict[str, Any] = {
        "session_id": session_id, "title": session.get("title"), "status": status,
        "ready": status in FINISHED,
    }
    if status == "failed":
        result["reason"] = progress.get("error") or "No reason was recorded."
        return result
    if status not in FINISHED:
        result["current_step"] = progress.get("pipeline_step") or "starting"
        return result
    result["length"] = summary.clock(session.get("duration_ms"))
    result["speakers"] = session.get("speaker_count")
    result["report_available"] = session.get("has_report")
    if session.get("analysis"):
        result["analysed"] = session["analysis"]
    if status == "partial":
        result["warning"] = "Part of the analysis failed, so some results may be missing."
    return result


@tool(annotations=READ_ONLY)
async def list_recordings(limit: Annotated[int, Field(ge=1, le=100)] = 20) -> dict:
    """List recordings already in NEXUS, newest first."""
    return {"recordings": [
        {
            "session_id": s["id"], "title": s.get("title"), "status": s.get("status"),
            "meeting_type": s.get("meeting_type"), "created": s.get("created_at"),
            "length": summary.clock(s.get("duration_ms")),
            "transcript_only": s.get("session_type") == "lightweight",
        }
        for s in await client().sessions(limit)
    ]}


# ── read ─────────────────────────────────────────────────────────────────────

@tool(annotations=READ_ONLY)
async def get_transcript(
    session_id: SessionId,
    start_segment: Annotated[int, Field(
        ge=0, description="Where to continue a long transcript: next_start_segment from the last call")] = 0,
) -> dict:
    """Read the transcript with speakers and timestamps. Long transcripts come in parts."""
    session = await _ready_session(session_id)
    segments, names = await asyncio.gather(
        client().transcript(session_id), client().speaker_names(session_id),
    )
    return _result(session, **summary.transcript_page(segments, names, start_segment))


AUDIO_AGENTS = ("voice", "language", "conversation")


async def _audio_signals(session_id: str) -> dict[str, list[dict]]:
    results = await asyncio.gather(*(client().signals(session_id, agent) for agent in AUDIO_AGENTS))
    return dict(zip(AUDIO_AGENTS, results))


@tool(annotations=READ_ONLY)
async def get_audio_analysis(session_id: SessionId) -> dict:
    """Summarise how each person spoke: voice, wording and conversation dynamics, with the strongest moments."""
    session = await _ready_session(session_id, "audio_analysis")
    by_agent, names = await asyncio.gather(_audio_signals(session_id), client().speaker_names(session_id))
    return _result(session, **{agent: summary.summarise(s, names) for agent, s in by_agent.items()})


@tool(annotations=READ_ONLY)
async def get_video_analysis(session_id: SessionId) -> dict:
    """Summarise each person's facial expression, body language and gaze, with the strongest moments."""
    session = await _ready_session(session_id, "video_analysis")
    signals, names = await asyncio.gather(
        client().video_signals(session_id), client().speaker_names(session_id),
    )
    if not signals:
        return _result(session, note="No video signals: no face was visible, or video was not analysed.")
    return _result(session, video=summary.summarise(signals, names))


@tool(annotations=READ_ONLY)
async def get_moments(
    session_id: SessionId,
    channel: Annotated[Literal["audio", "video", "combined"], Field(
        description='"combined" is where voice, words, face and body are compared; needs audio and video')],
    signal: Annotated[str, Field(
        description='Only this signal, as named in the summaries, e.g. "filler_detection"')] = "",
    speaker: Annotated[str, Field(description="Only this person: name or label such as Speaker_0")] = "",
    start_minute: Annotated[float, Field(ge=0)] = 0,
    end_minute: Annotated[Optional[float], Field(ge=0)] = None,
    limit: Annotated[int, Field(ge=1, le=100)] = 50,
) -> dict:
    """List individual signals with timestamps, to look closely at one signal, person or stretch of time."""
    session = await _ready_session(session_id)
    if channel == "audio":
        signals = [s for group in (await _audio_signals(session_id)).values() for s in group]
    elif channel == "video":
        signals = await client().video_signals(session_id)
    else:
        signals = await client().signals(session_id, "fusion")
    names = await client().speaker_names(session_id)
    return _result(session, **summary.moments(
        signals, names, signal_type=signal, speaker=speaker,
        start_minute=start_minute, end_minute=end_minute, limit=limit,
    ))


@tool(annotations=READ_ONLY)
async def get_report(session_id: SessionId) -> dict:
    """
    Read the written report: summary, notes, action items, speaker profiles and key moments.
    A transcript-only recording has just the extracted topics, people and commitments.
    """
    session = await _ready_session(session_id)
    if not session.get("has_report"):
        raise NexusError("There is no report for this recording.")
    return _result(session, report=summary.readable_report(await client().report(session_id)))


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO" if HOSTED else "WARNING").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stderr,                 # stdout carries the MCP protocol under stdio
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    mcp.run(transport="streamable-http" if HOSTED else "stdio")


if __name__ == "__main__":
    main()
