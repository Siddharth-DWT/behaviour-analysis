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
import tempfile
import time
from pathlib import Path
from typing import Annotated, Any, Awaitable, Callable, Literal, Optional

from mcp.server.fastmcp import Context
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from nexus_mcp import summary
from nexus_mcp.api import NexusError
from nexus_mcp.app import HOSTED, VIDEO_SITES, build_server, client, public_address
from nexus_mcp.media import find_recording, is_video, upload_source
from nexus_mcp.video_links import labels
from nexus_mcp.video_sites import check, download, save_copy

INSTRUCTIONS = """\
NEXUS transcribes recordings and analyses how people spoke. Video files are fine, but only their sound is used: faces and
body language aren't analysed here.{save_video}

If the user attached a recording to the chat, or has a file you can't open by path, use get_upload_link. Don't put
their recording on Google Drive or make it public to get it here. {video_sites}

Before calling analyze_recording or get_upload_link, know whether the user wants the transcript, the audio analysis or
both. If they said "everything", turn both on. If it isn't clear, ask. Either takes a few minutes.

analyze_recording returns a session_id at once; get_upload_link returns an upload_id that works the same way. Use get_status to see when it is ready, then read the results.

Reporting results: these are probabilistic observations with a confidence (under 0.35 is weak), measured
against each person's own normal. Use the "meaning" text where there is one. Never present them as proof of
lying, hidden feelings or intent."""

MeetingType = Literal["internal", "client_meeting", "sales_call", "interview", "podcast", "interrogation_video"]
SessionId = Annotated[str, Field(description="The session_id from analyze_recording or list_recordings")]
Transcript = Annotated[bool, Field(description="Does the user want the transcript?")]
AudioAnalysis = Annotated[bool, Field(description="Does the user want voice, language and conversation analysis?")]
Title = Annotated[str, Field(description="Name for the recording; defaults to the file name")]
Meeting = Annotated[MeetingType, Field(
    description="Sets speaker roles and what is extracted, not how behaviour is measured")]
Speakers = Annotated[Optional[int], Field(ge=1, le=10, description="Number of speakers, if known")]
Language = Annotated[Optional[str], Field(
    description='Spoken language as a code such as "en" or "hi"; leave out to detect it')]
KeyTerms = Annotated[Optional[list[str]], Field(
    max_length=100, description="Names and terms to expect, spelled correctly: people, companies, products. Helps "
                                "transcription get them right; pass any the user mentions")]
KeepRecording = Annotated[bool, Field(
    description="Keep the file on the NEXUS server for a few days so it can be played in the dashboard. "
                "Off: deleted after the analysis")]

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
POLL_SECONDS = 8
# Cloudflare, in front of the hosted server, drops a request after about 100 seconds.
MAX_WAIT_SECONDS = 60
# Results are saved before these last housekeeping steps, so they count as ready.
READY_STEPS = {"entity_extraction", "knowledge_graph", "completed"}
FINISHED = {"completed", "partial"}

mcp = build_server(INSTRUCTIONS.replace(
    "{save_video}",
    " If the user also wants the video itself from a link, ask whether it is theirs or they have permission to "
    "download it, then turn on save_video." if VIDEO_SITES else "",
).replace(
    "{video_sites}",
    f"For a public {labels(VIDEO_SITES)} link use analyze_video_link." if VIDEO_SITES else "Links to video sites such as YouTube can't be used.",
))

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

def _check_choice(transcript: bool, audio: bool) -> None:
    if not (transcript or audio):
        raise NexusError("Choose at least one of transcript and audio_analysis.")


def _config(
    audio: bool, num_speakers: Optional[int], language: Optional[str], keep_recording: bool,
    key_terms: Optional[list[str]],
) -> dict[str, Any]:
    """The backend's config object for what the user chose. Video analysis is never run from here."""
    config: dict[str, Any] = {
        "analysis": {"run_behavioural": audio, "run_audio": audio, "run_video": False},
        "retain_media": keep_recording,
    }
    if num_speakers:
        config["num_speakers"] = num_speakers
    terms = [t.strip() for t in key_terms or [] if t.strip()]
    config["transcription"] = {
        # Where AssemblyAI returns no words although someone speaks, NEXUS asks Deepgram. Only recordings from here.
        "recover_missing_speech": True,
        **({"language": language} if language else {}), **({"key_terms": terms} if terms else {}),
    }
    return config


@tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False))
async def analyze_recording(
    ctx: Context,
    recording: Annotated[str, Field(description=RECORDING_HELP)],
    transcript: Transcript,
    audio_analysis: AudioAnalysis,
    title: Title = "",
    meeting_type: Meeting = "internal",
    num_speakers: Speakers = None,
    language: Language = None,
    key_terms: KeyTerms = None,
    keep_recording: KeepRecording = False,
) -> dict:
    """
    Start processing a recording from a link (or, on the user's own computer, a file path). Returns a session_id
    without waiting for the result. For a file attached to the chat, use get_upload_link instead.
    """
    _check_choice(transcript, audio_analysis)
    by_link = recording.strip().lower().startswith(("https://", "http://"))
    if HOSTED and not by_link:
        raise NexusError(
            "This NEXUS connection can't read files from a computer or a chat. Call get_upload_link to get the "
            "user a private, one-time upload page."
        )
    path = None if by_link else find_recording(recording)

    notes = []
    config = _config(audio_analysis, num_speakers, language, keep_recording, key_terms)

    async def progress(done: int, total: int) -> None:
        await ctx.report_progress(done, total, f"Uploading {path.name}")

    if path is None:
        sent_video = False
        started = await client().submit_link(
            recording.strip(), title=title, meeting_type=meeting_type, config=config,
        )
    else:
        async with upload_source(path) as source:
            sent_video = is_video(source)
            started = await client().submit(
                source, title=title or path.stem, meeting_type=meeting_type, config=config, on_progress=progress,
            )
    if "analysis" not in started and sent_video and audio_analysis:
        notes.append("This NEXUS server is an older version that also analyses the picture, which takes longer. Update it.")

    result: dict[str, Any] = {
        "session_id": started["session_id"],
        "status": "processing",
        "running": {"transcript": True, "audio_analysis": audio_analysis},
        "next": "Call get_status with this session_id until it is ready.",
    }
    if not transcript:
        notes.append("A transcript is still made because the analysis needs it; don't show it unless asked.")
    if notes:
        result["notes"] = notes
    return result


VideoLink = Annotated[str, Field(description=f"Link to one public video on {labels(VIDEO_SITES) or 'a video site'}")]
PermissionGiven = Annotated[bool, Field(
    description="Only needed to keep a copy of the video or its sound, not for a transcript or analysis. True only if "
                "the user has said, in this chat, that the video is theirs or that its owner allowed this; being "
                "public is not permission")]


def _need_permission_to_keep(keeping: bool, given: bool) -> None:
    if keeping and not given:
        raise NexusError(
            "Keeping a copy needs permission. Ask the user whether the video is theirs or its owner allowed it, then "
            "try again. The transcript and audio analysis don't need this."
        )


def _need_site(url: str) -> None:
    if check(url).key not in VIDEO_SITES:
        raise NexusError(f"Only {labels(VIDEO_SITES)} links are switched on here. For another video, use the file itself.")


async def analyze_video_link(
    ctx: Context,
    url: VideoLink,
    audio_analysis: AudioAnalysis,
    save_video: Annotated[bool, Field(
        description="Does the user want the full video saved in their Downloads folder?")] = False,
    user_confirmed_permission: PermissionGiven = False,
    title: Annotated[str, Field(description="Name for the recording; defaults to the video's title")] = "",
    meeting_type: Meeting = "internal",
    num_speakers: Speakers = None,
    language: Language = None,
    key_terms: KeyTerms = None,
) -> dict:
    """
    Fetch a public YouTube, Facebook, Instagram or X video through this computer and start processing it in NEXUS.
    Always makes a transcript. Downloads only the audio unless save_video is on.
    """
    _need_permission_to_keep(save_video, user_confirmed_permission)
    _need_site(url)
    saved = None
    with tempfile.TemporaryDirectory(prefix="nexus-mcp-video-") as folder:
        await ctx.report_progress(0, 2, "Downloading the video" if save_video else "Downloading the audio")
        path = await download(url, Path(folder), video=save_video)
        if save_video:
            saved = await asyncio.to_thread(save_copy, path)
        await ctx.report_progress(1, 2, "Sending it to NEXUS")
        async with upload_source(path) as source:
            started = await client().submit(
                source, title=title or path.stem, meeting_type=meeting_type,
                config=_config(audio_analysis, num_speakers, language, False, key_terms),
            )
    return {
        "session_id": started["session_id"], "title": title or path.stem, "status": "processing",
        "downloaded": "full video" if save_video else "audio only",
        **({"saved_video": str(saved)} if saved else {}),
        "running": {"transcript": True, "audio_analysis": audio_analysis},
        "next": "Call get_status with this session_id until it is ready.",
    }


async def analyze_video_link_hosted(
    url: VideoLink,
    audio_analysis: AudioAnalysis,
    save_video: Annotated[bool, Field(
        description="Does the user want the video file too? Fetches the full video, for get_download_link")] = False,
    user_confirmed_permission: PermissionGiven = False,
    title: Annotated[str, Field(description="Name for the recording; defaults to the video's title")] = "",
    meeting_type: Meeting = "internal",
    num_speakers: Speakers = None,
    language: Language = None,
    key_terms: KeyTerms = None,
    keep_recording: KeepRecording = False,
) -> dict:
    """
    Have NEXUS fetch a public YouTube, Facebook, Instagram or X video and process it. Always makes a transcript.
    Fetches only the audio unless save_video is on. Returns a session_id without waiting.
    """
    _need_permission_to_keep(save_video or keep_recording, user_confirmed_permission)
    _need_site(url)
    started = await client().submit_link(
        url.strip(), title=title, meeting_type=meeting_type, save_video=save_video,
        rights_confirmed=user_confirmed_permission,
        config=_config(audio_analysis, num_speakers, language, keep_recording, key_terms),
    )
    return {
        "session_id": started["session_id"], "title": started.get("title"), "status": "processing",
        "running": {"transcript": True, "audio_analysis": audio_analysis},
        "next": "Call get_status with this session_id until it is ready."
                + (" Then get_download_link gives the user the video." if save_video else ""),
    }


_video_link_tool = tool(
    name="analyze_video_link",
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True),
)
if VIDEO_SITES:
    # Through the NEXUS server when hosted, otherwise through the user's own computer.
    _video_link_tool(analyze_video_link_hosted if HOSTED else analyze_video_link)


@tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False))
async def get_upload_link(
    transcript: Transcript,
    audio_analysis: AudioAnalysis,
    title: Title = "",
    meeting_type: Meeting = "internal",
    num_speakers: Speakers = None,
    language: Language = None,
    key_terms: KeyTerms = None,
    keep_recording: KeepRecording = False,
) -> dict:
    """
    Get a private, one-time link for sending a recording to NEXUS: use it when the user attached a file to the chat
    or has it on their device. Nothing is shared publicly. Processing starts by itself once the file arrives.
    """
    _check_choice(transcript, audio_analysis)
    link = await client().create_upload_link(
        title=title, meeting_type=meeting_type,
        config=_config(audio_analysis, num_speakers, language, keep_recording, key_terms),
    )
    page = public_address() + link["path"]
    return {
        "upload_page": page,
        "upload_id": link["id"],
        "valid_minutes": link["valid_minutes"],
        "if_you_have_the_file": (
            "If the file was attached to this chat, is under 100 MB and you can run commands, try once: "
            f'curl -sS --fail-with-body -T "<file>" "{page}/". If that fails or the network blocks it, use the page.'
        ),
        "otherwise": "Give the user upload_page as a link to open. They choose the file there and tell you when it's "
                     "done. It works once, and whoever has it can use it, so show it only to them.",
        "next": "Call get_status with upload_id.",
    }


# ── follow ───────────────────────────────────────────────────────────────────

def _is_ready(progress: dict) -> bool:
    return progress.get("status") in FINISHED or progress.get("pipeline_step") in READY_STEPS


@tool(annotations=READ_ONLY)
async def get_status(
    session_id: Annotated[str, Field(description="A session_id, or the upload_id from get_upload_link")],
    wait_seconds: Annotated[int, Field(
        ge=0, le=MAX_WAIT_SECONDS, description="Wait up to this long for it to finish before answering")] = 0,
) -> dict:
    """Check whether a recording has finished processing and what can be read."""
    deadline = time.monotonic() + wait_seconds
    if session_id.startswith("up_"):
        upload = await client().upload_link(session_id)
        while not upload["session_id"] and (remaining := deadline - time.monotonic()) > 0:
            await asyncio.sleep(min(POLL_SECONDS, remaining))
            upload = await client().upload_link(session_id)
        if not upload["session_id"]:
            return {"upload_id": session_id, "ready": False, "status": "waiting for the file to be uploaded"}
        session_id = upload["session_id"]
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
        result["analysed"] = {k: v for k, v in session["analysis"].items() if k != "video_analysis"}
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


@tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False))
async def get_download_link(session_id: SessionId) -> dict:
    """
    Get a private link to download the video or recording itself. Works when NEXUS kept the file: save_video or
    keep_recording was on, or it was uploaded in the dashboard in the last few days.
    """
    link = await client().create_download_link(session_id)
    return {
        "download_link": public_address() + link["path"],
        "file_type": link["file_type"], "size_mb": round(link["size_bytes"] / 1_000_000, 1),
        "valid_hours": link["valid_hours"],
        "tell_the_user": "Give them download_link as a link to open; the download starts by itself. Whoever has the "
                         f"link can download the file. NEXUS deletes the file after about {link['file_kept_days']} days.",
    }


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
    recovered = session.get("recovered_speech") or {}
    page = summary.transcript_page(segments, names, start_segment, recovered)
    if not segments:
        page["note"] = "No speech was found in this recording."
    elif recovered:
        page["tell_the_user"] = summary.recovered_note(recovered)
    return _result(session, **page)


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
async def get_moments(
    session_id: SessionId,
    signal: Annotated[str, Field(
        description='Only this signal, as named in the summaries, e.g. "filler_detection"')] = "",
    speaker: Annotated[str, Field(description="Only this person: name or label such as Speaker_0")] = "",
    start_minute: Annotated[float, Field(ge=0)] = 0,
    end_minute: Annotated[Optional[float], Field(ge=0)] = None,
    limit: Annotated[int, Field(ge=1, le=100)] = 50,
    skip: Annotated[int, Field(ge=0, description='Where to continue a long list: the number given in "more"')] = 0,
) -> dict:
    """List individual voice, language and conversation signals with timestamps, to look closely at one signal, person or stretch of time."""
    session = await _ready_session(session_id, "audio_analysis")
    by_agent, names = await asyncio.gather(_audio_signals(session_id), client().speaker_names(session_id))
    signals = [s for group in by_agent.values() for s in group]
    return _result(session, **summary.moments(
        signals, names, signal_type=signal, speaker=speaker,
        start_minute=start_minute, end_minute=end_minute, limit=limit, skip=skip,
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
