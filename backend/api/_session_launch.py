# backend/api/_session_launch.py
"""
Shared media-submission logic for POST /sessions (dashboard) and POST /v1/analyze
(programmatic API). Keeping this in one place guarantees both paths never diverge
on allowed suffixes, size cap, audio/video detection, or pipeline arguments.
"""
import asyncio
import functools
import json
import logging
import os
import uuid as _uuid_module
from pathlib import Path
from typing import Awaitable, Callable

from fastapi import HTTPException, UploadFile

from core.database import DEV_ORG_ID, create_session, update_session_status
from services import media_fetch, video_sites
from shared.models.analysis_scope import AnalysisScope

logger = logging.getLogger("nexus.backend.session_launch")

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "data/recordings"))
# _cleanup_old_recordings() (pipeline/analysis_pipeline.py) only scans UPLOAD_DIR's
# direct children — it never recurses into subdirectories — so anything stored
# under here is naturally exempt from the RECORDING_RETENTION_DAYS sweep.
PERMANENT_AUDIO_DIR = UPLOAD_DIR / "permanent"
ALLOWED_SUFFIXES = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".mp4"}
VIDEO_SUFFIXES = {".mp4", ".webm"}
MAX_FILE_SIZE = 300 * 1024 * 1024
PROBE_SECONDS = 60      # a link is checked while the person waits; Cloudflare gives up after about 2 minutes


def resolve_scope(analysis_config: dict, suffix: str) -> AnalysisScope:
    """The channels this upload will have analysed; 400 for video-only on an audio file."""
    has_video = suffix in VIDEO_SUFFIXES
    if not has_video and AnalysisScope.wants_only_video(analysis_config):
        raise HTTPException(
            400,
            f"Video analysis needs a video file ({', '.join(sorted(VIDEO_SUFFIXES))}); got {suffix}",
        )
    return AnalysisScope.from_config(analysis_config, has_video=has_video)


async def create_session_and_dispatch(
    *,
    file: UploadFile,
    title: str,
    meeting_type: str,
    config_dict: dict,
    current_user: dict,
    pipeline,
    pool,
    background_tasks,
    callback_url: str | None = None,
    retain_media: bool = False,
    include_media_in_webhook: bool = False,
    from_api: bool = False,
) -> dict:
    """
    Validate + persist the upload, create the DB session, and dispatch the
    analysis pipeline as a background task. Returns the response dict.

    retain_media=False: media_url is stored NULL (the pipeline still receives the
    real file_path argument), the overlay burn is skipped, and the raw file is
    deleted when the pipeline finishes — see analysis_pipeline / video_service.

    include_media_in_webhook=True: even when retain_media=False, the pipeline
    buffers the raw file on disk for WEBHOOK_MEDIA_BUFFER_HOURS after completion
    (instead of deleting it immediately) and includes a media_url in the
    completion webhook payload — see analysis_pipeline._fire_webhook.

    from_api=True (set only by POST /v1/analyze — never by the dashboard's
    POST /sessions or POST /uploads/complete): combined with retain_media=True
    on an audio-only file, stores it under PERMANENT_AUDIO_DIR instead of
    UPLOAD_DIR, so it's kept indefinitely instead of being swept after
    RECORDING_RETENTION_DAYS. Video files are unaffected — same 3-day sweep as
    always, regardless of caller.
    """
    filename = file.filename or "upload.wav"
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            400,
            f"Unsupported file type: {suffix}. Allowed: {', '.join(sorted(ALLOWED_SUFFIXES))}",
        )

    # Before the upload is written, so a request that can't be served leaves no file.
    scope = resolve_scope(config_dict.get("analysis") or {}, suffix)

    is_permanent_audio = from_api and retain_media and suffix not in VIDEO_SUFFIXES
    target_dir = PERMANENT_AUDIO_DIR if is_permanent_audio else UPLOAD_DIR

    session_id = str(_uuid_module.uuid4())
    file_name = f"{session_id}{suffix}"
    file_path = target_dir / file_name

    target_dir.mkdir(parents=True, exist_ok=True)

    file_size = 0
    with open(file_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            file_size += len(chunk)
            if file_size > MAX_FILE_SIZE:
                f.close()
                file_path.unlink(missing_ok=True)
                raise HTTPException(413, "File too large. Maximum size is 300 MB.")
            f.write(chunk)

    return await _launch(
        file_path=file_path, suffix=suffix, scope=scope, title=title or Path(filename).stem,
        meeting_type=meeting_type, config_dict=config_dict, current_user=current_user, pipeline=pipeline,
        pool=pool, background_tasks=background_tasks, callback_url=callback_url, retain_media=retain_media,
        include_media_in_webhook=include_media_in_webhook, from_api=from_api,
    )


async def create_session_from_url(
    *, url: str, title: str, meeting_type: str, config_dict: dict, current_user: dict,
    pipeline, pool, background_tasks, retain_media: bool = False, rights_confirmed: bool = False,
    save_video: bool = False,
) -> dict:
    """
    Like create_session_and_dispatch for a recording behind a link. The link is
    checked here, so a bad one is refused at once; the download itself runs as
    the first step of the background job. Links to video sites (YouTube, Facebook,
    Instagram, X) need rights_confirmed when a copy is kept (save_video or
    retain_media); save_video fetches and keeps the whole video even when only
    its sound is analysed.
    """
    analysis_config = config_dict.get("analysis") or {}
    file_stem = UPLOAD_DIR / str(_uuid_module.uuid4())
    try:
        if site := video_sites.site_for(url):
            if (save_video or retain_media) and not rights_confirmed:
                raise media_fetch.MediaFetchError(
                    f"To keep a copy, confirm that this {site.label} video is yours or that you have permission to.")
            video = await video_sites.probe(site, url)
            # Only what the request needs: the picture is ten times the size of the sound.
            wants_video = save_video or AnalysisScope.from_config(analysis_config, has_video=True).video
            suffix, name = (".mp4" if wants_video else ".m4a"), video.title
            file_path = file_stem.with_suffix(suffix)
            fetch = functools.partial(video_sites.download, video, file_path, video=wants_video)
            logger.info("%s: fetched for user %s, kept=%s, permission confirmed=%s",
                        video.url, current_user["id"], save_video or retain_media, rights_confirmed)
        else:
            media = await asyncio.wait_for(media_fetch.probe(url, ALLOWED_SUFFIXES), PROBE_SECONDS)
            suffix, name = media.suffix, Path(media.filename).stem
            file_path = file_stem.with_suffix(suffix)
            fetch = functools.partial(media_fetch.download, media.url, file_path)
    except media_fetch.MediaFetchError as exc:
        raise HTTPException(400, str(exc))
    except asyncio.TimeoutError:
        raise HTTPException(400, "The link took too long to answer. Try again later, or upload the file.")
    scope = resolve_scope(analysis_config, suffix)
    return await _launch(
        file_path=file_path, suffix=suffix, scope=scope, title=title or name,
        meeting_type=meeting_type, config_dict=config_dict, current_user=current_user, pipeline=pipeline,
        pool=pool, background_tasks=background_tasks,
        retain_media=retain_media or save_video, fetch=fetch,
    )


async def _launch(
    *, file_path: Path, suffix: str, scope: AnalysisScope, title: str, meeting_type: str, config_dict: dict,
    current_user: dict, pipeline, pool, background_tasks, callback_url: str | None = None,
    retain_media: bool = False, include_media_in_webhook: bool = False, from_api: bool = False,
    fetch: Callable[[], Awaitable[None]] | None = None,
) -> dict:
    """Create the session row and start the pipeline on file_path (filled by `fetch` first, if given)."""
    # Thread webhook + retention through upload_config so the pipeline can read
    # them at fire time. api_key_id lets webhook_deliveries link back to the key.
    if callback_url:
        wh = config_dict.setdefault("webhook", {})
        wh["callback_url"] = callback_url
        if current_user.get("_api_key_id"):
            wh["api_key_id"] = current_user["_api_key_id"]
    config_dict["retain_media"] = retain_media

    transcription_config = config_dict.get("transcription", {})
    analysis_config = config_dict.get("analysis", {})

    # API-only: a transcript-only request defaults to
    # the Parakeet backend instead of the normal AssemblyAI-first auto cascade
    # (see services/voiceAgent/transcriber.py) — faster/cheaper when full
    # behavioural analysis isn't needed. Never applied from the dashboard, and
    # never overrides an explicit model_preference the caller already set. If
    # Parakeet isn't configured (PARAKEET_URL unset), the transcriber's own
    # fallback logs a warning and uses the normal auto cascade instead.
    if (
        from_api
        and scope.transcript_only
        and not transcription_config.get("model_preference")
    ):
        transcription_config = {**transcription_config, "model_preference": "parakeet"}
        config_dict["transcription"] = transcription_config

    if not meeting_type or meeting_type == "sales_call":
        meeting_type = config_dict.get("meeting_type", meeting_type)
    num_speakers = config_dict.get("num_speakers") or None

    config_dict["analysis_scope"] = scope.to_dict()

    resolved_path = str(file_path.resolve())
    try:
        session = await create_session(
            title=title,
            session_type="lightweight" if scope.transcript_only else "recording",
            meeting_type=meeting_type,
            # Ephemeral requests store no media_url so GET /video degrades to 404.
            media_url=resolved_path if retain_media else None,
            user_id=current_user["id"],
            upload_config=config_dict,
        )
        session_id = str(session["id"])
        await update_session_status(session_id, "processing")
    except Exception as exc:
        # Without a session row the pipeline's writes all fail (FK) and the
        # caller would poll a session id that doesn't exist — fail the request.
        logger.error("DB create failed: %s", exc)
        file_path.unlink(missing_ok=True)
        raise HTTPException(500, "Could not create the analysis session")

    _video_path = resolved_path if suffix in VIDEO_SUFFIXES else None
    background_tasks.add_task(
        pipeline.run,
        session_id=session_id,
        file_path=resolved_path,
        video_path=_video_path,
        meeting_type=meeting_type,
        num_speakers=num_speakers,
        pool=pool,
        org_id=current_user.get("org_id", DEV_ORG_ID),
        user_id=current_user["id"],
        run_behavioural=analysis_config.get("run_behavioural", True),
        title=title,
        transcription_config=transcription_config,
        analysis_config=analysis_config,
        user_email=current_user.get("email", ""),
        retain_media=retain_media,
        callback_url=callback_url,
        include_media_in_webhook=include_media_in_webhook,
        **({"fetch": fetch} if fetch else {}),
    )

    return {
        "session_id": session_id,
        "status": "processing",
        "title": title,
        "meeting_type": meeting_type,
        "retain_media": retain_media,
        "analysis": scope.to_dict(),
    }
