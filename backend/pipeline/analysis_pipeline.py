# backend/pipeline/analysis_pipeline.py
"""
NEXUS Backend — AnalysisPipeline orchestrator.

Orchestrates the 5 in-process agent services for one analysis session.
Stateless with respect to sessions — holds only model references loaded
at startup.

Execution graph (mirrors _run_pipeline in services/api_gateway/main.py):
    Voice                             (sequential — transcript needed by all)
    Language + Video                  (asyncio.gather — parallel)
    Conversation                      (sequential — needs language signals)
    Fusion                            (sequential — needs all prior signals)
    Neo4j + knowledge store sync      (sequential, non-fatal)

DSA: asyncio.gather(Language, Video) reduces total time from
     T_lang + T_video → max(T_lang, T_video), saving 2–8 min per session.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid as _uuid_module
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Awaitable, Callable, Optional

from core.database import (
    clear_media_buffers,
    list_expired_media_buffers,
    set_session_media_buffer,
)
from services.fusion_agent.confidence import EMOTION_MIN_CONFIDENCE
from shared.models.analysis_scope import AnalysisScope
from shared.models.requests import (
    ConversationAnalysisRequest,
    FusionAnalyseRequest,
    FusionSignalInput,
    LanguageAnalysisRequest,
    VoiceAnalysisRequest,
)
from shared.redis_layer import SessionStateRecord

if TYPE_CHECKING:
    from agents.base import BaseAgentService
    from agents.conversation_service import ConversationAgentService
    from agents.fusion_service import FusionAgentService
    from agents.language_service import LanguageAgentService
    from agents.video_service import VideoAgentService
    from agents.voice_service import VoiceAgentService

logger = logging.getLogger("nexus.backend.pipeline")

_UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "data/recordings"))
_RECORDING_RETENTION_DAYS = int(os.getenv("RECORDING_RETENTION_DAYS", "3"))
_SESSION_FACE_LOCK_MIN_SCORE = float(os.getenv("SESSION_FACE_LOCK_MIN_SCORE", "0.10"))
_WEBHOOK_MEDIA_BUFFER_HOURS = float(os.getenv("WEBHOOK_MEDIA_BUFFER_HOURS", "24"))


class AnalysisPipeline:
    """
    Orchestrates 5 agent services for one analysis session.

    Stateless with respect to sessions — holds only model references loaded
    at startup. Thread-safe: async methods only; no shared mutable state.
    """

    def __init__(
        self,
        voice: "VoiceAgentService",
        language: "LanguageAgentService",
        conversation: "ConversationAgentService",
        video: "VideoAgentService",
        fusion: "FusionAgentService",
        redis_repo,
    ) -> None:
        self._voice = voice
        self._language = language
        self._conversation = conversation
        self._video = video
        self._fusion = fusion
        self._redis_repo = redis_repo

    @property
    def services(self) -> list["BaseAgentService"]:
        return [self._voice, self._language, self._conversation, self._video, self._fusion]

    # ── Public API ────────────────────────────────────────────────────────────

    async def run(
        self,
        session_id: str,
        file_path: str,
        video_path: Optional[str],
        meeting_type: str,
        num_speakers: Optional[int],
        pool,
        org_id: str,
        user_id: str,
        run_behavioural: bool = True,
        title: str = "",
        transcription_config: Optional[dict] = None,
        analysis_config: Optional[dict] = None,
        user_email: str = "",
        retain_media: bool = False,
        callback_url: Optional[str] = None,
        include_media_in_webhook: bool = False,
        fetch: Optional[Callable[[], Awaitable[None]]] = None,
    ) -> None:
        """
        Background task: full analysis pipeline. `fetch`, when given, first puts
        the recording at file_path (submissions by link).

        All exceptions are caught here — never propagated to the caller. An
        unexpected failure anywhere in the stages marks the session failed
        (Redis + DB), fires the analysis.failed webhook and deletes ephemeral
        media, so no session is left stuck in "processing".
        """
        try:
            if fetch is not None:
                await self._set_step(session_id, "downloading")
                await fetch()
            await self._run_inner(
                session_id=session_id, file_path=file_path, video_path=video_path,
                meeting_type=meeting_type, num_speakers=num_speakers, pool=pool,
                org_id=org_id, user_id=user_id, run_behavioural=run_behavioural,
                title=title, transcription_config=transcription_config,
                analysis_config=analysis_config, user_email=user_email,
                retain_media=retain_media, callback_url=callback_url,
                include_media_in_webhook=include_media_in_webhook,
            )
        except Exception as exc:
            logger.exception("[%s] Pipeline failed: %s", session_id, exc)
            await self._fail_session(
                session_id=session_id, step="failed", error=str(exc), pool=pool,
                callback_url=callback_url, title=title, meeting_type=meeting_type,
                file_path=file_path, retain_media=retain_media,
            )

    async def _fail_session(
        self,
        *,
        session_id: str,
        step: str,
        error: str,
        pool,
        callback_url: Optional[str],
        title: str,
        meeting_type: str,
        file_path: str,
        retain_media: bool,
    ) -> None:
        """Mark a session failed everywhere, notify, and drop ephemeral media. Never raises."""
        await self._set_state(
            session_id, SessionStateRecord(status="failed", current_step=step, error=error),
        )
        await self._try_update_status(session_id, "failed", pool=pool)
        await self._fire_webhook(
            session_id=session_id,
            event="analysis.failed",
            status="failed",
            callback_url=callback_url,
            pool=pool,
            title=title,
            meeting_type=meeting_type,
            duration_seconds=0.0,
            signal_counts={},
            error=error,
        )
        if not retain_media:
            try:
                Path(file_path).unlink(missing_ok=True)
            except Exception:
                pass

    async def _run_inner(
        self,
        *,
        session_id: str,
        file_path: str,
        video_path: Optional[str],
        meeting_type: str,
        num_speakers: Optional[int],
        pool,
        org_id: str,
        user_id: str,
        run_behavioural: bool,
        title: str,
        transcription_config: Optional[dict],
        analysis_config: Optional[dict],
        user_email: str,
        retain_media: bool,
        callback_url: Optional[str],
        include_media_in_webhook: bool,
    ) -> None:
        """The pipeline stages. Unexpected exceptions propagate to run()."""
        transcription_config = transcription_config or {}
        analysis_config = analysis_config or {}
        scope = AnalysisScope.from_config(
            {**analysis_config, "run_behavioural": run_behavioural}, has_video=video_path is not None,
        )
        logger.info(
            "[%s] Pipeline starting meeting_type=%s sensitivity=%s audio=%s video=%s",
            session_id, meeting_type, analysis_config.get("sensitivity", 0.5),
            scope.audio, scope.video,
        )

        t_pipeline = time.monotonic()
        _t_voice = _t_lang_video = _t_conv = _t_fusion = 0.0

        run_sentiment = analysis_config.get("run_sentiment", False)
        run_entity_extraction = analysis_config.get("run_entity_extraction", True)

        # ── Step 1: Voice Agent ───────────────────────────────────────────────
        await self._set_step(session_id, "transcribing")
        voice_result: dict = {}
        _t0 = time.monotonic()
        try:
            resp = await self._voice.analyse(
                VoiceAnalysisRequest(
                    file_path=file_path,
                    session_id=session_id,
                    meeting_type=meeting_type,
                    num_speakers=num_speakers,
                    transcription_config=transcription_config or None,
                    # For the Voice Agent run_behavioural = acoustic features + voice
                    # rules; without audio analysis it only transcribes + diarises.
                    # Null switches mean "default", so they are dropped rather than
                    # failing validation.
                    analysis_config={
                        **{k: v for k, v in analysis_config.items() if v is not None},
                        "run_behavioural": scope.audio,
                    },
                )
            )
            voice_result = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
            _t_voice = time.monotonic() - _t0
            logger.info(
                "[%s] Voice: %.0fs audio, %d speakers, stage=%.0fs",
                session_id,
                voice_result.get("duration_seconds", 0),
                len(voice_result.get("speakers", [])),
                _t_voice,
            )
        except Exception as exc:
            logger.error("[%s] Voice Agent failed: %s", session_id, exc)
            await self._fail_session(
                session_id=session_id, step="transcribing", error=str(exc), pool=pool,
                callback_url=callback_url, title=title, meeting_type=meeting_type,
                file_path=file_path, retain_media=retain_media,
            )
            return

        duration_seconds = voice_result.get("duration_seconds", 0)
        voice_signals: list[dict] = voice_result.get("signals", [])
        voice_speakers: list[dict] = voice_result.get("speakers", [])
        voice_summary: dict = voice_result.get("summary", {})
        speaker_count = len(voice_speakers)
        speaker_embeddings: dict = voice_result.get("speaker_embeddings") or {}

        # Persist speakers first — FK requirement for signals
        speaker_map: dict = {}
        try:
            from core.database import upsert_speakers
            speaker_map = await upsert_speakers(session_id, voice_speakers)
        except Exception as exc:
            logger.warning("[%s] Speaker upsert failed: %s", session_id, exc)

        await self._persist_signals(session_id, voice_signals, speaker_map, "voice", pool, content_type=meeting_type)

        transcript_segments = _extract_transcript_segments(voice_result)
        if transcript_segments:
            try:
                from core.database import insert_transcript_segments
                await insert_transcript_segments(session_id, transcript_segments, speaker_map)
            except Exception as exc:
                logger.warning("[%s] Transcript persist failed: %s", session_id, exc)
        if voice_result.get("recovered_speech"):
            try:
                from core.database import set_recovered_speech
                await set_recovered_speech(session_id, voice_result["recovered_speech"])
            except Exception as exc:
                logger.warning("[%s] Recovered-speech note not saved (non-fatal): %s", session_id, exc)

        # ── Step 2: Language + Video in parallel ─────────────────────────────
        await self._set_step(session_id, "language")

        agent_status = {
            "voice": "completed",
            "language": "skipped",
            "conversation": "skipped",
            "video": "skipped",
            "fusion": "skipped",
        }

        run_video = scope.video
        diar_segments_for_video: list[dict] = []
        if run_video:
            diar_segments_for_video = [
                {
                    "speaker": seg.get("speaker", "unknown"),
                    "start_ms": int(seg.get("start_ms", 0)),
                    "end_ms": int(seg.get("end_ms", 0)),
                }
                for seg in transcript_segments
                if seg.get("start_ms") is not None
            ]

        run_conversation = (
            scope.audio
            and bool(transcript_segments)
            and len({seg.get("speaker") for seg in transcript_segments}) >= 2
        )

        async def _run_language() -> dict:
            try:
                result: dict = {}
                if scope.audio or run_sentiment:
                    if not transcript_segments:
                        logger.warning("[%s] No segments — skipping Language", session_id)
                    else:
                        resp = await self._language.analyse(
                            LanguageAnalysisRequest(
                                segments=transcript_segments,
                                session_id=session_id,
                                meeting_type=meeting_type,
                                run_intent_classification=True,
                            )
                        )
                        agent_status["language"] = "completed"
                        result = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)

                elif run_entity_extraction and transcript_segments:
                    assemblyai_raw = voice_result.get("assemblyai_entities")
                    if assemblyai_raw is not None:
                        entities = _format_assemblyai_entities(assemblyai_raw)
                        result = {"summary": {"entities": entities}}
                    else:
                        try:
                            ee = getattr(self._language, "_entity_extractor", None)
                            if ee:
                                entities = await ee.extract(transcript_segments, meeting_type)
                                result = {"summary": {"entities": entities}}
                        except Exception as exc:
                            logger.warning("[%s] Entity extraction failed (non-fatal): %s", session_id, exc)

                # Language done — advance the step to video so "language" is visible
                # for its full duration before video takes over the display.
                if run_video:
                    await self._set_step(session_id, "video")
                return result
            except Exception as exc:
                agent_status["language"] = "failed"
                logger.warning("[%s] Language Agent failed (continuing): %s", session_id, exc)
                if run_video:
                    await self._set_step(session_id, "video")
                return {}

        async def _run_video() -> tuple[list[dict], dict, dict, dict, dict]:
            """Returns (signals, face_embeddings, face_to_speaker, lip_sync_scores, vid_cal_conf)."""
            if not run_video or video_path is None:
                return [], {}, {}, {}, {}
            try:
                result = await self._video.analyse(
                    session_id=session_id,
                    video_path=video_path,
                    diar_segments=diar_segments_for_video,
                    meeting_type=meeting_type,
                    num_speakers=speaker_count or (num_speakers or 2),
                    produce_overlay=retain_media,
                )
                sigs = result.get("signals", [])
                face_embs = result.get("face_embeddings", {})
                f2s = {int(k): v for k, v in result.get("face_to_speaker", {}).items()}
                lip_scores = result.get("lip_sync_scores", {})
                # {speaker_id: calibration_confidence} for Face_N speaker upsert
                vid_cal_conf: dict[str, float] = {
                    s["speaker_id"]: float(s.get("calibration_confidence") or 0.0)
                    for s in result.get("speaker_summaries", [])
                    if s.get("speaker_id")
                }
                agent_status["video"] = "completed"
                logger.info(
                    "[%s] Video: %d signals, %d face embeddings",
                    session_id, len(sigs), len(face_embs),
                )
                return sigs, face_embs, f2s, lip_scores, vid_cal_conf
            except Exception as exc:
                agent_status["video"] = "failed"
                logger.warning("[%s] Video Agent failed (continuing): %s", session_id, exc)
                return [], {}, {}, {}, {}

        _t0 = time.monotonic()
        lang_outcome, (vid_signals, face_embeddings_from_video, face_to_speaker, lip_sync_scores, video_cal_conf) = (
            await asyncio.gather(_run_language(), _run_video())
        )
        _t_lang_video = time.monotonic() - _t0

        language_signals: list[dict] = []
        language_summary: dict = {}
        if lang_outcome:
            language_signals = lang_outcome.get("signals", [])
            language_summary = lang_outcome.get("summary", {})
            logger.info("[%s] Language: %d signals", session_id, len(language_signals))
            await self._persist_signals(session_id, language_signals, speaker_map, "language", pool, content_type=meeting_type)

        # ── Step 3: Conversation (sequential — needs language signals) ────────
        await self._set_step(session_id, "conversation")
        conversation_signals: list[dict] = []
        conversation_summary: dict = {}
        _t0 = time.monotonic()

        if run_conversation:
            try:
                speakers_list = list({seg.get("speaker", "unknown") for seg in transcript_segments})
                conv_resp = await self._conversation.analyse(
                    ConversationAnalysisRequest(
                        segments=transcript_segments,
                        speakers=speakers_list,
                        content_type=meeting_type,
                        session_id=session_id,
                        language_signals=language_signals or None,
                    )
                )
                conv_result = conv_resp.model_dump() if hasattr(conv_resp, "model_dump") else dict(conv_resp)
                conversation_signals = conv_result.get("signals", [])
                conversation_summary = conv_result.get("summary", {})
                logger.info("[%s] Conversation: %d signals", session_id, len(conversation_signals))
                agent_status["conversation"] = "completed"
            except Exception as exc:
                agent_status["conversation"] = "failed"
                logger.warning("[%s] Conversation Agent failed (continuing): %s", session_id, exc)
            await self._persist_signals(session_id, conversation_signals, speaker_map, "conversation", pool, content_type=meeting_type)
        elif not scope.audio:
            logger.info("[%s] Audio analysis off — skipping Conversation", session_id)
        else:
            logger.info("[%s] < 2 speakers — skipping Conversation", session_id)
        _t_conv = time.monotonic() - _t0

        # ── Step 4: Video signal filtering + registry matching ────────────────
        # Advance to fusion now — conversation agent is done.
        # Registry matching + video signal persist below are fusion preparation,
        # not conversation work, so they display under "Fusion & signal scoring".
        await self._set_step(session_id, "fusion")
        video_signals: list[dict] = []
        video_speaker_map = dict(speaker_map)
        weak_faces: set[str] = set()

        if vid_signals:
            video_signals = vid_signals

            # One-pass: count signals per Face_* and collect IDs for set arithmetic
            MIN_FACE_SIGNALS = 10
            face_signal_counts: dict[str, int] = {}
            face_ids_in_signals: set[str] = set()
            for sig in video_signals:
                spk = sig.get("speaker_id", "")
                if spk.startswith("Face_"):
                    face_ids_in_signals.add(spk)
                    # presence_detected is a marker, not a behavioral signal —
                    # exclude from the weak-face count so a face with only a
                    # presence marker still passes the MIN_FACE_SIGNALS filter.
                    if sig.get("signal_type") != "presence_detected":
                        face_signal_counts[spk] = face_signal_counts.get(spk, 0) + 1

            # Drop Face_* with < MIN_FACE_SIGNALS before anything else
            weak_faces = {fid for fid, cnt in face_signal_counts.items() if cnt < MIN_FACE_SIGNALS}
            if weak_faces:
                before = len(video_signals)
                video_signals = [s for s in video_signals if s.get("speaker_id", "") not in weak_faces]
                logger.info(
                    "[%s] Filtered %d weak Face_* (< %d signals) — removed %d signals",
                    session_id, len(weak_faces), MIN_FACE_SIGNALS, before - len(video_signals),
                )

            unmatched_face_ids = face_ids_in_signals - weak_faces - set(video_speaker_map.keys())
            if unmatched_face_ids:
                try:
                    from core.database import upsert_speakers
                    new_face_speakers = await upsert_speakers(
                        session_id,
                        [
                            {
                                "speaker_id": fid,
                                "calibration_confidence": video_cal_conf.get(fid, 0.0),
                            }
                            for fid in unmatched_face_ids
                        ],
                    )
                    video_speaker_map.update(new_face_speakers)
                except Exception as exc:
                    logger.warning("[%s] Face speaker upsert failed: %s", session_id, exc)

        # ── Registry matching (after gather — both voice + face embeddings ready) ─
        locked_face_to_speaker, locked_speaker_to_face = _build_session_face_locks(
            face_to_speaker=face_to_speaker,
            lip_sync_scores=lip_sync_scores,
            face_embeddings_from_video=face_embeddings_from_video,
            session_id=session_id,
        )

        # Remap face embeddings by locked speaker label for fused registry matching
        speaker_keyed_face_embs: dict = {}
        for face_label, speaker_label in locked_face_to_speaker.items():
            face_data = face_embeddings_from_video.get(face_label)
            if not face_data:
                continue
            score = float(lip_sync_scores.get(speaker_label, 0.0) or 0.0)
            speaker_keyed_face_embs[speaker_label] = {
                **face_data,
                "source_face_label": face_label,
                "session_face_lock": True,
                "lip_sync_score": score,
            }

        speaker_identity_map: dict = {}
        if speaker_embeddings or face_embeddings_from_video:
            try:
                from core.speaker_registry import clear_session_appearances
                await clear_session_appearances(pool, session_id)
            except Exception as exc:
                logger.warning("[%s] Clearing stale appearances failed (non-fatal): %s", session_id, exc)
        if speaker_embeddings:
            try:
                from core.speaker_registry import match_or_create_speakers
                speaker_identity_map = await match_or_create_speakers(
                    pool=pool,
                    session_id=session_id,
                    speaker_embeddings=speaker_embeddings,
                    voice_speakers=voice_speakers,
                    speaker_map=speaker_map,
                    org_id=org_id,
                    face_embeddings=speaker_keyed_face_embs,
                )
                logger.info("[%s] Speaker identity: %s", session_id, speaker_identity_map)
            except Exception as exc:
                logger.warning("[%s] Speaker registry match failed (non-fatal): %s", session_id, exc)
        elif face_embeddings_from_video:
            try:
                from core.speaker_registry import match_or_create_by_face_only
                # Weak faces were dropped above — registering them would create
                # registry identities with no signals. video_speaker_map holds the
                # Face_N speaker rows, so their appearances get a speaker FK.
                speaker_identity_map = await match_or_create_by_face_only(
                    pool=pool,
                    session_id=session_id,
                    face_embeddings={
                        k: v for k, v in face_embeddings_from_video.items() if k not in weak_faces
                    },
                    speaker_map=video_speaker_map,
                    org_id=org_id,
                )
                logger.info("[%s] Face-only identity: %s", session_id, speaker_identity_map)
            except Exception as exc:
                logger.warning("[%s] Face-only registry match failed (non-fatal): %s", session_id, exc)

        # Register non-speaking faces (Face_N not linked to any Speaker_N)
        if speaker_embeddings and face_embeddings_from_video:
            linked_face_labels = set(locked_face_to_speaker.keys())
            non_speaking = {
                label: data
                for label, data in face_embeddings_from_video.items()
                if label.startswith("Face_")
                and label not in speaker_identity_map
                and label not in linked_face_labels
                and label not in weak_faces
            }
            if non_speaking:
                try:
                    from core.speaker_registry import match_or_create_by_face_only
                    face_only_matches = await match_or_create_by_face_only(
                        pool=pool,
                        session_id=session_id,
                        face_embeddings=non_speaking,
                        speaker_map=video_speaker_map,
                        org_id=org_id,
                    )
                    speaker_identity_map.update(face_only_matches)
                    logger.info(
                        "[%s] Non-speaking identities: %d registered",
                        session_id, len(face_only_matches),
                    )
                except Exception as exc:
                    logger.warning("[%s] Non-speaking face registry failed (non-fatal): %s", session_id, exc)

        # Alias Face_N → Speaker_N registry entries via lip-sync lock
        if locked_face_to_speaker:
            for face_label, speaker_label in locked_face_to_speaker.items():
                if speaker_label not in speaker_identity_map:
                    logger.warning(
                        "[%s] Cannot alias locked face %s → %s: no registry identity",
                        session_id, face_label, speaker_label,
                    )
                    continue
                if face_label not in speaker_identity_map:
                    score = float(lip_sync_scores.get(speaker_label, 0.0) or 0.0)
                    speaker_identity_map[face_label] = {
                        **speaker_identity_map[speaker_label],
                        "match_method": "session_lip_sync_lock",
                        "match_confidence": min(0.95, max(0.0, score)),
                        "source_speaker_label": speaker_label,
                    }

        # Persist speaker_appearances DB row for each linked Face_N.
        # The aliasing above writes Face_N into speaker_identity_map in memory,
        # but /video-signals JOINs on speaker_appearances to resolve registry_id.
        # Without this row Face_N signals have registry_id = NULL and the
        # dashboard canonical merge cannot group Face_N with its Speaker_N.
        if locked_face_to_speaker:
            try:
                from core.speaker_registry import _upsert_appearance
                for face_label, speaker_label in locked_face_to_speaker.items():
                    if face_label not in speaker_identity_map:
                        continue
                    reg_id = speaker_identity_map[face_label].get("registry_id")
                    if not reg_id:
                        continue
                    score = float(lip_sync_scores.get(speaker_label, 0.0) or 0.0)
                    await _upsert_appearance(
                        pool, reg_id, session_id,
                        video_speaker_map.get(face_label),
                        face_label,
                        "session_lip_sync_lock",
                        min(0.95, score),
                    )
                    logger.info(
                        "[%s] speaker_appearances persisted: %s → %s (registry_id=%s)",
                        session_id, face_label, speaker_label, reg_id,
                    )
            except Exception as exc:
                logger.warning(
                    "[%s] Linked face appearance persist failed (non-fatal): %s",
                    session_id, exc,
                )

        # Persist video signals — after registry so unregistered faces are excluded
        if vid_signals:
            registered_face_labels: set[str] = {
                label for label in speaker_identity_map if label.startswith("Face_")
            }
            all_face_labels_in_signals: set[str] = {
                s.get("speaker_id", "")
                for s in video_signals
                if s.get("speaker_id", "").startswith("Face_")
            }
            unregistered_faces = all_face_labels_in_signals - registered_face_labels
            if unregistered_faces:
                before = len(video_signals)
                video_signals = [s for s in video_signals if s.get("speaker_id", "") not in unregistered_faces]
                logger.info(
                    "[%s] Excluded %d unregistered Face_* — dropped %d signals",
                    session_id, len(unregistered_faces), before - len(video_signals),
                )
            await self._persist_signals(session_id, video_signals, video_speaker_map, "video", pool, content_type=meeting_type)

        # Write display names to Redis for overlay burn (replaces HTTP POST to video agent)
        if speaker_identity_map:
            display_name_map = {
                label: info["display_name"]
                for label, info in speaker_identity_map.items()
                if info.get("display_name") and info["display_name"] != label
            }
            if display_name_map:
                asyncio.create_task(
                    self._write_display_names(session_id, display_name_map)
                )

        # ── Step 5: Fusion ────────────────────────────────────────────────────
        _t0 = time.monotonic()
        fusion_signals: list[dict] = []
        alerts: list[dict] = []
        report: Optional[dict] = None
        fusion_result: Optional[dict] = None

        if not scope.transcript_only:
            enriched_voice_summary = dict(voice_summary)
            if conversation_summary:
                enriched_voice_summary["conversation"] = conversation_summary

            # Convert signals to FusionSignalInput format (mirrors _to_fusion_input in gateway)
            def _to_fusion_input(sig: dict, agent: str) -> dict:
                return {
                    "agent": sig.get("agent", agent),
                    "speaker_id": sig.get("speaker_id", "unknown"),
                    "signal_type": sig.get("signal_type", ""),
                    "value": sig.get("value"),
                    "value_text": sig.get("value_text", ""),
                    "confidence": sig.get("confidence", 0.5),
                    "window_start_ms": sig.get("window_start_ms", 0),
                    "window_end_ms": sig.get("window_end_ms", 0),
                    "metadata": sig.get("metadata"),
                }

            all_voice_side = [_to_fusion_input(s, "voice") for s in voice_signals]
            video_summary_for_fusion: Optional[dict] = None
            if video_signals:
                # One person per session: a locked face's video signals join its
                # Speaker_N bucket so cross-modal rules see voice + face together.
                # Persisted video rows above stay Face_N (dashboard overlay keys).
                fusion_video = _rekey_video_for_fusion(video_signals, locked_face_to_speaker)
                all_voice_side += [_to_fusion_input(s, "video") for s in fusion_video]
                presence = [
                    {**s, "speaker_id": locked_face_to_speaker.get(s.get("speaker_id", ""), s.get("speaker_id"))}
                    for s in video_signals if s.get("signal_type") == "presence_detected"
                ]
                video_summary_for_fusion = _build_video_summary(fusion_video, presence)

            # Build confirmed speaker name map from registry for the narrative LLM
            speaker_names: dict[str, str] = {
                label: info["display_name"]
                for label, info in speaker_identity_map.items()
                if info.get("display_name") and info["display_name"] != label
            }

            try:
                fusion_resp = await self._fusion.analyse(
                    FusionAnalyseRequest(
                        voice_signals=[FusionSignalInput(**s) for s in all_voice_side],
                        language_signals=[
                            FusionSignalInput(**_to_fusion_input(s, "language"))
                            for s in language_signals
                        ],
                        conversation_signals=[
                            FusionSignalInput(**_to_fusion_input(s, "conversation"))
                            for s in conversation_signals
                        ],
                        session_id=session_id,
                        meeting_type=meeting_type,
                        generate_report=True,
                        voice_summary=enriched_voice_summary,
                        language_summary=language_summary,
                        video_summary=video_summary_for_fusion,
                        transcript_segments=transcript_segments or [],
                        speaker_names=speaker_names or None,
                    )
                )
                fusion_result = fusion_resp.model_dump() if hasattr(fusion_resp, "model_dump") else dict(fusion_resp)
                fusion_signals = fusion_result.get("fusion_signals", [])
                alerts = fusion_result.get("alerts", [])
                report = fusion_result.get("report")
                agent_status["fusion"] = "completed"
                logger.info(
                    "[%s] Fusion: %d signals, %d alerts", session_id, len(fusion_signals), len(alerts)
                )
            except Exception as exc:
                agent_status["fusion"] = "failed"
                logger.warning("[%s] Fusion Agent failed (continuing): %s", session_id, exc)
        else:
            logger.info("[%s] Transcript only — skipping Fusion", session_id)
        _t_fusion = time.monotonic() - _t0

        await self._persist_signals(session_id, fusion_signals, video_speaker_map, "fusion", pool, content_type=meeting_type)

        # Back-fill speaker_appearances stats now all signals are persisted
        if speaker_embeddings:
            try:
                from core.speaker_registry import update_appearance_stats
                await update_appearance_stats(pool, session_id)
            except Exception as exc:
                logger.warning("[%s] Appearance stats update failed (non-fatal): %s", session_id, exc)

        if alerts:
            try:
                from core.database import insert_alerts
                _alert_profile = _profile_for(meeting_type)
                stored_alerts = [
                    {**a, "alert_type": _alert_profile.rename_signal(a.get("alert_type", ""))}
                    for a in alerts
                ] if _alert_profile is not None else alerts
                count = await insert_alerts(session_id, stored_alerts, video_speaker_map)
                logger.info("[%s] Persisted %d alerts", session_id, count)
            except Exception as exc:
                logger.warning("[%s] Alert persist failed: %s", session_id, exc)

        # ── Step 6: Persist report ────────────────────────────────────────────
        await self._set_step(session_id, "report")
        entities = language_summary.get("entities", {})
        fusion_summary = fusion_result.get("summary", {}) if fusion_result else {}
        signal_graph = fusion_summary.get("signal_graph", {})
        key_paths = fusion_summary.get("key_paths", [])
        graph_analytics = fusion_summary.get("graph_analytics", {})

        report_content: dict = report or {}
        if entities or signal_graph:
            report_content["entities"] = entities
            report_content["signal_graph"] = signal_graph
            report_content["key_paths"] = key_paths
            report_content["graph_analytics"] = graph_analytics

        report_generated = False
        if report_content:
            try:
                from core.database import save_report
                await save_report(
                    session_id=session_id,
                    content=report_content,
                    narrative=report_content.get("executive_summary", ""),
                )
                report_generated = True
            except Exception as exc:
                logger.warning("[%s] Report persist failed: %s", session_id, exc)

        # ── Finalise session ──────────────────────────────────────────────────
        any_failed = any(v == "failed" for v in agent_status.values())
        final_status = "partial" if any_failed else "completed"

        await self._try_update_status(
            session_id, final_status, pool=pool,
            duration_ms=int(duration_seconds * 1000),
            speaker_count=speaker_count,
            participant_count=speaker_count,
        )
        logger.info(
            "[%s] Stage timings (s): voice=%.0f lang+video=%.0f convo=%.0f fusion=%.0f total=%.0f",
            session_id, _t_voice, _t_lang_video, _t_conv, _t_fusion,
            time.monotonic() - t_pipeline,
        )
        logger.info("[%s] Pipeline complete status=%s agents=%s", session_id, final_status, agent_status)

        try:
            await asyncio.shield(self._post_process(
                session_id=session_id,
                run_behavioural=not scope.transcript_only,
                run_knowledge_graph=analysis_config.get("run_knowledge_graph", True),
                transcript_segments=transcript_segments,
                # Same display names as the persisted rows (knowledge chunks / graph).
                all_signals=_display_signals(
                    meeting_type,
                    voice_signals + language_signals + conversation_signals
                    + video_signals + fusion_signals,
                ),
                entities=entities,
                report_content=report_content,
                graph_analytics=graph_analytics,
                conversation_summary=conversation_summary,
                pool=pool,
            ))
        except BaseException as exc:
            logger.warning("[%s] Post-process interrupted (%s) — embeddings may be incomplete", session_id, type(exc).__name__)

        # Completion email — not for transcript-only runs (analysis takes 5-30+ min)
        if not scope.transcript_only and user_email:
            try:
                from core.email_service import is_email_configured, send_processing_complete_email
                if is_email_configured():
                    user_name = "there"
                    try:
                        row = await pool.fetchrow(
                            "SELECT full_name FROM users WHERE email = $1", user_email
                        )
                        if row and row["full_name"]:
                            user_name = row["full_name"]
                    except Exception:
                        pass
                    await send_processing_complete_email(
                        to_email=user_email,
                        to_name=user_name,
                        session_id=session_id,
                        session_title=title or session_id,
                        meeting_type=meeting_type,
                        status=final_status,
                        signal_counts={
                            "voice": len(voice_signals),
                            "language": len(language_signals),
                            "conversation": len(conversation_signals),
                            "video": len(video_signals),
                            "fusion": len(fusion_signals),
                        },
                        duration_seconds=duration_seconds,
                    )
            except Exception as exc:
                logger.warning("[%s] Completion email failed (non-fatal): %s", session_id, exc)

        # Housekeeping for OTHER sessions — must never block this session's
        # completion state, webhook or ephemeral-media delete below.
        try:
            _cleanup_old_recordings()
            await _cleanup_expired_media_buffers()
        except Exception as exc:
            logger.warning("[%s] Media housekeeping failed (non-fatal): %s", session_id, exc)
        await self._set_state(
            session_id,
            SessionStateRecord(status=final_status, current_step="completed"),
        )

        # include_media_in_webhook: reference the file in the completion payload.
        # For retain_media=True it's already kept long-term (RECORDING_RETENTION_DAYS
        # sweep governs it). For retain_media=False, buffer it on disk for
        # WEBHOOK_MEDIA_BUFFER_HOURS instead of deleting immediately below.
        media_available = False
        media_expires_at: Optional[datetime] = None
        if include_media_in_webhook:
            if retain_media:
                media_available = True
            else:
                try:
                    media_expires_at = datetime.now(timezone.utc) + timedelta(
                        hours=_WEBHOOK_MEDIA_BUFFER_HOURS
                    )
                    await set_session_media_buffer(
                        session_id,
                        media_url=str(Path(file_path).resolve()),
                        expires_at=media_expires_at,
                    )
                    media_available = True
                except Exception as exc:
                    # Not recorded → the buffer sweep would never delete it; fall
                    # back to deleting now and send no media_url.
                    media_expires_at = None
                    logger.warning("[%s] Media buffer record failed (non-fatal): %s", session_id, exc)

        # Completion webhook — signed POST to the caller's callback_url (non-fatal).
        await self._fire_webhook(
            session_id=session_id,
            event="analysis.completed",
            status=final_status,
            callback_url=callback_url,
            pool=pool,
            title=title,
            meeting_type=meeting_type,
            duration_seconds=duration_seconds,
            signal_counts={
                "voice": len(voice_signals),
                "language": len(language_signals),
                "conversation": len(conversation_signals),
                "video": len(video_signals),
                "fusion": len(fusion_signals),
            },
            media_available=media_available,
            media_expires_at=media_expires_at,
        )

        # Ephemeral media: delete the raw upload now that all analysis (and the
        # skipped overlay burn) is done — unless it's being buffered for the
        # webhook (media_expires_at set above), in which case
        # _cleanup_expired_media_buffers() removes it once that window elapses.
        if not retain_media and media_expires_at is None:
            try:
                Path(file_path).unlink(missing_ok=True)
                logger.info("[%s] Raw media deleted (retain_media=false)", session_id)
            except Exception as exc:
                logger.warning("[%s] Raw media delete failed (non-fatal): %s", session_id, exc)

        logger.info(
            "[%s] Pipeline finished: status=%s voice=%d lang=%d convo=%d video=%d fusion=%d alerts=%d report=%s",
            session_id, final_status,
            len(voice_signals), len(language_signals), len(conversation_signals),
            len(video_signals), len(fusion_signals),
            len(alerts), "yes" if report_generated else "no",
        )

    async def _fire_webhook(
        self,
        *,
        session_id: str,
        event: str,
        status: str,
        callback_url: Optional[str],
        pool,
        title: str,
        meeting_type: str,
        duration_seconds: float,
        signal_counts: dict,
        error: Optional[str] = None,
        media_available: bool = False,
        media_expires_at: Optional[datetime] = None,
    ) -> None:
        """
        Fire a signed completion/failure webhook. Non-fatal.

        Delivery resolution:
          - per-request callback_url present  → deliver to it (global signing secret).
          - otherwise → deliver to each of the session owner's ACTIVE managed webhook
            endpoints, signed with that endpoint's own secret.
        """
        try:
            from services.webhook_service import deliver_webhook

            now_iso = datetime.now(timezone.utc).isoformat()
            public_base = os.getenv("PUBLIC_BASE_URL", "").rstrip("/")
            payload = {
                "event": event,
                "session_id": session_id,
                "status": status,
                "title": title,
                "meeting_type": meeting_type,
                "duration_seconds": duration_seconds,
                "signal_counts": signal_counts,
                "results_url": f"{public_base}/v1/sessions/{session_id}" if public_base else None,
                "media_url": (
                    f"{public_base}/v1/sessions/{session_id}/media"
                    if (media_available and public_base) else None
                ),
                "media_expires_at": media_expires_at.isoformat() if media_expires_at else None,
                "sent_at": now_iso,
            }
            if error is not None:
                payload["error"] = error

            # Read the owning user + api_key_id (for audit) from the session row.
            key_id = None
            owner_user_id = None
            try:
                row = await pool.fetchrow(
                    "SELECT user_id, upload_config FROM sessions WHERE id = $1",
                    _uuid_module.UUID(session_id),
                )
                if row:
                    owner_user_id = str(row["user_id"]) if row["user_id"] else None
                    if row["upload_config"]:
                        cfg = row["upload_config"]
                        if isinstance(cfg, str):
                            cfg = json.loads(cfg)
                        key_id = (cfg.get("webhook") or {}).get("api_key_id")
            except Exception:
                pass

            # 1) Per-request callback_url — the owner's derived callback secret
            #    (None → deliver_webhook records "signing secret not configured").
            if callback_url:
                from services.webhook_service import callback_secret_for_user
                await deliver_webhook(
                    session_id=session_id, event=event, payload=payload,
                    callback_url=callback_url, key_id=key_id, pool=pool,
                    secret=callback_secret_for_user(owner_user_id) if owner_user_id else None,
                )
                return

            # 2) Fallback: the owner's managed endpoints — per-endpoint secret.
            if not owner_user_id:
                return
            from core.webhook_endpoints import (
                get_active_endpoints_for_user, mark_delivered,
            )
            endpoints = await get_active_endpoints_for_user(owner_user_id)
            for ep in endpoints:
                await deliver_webhook(
                    session_id=session_id, event=event, payload=payload,
                    callback_url=ep["url"], key_id=key_id, pool=pool,
                    secret=ep["secret"],
                )
                try:
                    await mark_delivered(ep["id"])
                except Exception:
                    pass
        except Exception as exc:
            logger.warning("[%s] Webhook fire failed (non-fatal): %s", session_id, exc)

    async def run_quick_transcribe(
        self,
        file_path: str,
        session_id: str,
        config: dict,
    ) -> dict:
        """
        Lightweight path for /quick-transcribe — no DB, no full pipeline.
        Delegates directly to VoiceAgentService.transcribe_only().
        """
        tc = config.get("transcription_config") if config else None
        return await self._voice.transcribe_only(
            VoiceAnalysisRequest(
                file_path=file_path,
                session_id=session_id,
                transcription_config=tc,
            )
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    async def _set_step(self, session_id: str, step: str, error: str = "") -> None:
        await self._set_state(
            session_id,
            SessionStateRecord(status="running", current_step=step, error=error),
        )

    async def _set_state(self, session_id: str, record: "SessionStateRecord") -> None:
        """Progress/status write to Redis. A Redis error is logged, never raised —
        progress display must not abort the analysis or skip failure handling."""
        try:
            await self._redis_repo.set_session_state(session_id, record)
        except Exception as exc:
            logger.warning("[%s] Session state write failed (non-fatal): %s", session_id, exc)

    async def _persist_signals(
        self,
        session_id: str,
        signals: list[dict],
        speaker_map: dict,
        label: str,
        pool,
        content_type: Optional[str] = None,
    ) -> None:
        if not signals:
            return
        # Scope ("moment" | "session") is decided on the canonical signal type and
        # written to copies — the in-memory signals other agents read are untouched.
        from shared.utils.signal_runs import scope_of
        signals = [
            {**s, "metadata": {**(s.get("metadata") or {}), "scope": scope_of(s)}}
            for s in signals
        ]
        # Output boundary: content-type display names are applied to copies here
        # (in memory every agent works with canonical names).
        profile = _profile_for(content_type)
        if profile is not None:
            signals = [profile.rename_output(s, label) for s in signals]
        try:
            from core.database import insert_signals
            await pool.execute(
                "DELETE FROM signals WHERE session_id = $1 AND agent = $2",
                _uuid_module.UUID(session_id), label,
            )
            count = await insert_signals(session_id, signals, speaker_map)
            logger.info("[%s] Persisted %d %s signals", session_id, count, label)
        except Exception as exc:
            logger.warning("[%s] %s signal persist failed: %s", session_id, label, exc)

    async def _try_update_status(
        self,
        session_id: str,
        status: str,
        pool=None,  # unused — update_session_status uses internal get_pool()
        duration_ms: Optional[int] = None,
        speaker_count: Optional[int] = None,
        participant_count: Optional[int] = None,
    ) -> None:
        try:
            from core.database import update_session_status
            await update_session_status(
                session_id, status,
                duration_ms=duration_ms,
                speaker_count=speaker_count,
                participant_count=participant_count,
            )
        except Exception as exc:
            logger.warning("[%s] Status update failed: %s", session_id, exc)

    async def _write_display_names(self, session_id: str, display_name_map: dict) -> None:
        """Write display names to Redis for video overlay burn (replaces HTTP POST to video agent)."""
        try:
            await self._redis_repo.write_artifact(session_id, "display_names", display_name_map)
            logger.info("[%s] Display names written to Redis: %s", session_id, list(display_name_map))
        except Exception as exc:
            logger.debug("[%s] Display names write failed (non-fatal): %s", session_id, exc)

    async def _post_process(
        self,
        session_id: str,
        run_behavioural: bool,
        run_knowledge_graph: bool,
        transcript_segments: list[dict],
        all_signals: list[dict],
        entities: dict,
        report_content: dict,
        graph_analytics: dict,
        conversation_summary: dict,
        pool,
    ) -> None:
        """Knowledge store embedding + Neo4j sync — both non-fatal."""
        await self._set_step(session_id, "entity_extraction")
        if run_behavioural:
            try:
                from core.knowledge_store import store_session_knowledge
                await store_session_knowledge(pool, session_id, {
                    "transcript_segments": transcript_segments,
                    "signals": all_signals,
                    "entities": entities,
                    "report": report_content or {},
                    "graph_analytics": graph_analytics or {},
                    "conversation_summary": conversation_summary or {},
                })
            except BaseException as exc:
                logger.warning("[%s] Knowledge store failed (%s): %s", session_id, type(exc).__name__, exc)
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise

        await self._set_step(session_id, "knowledge_graph")
        if run_knowledge_graph:
            try:
                from core.neo4j_sync import sync_session as neo4j_sync_session
                await neo4j_sync_session(pool, session_id)
            except BaseException as exc:
                logger.warning("[%s] Neo4j sync failed (%s): %s", session_id, type(exc).__name__, exc)
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise

            try:
                from core.neo4j_sync import sync_speaker_registry_to_neo4j
                reg_rows = await pool.fetch(
                    "SELECT DISTINCT registry_id FROM speaker_appearances WHERE session_id = $1",
                    _uuid_module.UUID(session_id),
                )
                for row in reg_rows:
                    await sync_speaker_registry_to_neo4j(pool, str(row["registry_id"]))
            except BaseException as exc:
                logger.warning("[%s] Speaker registry Neo4j sync failed (%s): %s", session_id, type(exc).__name__, exc)
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise


# ── Module-level helpers (stateless — no self reference needed) ───────────────

def _extract_transcript_segments(voice_result: dict) -> list[dict]:
    """Extract transcript segments from Voice Agent result dict."""
    segments = voice_result.get("transcript_segments", [])
    if segments:
        return segments

    # Reconstruct from signal metadata as fallback
    signals = voice_result.get("signals", [])
    seen: set[tuple] = set()
    reconstructed: list[dict] = []
    for s in signals:
        meta = s.get("metadata", {})
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except (json.JSONDecodeError, TypeError):
                meta = {}
        text = meta.get("transcript_text", "")
        if not text:
            continue
        start_ms = s.get("window_start_ms", 0)
        speaker = s.get("speaker_id", "unknown")
        key = (start_ms, speaker)
        if key in seen:
            continue
        seen.add(key)
        reconstructed.append({
            "speaker": speaker,
            "start_ms": start_ms,
            "end_ms": s.get("window_end_ms", 0),
            "text": text,
        })
    return reconstructed


def _format_assemblyai_entities(raw: list[dict]) -> dict:
    """Convert AssemblyAI entity_detection results to NEXUS entity format."""
    _TYPE_MAP = {
        "person_name": "people",
        "organization": "organizations",
        "location": "locations",
        "product_name": "products",
    }
    result: dict[str, list] = {
        "people": [], "organizations": [], "locations": [],
        "products": [], "topics": [], "objections": [], "commitments": [],
    }
    seen: set[tuple] = set()
    for ent in raw:
        bucket = _TYPE_MAP.get(ent.get("entity_type", ""))
        if not bucket:
            continue
        text = (ent.get("text") or "").strip()
        key = (bucket, text.lower())
        if text and key not in seen:
            seen.add(key)
            result[bucket].append({"text": text, "start_ms": ent.get("start"), "end_ms": ent.get("end")})
    return result


def _build_session_face_locks(
    face_to_speaker: dict,
    lip_sync_scores: dict,
    face_embeddings_from_video: dict,
    session_id: str,
) -> tuple[dict[str, str], dict[str, str]]:
    """
    Build a 1:1 mapping of face labels → speaker labels based on lip-sync score.

    Only accepts links above SESSION_FACE_LOCK_MIN_SCORE. Greedy assignment:
    sort candidates by score descending so the strongest link wins any conflict.
    Returns (locked_face_to_speaker, locked_speaker_to_face).
    """
    locked_f2s: dict[str, str] = {}
    locked_s2f: dict[str, str] = {}
    if not face_to_speaker or not lip_sync_scores:
        return locked_f2s, locked_s2f

    candidates: list[tuple[float, str, str]] = []
    for raw_face_idx, speaker_label in face_to_speaker.items():
        if not str(speaker_label).startswith("Speaker_"):
            continue
        try:
            face_label = (
                raw_face_idx if str(raw_face_idx).startswith("Face_")
                else f"Face_{int(raw_face_idx)}"
            )
        except Exception:
            face_label = f"Face_{raw_face_idx}"

        if face_label not in face_embeddings_from_video:
            continue

        score = float(lip_sync_scores.get(speaker_label, 0.0) or 0.0)
        candidates.append((score, face_label, speaker_label))

    candidates.sort(reverse=True, key=lambda x: x[0])

    for score, face_label, speaker_label in candidates:
        if score < _SESSION_FACE_LOCK_MIN_SCORE:
            logger.warning(
                "[%s] Rejecting weak face lock %s → %s score=%.4f threshold=%.4f",
                session_id, face_label, speaker_label, score, _SESSION_FACE_LOCK_MIN_SCORE,
            )
            continue
        if face_label in locked_f2s or speaker_label in locked_s2f:
            continue
        locked_f2s[face_label] = speaker_label
        locked_s2f[speaker_label] = face_label
        logger.info(
            "[%s] Session face lock: %s → %s score=%.4f",
            session_id, face_label, speaker_label, score,
        )

    return locked_f2s, locked_s2f


def _profile_for(content_type: Optional[str]):
    """ContentTypeProfile for display renames, or None when unavailable."""
    if not content_type:
        return None
    try:
        from shared.config.content_type_profile import ContentTypeProfile
        return ContentTypeProfile(content_type)
    except Exception:
        return None


def _display_signals(content_type: Optional[str], signals: list[dict]) -> list[dict]:
    """Renamed copies of signals for output (each by its own agent's rename policy)."""
    profile = _profile_for(content_type)
    return [profile.rename_output(s) for s in signals] if profile is not None else signals


def _rekey_video_for_fusion(
    video_signals: list[dict],
    locked_face_to_speaker: dict[str, str],
) -> list[dict]:
    """
    Copy video signals for the fusion input, re-keying each locked Face_N signal to
    its Speaker_N (original label kept in metadata.face_label). Unlocked faces stay
    Face_N — they are video-only people. presence_detected is a display marker,
    not behaviour, so it is not sent to fusion. Inputs are never mutated.
    """
    out: list[dict] = []
    for s in video_signals:
        if s.get("signal_type") == "presence_detected":
            continue
        face_label = s.get("speaker_id", "")
        speaker_label = locked_face_to_speaker.get(face_label)
        if speaker_label is None:
            out.append(s)
            continue
        out.append({
            **s,
            "speaker_id": speaker_label,
            "metadata": {**(s.get("metadata") or {}), "face_label": face_label},
        })
    return out


# A "dominant facial emotion" for the report needs confident readings: 18
# windows of "angry" at 0.20 confidence (below what the dashboard shows) made the
# report call a neutral, thinking face "angry". The confidence bar
# (EMOTION_MIN_CONFIDENCE) is shared with fusion evidence.
EMOTION_MIN_WINDOWS = 3
EMOTION_MIN_SHARE = 0.30          # of the person's confident emotion readings
# Presence windows closer than this are one on-camera stretch in the report.
ON_CAMERA_GAP_MS = 10_000


def _on_camera_ranges(presence: list[dict]) -> tuple[list[tuple[int, int]], int]:
    """Merged on-camera stretches (ms) and total on-camera seconds from presence windows."""
    spans = sorted((int(s.get("window_start_ms", 0)), int(s.get("window_end_ms", 0))) for s in presence)
    merged: list[list[int]] = []
    for a, b in spans:
        if merged and a - merged[-1][1] <= ON_CAMERA_GAP_MS:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged], sum(b - a for a, b in spans) // 1000


def _build_video_summary(video_signals: list[dict], presence_signals: Optional[list[dict]] = None) -> dict:
    """
    Aggregate raw video signals into a per-speaker summary dict for Fusion LLM context.
    presence_signals (keyed like video_signals) add when each person was on camera,
    so the report never cites facial evidence for a time they were not visible.
    """
    per_speaker: dict = defaultdict(lambda: {
        "emotions": [], "facial_stress": [], "facial_engagement": [],
        "gaze_on_screen": [], "blink_anomalies": 0, "head_nods": 0,
        "head_shakes": 0, "body_movement": [], "posture_changes": 0,
        "valence_arousal": [], "hand_near_face": 0, "gaze_breaks": 0,
    })

    for s in video_signals:
        spk = s.get("speaker_id") or s.get("speaker_label") or "unknown"
        st = s.get("signal_type", "")
        val = s.get("value")
        vt = s.get("value_text", "")
        conf = s.get("confidence", 0.5)
        sp = per_speaker[spk]

        if st == "facial_emotion" and vt:
            sp["emotions"].append((vt, conf))
        elif st == "facial_stress" and val is not None:
            sp["facial_stress"].append(val)
        elif st == "facial_engagement" and val is not None:
            sp["facial_engagement"].append(val)
        elif st == "screen_contact" and val is not None:
            sp["gaze_on_screen"].append(val)
        elif st == "blink_rate_anomaly":
            sp["blink_anomalies"] += 1
        elif st == "head_nod":
            sp["head_nods"] += 1
        elif st == "head_shake":
            sp["head_shakes"] += 1
        elif st == "body_fidgeting" and val is not None:
            sp["body_movement"].append(val)
        elif st == "posture_transition":
            sp["posture_changes"] += 1
        elif st == "valence_arousal" and vt:
            sp["valence_arousal"].append((vt, val or 0))
        elif st == "self_touch":
            sp["hand_near_face"] += 1
        elif st in ("gaze_direction_shift", "sustained_distraction"):
            sp["gaze_breaks"] += 1

    def _avg(lst: list) -> Optional[float]:
        return round(sum(lst) / len(lst), 3) if lst else None

    presence_by_spk: dict[str, list[dict]] = defaultdict(list)
    for s in presence_signals or []:
        presence_by_spk[s.get("speaker_id") or "unknown"].append(s)

    summary: dict = {}
    for spk, data in per_speaker.items():
        confident = [(e, c) for e, c in data["emotions"] if (c or 0) >= EMOTION_MIN_CONFIDENCE]
        emotion_counts = Counter(e for e, _ in confident)
        dominant_emotion = None
        if emotion_counts:
            top, n = emotion_counts.most_common(1)[0]
            if n >= EMOTION_MIN_WINDOWS and n / len(confident) >= EMOTION_MIN_SHARE:
                dominant_emotion = top
        dominant_emotion_conf = (
            sum(c for e, c in confident if e == dominant_emotion) / emotion_counts[dominant_emotion]
            if dominant_emotion else 0.0
        )
        va_counts = Counter(vt for vt, _ in data["valence_arousal"])
        dominant_valence = va_counts.most_common(1)[0][0] if va_counts else None

        summary[spk] = {
            "dominant_emotion": dominant_emotion,
            "dominant_emotion_confidence": round(dominant_emotion_conf, 3) if dominant_emotion else None,
            "dominant_valence": dominant_valence,
            "avg_facial_stress": _avg(data["facial_stress"]),
            "avg_facial_engagement": _avg(data["facial_engagement"]),
            "avg_gaze_on_screen_pct": _avg(data["gaze_on_screen"]),
            "gaze_breaks": data["gaze_breaks"],
            "blink_anomalies": data["blink_anomalies"],
            "head_nods": data["head_nods"],
            "head_shakes": data["head_shakes"],
            "avg_body_movement": _avg(data["body_movement"]),
            "posture_changes": data["posture_changes"],
            "hand_near_face_events": data["hand_near_face"],
            "emotion_windows": len(data["emotions"]),
            "confident_emotion_windows": len(confident),
        }
        if spk in presence_by_spk:
            ranges, seconds = _on_camera_ranges(presence_by_spk[spk])
            summary[spk]["on_camera_ranges_ms"] = ranges
            summary[spk]["on_camera_seconds"] = seconds

    return {"per_speaker": summary}


def _cleanup_old_recordings() -> None:
    """Delete recording files older than RECORDING_RETENTION_DAYS."""
    if not _UPLOAD_DIR.exists():
        return
    cutoff = time.time() - (_RECORDING_RETENTION_DAYS * 86400)
    removed = 0
    for f in _UPLOAD_DIR.iterdir():
        if f.is_file() and f.stat().st_mtime < cutoff:
            try:
                f.unlink()
                removed += 1
            except OSError:
                pass
    if removed:
        logger.info("Cleaned up %d recording(s) older than %d days", removed, _RECORDING_RETENTION_DAYS)


async def _cleanup_expired_media_buffers() -> None:
    """
    Delete files whose include_media_in_webhook buffer window has elapsed and
    null the DB pointer. Runs opportunistically once per completed pipeline run,
    same cadence as _cleanup_old_recordings().
    """
    expired = await list_expired_media_buffers()
    if not expired:
        return
    deleted_ids = []
    for row in expired:
        try:
            if row["media_url"]:
                Path(row["media_url"]).unlink(missing_ok=True)
            deleted_ids.append(row["id"])
        except OSError:
            pass
    if deleted_ids:
        await clear_media_buffers(deleted_ids)
        logger.info("Cleaned up %d buffered media file(s) past their webhook window", len(deleted_ids))
