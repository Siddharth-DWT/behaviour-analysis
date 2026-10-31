# services/video_agent/main.py
"""
NEXUS Video Agent — FastAPI Service
Processes uploaded video files; extracts frame-level visual features
and builds per-speaker baselines.  Rule engines (Phase 2B-D) slot in
after calibration without changing this service's API contract.

Endpoints:
POST /analyse  → Full video analysis pipeline (feature extraction + calibration)
GET  /health   → Liveness check

Pipeline:
1. Save uploaded video to temp file
2. VideoFeatureExtractor.extract_all()  → (list[WindowFeatures], lip_activity_map)
3. SpeakerFaceMapper.assign()           → (dict[str, list[WindowFeatures]], dict[str, float])
4. VideoCalibrationModule.build_all_baselines() per speaker
5. Rule engines (Phase 2B-D placeholder — returns empty signals for now)
6. Return VideoAnalysisResponse
"""
import os
import json
import time
import uuid
import asyncio
import logging
import tempfile
import threading
import subprocess
import concurrent.futures
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from shared.redis_layer import (
    AgentStatusRecord,
    EventRecord,
    RedisEventStore,
    RedisJobConsumer,
    RedisLockManager,
    SessionStateRecord,
    SignalRecord,
    SyncRedisRepository,
)

from .feature_extractor import (
    VideoFeatureExtractor, SpeakerFaceMapper, WindowFeatures,
    FaceEmbeddingExtractor, LightASDClassifier,
    MeetingTypeProbe, MeetingProfile, VIDEO_LINK_SKIPPED_LAYOUTS,
)
from .calibration import VideoCalibrationModule, FacialBaseline, BodyBaseline, GazeBaseline
from .base_rule_engine import BaseVideoRuleEngine
from .facial_rules import FacialRuleEngine
from .gaze_rules import GazeRuleEngine
from .body_rules import BodyRuleEngine
from .handcuff_detector import HandcuffDetector as _HandcuffDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("nexus.video")

_redis_repo = SyncRedisRepository()
_event_store = RedisEventStore()
_lock_manager = RedisLockManager()


def _record_to_signal(session_id: str, signal: dict) -> SignalRecord:
    return SignalRecord(
        session_id=session_id,
        agent="video",
        speaker_id=signal.get("speaker_id", "unknown"),
        registry_id=signal.get("registry_id"),
        signal_type=signal.get("signal_type", ""),
        value=signal.get("value"),
        value_text=signal.get("value_text", ""),
        confidence=signal.get("confidence", 0.5),
        window_start_ms=signal.get("window_start_ms", 0),
        window_end_ms=signal.get("window_end_ms", 0),
        metadata=signal.get("metadata") or {},
    )


def _set_video_status(session_id: str, status: str, signal_count: int = 0, error: str = "") -> None:
    _redis_repo.set_agent_status(
        session_id,
        "video",
        AgentStatusRecord(
            status=status,
            signal_count=signal_count,
            summary_key="summary:video",
            error=error or "",
        ),
    )


def _publish_video_artifacts(session_id: str, analysis: "VideoAnalysisResponse") -> None:
    _redis_repo.write_artifact(
        session_id,
        "summary:video",
        {
            "session_id": session_id,
            "duration_seconds": analysis.duration_seconds,
            "total_windows": analysis.total_windows,
            "speakers": analysis.speakers,
            "speaker_summaries": [summary.model_dump() for summary in analysis.speaker_summaries],
            "participant_count": analysis.participant_count,
            "backend": analysis.backend,
            "face_embeddings": analysis.face_embeddings,
            "lip_sync_scores": analysis.lip_sync_scores,
            "face_to_speaker": analysis.face_to_speaker,
        },
    )


def _static_variance(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    mean = sum(vals) / len(vals)
    return sum((x - mean) ** 2 for x in vals) / len(vals)


def _is_static_face(windows: list) -> bool:
    """
    Detect photo/graphic faces vs real faces using biological motion variance.

    A photo on screen has zero biological motion: no blinks, no breathing-driven
    jaw micro-movement, no head micro-movements. Real faces have measurable
    variance in at least one of these signals across multiple windows.

    Uses three MediaPipe-derived signals from WindowFeatures:
      - blink_rate_bpm variance across windows (blinks change over time)
      - blendshapes_mean["jawOpen"] variance (breathing moves jaw slightly)
      - head_pose_variance mean (within-window orientation spread, 0 for static images)

    DSA: O(W) single pass where W = windows for this track.
    Returns False (not static) when fewer than 5 detected windows to avoid
    false-positives on briefly visible faces.
    """
    active = [w for w in windows if w.face_detection_rate > 0.5]
    if len(active) < 3:
        return False

    blink_var = _static_variance([w.blink_rate_bpm for w in active])
    jaw_var   = _static_variance([w.blendshapes_mean.get("jawOpen", 0.0) for w in active])
    head_avg  = sum(w.head_pose_variance for w in active) / len(active)

    return blink_var < 0.001 and jaw_var < 0.0005 and head_avg < 0.01


def _push_signals_to_redis(session_id: str, signals: list[dict]) -> None:
    """Persist signals to the canonical Redis stream for this session."""
    if not signals:
        return
    try:
        _redis_repo.publish_signal_batch(_record_to_signal(session_id, signal) for signal in signals)
    except Exception as exc:
        logger.warning(f"[{session_id}] Redis signal publish failed (non-fatal): {exc}")


# ─── FastAPI app ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="NEXUS Video Agent",
    description="Visual behavioural feature extraction via MediaPipe",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Module-level singletons (created once, reused across requests) ───────────
_extractor:   Optional[VideoFeatureExtractor]   = None
_mapper:      Optional[SpeakerFaceMapper]       = None
_calibrator:  Optional[VideoCalibrationModule]  = None

# Lock protecting per-job state mutations on the shared _extractor singleton.
# Only the setup/teardown sections that write to _extractor's mutable fields
# are wrapped — the long-running extract_all() itself is NOT wrapped so that
# jobs remain concurrent.
_extractor_lock = threading.Lock()

# ─── Async job state ──────────────────────────────────────────────────────────
# job_id → {status, result, error, created_at}
# Status lifecycle: "queued" → "running" → "done" | "failed"
_video_jobs: dict[str, dict] = {}

# CPU-bound pipeline.run() runs in this thread pool so the event loop stays free
_thread_pool = concurrent.futures.ThreadPoolExecutor(
    max_workers=min(os.cpu_count() or 4, 8),
    thread_name_prefix="video-pipeline",
)


def _get_extractor() -> VideoFeatureExtractor:
    global _extractor
    if _extractor is None:
        model_dir = os.getenv("MEDIAPIPE_MODEL_DIR", "models/mediapipe")
        _extractor = VideoFeatureExtractor(model_dir=model_dir)
    return _extractor


def _get_mapper() -> SpeakerFaceMapper:
    global _mapper
    if _mapper is None:
        _mapper = SpeakerFaceMapper()
    return _mapper


def _get_calibrator() -> VideoCalibrationModule:
    global _calibrator
    if _calibrator is None:
        _calibrator = VideoCalibrationModule()
    return _calibrator


# ══════════════════════════════════════════════════════════════════════════════
# ModelPrewarmer
# ══════════════════════════════════════════════════════════════════════════════

class ModelPrewarmer:
    """
    Eliminates the 30-90s model-loading tax paid on the first video job.

    All work runs in background threads (run_in_executor) so the event loop
    is never blocked during or after startup.

    Loading strategy — two ordered phases:
      Phase 1: MediaPipe .task file downloads in parallel (IO-bound, ~10-100 MB
               each; skipped when files are already cached on disk).
      Phase 2: All heavy singletons in parallel (CPU-bound init):
               - FaceEmbeddingExtractor  (InsightFace ArcFace buffalo_l, ~20-30s)
               - VideoFeatureExtractor   (lightweight, but kicks the lazy check)
               - SpeakerFaceMapper       (lightweight)
               - VideoCalibrationModule  (lightweight)

    Failures in any individual warm-up step are non-fatal: logged as warnings
    so a missing optional model never prevents the agent from starting.
    """

    # Getter names on MediaPipeModelManager — called to ensure .task files exist.
    _MEDIAPIPE_GETTERS: tuple[str, ...] = (
        "get_face_landmarker_path",
        "get_pose_landmarker_path",
        "get_hand_landmarker_path",
        "get_face_detector_path",
        "get_gesture_recognizer_path",
    )

    # (display_name, loader_fn) — each loader_fn is called once in a thread.
    _SINGLETONS: tuple[tuple[str, Callable[[], Any]], ...] = (
        ("FaceEmbeddingExtractor (InsightFace ArcFace)", FaceEmbeddingExtractor.get_instance),
        ("VideoFeatureExtractor",                        _get_extractor),
        ("SpeakerFaceMapper",                            _get_mapper),
        ("VideoCalibrationModule",                       _get_calibrator),
    )

    async def warm_up(self) -> None:
        loop = asyncio.get_running_loop()
        logger.info("Model pre-warming started (background)...")

        # Phase 1 — MediaPipe model file downloads (parallel IO)
        dl_tasks = [
            loop.run_in_executor(None, self._download_mediapipe_model, getter)
            for getter in self._MEDIAPIPE_GETTERS
        ]
        await asyncio.gather(*dl_tasks, return_exceptions=True)

        # Phase 2 — singleton initialisation (parallel CPU)
        init_tasks = [
            loop.run_in_executor(None, loader)
            for _, loader in self._SINGLETONS
        ]
        results = await asyncio.gather(*init_tasks, return_exceptions=True)

        for (name, _), result in zip(self._SINGLETONS, results):
            if isinstance(result, Exception):
                logger.warning(f"Pre-warm failed [{name}]: {result}")
            else:
                logger.info(f"Pre-warmed: {name}")

        logger.info("Model pre-warming complete.")

    def _download_mediapipe_model(self, getter_name: str) -> None:
        model_dir = os.getenv("MEDIAPIPE_MODEL_DIR", "models/mediapipe")
        mgr = MediaPipeModelManager(model_dir)
        try:
            path = getattr(mgr, getter_name)()
            logger.info(f"MediaPipe model ready: {Path(path).name}")
        except Exception as exc:
            logger.warning(f"MediaPipe model download failed [{getter_name}]: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# Request / Response models
# ══════════════════════════════════════════════════════════════════════════════

class DiarSegment(BaseModel):
    """Single diarization segment from the voice agent."""
    speaker:  str
    start_ms: int
    end_ms:   int


class VideoAnalysisRequest(BaseModel):
    """
    Metadata sent alongside the video file.
    diar_segments must come from the voice agent's diarization output
    so that windows can be mapped to the correct speaker.
    """
    session_id:     str
    meeting_type:   str          = "general"
    diar_segments:  list[DiarSegment] = []
    num_speakers:   int          = 2


class SpeakerVideoSummary(BaseModel):
    """Calibration summary for one speaker returned in the response."""
    speaker_id:               str
    window_count:             int
    face_detection_rate:      float
    calibration_confidence:   float

    # Facial baseline snapshot
    head_pitch_baseline:  float
    head_yaw_baseline:    float
    blink_rate_baseline:  float

    # Body baseline snapshot
    spine_angle_baseline:   float
    body_movement_baseline: float

    # Gaze baseline snapshot
    screen_engagement_baseline: float
    gaze_y_offset:              float


class VideoAnalysisResponse(BaseModel):
    """
    Response from POST /analyse.
    signals will be populated by rule engines (Phase 2B-D).
    window_features contains raw aggregated data for debugging.
    """
    session_id:            str
    duration_seconds:      float
    total_windows:         int
    speakers:              list[str]
    speaker_summaries:     list[SpeakerVideoSummary]
    signals:               list[dict]
    processing_time:       float
    participant_count:     int = 0        # tracked face identities that were analysed
    backend:               str = "mediapipe"
    annotated_video_path:  Optional[str] = None
    face_embeddings:       dict = {}      # {Face_N: {embedding, thumbnail_b64, track_id}}
    lip_sync_scores:       dict = {}      # {Speaker_N: correlation_score} — lip-sync assignment quality
    face_to_speaker:       dict = {}      # {face_index_int: "Speaker_N"} — linkage map for gateway


class VideoJobResponse(BaseModel):
    """Returned immediately by POST /analyse; polled via GET /jobs/{job_id}."""
    job_id:  str
    status:  str                              # queued | running | done | failed
    result:  Optional[VideoAnalysisResponse] = None
    error:   Optional[str]                   = None


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline
# ══════════════════════════════════════════════════════════════════════════════

class VideoPipeline:
    """
    Orchestrates the full video analysis pipeline for one session.

    Encapsulates the stateful progression: extract → map → calibrate → rules.
    Holding this as a class (rather than a bare function) makes it easy to
    inject rule engines in Phase 2B-D without touching the endpoint handler.

    OOP principle: open-closed — new rule engines slot in via register_rules(),
    this class stays closed for modification.
    """

    def __init__(
        self,
        extractor:      VideoFeatureExtractor,
        mapper:         SpeakerFaceMapper,
        calibrator:     VideoCalibrationModule,
        extractor_lock: Optional[threading.Lock] = None,
    ) -> None:
        self._extractor      = extractor
        self._mapper         = mapper
        self._calibrator     = calibrator
        self._facial_rules   = FacialRuleEngine()
        self._gaze_rules     = GazeRuleEngine()
        self._body_rules     = BodyRuleEngine()
        # Protects shared extractor state (_diar_segments, _active_tile_face_to_speaker)
        # from concurrent mutation when multiple sessions run simultaneously.
        self._extractor_lock = extractor_lock or threading.Lock()

    def run_analysis(
        self,
        video_path:    str,
        session_id:    str,
        diar_segments: list[dict],
        meeting_type:  str = "general",
    ) -> tuple["VideoAnalysisResponse", str]:
        """
        Phase 1 — MediaPipe extraction + calibration + rule engines.

        Returns (VideoAnalysisResponse with signals, video_path).
        Extraction runs WITHOUT overlay so signals are available as fast
        as possible. Phase 2 (burn_overlay) burns labels onto the original
        video in the background without blocking signal return.
        """
        start = time.time()

        # ── Step 1: Frame extraction (no overlay — fast path) ─────────────────
        # Lock guards shared extractor state: _diar_segments (written before
        # extract_all) and _active_tile_face_to_speaker (read after). Without
        # the lock, concurrent sessions would race on these attributes.
        # ── Pre-scan: classify meeting type (~500ms, uses already-loaded model) ──
        import mediapipe as _mp
        _profile: MeetingProfile = MeetingProfile.default()
        # For explicitly known meeting types, bypass the visual probe — the probe
        # can misclassify (e.g., 2-person seated interrogation room → active_speaker
        # when the subject is closer to the camera than the interviewer).
        _FORCED_PROFILES: dict[str, MeetingProfile] = {
            "interrogation_video": MeetingProfile.room(2),
        }
        if meeting_type in _FORCED_PROFILES:
            _profile = _FORCED_PROFILES[meeting_type]
            logger.info(
                "[%s] Meeting profile forced by meeting_type=%r → %s",
                session_id, meeting_type, _profile.meeting_type,
            )
        else:
            try:
                _face_det_probe = _mp.tasks.vision.FaceDetector.create_from_options(
                    _mp.tasks.vision.FaceDetectorOptions(
                        base_options=_mp.tasks.BaseOptions(
                            model_asset_path=self._extractor._model_mgr.get_face_detector_path()
                        ),
                        running_mode=_mp.tasks.vision.RunningMode.IMAGE,
                        min_detection_confidence=0.3,
                    )
                )
                _profile = MeetingTypeProbe().probe(video_path, _face_det_probe, _mp)
                _face_det_probe.close()
            except Exception as _probe_exc:
                logger.warning(
                    "[%s] Meeting type probe failed (non-fatal): %s — using default profile",
                    session_id, _probe_exc,
                )
            logger.info("[%s] Meeting profile: %s", session_id, _profile.meeting_type)

        logger.info(f"[{session_id}] Extracting video features from {Path(video_path).name}")
        with self._extractor_lock:
            self._extractor.apply_profile(_profile)
            self._extractor._diar_segments = diar_segments
            try:
                windows, lip_activity_map, artifacts = self._extractor.extract_all(
                    video_path, overlay_output_path=None, meeting_type=meeting_type
                )
            finally:
                self._extractor._diar_segments = []
        # Everything session-specific comes from `artifacts` from here on — the
        # extractor's attributes may already belong to the next session.
        active_tile_tags = artifacts.active_tile_tags

        logger.info(f"[{session_id}] {len(windows)} windows extracted")

        if not windows:
            raise ValueError("No frames could be extracted from the video file.")

        duration_sec = (windows[-1].window_end_ms - windows[0].window_start_ms) / 1000.0

        _is_interrogation = meeting_type == "interrogation_video"

        # Meeting types where video-call tile position is a reliable identity marker.
        # Position re-indexing is ONLY safe when the probe explicitly confirms a
        # simultaneous multi-face grid layout. In active_speaker / unknown probes,
        # different people share the same full-screen tile at different times →
        # collapsing by tile position merges them into one Face_N and mixes all signals.
        # meeting_type="grid" is kept as a user-level hint but still requires the probe
        # to confirm a non-room, non-active_speaker layout before re-indexing fires.
        _PROBE_GRID_TYPES = {"grid"}
        _use_position_index = (
            _profile.meeting_type in _PROBE_GRID_TYPES
            or (meeting_type == "grid" and _profile.meeting_type not in {"room", "active_speaker", "unknown"})
        )

        # ── Position-based face re-indexing ───────────────────────────────────
        # All faces are visible simultaneously in grid/video-call layouts, making
        # lip-sync correlation unreliable (silence baseline contaminated by listener
        # reactions). Tile position is stable identity — quantise median (cx, cy)
        # per track_id to a cell and collapse fragmented tracks at the same tile.
        _old_to_new_idx: dict[int, int] = {}
        _track_window_counts: dict[int, int] = {}
        if _use_position_index:
            windows, _old_to_new_idx, _track_window_counts = VideoPipeline._reindex_by_position(
                windows,
                track_embeddings={
                    tid: emb for tid, (emb, _) in artifacts.cached_embeddings.items()
                },
            )
            logger.info(
                "[%s] Position re-indexing (meeting_type=%r, probe=%r): "
                "%d track_id(s) → %d tile cluster(s)",
                session_id, meeting_type, _profile.meeting_type,
                len(_old_to_new_idx),
                len(set(_old_to_new_idx.values())),
            )

        # ── Speaker-link mode per layout ──────────────────────────────────────
        # Interrogation and position-indexed (grid) sessions skip voice↔face
        # linking unless VIDEO_LINK_SKIPPED_LAYOUTS is on: interrogation then links
        # via ASD (a fixed camera hurts jawOpen lip-sync, not ASD); grid links via
        # platform-border active-tile tags only.
        _link_grid = _use_position_index and VIDEO_LINK_SKIPPED_LAYOUTS
        _skip_link = (
            (_is_interrogation and not VIDEO_LINK_SKIPPED_LAYOUTS)
            or (_use_position_index and not _link_grid)
        )
        if _link_grid and _old_to_new_idx:
            # Tags are keyed by pre-re-index track ids; keep one tag per tile.
            remapped: dict[int, str] = {}
            for old_tid, spk in sorted(
                active_tile_tags.items(), key=lambda kv: -_track_window_counts.get(kv[0], 0),
            ):
                new_tid = _old_to_new_idx.get(old_tid)
                if new_tid is not None and new_tid not in remapped:
                    remapped[new_tid] = spk
            active_tile_tags = remapped

        # ── Inject active-tile tags into mapper ───────────────────────────────
        # Skipped when speaker-face linking is skipped (identity comes from pose
        # label or tile position).
        if not _skip_link:
            self._mapper.set_active_tile_tags(active_tile_tags)
            if active_tile_tags:
                logger.info(
                    f"[{session_id}] Active-tile tags → mapper: "
                    f"{len(active_tile_tags)} face(s) {{{', '.join(f'Face_{k}: {v}' for k, v in active_tile_tags.items())}}}"
                )
            else:
                logger.warning(
                    f"[{session_id}] No active-tile tags from extractor — "
                    f"mapper will use lip-sync only (may produce weak linkage)"
                )

        # ── Step 1b: ASD active speaker scoring (optional) ───────────────────
        # Skipped when linking is skipped, and for grid (tag-only linking; ASD crops
        # are keyed by pre-re-index track ids). Otherwise replaces MediaPipe jawOpen
        # lip-sync correlation with LR-ASD (94.45% mAP, IJCV 2025) or Light-ASD
        # (94.1%, CVPR 2023) fallback.
        asd_scores: dict | None = None
        if not _skip_link and not _use_position_index:
            _asd = LightASDClassifier.get_instance(
                model_dir=os.path.join(os.path.dirname(__file__), "..", "..", "models")
            )
            if _asd.available:
                _tmp_audio = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                _tmp_audio.close()
                try:
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-i", video_path,
                            "-vn", "-ar", "16000", "-ac", "1",
                            _tmp_audio.name,
                        ],
                        check=True,
                        capture_output=True,
                    )
                    _face_crops = artifacts.face_crops_sequence
                    _fps = artifacts.asd_fps
                    if _face_crops:
                        asd_scores = _asd.score(_face_crops, _tmp_audio.name, fps=_fps)
                        logger.info(
                            "[%s] %s: scored %d tracks", session_id, _asd._model_name, len(asd_scores)
                        )
                    else:
                        logger.warning(
                            "[%s] %s: no face crops buffered — "
                            "falling back to lip-sync", session_id, _asd._model_name
                        )
                except Exception as exc:
                    logger.warning(
                        "[%s] %s audio extraction failed (non-fatal): %s",
                        session_id, _asd._model_name, exc,
                    )
                finally:
                    try:
                        os.unlink(_tmp_audio.name)
                    except OSError:
                        pass

        # ── Step 2: Map windows → speakers ────────────────────────────────────
        # Interrogation: single-camera angle makes lip-sync unreliable — link only
        # from ASD, never fall back to jawOpen / time-overlap.
        # Position-indexed sessions: tile position already defines identity —
        # silence baseline is contaminated by listener reactions in multi-face layouts.
        # When linking is skipped, Face_N labels carry signals directly.
        if _is_interrogation and not _skip_link and not asd_scores:
            logger.info("[%s] Interrogation link requested but ASD produced no scores — skipping", session_id)
            _skip_link = True
        windows_by_speaker, lip_sync_scores, face_to_speaker = self._mapper.assign(
            windows, diar_segments, lip_activity_map,
            asd_scores=asd_scores,
            skip_speaker_link=_skip_link,
            tags_only=_link_grid,
        )
        # ── Step 2b: Remove static faces (photos/graphics on screen) ─────────
        # Skipped for room profiles — no screen share possible in physical rooms.
        # For all other profiles (grid, active_speaker, unknown) static graphics
        # (avatars, shared slides, presentation thumbnails) can appear as faces.
        static_tracks: set[str] = set()
        if _profile.static_face_filter_enabled:
            static_tracks = {
                spk for spk, wins in windows_by_speaker.items()
                if _is_static_face(wins)
            }
        if static_tracks:
            for tid in static_tracks:
                del windows_by_speaker[tid]
            logger.info(
                "[%s] Static face(s) removed before signal computation: %s",
                session_id, sorted(static_tracks),
            )

        speakers = sorted(windows_by_speaker.keys())
        logger.info(
            f"[{session_id}] Speakers: {speakers} | "
            f"face_to_speaker={face_to_speaker} | lip_sync_scores={lip_sync_scores}"
        )

        # ── Step 3: Per-speaker baselines (parallel — stateless, each speaker independent) ─
        # VideoCalibrationModule has no mutable instance state; each call only reads
        # its own `windows` slice and returns new typed dataclasses. Safe for threads.
        baselines: dict[str, tuple[FacialBaseline, BodyBaseline, GazeBaseline]] = {}
        if not windows_by_speaker:
            # Every face was removed (static) or none was tracked — the pools below
            # can't take max_workers=0. Return a valid response with no signals.
            logger.warning("[%s] No analysable faces after mapping/static filter", session_id)
            return VideoAnalysisResponse(
                session_id=session_id,
                duration_seconds=round(duration_sec, 2),
                total_windows=len(windows),
                speakers=[],
                speaker_summaries=[],
                signals=[],
                processing_time=round(time.time() - start, 2),
                participant_count=0,
                annotated_video_path=None,
            ), video_path
        # Thumbnail-only people whose identity was never confirmed by ArcFace get
        # presence only: a sidebar tile changes occupant, and without an
        # embedding nothing says whose behaviour the labels would describe.
        rule_windows = VideoPipeline._behaviour_windows(
            windows_by_speaker, set(artifacts.cached_embeddings),
        )
        if len(rule_windows) < len(windows_by_speaker):
            logger.info(
                "[%s] Presence only (unconfirmed screenshare thumbnail): %s",
                session_id, sorted(set(windows_by_speaker) - set(rule_windows)),
            )
        if rule_windows:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(len(rule_windows), 4),
            ) as bl_pool:
                future_to_speaker = {
                    bl_pool.submit(
                        self._calibrator.build_all_baselines,
                        speaker_id=spk,
                        session_id=session_id,
                        # Baselines from full-size face windows when there are any —
                        # thumbnails would skew a person's normal toward tile noise.
                        windows=[
                            w for w in wins if not BaseVideoRuleEngine.is_thumbnail_window(w)
                        ] or wins,
                    ): spk
                    for spk, wins in rule_windows.items()
                }
                for fut in concurrent.futures.as_completed(future_to_speaker):
                    spk = future_to_speaker[fut]
                    facial, body, gaze = fut.result()
                    baselines[spk] = (facial, body, gaze)

        # ── Step 4: Rule engines ──────────────────────────────────────────────────
        # Facial and Gaze are fully stateless and mutually independent — run in parallel.
        # Body depends on their outputs (extra_signals) — runs strictly after both finish.
        _vq = artifacts.video_quality
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as rule_pool:
            facial_future = rule_pool.submit(
                self._facial_rules.evaluate,
                rule_windows, baselines, session_id, meeting_type, _vq,
            )
            gaze_future = rule_pool.submit(
                self._gaze_rules.evaluate,
                rule_windows, baselines, session_id, meeting_type, _vq,
            )
            facial_signals = facial_future.result()
            gaze_signals   = gaze_future.result()

        # Room-camera gate: corner/ceiling-mounted interrogation cameras make gaze
        # direction and screen-engagement signals unreliable — suppress them before
        # body rules consume gaze output and before persistence.
        if meeting_type == "interrogation_video":
            from .interrogation_rules import _ROOM_CAMERA_GATED
            n_before = len(gaze_signals)
            gaze_signals = [s for s in gaze_signals if s["signal_type"] not in _ROOM_CAMERA_GATED]
            dropped = n_before - len(gaze_signals)
            if dropped:
                logger.info(
                    "[%s] Room camera gate: suppressed %d standard gaze signal(s) "
                    "(sustained_distraction / attention_level / screen_contact / erratic_gaze_pattern)",
                    session_id, dropped,
                )

        body_signals = self._body_rules.evaluate(
            rule_windows, baselines, session_id, meeting_type,
            extra_signals=facial_signals + gaze_signals,
            video_quality=_vq,
        )

        # ── Apply body confidence cap for meeting profiles where body pose is unreliable ──
        # Grid meetings: 80px face tiles make pose estimation noise; cap at 0.60.
        _body_cap = _profile.body_rules_confidence_cap
        if _body_cap < 1.0:
            for sig in body_signals:
                if sig.get("agent") in ("body", "video"):
                    original = sig.get("confidence", 0.5)
                    capped = round(min(original, _body_cap), 4)
                    if capped != original:
                        sig["confidence"] = capped
                        sig.setdefault("metadata", {})["body_cap_applied"] = True
                        sig["metadata"]["original_confidence"] = original

        # Thumbnail windows keep only the coarse cues a 70–90 px face supports.
        all_signals: list[dict] = BaseVideoRuleEngine.apply_thumbnail_policy(
            facial_signals + gaze_signals + body_signals
        )

        # ── Step 4b: Interrogation-specific video rules ───────────────────────
        if meeting_type == "interrogation_video":
            try:
                import cv2 as _cv2
                _cap = _cv2.VideoCapture(video_path)
                _real_fps = _cap.get(_cv2.CAP_PROP_FPS) or 30.0
                _cap.release()

                # Handcuff detection — visual (pose) + contextual (transcript).
                _transcript_text = " ".join(
                    seg.get("text", "") for seg in (diar_segments or [])
                )
                _hc_result  = _HandcuffDetector().detect(
                    windows_by_speaker=windows_by_speaker,
                    transcript=_transcript_text,
                    session_id=session_id,
                )
                _handcuffed = _hc_result["handcuffs_detected"]

                from .interrogation_rules import InterrogationVideoRules
                interrog_signals = InterrogationVideoRules().evaluate(
                    windows_by_speaker=windows_by_speaker,
                    baselines=baselines,
                    diar_segments=diar_segments,
                    session_id=session_id,
                    video_fps=_real_fps,
                    handcuffed=_handcuffed,
                )
                all_signals.extend(interrog_signals)
                if interrog_signals:
                    logger.info(
                        "[%s] Interrogation video rules: %d signals (handcuffed=%s)",
                        session_id, len(interrog_signals), _handcuffed,
                    )
            except Exception as exc:
                logger.warning("[%s] Interrogation video rules failed (non-fatal): %s", session_id, exc)

        # Per-window presence_detected — one signal per speaker per 2s window they appear in.
        # Replaces the old single session-spanning marker. The frontend activeSignals filter
        # runs every animation frame, so the speaker panel and face highlight coords are
        # visible exactly when the face is on screen and hidden when they leave frame.
        # face_centre_x/y are stored so FaceHighlight always has valid coords even when
        # no behavioural signal is firing in that window.
        for spk, spk_wins in windows_by_speaker.items():
            for w in spk_wins:
                all_signals.append({
                    "agent":           "video",
                    "signal_type":     "presence_detected",
                    "speaker_id":      spk,
                    "window_start_ms": w.window_start_ms,
                    "window_end_ms":   w.window_end_ms,
                    "confidence":      1.0,
                    "value":           round(w.face_detection_rate, 3),
                    "value_text":      "present",
                    "metadata": {
                        "face_centre_x":    round(w.face_centre_x, 4) if w.face_centre_x else None,
                        "face_centre_y":    round(w.face_centre_y, 4) if w.face_centre_y else None,
                        "face_box_area":    round(w.face_box_area_mean, 5) if w.face_box_area_mean else None,
                        "face_detect_rate": round(w.face_detection_rate, 3),
                    },
                })

        # Persist all signals in one Redis call instead of three separate connections
        _push_signals_to_redis(session_id, all_signals)

        summaries    = self._build_summaries(windows_by_speaker, baselines)
        # Tracked, analysed identities — raw MediaPipe face_count also counts
        # untracked tiny faces, photos and the static faces removed above.
        participant_count = len(speakers)

        # ── Step 5: ArcFace embeddings for cross-session identity ─────────────
        # Prefer cached embeddings from the identity merge in _extract_frames
        # to avoid running ArcFace a second time on the same crops.
        face_embeddings_data: dict = {}
        try:
            import base64
            cached = artifacts.cached_embeddings
            if cached:
                emb_results = cached
                source = "cache"
            elif artifacts.best_face_crops:
                embedder = FaceEmbeddingExtractor.get_instance()
                emb_results = embedder.extract_from_crops(artifacts.best_face_crops) if embedder.available else {}
                source = "fresh"
            else:
                emb_results = {}
                source = "none"

            for track_id, (embedding, thumbnail) in emb_results.items():
                # Always key by Face_N — SpeakerFaceMapper guarantees wf.speaker_id
                # is Face_N for every window. _build_session_face_locks looks up
                # face_embeddings_data by Face_N key; a Speaker_N key here would
                # make the lookup miss and silently drop the face→speaker link.
                face_embeddings_data[f"Face_{track_id}"] = {
                    "embedding":     embedding,
                    "thumbnail_b64": base64.b64encode(thumbnail).decode(),
                    "track_id":      track_id,
                }
            if emb_results:
                logger.info(
                    f"[{session_id}] Face embeddings: {len(face_embeddings_data)} "
                    f"({source})"
                )
        except Exception as exc:
            logger.warning(f"[{session_id}] Face embedding extraction failed (non-fatal): {exc}")

        # ── Step 5b: Re-key embeddings after position-based re-indexing ─────────
        if _old_to_new_idx and face_embeddings_data:
            face_embeddings_data = VideoPipeline._rekey_embeddings(
                face_embeddings_data, _old_to_new_idx, _track_window_counts
            )
            logger.info("[%s] Position re-index: embeddings re-keyed → %d entries", session_id, len(face_embeddings_data))

        elapsed = time.time() - start

        logger.info(
            f"[{session_id}] Analysis complete: {len(all_signals)} signals in {elapsed:.1f}s"
        )

        return VideoAnalysisResponse(
            session_id=session_id,
            duration_seconds=round(duration_sec, 2),
            total_windows=len(windows),
            speakers=speakers,
            speaker_summaries=summaries,
            signals=all_signals,
            processing_time=round(elapsed, 2),
            participant_count=participant_count,
            annotated_video_path=None,   # Phase 2 fills this in
            face_embeddings=face_embeddings_data,
            lip_sync_scores=lip_sync_scores,
            face_to_speaker={str(k): v for k, v in face_to_speaker.items()},
        ), video_path

    # Two track medians closer than this are the same grid tile. Tile centres in
    # a 5-column gallery are 0.20 apart, so 0.10 is half a tile.
    GRID_CLUSTER_MAX_DIST: float = 0.10
    # When both tracks have ArcFace embeddings, a tile match also needs this
    # cosine similarity — different people use the same tile at different times.
    GRID_CLUSTER_MIN_COS: float = 0.40

    @staticmethod
    def _behaviour_windows(windows_by_speaker: dict, embedded_tids: set) -> dict:
        """
        People whose behaviour may be analysed: everyone except those seen only
        as screenshare thumbnails whose track never got an ArcFace embedding
        (identity unconfirmed). Those keep presence_detected only.
        """
        return {
            spk: wins for spk, wins in windows_by_speaker.items()
            if not all(BaseVideoRuleEngine.is_thumbnail_window(w) for w in wins)
            or any(getattr(w, "face_index", None) in embedded_tids for w in wins)
        }

    @classmethod
    def _reindex_by_position(
        cls,
        windows: list,
        track_embeddings: "dict[int, list[float]] | None" = None,
    ) -> tuple[list, dict, dict]:
        """
        Collapse fragmented CentroidTracker IDs at the same grid tile into one Face_N.

        Greedy distance clustering of per-track median (cx, cy): tracks are visited
        most-windowed first and join the nearest cluster whose anchor is within
        GRID_CLUSTER_MAX_DIST (and, when both have embeddings, cosine ≥
        GRID_CLUSTER_MIN_COS against the anchor); otherwise they start a new cluster.
        Fixed-cell rounding put tile centres on rounding boundaries (cx 0.305 and
        0.495 both rounded to cell 2), merging neighbouring tiles.

        Returns (updated_windows, old_track_id → new_face_index mapping,
                 old_track_id → window_count mapping).
        Window counts are passed to _rekey_embeddings so it can choose the thumbnail
        from the dominant (most-windowed) track rather than any arbitrary track.
        """
        from collections import defaultdict
        pos_by_track: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for wf in windows:
            if wf.face_centre_x > 0 or wf.face_centre_y > 0:
                pos_by_track[wf.face_index].append((wf.face_centre_x, wf.face_centre_y))

        track_window_counts: dict[int, int] = {tid: len(pts) for tid, pts in pos_by_track.items()}
        embs = {
            tid: np.asarray(e, dtype=np.float32) for tid, e in (track_embeddings or {}).items()
        }

        # cluster index → (anchor median, anchor track_id)
        clusters: list[tuple[tuple[float, float], int]] = []
        old_to_new: dict[int, int] = {}
        for track_id in sorted(pos_by_track, key=lambda t: (-track_window_counts[t], t)):
            pts = pos_by_track[track_id]
            med = (
                sorted(p[0] for p in pts)[len(pts) // 2],
                sorted(p[1] for p in pts)[len(pts) // 2],
            )
            best_idx, best_d = None, cls.GRID_CLUSTER_MAX_DIST
            for idx, ((ax, ay), anchor_tid) in enumerate(clusters):
                d = ((med[0] - ax) ** 2 + (med[1] - ay) ** 2) ** 0.5
                if d > best_d:
                    continue
                if track_id in embs and anchor_tid in embs:
                    if float(np.dot(embs[track_id], embs[anchor_tid])) < cls.GRID_CLUSTER_MIN_COS:
                        continue   # same tile, different person
                best_idx, best_d = idx, d
            if best_idx is None:
                clusters.append((med, track_id))
                best_idx = len(clusters) - 1
            old_to_new[track_id] = best_idx

        for wf in windows:
            if wf.face_index in old_to_new:
                wf.face_index = old_to_new[wf.face_index]
        return windows, old_to_new, track_window_counts

    @staticmethod
    def _rekey_embeddings(
        embeddings: dict,
        old_to_new: dict,
        track_window_counts: dict | None = None,
    ) -> dict:
        """Re-key face_embeddings_data after position-based re-indexing.

        When multiple track_ids collapse to the same tile cell, keeps the embedding
        from the track with the MOST windows (dominant occupant of that tile position).
        This prevents a brief initial track (e.g. 2s before a scene cut showing a
        different person) from overwriting the thumbnail of the person who occupied
        the tile for the rest of the session.
        """
        result: dict = {}
        result_window_counts: dict[str, int] = {}
        for old_label, data in sorted(embeddings.items()):
            track_id = data.get("track_id")
            if track_id is not None and track_id in old_to_new:
                new_label = f"Face_{old_to_new[track_id]}"
                this_count = (track_window_counts or {}).get(track_id, 0)
                if new_label not in result or this_count > result_window_counts.get(new_label, 0):
                    result[new_label] = {**data, "track_id": old_to_new[track_id]}
                    result_window_counts[new_label] = this_count
            else:
                if old_label not in result:
                    result[old_label] = data
        return result

    def burn_overlay(
        self,
        session_id:    str,
        video_path:    str,
        all_signals:   list[dict],
        diar_segments: list[dict] | None = None,
        display_names: dict | None = None,
    ) -> Optional[str]:
        """
        Phase 2 — Burn signal text labels onto the original video.

        Purely cosmetic. Runs after signals are already available in the job store.
        Writes {overlay_dir}/{session_id}_annotated.mp4. Returns that path on
        success, None on any failure (non-fatal — signals are already persisted).
        """
        overlay_dir = Path(os.getenv("OVERLAY_DIR", "data/overlays"))
        overlay_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(overlay_dir / f"{session_id}_annotated.mp4")

        try:
            logger.info(
                f"[{session_id}] Burning landmarks + {len(all_signals)} signal labels onto video "
                f"→ {output_path}"
            )
            # burn_landmarks_and_labels does not read diarization segments; it
            # must not write extractor state either (another session may be
            # inside extract_all, which reads _diar_segments).
            self._extractor.burn_landmarks_and_labels(
                video_path, all_signals, output_path=output_path,
                display_names=display_names or {},
            )
            logger.info(f"[{session_id}] Annotated video ready → {output_path}")
            return output_path
        except Exception as exc:
            logger.warning(f"[{session_id}] Landmark burn failed (non-fatal): {exc}")
            return None

    def _build_summaries(
        self,
        windows_by_speaker: dict[str, list[WindowFeatures]],
        baselines: dict[str, tuple[FacialBaseline, BodyBaseline, GazeBaseline]],
    ) -> list[SpeakerVideoSummary]:
        summaries: list[SpeakerVideoSummary] = []
        for spk, spk_windows in windows_by_speaker.items():
            facial, body, gaze = baselines.get(spk, (
                FacialBaseline(speaker_id=spk),
                BodyBaseline(speaker_id=spk),
                GazeBaseline(speaker_id=spk),
            ))

            avg_face_rate = (
                sum(w.face_detection_rate for w in spk_windows) / len(spk_windows)
                if spk_windows else 0.0
            )

            summaries.append(SpeakerVideoSummary(
                speaker_id=spk,
                window_count=len(spk_windows),
                face_detection_rate=round(avg_face_rate, 3),
                calibration_confidence=round(facial.calibration_confidence, 3),

                head_pitch_baseline=round(facial.head_pitch_mean, 2),
                head_yaw_baseline=round(facial.head_yaw_mean, 2),
                blink_rate_baseline=round(facial.blink_rate_bpm, 1),

                spine_angle_baseline=round(body.spine_angle_mean, 2),
                body_movement_baseline=round(body.body_movement_mean, 5),

                screen_engagement_baseline=round(gaze.screen_engagement_rate, 3),
                gaze_y_offset=round(gaze.gaze_y_offset, 4),
            ))

        return summaries


# ══════════════════════════════════════════════════════════════════════════════
# Background job runner
# ══════════════════════════════════════════════════════════════════════════════

async def _run_video_job(
    job_id: str,
    video_path: str,
    session_id: str,
    diar_segments: list[dict],
    meeting_type: str,
) -> None:
    """
    Coroutine launched as an asyncio background task.
    Runs the CPU-bound pipeline in the thread pool so the event loop stays free
    for health checks and job-status polling during processing.
    """
    loop = asyncio.get_event_loop()
    pipeline = VideoPipeline(
        extractor=_get_extractor(),
        mapper=_get_mapper(),
        calibrator=_get_calibrator(),
    )
    lock_token = await _lock_manager.acquire(session_id, "video")
    if not lock_token:
        logger.warning(f"[{session_id}] Video agent lock already held; skipping duplicate execution")
        _video_jobs[job_id]["status"] = "failed"
        _video_jobs[job_id]["error"] = "video agent already running for this session"
        _set_video_status(session_id, "skipped", error="duplicate execution prevented")
        return

    _redis_repo.set_session_state(
        session_id,
        SessionStateRecord(status="running", current_step="video"),
    )
    _set_video_status(session_id, "running")
    await _event_store.append(
        session_id,
        EventRecord(session_id=session_id, agent="video", event_type="agent_started", payload={"job_id": job_id}),
    )

    # ── Phase 1: Frame extraction ─────────────────────────────────────────────
    _video_jobs[job_id]["status"] = "extracting"
    try:
        analysis, src_video_path = await loop.run_in_executor(
            _thread_pool,
            lambda: pipeline.run_analysis(
                video_path=video_path,
                session_id=session_id,
                diar_segments=diar_segments,
                meeting_type=meeting_type,
            ),
        )
    except Exception as exc:
        logger.exception(f"[{session_id}] Video job {job_id} analysis failed: {exc}")
        _video_jobs[job_id]["status"] = "failed"
        _video_jobs[job_id]["error"] = str(exc)
        _set_video_status(session_id, "failed", error=str(exc))
        await _event_store.append(
            session_id,
            EventRecord(session_id=session_id, agent="video", event_type="agent_failed", payload={"error": str(exc)}),
        )
        await _lock_manager.release(session_id, "video", lock_token)
        return

    # ── Signals ready — gateway can return results immediately ────────────────
    _video_jobs[job_id]["status"] = "signals_ready"
    _video_jobs[job_id]["result"] = analysis.model_dump()
    _publish_video_artifacts(session_id, analysis)
    _set_video_status(session_id, "completed", signal_count=len(analysis.signals))
    _redis_repo.write_result(session_id, "video", analysis.model_dump())
    await _event_store.append(
        session_id,
        EventRecord(
            session_id=session_id,
            agent="video",
            event_type="signals_ready",
            payload={"job_id": job_id, "signal_count": len(analysis.signals)},
        ),
    )
    logger.info(
        f"[{session_id}] Video job {job_id} signals_ready: {len(analysis.signals)} signals"
    )

    # Wait 15s so the gateway can complete registry matching and POST display names
    # before Phase 2 burn begins. Non-blocking — event loop handles display-names
    # POST requests from the gateway during this window.
    await asyncio.sleep(15)
    _dn_raw = _redis_repo.client.get(f"nexus:session:{session_id}:display_names")
    display_names: dict = {}
    if _dn_raw is not None:
        _dn_bytes: bytes = _dn_raw if isinstance(_dn_raw, (bytes, bytearray)) else str(_dn_raw).encode()
        try:
            _dn_data = json.loads(_dn_bytes)
            display_names = _dn_data.get("payload", {}).get("names", {})
        except json.JSONDecodeError as _dn_err:
            logger.warning(
                f"[{session_id}] Failed to parse display_names from Redis (skipping): {_dn_err}"
            )
    if display_names:
        logger.info(f"[{session_id}] Video job {job_id} burn: {len(display_names)} display names received")

    # ── Phase 2: Burn signal labels onto original video (cosmetic) ────────────
    _video_jobs[job_id]["status"] = "annotating"
    if "result" not in _video_jobs.get(job_id, {}):
        logger.warning(f"[{session_id}] Job {job_id} missing 'result' before Phase 2 burn; skipping overlay")
        await _lock_manager.release(session_id, "video", lock_token)
        return
    try:
        annotated_path = await loop.run_in_executor(
            _thread_pool,
            lambda: pipeline.burn_overlay(
                session_id, src_video_path, analysis.signals, diar_segments,
                display_names=display_names,
            ),
        )
        if annotated_path:
            _video_jobs[job_id]["result"]["annotated_video_path"] = annotated_path
    except Exception as exc:
        logger.warning(f"[{session_id}] Overlay burn failed (non-fatal): {exc}")

    _video_jobs[job_id]["status"] = "done"
    logger.info(f"[{session_id}] Video job {job_id} done")
    await _event_store.append(
        session_id,
        EventRecord(session_id=session_id, agent="video", event_type="agent_completed", payload={"job_id": job_id}),
    )
    await _lock_manager.release(session_id, "video", lock_token)


# ══════════════════════════════════════════════════════════════════════════════
# Redis job consumer
# ══════════════════════════════════════════════════════════════════════════════

class VideoJobConsumer(RedisJobConsumer):
    """
    Fire-and-forget consumer for video analysis jobs.

    Video processing takes 10-90 minutes so the message is ACKed immediately
    after the background task is created. _run_video_job writes the result
    directly to Redis when it finishes, triggering the gateway's pub/sub listener.
    _handle is overridden instead of process_job to control ACK timing.
    """

    def __init__(self) -> None:
        super().__init__("video", "video-workers", "video-1")

    async def process_job(self, session_id: str, payload: dict) -> dict:
        raise NotImplementedError("VideoJobConsumer uses fire-and-forget via _handle override")

    async def _handle(self, msg_id: str, fields: dict) -> None:
        session_id: str = fields.get("session_id", "")
        try:
            payload = json.loads(fields.get("payload", "{}"))
            video_path    = payload["video_path"]
            diar_segments = payload.get("diar_segments", [])
            meeting_type  = payload.get("meeting_type", "general")
            job_id = str(uuid.uuid4())
            _video_jobs[job_id] = {
                "status": "queued",
                "session_id": session_id,
                "result": None,
                "error": None,
                "created_at": time.time(),
            }
            asyncio.create_task(
                _run_video_job(job_id, video_path, session_id, diar_segments, meeting_type),
                name=f"video-job-{job_id[:8]}",
            )
        except Exception as exc:
            logger.error("[%s] Video job dispatch failed: %s", session_id, exc)
            _redis_repo.write_result(session_id, "video", {"error": str(exc)})
        finally:
            await self._ack(msg_id)


# ══════════════════════════════════════════════════════════════════════════════
# Startup
# ══════════════════════════════════════════════════════════════════════════════

@app.on_event("startup")
async def startup_event():
    logger.info("Video Agent starting...")
    asyncio.create_task(VideoJobConsumer().run())
    asyncio.create_task(ModelPrewarmer().warm_up())


# ══════════════════════════════════════════════════════════════════════════════
# Endpoints
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/health")
async def health():
    try:
        import mediapipe  # noqa: F401
        mp_status = "ok"
    except ImportError:
        mp_status = "not_installed"
    try:
        import cv2  # noqa: F401
        cv_status = "ok"
    except ImportError:
        cv_status = "not_installed"

    return {
        "status": "ok",
        "agent": "video",
        "mediapipe": mp_status,
        "opencv": cv_status,
    }


@app.post("/analyse", response_model=VideoJobResponse, status_code=202)
async def analyse(
    video: UploadFile = File(...),
    session_id: str = Form(default=""),
    meeting_type: str = Form(default="general"),
    diar_segments_json: str = Form(default="[]"),
    num_speakers: int = Form(default=2),  # noqa: ARG001 — reserved for future face-budget tuning
):
    """
    Submit a video file for async analysis.

    Returns immediately with a job_id (HTTP 202).
    Poll GET /jobs/{job_id} until status == "done" or "failed".

    Form fields:
    video               — mp4 / webm / avi file
    session_id          — UUID from API Gateway (generated if blank)
    meeting_type        — sales | interview | general | etc.
    diar_segments_json  — JSON array of {speaker,start_ms,end_ms} from voice agent
    num_speakers        — expected speaker count (reserved for Phase 2B face budget)
    """
    if not session_id:
        session_id = str(uuid.uuid4())

    job_id = str(uuid.uuid4())

    # Parse diarization segments
    try:
        raw_segs: list[dict] = json.loads(diar_segments_json)
    except (json.JSONDecodeError, ValueError):
        raw_segs = []

    # Validate file type
    suffix = Path(video.filename or "video.mp4").suffix.lower()
    if suffix not in {".mp4", ".webm", ".avi", ".mov", ".mkv"}:
        raise HTTPException(status_code=400, detail=f"Unsupported video format: {suffix}")

    # Write to a persistent staging dir — background task owns cleanup
    staging_dir = Path(tempfile.gettempdir()) / "nexus_video_jobs"
    staging_dir.mkdir(parents=True, exist_ok=True)
    video_path = str(staging_dir / f"{job_id}{suffix}")

    content = await video.read()
    with open(video_path, "wb") as fh:
        fh.write(content)

    # Register job entry before creating task (avoids a race on GET /jobs)
    _video_jobs[job_id] = {
        "status": "queued",
        "session_id": session_id,
        "result": None,
        "error": None,
        "created_at": time.time(),
    }

    async def _job_with_cleanup():
        try:
            await _run_video_job(job_id, video_path, session_id, raw_segs, meeting_type)
        finally:
            Path(video_path).unlink(missing_ok=True)

    asyncio.create_task(
        _job_with_cleanup(),
        name=f"video-job-{job_id[:8]}",
    )

    logger.info(f"[{session_id}] Video job {job_id} queued")
    return VideoJobResponse(job_id=job_id, status="queued")


@app.post("/embed-face")
async def embed_face(image: UploadFile = File(...)):
    """
    Extract a 512-dim ArcFace embedding from an uploaded face image.
    Used by the API gateway's /speakers/search-by-face endpoint.

    Returns: { embedding: [float×512], detected: bool }
    """
    import cv2
    import numpy as np

    img_bytes = await image.read()
    nparr = np.frombuffer(img_bytes, np.uint8)
    bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    fe = FaceEmbeddingExtractor.get_instance()
    if not fe.available:
        raise HTTPException(status_code=503, detail="Face recognition model not available")

    results = fe.extract_from_crops({0: bgr})
    if not results:
        return {"embedding": [], "detected": False}

    embedding, _ = results[0]
    return {"embedding": embedding, "detected": True}


@app.post("/jobs/{job_id}/display-names")
async def set_display_names(job_id: str, body: dict):
    """
    Set speaker display names for the overlay burn pass.
    Called by the API gateway after registry matching completes,
    during the 15s window between signals_ready and Phase 2 burn.
    """
    job = _video_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    job["display_names"] = body.get("names", {})
    return {"status": "ok", "names_received": len(job["display_names"])}


@app.get("/jobs/{job_id}", response_model=VideoJobResponse)
async def get_job(job_id: str):
    """Poll the status of an async video analysis job."""
    job = _video_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    result: Optional[VideoAnalysisResponse] = None
    if job["result"] is not None:
        result = VideoAnalysisResponse(**job["result"])

    return VideoJobResponse(
        job_id=job_id,
        status=job["status"],
        result=result,
        error=job.get("error"),
    )
