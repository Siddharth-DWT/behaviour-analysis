"""
Shared Request / Response Models per Agent
These are the Pydantic models for each service's HTTP API.
Import from here instead of redefining per service.
"""
from typing import Optional
from pydantic import BaseModel

from shared.models.signals import FusionSignalInput
from shared.models.transcript import TranscriptSegment


# ─────────────────────────────────────────────────────────
# VOICE AGENT  (port 8001)
# ─────────────────────────────────────────────────────────

class TranscriptionConfig(BaseModel):
    """User-configurable transcription settings (from upload settings panel)."""
    language: Optional[str] = None            # None = auto-detect; ISO 639-1 code e.g. "en"
    model_preference: Optional[str] = None    # None = auto; "parakeet"|"whisper"|"deepgram"|"assemblyai"
    custom_prompt: Optional[str] = None       # Style instructions forwarded to Whisper initial_prompt
    key_terms: Optional[list[str]] = None     # Domain vocabulary boost (word_boost / keywords)
    multichannel: bool = False                # Each audio channel = one speaker
    keep_filler_words: bool = False           # Keep "um", "uh" in transcript text
    auto_punctuation: bool = True             # Smart punctuation
    text_formatting: bool = False             # Smart formatting (dates, numbers, URLs)
    word_timestamps: bool = False             # Per-word timing
    temperature: Optional[float] = None       # 0.0–1.0 — AssemblyAI + Whisper randomness control
    recover_missing_speech: bool = False      # Where AssemblyAI returns no words for speech, ask Deepgram (set by the MCP server)


class AnalysisConfig(BaseModel):
    """User-configurable analysis settings (from upload settings panel)."""
    run_behavioural: bool = True              # Master switch: false = transcript only
    run_audio: bool = True                    # Voice + Language + Conversation (see analysis_scope.py)
    run_video: bool = True                    # Face + body + gaze; ignored for audio-only files
    run_sentiment: bool = False               # Sentiment-only pass (Language Agent without full behavioural)
    run_diarization: bool = True             # Speaker separation (if false, all speech = Speaker_0)
    run_entity_extraction: bool = True        # Entity extractor
    run_knowledge_graph: bool = True          # Neo4j sync
    sensitivity: float = 0.5                  # 0.0 (low/high-confidence only) to 1.0 (catch everything)
    translate_to: Optional[str] = None        # Target language for post-transcription translation


class VoiceAnalysisRequest(BaseModel):
    """POST /analyse — process an audio file already on disk."""
    file_path: str
    session_id: Optional[str] = None
    meeting_type: Optional[str] = "sales_call"
    num_speakers: Optional[int] = None              # Diarisation hint (2–10)
    transcription_config: Optional[TranscriptionConfig] = None
    analysis_config: Optional[AnalysisConfig] = None


class VoiceAnalysisResponse(BaseModel):
    """Response from Voice Agent POST /analyse."""
    session_id: str
    duration_seconds: float
    speakers: list[dict]                        # [{speaker_id, baseline, signal_count}]
    signals: list[dict]                         # List of Signal.to_dict()
    summary: dict                               # Per-speaker stress / filler / tone stats
    transcript_segments: Optional[list[dict]] = None  # Diarised segments for Language Agent
    speaker_embeddings: Optional[dict] = None   # {speaker_label: [float, ...]} L2-normalised voice embeddings
    recovered_speech: Optional[dict] = None     # {service, stretches: [{start_ms, end_ms}]} filled in by another service


# ─────────────────────────────────────────────────────────
# LANGUAGE AGENT  (port 8002)
# ─────────────────────────────────────────────────────────

class LanguageAnalysisRequest(BaseModel):
    """POST /analyse — analyse transcript segments."""
    segments: list[TranscriptSegment]
    session_id: Optional[str] = None
    meeting_type: Optional[str] = "sales_call"
    content_type: Optional[str] = None         # Auto-detected if omitted
    run_intent_classification: Optional[bool] = True


class LanguageAnalysisResponse(BaseModel):
    """Response from Language Agent POST /analyse."""
    session_id: str
    segment_count: int
    speakers: list[str]
    signals: list[dict]                         # List of Signal.to_dict()
    summary: dict                               # Per-speaker sentiment / buying / objection stats


# ─────────────────────────────────────────────────────────
# CONVERSATION AGENT  (port 8006)
# ─────────────────────────────────────────────────────────

class ConversationAnalysisRequest(BaseModel):
    """POST /analyse — analyse transcript segments for conversation dynamics."""
    segments: list[dict]
    speakers: list[str] = []
    content_type: Optional[str] = "sales_call"
    session_id: Optional[str] = None
    language_signals: Optional[list[dict]] = None  # Language Agent signals for cross-modal rules


class ConversationAnalysisResponse(BaseModel):
    """Response from Conversation Agent POST /analyse."""
    session_id: str
    speaker_count: int
    signals: list[dict]                         # List of Signal.to_dict()
    summary: dict                               # Per-speaker + session conversation stats


# ─────────────────────────────────────────────────────────
# FUSION AGENT  (port 8007)
# ─────────────────────────────────────────────────────────

class FusionAnalyseRequest(BaseModel):
    """POST /analyse — run fusion on pre-collected signals."""
    voice_signals: list[FusionSignalInput] = []
    language_signals: list[FusionSignalInput] = []
    # Conversation Agent output (dominance, response latency, …) — FUSION-10/-11,
    # compound and temporal patterns read these.
    conversation_signals: list[FusionSignalInput] = []
    session_id: Optional[str] = None
    meeting_type: Optional[str] = "sales_call"
    content_type: Optional[str] = None
    generate_report: Optional[bool] = True
    voice_summary: Optional[dict] = None
    language_summary: Optional[dict] = None
    video_summary: Optional[dict] = None
    transcript_segments: Optional[list[dict]] = None
    speaker_names: Optional[dict] = None


class FusionSessionAnalyseRequest(BaseModel):
    """POST /analyse/session — run fusion by reading from Redis Streams."""
    session_id: str
    meeting_type: Optional[str] = "sales_call"
    content_type: Optional[str] = None
    generate_report: Optional[bool] = True
    voice_summary: Optional[dict] = None
    language_summary: Optional[dict] = None
    video_summary: Optional[dict] = None


class ReportRequest(BaseModel):
    """POST /report — generate a narrative report for a completed session."""
    session_id: str
    duration_seconds: float
    speakers: list[str]
    voice_summary: dict
    language_summary: dict
    fusion_signals: list[dict] = []
    unified_states: list[dict] = []
    meeting_type: Optional[str] = "sales_call"
    video_summary: Optional[dict] = None


class FusionAnalyseResponse(BaseModel):
    """Response from Fusion Agent POST /analyse."""
    session_id: str
    speakers: list[str]
    fusion_signals: list[dict]
    unified_states: list[dict]
    alerts: list[dict]
    report: Optional[dict] = None
    summary: dict


# ─────────────────────────────────────────────────────────
# API GATEWAY  (port 8000)
# ─────────────────────────────────────────────────────────

class SessionCreateResponse(BaseModel):
    """Response from POST /sessions — upload + full pipeline result."""
    session_id: str
    status: str
    title: str
    meeting_type: str
    duration_seconds: Optional[float] = None
    speaker_count: Optional[int] = None
    voice_signal_count: int = 0
    language_signal_count: int = 0
    conversation_signal_count: int = 0
    fusion_signal_count: int = 0
    alert_count: int = 0
    report_generated: bool = False
    agent_status: Optional[dict[str, str]] = None


class SessionListResponse(BaseModel):
    """Response from GET /sessions — paginated session list."""
    sessions: list[dict]
    total: int
    limit: int
    offset: int
