"""
Batch C — voice agent correctness.
"""
import copy
import importlib.util
import sys
import types

import numpy as np

# The functions under test don't call librosa / soundfile; stub them where the
# audio stack isn't installed (it is inside the backend container).
for _mod in ("librosa", "soundfile"):
    if importlib.util.find_spec(_mod) is None:
        sys.modules[_mod] = types.ModuleType(_mod)

from services.voiceAgent.feature_extractor import VoiceFeatureExtractor  # noqa: E402
from services.voiceAgent.rules import VoiceRuleEngine
from services.voiceAgent.transcriber import Transcriber
from shared.models.signals import SpeakerBaseline


def _baseline(spk="Speaker_1"):
    b = SpeakerBaseline(speaker_id=spk)
    b.f0_mean, b.f0_variance, b.speech_rate_wpm = 150.0, 400.0, 160.0
    b.energy_rms_db, b.energy_dynamic_range_db = -22.0, 20.0
    b.calibration_confidence = 0.9
    return b


# ── C4 interruptions ─────────────────────────────────────────────────────────

SEGS = [
    {"speaker": "Speaker_0", "start_ms": 0, "end_ms": 4000, "text": "so as I was saying the plan is"},
    {"speaker": "Speaker_1", "start_ms": 3000, "end_ms": 6000, "text": "no wait that is not what we agreed"},
]


def _int_signals(speaker, slot_start, slot_end):
    f = {"speaker_id": speaker, "window_start_ms": slot_start, "window_end_ms": slot_start + 5000,
         "event_slot_start_ms": slot_start, "event_slot_end_ms": slot_end}
    return VoiceRuleEngine()._rule_int_01(f, _baseline(speaker), SEGS) or []


def test_interruption_emitted_once_and_only_for_interrupter():
    # 50%-overlapping windows (5s / 2.5s hop) that contain t=3000: grid 0 and 2500
    hits = _int_signals("Speaker_1", 0, 2500) + _int_signals("Speaker_1", 2500, 5000)
    assert len(hits) == 1
    assert hits[0]["evidence"]["interrupter"] == "Speaker_1"
    assert _int_signals("Speaker_0", 2500, 5000) == []


# ── C5 pauses ────────────────────────────────────────────────────────────────

def test_pauses_are_word_gaps_not_turn_gaps():
    fe = VoiceFeatureExtractor()
    segs = [
        {"start_ms": 0, "end_ms": 2000, "words": [
            {"word": "so", "start": 0.0, "end": 0.3},
            {"word": "um", "start": 1.1, "end": 1.3},          # 800 ms hesitation
            {"word": "yes", "start": 1.4, "end": 2.0},
        ]},
        {"start_ms": 7000, "end_ms": 8000, "words": [            # 5 s gap = other speaker's turn
            {"word": "fine", "start": 7.0, "end": 8.0},
        ]},
    ]
    p = fe._detect_pauses(np.zeros(16000), 16000, segs, 0, 10000)
    assert p["pause_count"] == 1 and p["max_pause_ms"] == 800


def test_pauses_fall_back_to_segment_gaps_without_words():
    fe = VoiceFeatureExtractor()
    segs = [{"start_ms": 0, "end_ms": 1000}, {"start_ms": 1600, "end_ms": 2000}]
    assert fe._detect_pauses(np.zeros(16000), 16000, segs, 0, 5000)["max_pause_ms"] == 600


# ── C6 cold tone like-for-like ───────────────────────────────────────────────

def test_cold_tone_compares_dynamic_range_to_baseline_range():
    eng = VoiceRuleEngine()
    flat = {"f0_variance": 200.0, "energy_dynamic_range_db": 10.0, "speech_rate_wpm": 140.0}
    assert eng._rule_tone_cold(flat, _baseline()) is not None        # range halved → narrow
    lively = {**flat, "energy_dynamic_range_db": 21.0, "speech_rate_wpm": 165.0}
    assert eng._rule_tone_cold(lively, _baseline()) is None


# ── C1/C2/C3 transcriber ─────────────────────────────────────────────────────

def _bare_transcriber():
    t = Transcriber.__new__(Transcriber)
    for flag in ("_use_assemblyai", "_use_parakeet", "_use_deepgram",
                 "_use_whisper_pyannote", "_use_external", "_use_external_diarize"):
        setattr(t, flag, False)
    t._last_speaker_embeddings = {}
    t._audio_data = (np.zeros(16000), 16000)
    return t


def test_copies_do_not_share_per_call_state():
    base = _bare_transcriber()
    a, b = copy.copy(base), copy.copy(base)
    a._last_speaker_embeddings = {"Speaker_0": [1.0]}
    a._num_speakers = 3
    assert b._last_speaker_embeddings == {} and getattr(b, "_num_speakers", None) != 3


def test_failed_cloud_backend_hands_next_backend_its_own_input(tmp_path, monkeypatch):
    t = _bare_transcriber()
    t._use_assemblyai = True
    t._use_external = True
    t._run_diarization = True
    seen = {}

    def aai(path):
        seen["assemblyai"] = path
        return None                                         # per-call failure

    def ext(path):
        seen["external"] = path
        return {"segments": [], "duration_seconds": 1.0}

    t._transcribe_assemblyai = aai
    t._transcribe_external = ext
    t._extract_audio_for_cloud = lambda p: str(tmp_path / "cloud.m4a")
    t._ensure_wav = lambda p: str(tmp_path / "local.wav")
    t._compute_mfcc_embeddings = lambda *a, **k: None
    t._last_speaker_embeddings = {"stale": [0.0]}

    out = t.transcribe(str(tmp_path / "in.mp4"), audio_data=(np.zeros(16000), 16000))
    assert seen == {"assemblyai": str(tmp_path / "cloud.m4a"), "external": str(tmp_path / "local.wav")}
    assert t._use_assemblyai is True                       # not disabled for later sessions
    assert "speaker_embeddings" not in out                 # stale embeddings were reset
