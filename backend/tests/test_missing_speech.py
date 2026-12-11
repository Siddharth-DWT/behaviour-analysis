"""
Speech AssemblyAI left out is filled in by Deepgram, only for recordings that
ask for it. When AssemblyAI is down, the usual order of services is unchanged.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from services.voiceAgent import missing_speech as ms
from services.voiceAgent.transcriber import Transcriber

RATE = 16000


def seg(speaker, *words):
    """seg("A", ("hello", 0, 0.5), …): a segment made of its words, in seconds."""
    return {"speaker": speaker, "start_ms": int(words[0][1] * 1000), "end_ms": int(words[-1][2] * 1000),
            "text": " ".join(w[0] for w in words), "words": [{"word": w, "start": a, "end": b} for w, a, b in words]}


def silence(seconds):
    return np.zeros(int(seconds * RATE), dtype=np.float32)


@pytest.fixture
def speaking(monkeypatch):
    """Sets when the voice detector hears someone, in seconds."""
    def at(*spans):
        monkeypatch.setattr(ms, "_speech", lambda audio, rate: [(int(a * 1000), int(b * 1000)) for a, b in spans])
    at((0, 60))
    return at


FIRST = [seg("Speaker_0", ("one", 0, 5), ("two", 5, 10), ("five", 20, 25)), seg("Speaker_1", ("six", 25, 30))]
OTHER = [seg("Speaker_4", ("one", 0, 5), ("two", 5, 10), ("three", 11, 14), ("four", 15, 19), ("five", 20, 25)),
         seg("Speaker_7", ("six", 25, 30))]


def test_the_missing_part_goes_in_its_place_under_the_right_speaker(speaking):
    segments, recovered = ms.fill_in(FIRST, silence(30), RATE, lambda: OTHER)
    assert [(s["speaker"], s["text"]) for s in segments] == [
        ("Speaker_0", "one two"), ("Speaker_0", "three four"), ("Speaker_0", "five"), ("Speaker_1", "six")]
    assert recovered == [{"start_ms": 11000, "end_ms": 19000}]
    assert FIRST[0]["text"] == "one two five"                                   # the original isn't changed


def test_words_timed_slightly_differently_stay_inside_the_gap(speaking):
    other = [seg("Speaker_0", ("one", 0, 5), ("three", 9.8, 14), ("four", 15, 20.6), ("five", 20.6, 25))]
    segments, recovered = ms.fill_in(FIRST, silence(30), RATE, lambda: other)
    assert recovered == [{"start_ms": 10000, "end_ms": 20000}]                    # so line "five" at 20.0 isn't in it
    assert [(s["text"], s["start_ms"]) for s in segments[:3]] == [("one two", 0), ("three four", 10000), ("five", 20000)]


@pytest.mark.parametrize("heard, reason", [([(0, 10), (20, 30)], "silence"), ([(0, 11), (20, 30)], "a short sound")])
def test_a_quiet_gap_is_not_sent_anywhere(speaking, heard, reason):
    speaking(*heard)
    segments, recovered = ms.fill_in(FIRST, silence(30), RATE, lambda: pytest.fail(reason))
    assert segments is FIRST and recovered is None


def test_nothing_changes_when_the_other_service_finds_nothing_either(speaking):
    for other in ([], [seg("Speaker_0", ("one", 0, 5))]):
        segments, recovered = ms.fill_in(FIRST, silence(30), RATE, lambda: other)
        assert segments is FIRST and recovered is None


def test_no_speech_at_all_is_always_tried_again(speaking):
    speaking()                                                                  # even if the detector hears nobody
    segments, recovered = ms.fill_in([], silence(30), RATE, lambda: OTHER)
    assert [s["text"] for s in segments] == ["one two three four five", "six"]
    assert [s["speaker"] for s in segments] == ["Speaker_0", "Speaker_1"]
    assert recovered == [{"start_ms": 0, "end_ms": 30000}]
    assert ms.fill_in([], silence(30), RATE, lambda: []) == ([], None)


def test_gaps_at_the_start_and_end_count(speaking):
    middle = [seg("Speaker_0", ("x", 10, 20))]
    assert ms.missing_stretches(middle, silence(30), RATE) == [(0, 10000), (20000, 30000)]


# ── in the transcriber ───────────────────────────────────────────────────────

@pytest.fixture
def world(monkeypatch, tmp_path, speaking):
    """A transcriber whose services are stand-ins; `w.run()` transcribes and `w.asked` lists who was asked."""
    file = tmp_path / "a.wav"
    t = object.__new__(Transcriber)
    t._load_audio_cached = lambda path: (silence(30), RATE)
    w = SimpleNamespace(asked=[], t=t, answers={"assemblyai": FIRST, "deepgram": OTHER})
    for flag in ("assemblyai", "parakeet", "deepgram", "whisper_pyannote", "external"):
        setattr(t, f"_use_{flag}", True)

    def service(name):
        def answer(path):
            w.asked.append(name)
            segments = w.answers.get(name)
            return None if segments is None else {"backend": name, "duration_seconds": 30, "segments": list(segments)}
        return answer
    for name in ("assemblyai", "parakeet", "deepgram", "whisper_pyannote", "external"):
        setattr(t, f"_transcribe_{name}", service(name))
    t._transcribe_local = lambda path: {"backend": "local", "duration_seconds": 30, "segments": []}
    t._compute_mfcc_embeddings = lambda *a: None
    w.run = lambda **kw: t.transcribe(str(file), **kw)
    return w


def test_deepgram_is_asked_when_assemblyai_leaves_speech_out(world):
    result = world.run(recover_missing_speech=True)
    assert world.asked == ["assemblyai", "deepgram"]
    assert result["recovered_speech"] == {"service": "Deepgram", "stretches": [{"start_ms": 11000, "end_ms": 19000}]}
    assert "three four" in [s["text"] for s in result["segments"]]


def test_other_routes_are_untouched(world):
    result = world.run()
    assert world.asked == ["assemblyai"] and "recovered_speech" not in result
    assert [s["text"] for s in result["segments"]] == ["one two five", "six"]


def test_a_complete_transcript_asks_nobody_else(world):
    world.answers["assemblyai"] = OTHER
    assert "recovered_speech" not in world.run(recover_missing_speech=True) and world.asked == ["assemblyai"]


def test_only_deepgram_is_tried_for_missing_speech(world):
    world.answers["deepgram"] = None                                            # Deepgram is down too
    result = world.run(recover_missing_speech=True)
    assert world.asked == ["assemblyai", "deepgram"]
    assert [s["text"] for s in result["segments"]] == ["one two five", "six"] and "recovered_speech" not in result


def test_when_assemblyai_is_down_all_services_are_tried_in_the_usual_order(world):
    world.answers = {}
    for flag in (True, False):
        world.asked.clear()
        world.run(recover_missing_speech=flag)
        assert world.asked == ["assemblyai", "parakeet", "deepgram", "whisper_pyannote", "external"]


def test_a_problem_in_the_check_never_costs_the_transcript(world, monkeypatch):
    monkeypatch.setattr(ms, "missing_stretches", lambda *a: 1 / 0)
    assert [s["text"] for s in world.run(recover_missing_speech=True)["segments"]] == ["one two five", "six"]
