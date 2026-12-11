"""
Long stretches by one speaker get timestamps along the way. Seen on a real
6-minute narration: one block, one timestamp.
"""
import pytest

from services.conversation_agent.feature_extractor import ConversationFeatureExtractor
from shared.utils.transcript_split import MAX_PIECE_MS, split_long_segments


def _talk(text, start=0.0, per_word=0.4, pause=0.0, speaker="Speaker_0", **extra):
    """A segment as the transcription clients return it, with a pause after each sentence."""
    words, t = [], start
    for w in text.split():
        words.append({"word": w, "start": round(t, 3), "end": round(t + per_word * 0.9, 3), "confidence": 0.9})
        t += per_word + (pause if w[-1] in ".?!।" else 0)
    return {"speaker": speaker, "start_ms": int(start * 1000), "end_ms": int(words[-1]["end"] * 1000),
            "text": text, "words": words, **extra}


def _narration(sentences=60):
    return _talk(" ".join(f"This is sentence number {i} of the film." for i in range(sentences)), start=1.0, pause=0.3)


def test_a_long_narration_gets_timestamps_and_loses_nothing():
    film = _narration()
    pieces = split_long_segments([film])
    assert len(pieces) > 5
    assert " ".join(p["text"] for p in pieces) == film["text"]
    assert [w for p in pieces for w in p["words"]] == film["words"]
    assert all(p["end_ms"] - p["start_ms"] <= MAX_PIECE_MS for p in pieces)
    assert all(p["text"].endswith(".") for p in pieces)                     # cut between sentences
    assert all(a["end_ms"] <= b["start_ms"] for a, b in zip(pieces, pieces[1:]))
    assert (pieces[0]["start_ms"], pieces[-1]["end_ms"]) == (film["start_ms"], film["end_ms"])


def test_ordinary_turns_are_left_exactly_as_they_were():
    turns = [_talk("Hello there. How are you?"), _talk("Fine, thanks.", start=3, speaker="Speaker_1")]
    assert split_long_segments(turns) == turns


def test_other_fields_and_the_speaker_are_kept():
    pieces = split_long_segments([{**_narration(), "speaker": "Speaker_2", "channel": 1}])
    assert {(p["speaker"], p["channel"]) for p in pieces} == {("Speaker_2", 1)}


def test_one_endless_sentence_is_cut_at_its_pauses():
    run_on = _talk(" ".join(["and"] * 200))
    run_on["words"][95]["end"] -= 0.2                                       # the one audible pause
    pieces = split_long_segments([run_on])
    assert len(pieces) > 2 and " ".join(p["text"] for p in pieces) == run_on["text"]
    assert all(p["end_ms"] - p["start_ms"] <= MAX_PIECE_MS for p in pieces)
    assert any(len(p["words"]) and p["words"][0] is run_on["words"][96] for p in pieces)


def test_hindi_sentences():
    pieces = split_long_segments([_talk(" ".join(["यह एक लंबा वाक्य है।"] * 40), pause=0.3)])
    assert len(pieces) > 2 and all(p["text"].endswith("।") for p in pieces)


@pytest.mark.parametrize("change", [
    {"text": "translated into another language " * 40}, {"words": []}, {"words": None}])
def test_without_matching_word_times_nothing_is_guessed(change):
    segment = {**_narration(), **change}
    assert split_long_segments([segment]) == [segment]


def test_a_conversation_has_the_same_turns_as_before():
    talk = [_narration(40)]
    for i in range(4):
        talk.append(_talk("Right. And what happens next?", start=talk[-1]["end_ms"] / 1000 + 0.3, speaker="Speaker_1"))
        talk.append({**_narration(30), "speaker": "Speaker_0"})
        shift = talk[-2]["end_ms"] / 1000 + 0.3 - 1.0
        talk[-1]["words"] = [{**w, "start": w["start"] + shift, "end": w["end"] + shift} for w in talk[-1]["words"]]
        talk[-1]["start_ms"] += int(shift * 1000)
        talk[-1]["end_ms"] += int(shift * 1000)
    extract = ConversationFeatureExtractor().extract_all
    before, after = extract(talk), extract(split_long_segments(talk))
    assert len(split_long_segments(talk)) > len(talk)
    assert after["per_pair"] == before["per_pair"]
    for key in ("total_turns", "avg_turn_duration_ms"):
        assert after["session"][key] == before["session"][key]
