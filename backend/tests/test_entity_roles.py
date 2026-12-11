"""
People's roles come from the meeting type. Seen on a real run: colleagues in an
internal meeting were labelled seller and prospect.
"""
import asyncio
import json

import pytest

import shared.utils.llm_client as llm
from services.language_agent.entity_extractor import EntityExtractor
from shared.config.content_types import CONTENT_TYPE_CONFIG

SEGMENTS = [
    {"speaker": "Speaker_0", "text": "Good morning Sarah, let's go through the launch plan.", "start_ms": 0, "end_ms": 5000},
    {"speaker": "Speaker_1", "text": "Good morning Tom. The payment page is not ready.", "start_ms": 5000, "end_ms": 60000},
]


def _extract(monkeypatch, content_type, roles):
    """Run the extractor with the model answering `roles`. Returns (roles kept, prompt sent)."""
    sent = {}

    async def acomplete(**kw):
        sent.update(kw)
        return json.dumps({"people": [{"name": f"P{i}", "role": r} for i, r in enumerate(roles)],
                           "topics": [{"name": "a", "start_ms": 0, "end_ms": 9}, {"name": "b", "start_ms": 9, "end_ms": 99}]})
    monkeypatch.setattr(llm, "acomplete", acomplete)
    monkeypatch.setattr(llm, "is_configured", lambda: True)
    result = asyncio.run(EntityExtractor().extract(SEGMENTS, content_type))
    return [p["role"] for p in result["people"]], sent["user_prompt"]


@pytest.mark.parametrize("content_type", ["internal", "client_meeting", "interview", "podcast", "debate", "meeting",
                                          "lecture", "something_new"])
def test_only_sales_calls_have_sellers_and_prospects(monkeypatch, content_type):
    kept, prompt = _extract(monkeypatch, content_type, ["seller", "Prospect"])
    assert kept == ["participant", "participant"]                          # whatever the model says
    assert "seller|" not in prompt and "prospect" not in prompt.lower()


@pytest.mark.parametrize("content_type, answered, kept", [
    ("sales_call", ["Seller", "prospect"], ["seller", "prospect"]),
    ("internal", ["facilitator", "participant"], ["facilitator", "participant"]),
    ("client_meeting", ["Account Manager", "client"], ["account manager", "client"]),
    ("interview", ["interviewer", "candidate"], ["interviewer", "candidate"]),
    ("interrogation_video", ["interrogator", "suspect"], ["interrogator", "suspect"]),
    ("internal", [None, "", "boss"], ["participant"] * 3),
])
def test_each_meeting_type_keeps_its_own_roles(monkeypatch, content_type, answered, kept):
    assert _extract(monkeypatch, content_type, answered)[0] == kept


def test_the_example_phases_suit_the_meeting_type(monkeypatch):
    _, prompt = _extract(monkeypatch, "internal", [])
    assert "Pitch" not in prompt and "objection\"" not in prompt and '"end_ms": 60000' in prompt
    assert "Pitch" in _extract(monkeypatch, "sales_call", [])[1]


def test_every_type_explains_its_roles():
    assert all(c["role_guide"] and c["roles"] for c in CONTENT_TYPE_CONFIG.values())
