"""
Batch B — sessions never stuck in "processing", locks always released.
"""
import asyncio

import pytest

from agents.conversation_service import ConversationAgentService
from agents.language_service import LanguageAgentService
from pipeline.analysis_pipeline import AnalysisPipeline
from shared.models.requests import ConversationAnalysisRequest, LanguageAnalysisRequest


def run(coro):
    return asyncio.run(coro)


class _BrokenRedis:
    async def set_session_state(self, *a, **k):
        raise ConnectionError("redis down")

    async def set_agent_status(self, *a, **k):
        raise ConnectionError("redis down")


class _Locks:
    def __init__(self):
        self.released = []

    async def acquire(self, session_id, name):
        return "tok"

    async def release(self, session_id, name, token):
        self.released.append((session_id, name, token))


def _pipeline():
    p = AnalysisPipeline.__new__(AnalysisPipeline)
    p._redis_repo = _BrokenRedis()
    return p


def test_set_state_survives_redis_errors():
    from shared.redis_layer import SessionStateRecord
    run(_pipeline()._set_state("s", SessionStateRecord(status="running", current_step="x")))


def test_unexpected_stage_error_fails_the_session(tmp_path):
    p = _pipeline()
    calls = {}

    async def boom(**kw):
        raise RuntimeError("stage exploded")

    async def status(session_id, status, pool=None, **kw):
        calls["status"] = status

    async def webhook(**kw):
        calls["webhook"] = kw["event"]

    p._run_inner = boom
    p._try_update_status = status
    p._fire_webhook = webhook
    media = tmp_path / "upload.mp4"
    media.write_bytes(b"x")

    run(p.run(
        session_id="s1", file_path=str(media), video_path=None, meeting_type="sales_call",
        num_speakers=None, pool=None, org_id="o", user_id="u", retain_media=False,
    ))
    assert calls == {"status": "failed", "webhook": "analysis.failed"}
    assert not media.exists()


@pytest.mark.parametrize("service_cls, request_obj", [
    (LanguageAgentService, LanguageAnalysisRequest(
        segments=[{"speaker": "Speaker_0", "text": "hi", "start_ms": 0, "end_ms": 500}],
        session_id="s2")),
    (ConversationAgentService, ConversationAnalysisRequest(
        segments=[{"speaker": "Speaker_0", "text": "hi", "start_ms": 0, "end_ms": 500}],
        session_id="s2")),
])
def test_lock_released_when_analysis_raises(service_cls, request_obj):
    svc = service_cls.__new__(service_cls)
    svc._lock_manager = _Locks()
    svc._redis_repo = _BrokenRedis()      # first call inside the locked body raises
    with pytest.raises(ConnectionError):
        run(svc.analyse(request_obj))
    assert svc._lock_manager.released == [("s2", svc.name, "tok")]
