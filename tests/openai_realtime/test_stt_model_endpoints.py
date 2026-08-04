"""Unit tests for GET /v1/stt/models and POST /v1/stt/model.

Switching STT preset loads different weights into RAM, so the contract these
tests pin down is mostly about refusing to do it at the wrong moment: never
mid-conversation, never for a model the server can't build, and never leaving
the pipeline without a working transcriber when a load fails.
"""

from __future__ import annotations

import queue
import threading
from queue import Queue
from threading import Event as ThreadingEvent

import pytest
from starlette.testclient import TestClient

from speech_to_speech.api.openai_realtime.pipeline_unit import PipelineUnit, SessionState
from speech_to_speech.api.openai_realtime.service import RealtimeService
from speech_to_speech.api.openai_realtime.websocket_router import create_app
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.messages import Transcription
from speech_to_speech.STT.base_stt_handler import BaseSTTHandler
from speech_to_speech.STT.switchable_stt_handler import SwitchableSTTHandler


class _FakeSTT(BaseSTTHandler):
    def setup(self, name: str) -> None:
        self.name = name

    def process(self, item):
        yield Transcription(text=self.name, language_code="en")


def _switchable(model_id: str = "parakeet-tdt", *, factory=None) -> SwitchableSTTHandler:
    def default_factory(requested: str) -> BaseSTTHandler:
        return _FakeSTT(threading.Event(), queue.Queue(), queue.Queue(), setup_kwargs={"name": requested})

    return SwitchableSTTHandler(
        threading.Event(),
        queue.Queue(),
        queue.Queue(),
        setup_kwargs={"factory": factory or default_factory, "model_id": model_id},
    )


def _unit(index: int, handlers: list) -> PipelineUnit:
    should_listen = ThreadingEvent()
    should_listen.set()
    text_prompt_queue: Queue = Queue()
    return PipelineUnit(
        index=index,
        service=RealtimeService(text_prompt_queue=text_prompt_queue, should_listen=should_listen),
        cancel_scope=CancelScope(),
        should_listen=should_listen,
        response_playing=ThreadingEvent(),
        input_queue=Queue(),
        output_queue=Queue(),
        text_output_queue=Queue(),
        text_prompt_queue=text_prompt_queue,
        handlers=handlers,
    )


@pytest.fixture
def pool():
    return [_unit(0, [_switchable()])]


@pytest.fixture
def client(pool):
    with TestClient(create_app(pool=pool, stop_event=ThreadingEvent())) as c:
        yield c


# ── listing ──────────────────────────────────────────────────────────────────


def test_the_listing_reports_the_loaded_model_and_the_measured_bars(client):
    body = client.get("/v1/stt/models").json()

    assert body["current"] == "parakeet-tdt"
    assert body["switchable"] is True
    assert body["busy"] is False
    assert set(body["presets"]) == {"moonshine-streaming", "parakeet-tdt", "qwen3-asr"}
    parakeet = next(m for m in body["models"] if m["id"] == "parakeet-tdt")
    # The raw figures ship alongside the bar, so the UI can print both.
    assert parakeet["rtfx"] is not None
    assert parakeet["bars"]["speed"] is not None


def test_a_server_on_a_fixed_stt_reports_the_model_as_unswitchable():
    with TestClient(create_app(pool=[_unit(0, [])], stop_event=ThreadingEvent())) as client:
        body = client.get("/v1/stt/models").json()

    assert body["switchable"] is False
    assert body["current"] is None


def test_the_listing_reports_a_busy_pipeline(client, pool):
    pool[0].session = SessionState(session_id="live")

    assert client.get("/v1/stt/models").json()["busy"] is True


# ── switching ────────────────────────────────────────────────────────────────


def test_a_swap_loads_the_requested_model(client, pool):
    resp = client.post("/v1/stt/model", json={"model": "qwen3-asr"})

    assert resp.status_code == 200
    assert resp.json()["current"] == "qwen3-asr"
    assert pool[0].handlers[0].model_id == "qwen3-asr"


def test_every_pipeline_in_the_pool_is_switched_together():
    """A pool where units disagree would transcribe differently per caller."""
    pool = [_unit(0, [_switchable()]), _unit(1, [_switchable()])]
    with TestClient(create_app(pool=pool, stop_event=ThreadingEvent())) as client:
        client.post("/v1/stt/model", json={"model": "moonshine-streaming"})

    assert [u.handlers[0].model_id for u in pool] == ["moonshine-streaming", "moonshine-streaming"]


def test_a_swap_is_refused_while_a_conversation_is_live(client, pool):
    pool[0].session = SessionState(session_id="live")

    resp = client.post("/v1/stt/model", json={"model": "qwen3-asr"})

    assert resp.status_code == 409
    assert "in progress" in resp.json()["error"]
    assert pool[0].handlers[0].model_id == "parakeet-tdt"


def test_an_unknown_model_is_refused_with_the_available_ones(client, pool):
    resp = client.post("/v1/stt/model", json={"model": "whisper-large-v9"})

    assert resp.status_code == 400
    assert "qwen3-asr" in resp.json()["error"]
    assert pool[0].handlers[0].model_id == "parakeet-tdt"


def test_a_comparison_only_model_cannot_be_loaded(client, pool):
    """Granite is in the registry to show its cost, not to be run."""
    resp = client.post("/v1/stt/model", json={"model": "granite-speech"})

    assert resp.status_code == 400
    assert pool[0].handlers[0].model_id == "parakeet-tdt"


def test_a_missing_model_field_is_a_bad_request(client):
    assert client.post("/v1/stt/model", json={}).status_code == 400


def test_a_fixed_stt_server_reports_that_switching_is_unsupported():
    with TestClient(create_app(pool=[_unit(0, [])], stop_event=ThreadingEvent())) as client:
        resp = client.post("/v1/stt/model", json={"model": "qwen3-asr"})

    assert resp.status_code == 501


def test_a_failed_load_reports_the_model_still_serving():
    def factory(model_id: str) -> BaseSTTHandler:
        if model_id == "qwen3-asr":
            raise RuntimeError("out of memory")
        return _FakeSTT(threading.Event(), queue.Queue(), queue.Queue(), setup_kwargs={"name": model_id})

    pool = [_unit(0, [_switchable(factory=factory)])]
    with TestClient(create_app(pool=pool, stop_event=ThreadingEvent())) as client:
        resp = client.post("/v1/stt/model", json={"model": "qwen3-asr"})

    assert resp.status_code == 502
    assert "out of memory" in resp.json()["error"]
    # The previous model keeps transcribing rather than the pipeline going deaf.
    assert resp.json()["current"] == "parakeet-tdt"
    assert pool[0].handlers[0].model_id == "parakeet-tdt"
