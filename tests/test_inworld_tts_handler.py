"""Unit tests for the Inworld TTS handler.

Nothing here touches the network: the HTTP transport runs against an
``httpx.MockTransport`` serving real NDJSON, the WebSocket transport runs
against a fake connection, and the handler itself runs against scripted
transports. What is being pinned down is the behaviour a realtime loop depends
on — chunks leaving as they decode, an interruption abandoning the in-flight
request, and a dropped connection never taking the pipeline down with it.
"""

from __future__ import annotations

import base64
import json
import queue
import threading

import httpx
import numpy as np
import pytest
from openai.types.realtime.realtime_response_create_params import RealtimeResponseCreateParams

import speech_to_speech.TTS.inworld_tts_handler as mod
from speech_to_speech.api.openai_realtime.runtime_config import ModelSelection, RuntimeConfig
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.messages import AUDIO_RESPONSE_DONE, EndOfResponse, TTSInput
from speech_to_speech.TTS.inworld_tts_handler import (
    INWORLD_VOICES,
    InworldAuthError,
    InworldTTSHandler,
    _audio_from_payload,
    _InworldHttpTransport,
    _InworldWebSocketTransport,
    _payload_is_final,
    _raise_for_payload_error,
    _strip_wav_header,
)

# ── helpers ──────────────────────────────────────────────────────────────────


def _pcm(*samples: int) -> np.ndarray:
    return np.array(samples, dtype=np.int16)


def _encode(samples: np.ndarray) -> str:
    return base64.b64encode(samples.tobytes()).decode()


def _envelope(samples: np.ndarray) -> dict:
    return {"result": {"audioContent": _encode(samples)}}


class _ScriptedTransport:
    """Stand-in transport that replays a scripted list of outcomes.

    Each entry is either a list of chunks to yield or an exception to raise, so
    a test can describe "fails once, then succeeds" directly. A callable inside a
    chunk list runs between chunks without yielding, which is how a test fires an
    interruption partway through an utterance.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.script: list = []
        self.bodies: list[dict] = []
        self.closed = 0

    def synthesize(self, body):
        self.bodies.append(body)
        outcome = self.script.pop(0) if self.script else []
        if isinstance(outcome, BaseException):
            raise outcome
        for item in outcome:
            if isinstance(item, BaseException):
                raise item
            if callable(item):
                item()
                continue
            yield item

    def close(self):
        self.closed += 1


def _make_handler(monkeypatch, **overrides):
    """Build a handler wired to scripted transports, past warmup."""
    http = _ScriptedTransport("http")
    ws = _ScriptedTransport("ws")
    monkeypatch.setattr(mod, "_InworldHttpTransport", lambda **kw: http)
    monkeypatch.setattr(mod, "_InworldWebSocketTransport", lambda **kw: ws)

    kwargs = dict(api_key="key", blocksize=4)
    kwargs.update(overrides)
    handler = InworldTTSHandler(
        threading.Event(),
        queue.Queue(),
        queue.Queue(),
        setup_args=(threading.Event(),),
        setup_kwargs=kwargs,
    )
    # Forget the warmup turn so tests script only what they care about.
    http.bodies.clear()
    ws.bodies.clear()
    http.closed = 0
    ws.closed = 0
    return handler, http, ws


def _response_with_voice(voice: str) -> RealtimeResponseCreateParams:
    return RealtimeResponseCreateParams.model_validate({"audio": {"output": {"voice": voice}}})


def _drive(handler, text="Hello there.", **tts_input_kwargs):
    out = []
    for chunk in handler.process(TTSInput(text=text, **tts_input_kwargs)):
        out.append(chunk)
    return out


# ── payload decoding ─────────────────────────────────────────────────────────


def test_audio_from_payload_decodes_nested_and_flat_envelopes():
    samples = _pcm(1, -2, 3)
    assert np.array_equal(_audio_from_payload(_envelope(samples)), samples)
    assert np.array_equal(_audio_from_payload({"audioContent": _encode(samples)}), samples)
    assert np.array_equal(_audio_from_payload({"result": {"audio_content": _encode(samples)}}), samples)


def test_audio_from_payload_returns_none_without_audio():
    assert _audio_from_payload({"result": {}}) is None
    assert _audio_from_payload({"result": {"audioContent": ""}}) is None
    assert _audio_from_payload("not a dict") is None


def test_audio_from_payload_drops_an_odd_trailing_byte():
    """A half sample would misalign every sample after it."""
    raw = _pcm(7, 8).tobytes() + b"\x01"
    payload = {"audioContent": base64.b64encode(raw).decode()}

    assert np.array_equal(_audio_from_payload(payload), _pcm(7, 8))


def test_strip_wav_header_removes_a_riff_container():
    pcm = _pcm(4, 5, 6).tobytes()
    wav = b"RIFF" + b"\x00" * 32 + b"data" + len(pcm).to_bytes(4, "little") + pcm

    assert _strip_wav_header(wav) == pcm
    assert _strip_wav_header(pcm) == pcm


def test_raise_for_payload_error_surfaces_in_band_errors():
    with pytest.raises(RuntimeError, match="voice not found"):
        _raise_for_payload_error({"error": {"message": "voice not found"}})
    _raise_for_payload_error({"result": {"audioContent": "AA=="}})  # no error: no raise


def test_payload_is_final_recognises_end_markers():
    assert _payload_is_final({"final": True})
    assert _payload_is_final({"isFinal": True})
    assert _payload_is_final({"type": "end"})
    assert not _payload_is_final({"result": {"audioContent": "AA=="}})
    assert not _payload_is_final({"final": False})


# ── HTTP NDJSON transport ────────────────────────────────────────────────────


def _http_transport(handler_fn):
    transport = _InworldHttpTransport(
        url="https://api.inworld.ai/tts/v1/voice:stream",
        headers={"Authorization": "Basic key"},
        connect_timeout_s=1.0,
        read_timeout_s=1.0,
    )
    transport._client = httpx.Client(transport=httpx.MockTransport(handler_fn))
    return transport


def test_http_transport_streams_ndjson_chunks_in_order():
    payloads = [_envelope(_pcm(1, 2)), _envelope(_pcm(3, 4)), _envelope(_pcm(5, 6))]
    body = "\n".join(json.dumps(p) for p in payloads).encode()
    seen_request = {}

    def respond(request: httpx.Request) -> httpx.Response:
        seen_request["json"] = json.loads(request.content)
        seen_request["auth"] = request.headers["Authorization"]
        return httpx.Response(200, content=body)

    transport = _http_transport(respond)
    chunks = list(transport.synthesize({"text": "hi"}))

    assert [c.tolist() for c in chunks] == [[1, 2], [3, 4], [5, 6]]
    assert seen_request["json"] == {"text": "hi"}
    assert seen_request["auth"] == "Basic key"


def test_http_transport_raises_on_an_error_status():
    transport = _http_transport(lambda request: httpx.Response(401, content=b"bad key"))

    with pytest.raises(RuntimeError, match="401"):
        list(transport.synthesize({"text": "hi"}))


def test_http_transport_stops_pulling_when_the_consumer_walks_away():
    """Barge-in must not keep decoding audio nobody will hear."""
    payloads = [_envelope(_pcm(i, i)) for i in range(1, 21)]
    produced: list[dict] = []

    def body():
        for payload in payloads:
            produced.append(payload)
            yield (json.dumps(payload) + "\n").encode()

    transport = _http_transport(lambda request: httpx.Response(200, content=body()))

    stream = transport.synthesize({"text": "hi"})
    next(stream)
    stream.close()

    assert len(produced) < len(payloads)


# ── WebSocket transport ──────────────────────────────────────────────────────


class _FakeConnection:
    def __init__(self, frames):
        self.frames = list(frames)
        self.sent: list[str] = []
        self.closed = False

    def send(self, message):
        self.sent.append(message)

    def recv(self, timeout=None):
        if not self.frames:
            raise AssertionError("recv() called after the scripted frames ran out")
        frame = self.frames.pop(0)
        if isinstance(frame, BaseException):
            raise frame
        return json.dumps(frame)

    def close(self):
        self.closed = True


def _ws_transport(monkeypatch, frames):
    connection = _FakeConnection(frames)
    monkeypatch.setattr("websockets.sync.client.connect", lambda *a, **k: connection)
    transport = _InworldWebSocketTransport(
        url="wss://api.inworld.ai/tts/v1/voice:websocket",
        headers={"Authorization": "Basic key"},
        connect_timeout_s=1.0,
        read_timeout_s=1.0,
    )
    return transport, connection


def test_ws_transport_sends_the_request_and_streams_until_the_final_frame(monkeypatch):
    frames = [_envelope(_pcm(1, 2)), _envelope(_pcm(3, 4)), {"type": "end"}]
    transport, connection = _ws_transport(monkeypatch, frames)

    chunks = list(transport.synthesize({"text": "hi"}))

    assert [c.tolist() for c in chunks] == [[1, 2], [3, 4]]
    assert json.loads(connection.sent[0]) == {"text": "hi"}
    assert not connection.closed


def test_ws_transport_reuses_one_connection_across_utterances(monkeypatch):
    frames = [_envelope(_pcm(1)), {"type": "end"}, _envelope(_pcm(2)), {"type": "end"}]
    transport, connection = _ws_transport(monkeypatch, frames)

    list(transport.synthesize({"text": "one"}))
    list(transport.synthesize({"text": "two"}))

    assert len(connection.sent) == 2
    assert not connection.closed


def test_ws_transport_treats_an_empty_frame_as_the_terminator(monkeypatch):
    transport, connection = _ws_transport(monkeypatch, [_envelope(_pcm(1)), {"result": {}}])

    chunks = list(transport.synthesize({"text": "hi"}))

    assert [c.tolist() for c in chunks] == [[1]]
    assert not connection.closed


def test_ws_transport_drops_the_socket_when_an_utterance_is_abandoned(monkeypatch):
    """Unread frames from the abandoned turn would be decoded as the next turn's audio."""
    frames = [_envelope(_pcm(1)), _envelope(_pcm(2)), {"type": "end"}]
    transport, connection = _ws_transport(monkeypatch, frames)

    stream = transport.synthesize({"text": "hi"})
    next(stream)
    stream.close()

    assert connection.closed
    assert transport._connection is None


def test_ws_transport_reconnects_after_a_drop(monkeypatch):
    connections = [_FakeConnection([RuntimeError("socket died")]), _FakeConnection([{"type": "end"}])]
    monkeypatch.setattr("websockets.sync.client.connect", lambda *a, **k: connections.pop(0))
    transport = _InworldWebSocketTransport(
        url="wss://x/tts/v1/voice:websocket", headers={}, connect_timeout_s=1.0, read_timeout_s=1.0
    )

    with pytest.raises(RuntimeError, match="socket died"):
        list(transport.synthesize({"text": "one"}))
    list(transport.synthesize({"text": "two"}))

    assert connections == []


# ── handler behaviour ────────────────────────────────────────────────────────


def test_process_emits_fixed_size_blocks_with_a_padded_tail(monkeypatch):
    handler, _http, ws = _make_handler(monkeypatch, blocksize=4)
    ws.script = [[_pcm(*range(1, 11))]]

    chunks = _drive(handler)

    assert [c.tolist() for c in chunks] == [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 0, 0]]


def test_process_builds_the_expected_synthesize_request(monkeypatch):
    handler, _http, ws = _make_handler(
        monkeypatch, model_id="inworld-tts-1.5-max", voice_id="Mark", temperature=0.5, sample_rate=16000
    )
    ws.script = [[_pcm(1, 2, 3, 4)]]

    _drive(handler, "Bonjour.", language_code="fr")

    assert ws.bodies[0] == {
        "text": "Bonjour.",
        "voiceId": "Mark",
        "modelId": "inworld-tts-1.5-max",
        "audioConfig": {"audioEncoding": "LINEAR16", "sampleRateHertz": 16000},
        "temperature": 0.5,
        "deliveryMode": "BALANCED",
        "applyTextNormalization": "ON",
        "language": "fr-FR",
    }


def test_cancellation_stops_emitting_mid_utterance(monkeypatch):
    cancel_scope = CancelScope()
    handler, _http, ws = _make_handler(monkeypatch, blocksize=2, cancel_scope=cancel_scope)

    # The callable fires between chunks: the client barges in mid-utterance.
    ws.script = [[_pcm(1, 2), cancel_scope.cancel, _pcm(3, 4), _pcm(5, 6)]]

    chunks = _drive(handler)

    assert [c.tolist() for c in chunks] == [[1, 2]]


def test_websocket_failure_falls_back_to_http_and_stays_there(monkeypatch):
    handler, http, ws = _make_handler(monkeypatch, transport="auto", max_retries=0)
    ws.script = [RuntimeError("no route to host")]
    http.script = [[_pcm(1, 2, 3, 4)], [_pcm(5, 6, 7, 8)]]

    first = _drive(handler)
    second = _drive(handler)

    assert [c.tolist() for c in first] == [[1, 2, 3, 4]]
    assert [c.tolist() for c in second] == [[5, 6, 7, 8]]
    assert handler._ws_disabled is True
    # The second turn never paid the WebSocket connect timeout again.
    assert len(ws.bodies) == 1


def test_a_failed_attempt_is_retried_on_a_fresh_connection(monkeypatch):
    handler, _http, ws = _make_handler(monkeypatch, transport="ws", max_retries=1)
    ws.script = [RuntimeError("connection reset"), [_pcm(1, 2, 3, 4)]]

    chunks = _drive(handler)

    assert [c.tolist() for c in chunks] == [[1, 2, 3, 4]]
    assert ws.closed >= 1


def test_a_failure_after_audio_has_shipped_is_not_replayed(monkeypatch):
    """Retrying mid-utterance would speak the opening words twice."""
    handler, _http, ws = _make_handler(monkeypatch, transport="ws", max_retries=2, blocksize=2)
    ws.script = [[_pcm(1, 2), RuntimeError("stream died")], [_pcm(9, 9)]]

    chunks = _drive(handler)

    assert [c.tolist() for c in chunks] == [[1, 2]]
    assert len(ws.bodies) == 1


def test_a_dead_backend_ends_the_turn_without_raising(monkeypatch):
    """A TTS outage must not kill the handler thread."""
    handler, http, ws = _make_handler(monkeypatch, transport="auto", max_retries=1)
    ws.script = [RuntimeError("down"), RuntimeError("down")]
    http.script = [RuntimeError("down"), RuntimeError("down")]

    assert _drive(handler) == []


def test_end_of_response_is_forwarded(monkeypatch):
    handler, _http, _ws = _make_handler(monkeypatch)

    assert list(handler.process(EndOfResponse())) == [AUDIO_RESPONSE_DONE]


# ── voice selection ──────────────────────────────────────────────────────────


def test_session_voice_override_is_applied_case_insensitively(monkeypatch):
    handler, _http, _ws = _make_handler(monkeypatch, voice_id="Ashley")

    handler._apply_session_voice_override(None, _response_with_voice("mark"))

    assert handler.voice_id == "Mark"


def test_unknown_session_voice_is_ignored(monkeypatch):
    handler, _http, _ws = _make_handler(monkeypatch, voice_id="Ashley")

    handler._apply_session_voice_override(None, _response_with_voice("alloy"))

    assert handler.voice_id == "Ashley"


def test_on_session_end_restores_the_configured_voice(monkeypatch):
    handler, _http, _ws = _make_handler(monkeypatch, voice_id="Ashley")
    handler.voice_id = "Priya"

    handler.on_session_end()

    assert handler.voice_id == "Ashley"


def test_every_advertised_voice_round_trips():
    for voice in INWORLD_VOICES:
        assert InworldTTSHandler._normalize_voice(voice.lower()) == voice


# ── resampling ───────────────────────────────────────────────────────────────


def test_a_non_pipeline_sample_rate_is_resampled_to_16k(monkeypatch):
    handler, _http, ws = _make_handler(monkeypatch, sample_rate=24000, blocksize=8)
    # 24 samples at 24 kHz is 1 ms of audio, which is 16 samples at 16 kHz.
    ws.script = [[np.zeros(24, dtype=np.int16)]]

    chunks = _drive(handler)

    assert sum(len(c) for c in chunks) == 16
    assert all(c.dtype == np.int16 for c in chunks)


def test_the_pipeline_sample_rate_is_passed_through_untouched(monkeypatch):
    handler, _http, ws = _make_handler(monkeypatch, sample_rate=16000, blocksize=4)
    ws.script = [[_pcm(1, 2, 3, 4)]]

    assert [c.tolist() for c in _drive(handler)] == [[1, 2, 3, 4]]


# ── configuration ────────────────────────────────────────────────────────────


def test_missing_api_key_fails_fast_with_an_actionable_message(monkeypatch):
    monkeypatch.delenv("INWORLD_API_KEY", raising=False)
    with pytest.raises(InworldAuthError, match="INWORLD_API_KEY"):
        _make_handler(monkeypatch, api_key=None)


def test_api_key_falls_back_to_the_environment(monkeypatch):
    monkeypatch.setenv("INWORLD_API_KEY", "from-env")
    handler, _http, _ws = _make_handler(monkeypatch, api_key=None)

    assert handler.api_key == "from-env"


def test_an_unknown_transport_is_rejected(monkeypatch):
    with pytest.raises(ValueError, match="inworld_tts_transport"):
        _make_handler(monkeypatch, transport="carrier-pigeon")


def test_the_websocket_url_is_derived_from_the_base_url():
    assert InworldTTSHandler._derive_ws_url("https://api.inworld.ai") == "wss://api.inworld.ai/tts/v1/voice:websocket"
    assert InworldTTSHandler._derive_ws_url("http://localhost:8080/") == "ws://localhost:8080/tts/v1/voice:websocket"


def test_bcp47_mapping():
    assert InworldTTSHandler._to_bcp47("en") == "en-US"
    assert InworldTTSHandler._to_bcp47("pt-PT") == "pt-PT"  # already regional
    assert InworldTTSHandler._to_bcp47("auto") is None
    assert InworldTTSHandler._to_bcp47(None) is None


# ── session model selection ──────────────────────────────────────────────────
# The Settings window changes the Inworld model mid-conversation, so it is read
# per utterance from the session's `s2s` block rather than latched at connect.


def _runtime_config(**selection):
    return RuntimeConfig(models=ModelSelection(**selection))


def test_the_session_model_is_adopted_for_the_next_utterance(monkeypatch):
    handler, _http, _ws = _make_handler(monkeypatch, model_id="inworld-tts-1.5-mini")

    handler._apply_session_overrides(_runtime_config(tts_model="inworld-tts-1.5-max"))

    assert handler.model_id == "inworld-tts-1.5-max"
    assert handler._build_request("hi", None)["modelId"] == "inworld-tts-1.5-max"


def test_an_unknown_session_model_is_ignored_rather_than_sent(monkeypatch):
    handler, _http, _ws = _make_handler(monkeypatch, model_id="inworld-tts-1.5-mini")

    handler._apply_session_overrides(_runtime_config(tts_model="some-other-vendor-tts"))

    assert handler.model_id == "inworld-tts-1.5-mini"


def test_the_voice_can_also_arrive_in_the_vendor_block(monkeypatch):
    """Clients that configure everything in one block shouldn't have to split it."""
    handler, _http, _ws = _make_handler(monkeypatch, voice_id="Ashley")

    handler._apply_session_overrides(_runtime_config(tts_voice="priya"))

    assert handler.voice_id == "Priya"


def test_the_standard_voice_field_wins_over_the_vendor_block(monkeypatch):
    handler, _http, _ws = _make_handler(monkeypatch, voice_id="Ashley")
    config = _runtime_config(tts_voice="Priya")
    config.session.audio.output.voice = "Mark"

    handler._apply_session_overrides(config)

    assert handler.voice_id == "Mark"


def test_on_session_end_restores_the_configured_model(monkeypatch):
    handler, _http, _ws = _make_handler(monkeypatch, model_id="inworld-tts-1.5-mini")
    handler._apply_session_overrides(_runtime_config(tts_model="inworld-tts-2"))

    handler.on_session_end()

    assert handler.model_id == "inworld-tts-1.5-mini"
