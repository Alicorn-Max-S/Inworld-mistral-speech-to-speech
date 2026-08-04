"""
Inworld TTS Handler

Network-backed streaming text-to-speech against the Inworld TTS API.

Two transports are supported and share one request/response schema:

* ``ws``   — a persistent bidirectional WebSocket (``wss://…/tts/v1/voice:websocket``).
  One ``SynthesizeRequest`` frame goes out per utterance and chunked audio frames
  come back. Reusing the socket across turns removes the TLS + HTTP handshake
  from the critical path, which is where most of the first-audio latency lives.
* ``http`` — ``POST https://api.inworld.ai/tts/v1/voice:stream``, whose response is
  NDJSON: one JSON object per line, each carrying a base64 LINEAR16 chunk.

``auto`` (the default) prefers the WebSocket and falls back to HTTP if the socket
cannot be established, so a network or endpoint problem degrades latency instead
of breaking the pipeline.

Audio is requested as LINEAR16 at 16 kHz, which is the pipeline's rate, so the
common path does no resampling at all. Any other configured rate is resampled
locally before the audio is handed downstream.
"""

from __future__ import annotations

import base64
import json
import logging
import os
from abc import ABC, abstractmethod
from threading import Event
from time import perf_counter
from typing import Any, Iterator, Optional
from urllib.parse import urlsplit, urlunsplit

import httpx
import numpy as np
from openai.types.realtime.realtime_response_create_params import RealtimeResponseCreateParams
from rich.console import Console

from speech_to_speech.api.openai_realtime.runtime_config import RuntimeConfig
from speech_to_speech.baseHandler import BaseHandler
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.control import SESSION_END, is_control_message
from speech_to_speech.pipeline.handler_types import TTSIn, TTSOut
from speech_to_speech.pipeline.messages import AUDIO_RESPONSE_DONE, PIPELINE_END, EndOfResponse, TTSInput
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker

logger = logging.getLogger(__name__)
console = Console()

PIPELINE_SR = 16000

DEFAULT_BASE_URL = "https://api.inworld.ai"
HTTP_STREAM_PATH = "/tts/v1/voice:stream"
WS_PATH = "/tts/v1/voice:websocket"

DEFAULT_MODEL_ID = "inworld-tts-1.5-mini"
DEFAULT_VOICE_ID = "Ashley"

VALID_TRANSPORTS = ("auto", "ws", "http")
VALID_DELIVERY_MODES = ("STABLE", "BALANCED", "CREATIVE")
VALID_TEXT_NORMALIZATION = ("ON", "OFF", "AUTO")

# Vendor-published latency is P90 over the full stack, so it is only meaningful as
# a relative ordering between the models — it is not a local measurement.
INWORLD_MODELS: dict[str, dict[str, Any]] = {
    "inworld-tts-1.5-mini": {"size": "1B", "vendor_p90_latency_ms": 130, "languages": 15},
    "inworld-tts-1.5-max": {"size": "8B", "vendor_p90_latency_ms": 250, "languages": 15},
    "inworld-tts-2": {"size": "research preview", "vendor_p90_latency_ms": 250, "languages": 15},
}

# Hardcoded on purpose: Inworld deprecated and removed the List Voices endpoint on
# 1 Jul 2026, so there is nothing left to enumerate at runtime.
INWORLD_VOICES: tuple[str, ...] = (
    "Alex",
    "Ashley",
    "Craig",
    "Deborah",
    "Dennis",
    "Dominus",
    "Edward",
    "Elizabeth",
    "Hades",
    "Heitor",
    "Julia",
    "Maitê",
    "Mark",
    "Olivia",
    "Pixie",
    "Priya",
    "Ronald",
    "Sarah",
    "Shaun",
    "Theodore",
    "Timothy",
    "Wendy",
)

_VOICES_BY_LOWER = {voice.lower(): voice for voice in INWORLD_VOICES}

# Inworld expects BCP-47 language tags; the pipeline's STT reports bare ISO-639-1
# codes. Anything already carrying a region subtag is passed through untouched.
LANGUAGE_TO_BCP47 = {
    "en": "en-US",
    "es": "es-ES",
    "fr": "fr-FR",
    "de": "de-DE",
    "it": "it-IT",
    "pt": "pt-BR",
    "pl": "pl-PL",
    "nl": "nl-NL",
    "ja": "ja-JP",
    "ko": "ko-KR",
    "zh": "zh-CN",
    "hi": "hi-IN",
    "ru": "ru-RU",
    "ar": "ar-SA",
    "tr": "tr-TR",
}


class InworldAuthError(RuntimeError):
    """Raised when no Inworld API key is configured."""


# ── payload helpers ───────────────────────────────────────────────────────────


def _strip_wav_header(raw: bytes) -> bytes:
    """Return the PCM payload of *raw*, dropping a RIFF/WAVE header if present.

    Inworld's LINEAR16 stream is raw PCM, but the first frame of a synthesis can
    carry a WAV header. Feeding those 44-odd header bytes into the pipeline as
    samples produces an audible click at the start of every utterance.
    """
    if not raw.startswith(b"RIFF"):
        return raw
    marker = raw.find(b"data")
    if marker == -1 or len(raw) < marker + 8:
        return b""
    return raw[marker + 8 :]


def _audio_from_payload(payload: Any) -> np.ndarray | None:
    """Extract the int16 samples from one Inworld stream envelope.

    Envelopes nest the chunk under ``result`` and may use either the camelCase or
    the snake_case spelling depending on how the request was serialised, so both
    are accepted at either level.
    """
    if not isinstance(payload, dict):
        return None

    encoded: Any = None
    for container in (payload.get("result"), payload):
        if not isinstance(container, dict):
            continue
        encoded = container.get("audioContent") or container.get("audio_content")
        if encoded:
            break

    if not encoded or not isinstance(encoded, str):
        return None

    raw = _strip_wav_header(base64.b64decode(encoded))
    if not raw:
        return None
    # An odd trailing byte would misalign every following sample; drop it.
    if len(raw) % 2:
        raw = raw[:-1]
    return np.frombuffer(raw, dtype=np.int16)


def _raise_for_payload_error(payload: Any) -> None:
    """Surface an in-band Inworld error as an exception.

    A streamed error arrives as an ordinary envelope rather than a transport
    failure, so without this the turn would silently produce no audio.
    """
    if not isinstance(payload, dict):
        return
    error = payload.get("error")
    if not error:
        return
    if isinstance(error, dict):
        message = error.get("message") or json.dumps(error)
    else:
        message = str(error)
    raise RuntimeError(f"Inworld TTS error: {message}")


def _payload_is_final(payload: Any) -> bool:
    """Whether this envelope terminates the current utterance.

    The HTTP stream ends by closing the response body, but a reused WebSocket has
    to be told where one utterance stops, so several end-of-turn spellings are
    accepted.
    """
    if not isinstance(payload, dict):
        return False
    for key in ("final", "isFinal", "is_final", "done", "end", "endOfStream", "end_of_stream"):
        if payload.get(key) is True:
            return True
    message_type = payload.get("type") or payload.get("event")
    if isinstance(message_type, str) and message_type.lower() in ("end", "done", "finished", "complete"):
        return True
    return False


# ── transports ────────────────────────────────────────────────────────────────


class _InworldTransport(ABC):
    """One way of getting a ``SynthesizeRequest`` to Inworld and audio back."""

    name: str

    @abstractmethod
    def synthesize(self, body: dict[str, Any]) -> Iterator[np.ndarray]:
        """Yield int16 chunks at the requested sample rate until the utterance ends."""
        ...

    def close(self) -> None:
        """Release any held connection. Must be safe to call repeatedly."""


class _InworldHttpTransport(_InworldTransport):
    """NDJSON streaming over ``POST /tts/v1/voice:stream``."""

    name = "http"

    def __init__(
        self,
        url: str,
        headers: dict[str, str],
        connect_timeout_s: float,
        read_timeout_s: float,
    ) -> None:
        self._url = url
        self._headers = headers
        self._client = httpx.Client(
            timeout=httpx.Timeout(read_timeout_s, connect=connect_timeout_s),
        )

    def synthesize(self, body: dict[str, Any]) -> Iterator[np.ndarray]:
        # Leaving the `with` block — including when the consumer abandons this
        # generator on barge-in — closes the response and drops the connection,
        # so no orphaned audio is decoded after an interruption.
        with self._client.stream("POST", self._url, json=body, headers=self._headers) as response:
            if response.status_code >= 400:
                response.read()
                raise RuntimeError(f"Inworld TTS HTTP {response.status_code}: {response.text[:500]}")
            for line in response.iter_lines():
                if not line.strip():
                    continue
                payload = json.loads(line)
                _raise_for_payload_error(payload)
                if _payload_is_final(payload):
                    break
                audio = _audio_from_payload(payload)
                if audio is not None and audio.size:
                    yield audio

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass


class _InworldWebSocketTransport(_InworldTransport):
    """Persistent bidirectional WebSocket, reconnecting lazily when dropped."""

    name = "ws"

    def __init__(
        self,
        url: str,
        headers: dict[str, str],
        connect_timeout_s: float,
        read_timeout_s: float,
    ) -> None:
        self._url = url
        self._headers = headers
        self._connect_timeout_s = connect_timeout_s
        self._read_timeout_s = read_timeout_s
        self._connection: Any = None

    def connect(self) -> None:
        """Open the socket if it is not already up."""
        if self._connection is not None:
            return
        try:
            from websockets.sync.client import connect
        except ImportError as e:  # pragma: no cover - websockets is a hard dependency
            raise ImportError(
                "The Inworld WebSocket transport requires the 'websockets' package. "
                "Install it with: pip install websockets"
            ) from e

        self._connection = connect(
            self._url,
            additional_headers=self._headers,
            open_timeout=self._connect_timeout_s,
            max_size=None,
        )
        logger.debug("Inworld WebSocket connected: %s", self._url)

    def synthesize(self, body: dict[str, Any]) -> Iterator[np.ndarray]:
        self.connect()
        connection = self._connection
        connection.send(json.dumps(body))

        completed = False
        try:
            while True:
                message = connection.recv(timeout=self._read_timeout_s)
                if isinstance(message, (bytes, bytearray)):
                    message = message.decode("utf-8")
                payload = json.loads(message)
                _raise_for_payload_error(payload)
                if _payload_is_final(payload):
                    completed = True
                    break
                audio = _audio_from_payload(payload)
                if audio is None or not audio.size:
                    # No audio and no explicit end marker: treat the empty frame as
                    # the terminator rather than blocking until the read timeout.
                    completed = True
                    break
                yield audio
        finally:
            if not completed:
                # The utterance was abandoned (barge-in) or failed mid-stream. Frames
                # for it are still queued on the socket and would be decoded as the
                # next turn's audio, so the connection is dropped instead of reused.
                self.close()

    def close(self) -> None:
        connection, self._connection = self._connection, None
        if connection is None:
            return
        try:
            connection.close()
        except Exception:
            pass


class InworldTTSHandler(BaseHandler[TTSIn, TTSOut]):
    """Streams speech from the Inworld TTS API into the pipeline.

    Chunks are emitted downstream as they decode — a whole utterance is never
    buffered — and an interruption abandons the in-flight request immediately.
    """

    def setup(
        self,
        should_listen: Event,
        api_key: Optional[str] = None,
        model_id: str = DEFAULT_MODEL_ID,
        voice_id: str = DEFAULT_VOICE_ID,
        temperature: float = 0.8,
        sample_rate: int = PIPELINE_SR,
        transport: str = "auto",
        base_url: str = DEFAULT_BASE_URL,
        ws_url: Optional[str] = None,
        delivery_mode: str = "BALANCED",
        apply_text_normalization: str = "ON",
        connect_timeout_s: float = 5.0,
        read_timeout_s: float = 30.0,
        max_retries: int = 2,
        blocksize: int = 512,
        gen_kwargs: dict[str, Any] | None = None,
        cancel_scope: CancelScope | None = None,
        speculative_turns: SpeculativeTurnTracker | None = None,
    ) -> None:
        self.should_listen = should_listen
        self.cancel_scope = cancel_scope
        self.speculative_turns = speculative_turns

        self.api_key = self._resolve_api_key(api_key)
        self.model_id = model_id or DEFAULT_MODEL_ID
        self.voice_id = self._normalize_voice(voice_id) or DEFAULT_VOICE_ID
        self.temperature = float(temperature)
        self.sample_rate = int(sample_rate)
        self.transport_preference = self._validate_choice(transport, VALID_TRANSPORTS, "inworld_tts_transport")
        self.delivery_mode = self._validate_choice(
            delivery_mode, VALID_DELIVERY_MODES, "inworld_tts_delivery_mode", upper=True
        )
        self.apply_text_normalization = self._validate_choice(
            apply_text_normalization, VALID_TEXT_NORMALIZATION, "inworld_tts_apply_text_normalization", upper=True
        )
        self.max_retries = max(0, int(max_retries))
        self.blocksize = max(1, int(blocksize))
        self.gen_kwargs = dict(gen_kwargs or {})

        if self.model_id not in INWORLD_MODELS:
            logger.warning(
                "Unknown Inworld model id %r; sending it anyway. Known ids: %s",
                self.model_id,
                ", ".join(INWORLD_MODELS),
            )

        headers = {
            # Inworld issues the key already base64-encoded, so it is sent verbatim.
            "Authorization": f"Basic {self.api_key}",
            "Content-Type": "application/json",
        }
        self._http = _InworldHttpTransport(
            url=base_url.rstrip("/") + HTTP_STREAM_PATH,
            headers=headers,
            connect_timeout_s=connect_timeout_s,
            read_timeout_s=read_timeout_s,
        )
        self._ws: _InworldWebSocketTransport | None = None
        if self.transport_preference in ("auto", "ws"):
            self._ws = _InworldWebSocketTransport(
                url=ws_url or self._derive_ws_url(base_url),
                headers=headers,
                connect_timeout_s=connect_timeout_s,
                read_timeout_s=read_timeout_s,
            )
        self._ws_disabled = False

        self._initial_voice_id = self.voice_id
        self._initial_model_id = self.model_id

        logger.info(
            "Inworld TTS ready: model=%s voice=%s %dHz transport=%s",
            self.model_id,
            self.voice_id,
            self.sample_rate,
            self.transport_preference,
        )
        self.warmup()

    # ── configuration ─────────────────────────────────────────────────────────

    @staticmethod
    def _resolve_api_key(api_key: Optional[str]) -> str:
        """Resolve the key from the flag then the environment, failing loudly.

        A missing key must stop startup: left to surface later it would appear as
        an opaque 401 in the middle of a conversation.
        """
        resolved = (api_key or os.environ.get("INWORLD_API_KEY") or "").strip()
        if not resolved:
            raise InworldAuthError(
                "No Inworld API key configured. Set INWORLD_API_KEY in the environment (or a .env file), "
                "or pass --inworld_tts_api_key. The key is issued already base64-encoded and is sent "
                "verbatim as 'Authorization: Basic <key>'."
            )
        return resolved

    @staticmethod
    def _validate_choice(value: Any, allowed: tuple[str, ...], flag: str, upper: bool = False) -> str:
        normalized = str(value or "").strip()
        normalized = normalized.upper() if upper else normalized.lower()
        if normalized not in allowed:
            raise ValueError(f"Unsupported {flag} value {value!r}. Supported values: {', '.join(allowed)}")
        return normalized

    @staticmethod
    def _normalize_voice(voice: Optional[str]) -> Optional[str]:
        """Map a voice name onto its canonical spelling, or None if unknown."""
        if not voice:
            return None
        return _VOICES_BY_LOWER.get(str(voice).strip().lower())

    @staticmethod
    def _derive_ws_url(base_url: str) -> str:
        parts = urlsplit(base_url.rstrip("/"))
        scheme = "wss" if parts.scheme in ("https", "wss") else "ws"
        return urlunsplit((scheme, parts.netloc, WS_PATH, "", ""))

    @staticmethod
    def _to_bcp47(language_code: Optional[str]) -> Optional[str]:
        if not language_code:
            return None
        normalized = str(language_code).strip().replace("_", "-")
        if not normalized or normalized.lower() == "auto":
            return None
        if "-" in normalized:
            return normalized
        return LANGUAGE_TO_BCP47.get(normalized.lower(), normalized)

    def _build_request(self, text: str, language_code: Optional[str]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "text": text,
            "voiceId": self.voice_id,
            "modelId": self.model_id,
            "audioConfig": {
                "audioEncoding": "LINEAR16",
                "sampleRateHertz": self.sample_rate,
            },
            "temperature": self.temperature,
            "deliveryMode": self.delivery_mode,
            "applyTextNormalization": self.apply_text_normalization,
        }
        language = self._to_bcp47(language_code)
        if language:
            body["language"] = language
        body.update(self.gen_kwargs)
        return body

    # ── session overrides ─────────────────────────────────────────────────────

    def _apply_session_overrides(
        self,
        runtime_config: RuntimeConfig | None = None,
        response: RealtimeResponseCreateParams | None = None,
    ) -> None:
        """Adopt the voice and model the client selected for this session.

        Read per utterance rather than latched at connect, so changing either in
        the Settings window takes effect on the next response with no reconnect.
        """
        self._apply_session_voice_override(runtime_config, response)
        self._apply_session_model_override(runtime_config)

    def _apply_session_voice_override(
        self,
        runtime_config: RuntimeConfig | None = None,
        response: RealtimeResponseCreateParams | None = None,
    ) -> None:
        """Adopt the voice the client selected for this session or response."""
        session_voice: Optional[str] = None
        if response and response.audio and response.audio.output and response.audio.output.voice:
            session_voice = str(response.audio.output.voice)
        if not session_voice and runtime_config is not None:
            audio = runtime_config.session.audio
            output = audio.output if audio is not None else None
            voice = output.voice if output is not None else None
            session_voice = str(voice) if voice else None
        # Fall back to the vendor-namespaced block for clients that configure
        # everything there instead of through the standard voice field.
        if not session_voice and runtime_config is not None and runtime_config.models.tts_voice:
            session_voice = runtime_config.models.tts_voice
        if not session_voice:
            return

        resolved = self._normalize_voice(session_voice)
        if resolved is None:
            logger.warning(
                "Ignoring Inworld session voice override %r: not a known Inworld voice. Supported voices: %s",
                session_voice,
                ", ".join(INWORLD_VOICES),
            )
            return
        self.voice_id = resolved

    def _apply_session_model_override(self, runtime_config: RuntimeConfig | None = None) -> None:
        """Adopt the Inworld model the client picked, if it is one we know."""
        if runtime_config is None:
            return
        requested = runtime_config.models.tts_model
        if not requested or requested == self.model_id:
            return

        if requested not in INWORLD_MODELS:
            logger.warning(
                "Ignoring Inworld session model override %r: not a known Inworld model. Supported models: %s",
                requested,
                ", ".join(INWORLD_MODELS),
            )
            return
        logger.info("Inworld TTS model for this session: %s", requested)
        self.model_id = requested

    # ── synthesis ─────────────────────────────────────────────────────────────

    def _transports(self) -> list[_InworldTransport]:
        """Transports to try for one utterance, in preference order."""
        if self.transport_preference == "http":
            return [self._http]
        if self._ws is None or self._ws_disabled:
            return [self._http]
        if self.transport_preference == "ws":
            return [self._ws]
        return [self._ws, self._http]

    def _synthesize(self, text: str, language_code: Optional[str]) -> Iterator[np.ndarray]:
        """Yield int16 chunks for *text*, retrying on a fresh connection if needed.

        A retry is only attempted while nothing has been emitted yet — once audio
        has reached the client, replaying the utterance would duplicate speech.
        """
        body = self._build_request(text, language_code)
        attempts = self.max_retries + 1
        last_error: Exception | None = None

        for transport in self._transports():
            for attempt in range(attempts):
                emitted = False
                try:
                    for chunk in transport.synthesize(body):
                        emitted = True
                        yield chunk
                    return
                except Exception as e:
                    last_error = e
                    transport.close()
                    if emitted:
                        logger.error(
                            "Inworld TTS stream failed mid-utterance over %s: %s", transport.name, e, exc_info=True
                        )
                        return
                    logger.warning(
                        "Inworld TTS synthesis over %s failed (attempt %d/%d): %s",
                        transport.name,
                        attempt + 1,
                        attempts,
                        e,
                    )
            if transport is self._ws and self.transport_preference == "auto":
                # Stop paying the connect timeout on every turn once the socket has
                # proven unreachable; HTTP carries the rest of the process.
                self._ws_disabled = True
                logger.warning("Inworld WebSocket unavailable; falling back to the HTTP NDJSON transport")

        if last_error is not None:
            logger.error("Inworld TTS synthesis gave up after all transports failed: %s", last_error)

    def _resample_to_pipeline_sr(self, audio: np.ndarray) -> np.ndarray:
        if self.sample_rate == PIPELINE_SR:
            return audio
        from scipy.signal import resample_poly

        gcd = int(np.gcd(PIPELINE_SR, self.sample_rate))
        resampled = resample_poly(audio.astype(np.float32), up=PIPELINE_SR // gcd, down=self.sample_rate // gcd)
        return np.clip(resampled, -32768, 32767).astype(np.int16)

    def _stream_blocks(self, text: str, language_code: Optional[str]) -> Iterator[np.ndarray]:
        """Emit fixed-size int16 blocks at the pipeline rate, logging TTFA and RTF."""
        cancel_gen = self.cancel_scope.generation if self.cancel_scope else None
        start = perf_counter()
        total_samples = 0
        first_chunk = True
        leftover = np.array([], dtype=np.int16)

        for audio_chunk in self._synthesize(text, language_code):
            if cancel_gen is not None and self.cancel_scope is not None and self.cancel_scope.is_stale(cancel_gen):
                # Abandoning the generator closes the HTTP response / drops the
                # WebSocket, so no further audio is pulled from Inworld.
                logger.info("TTS generation cancelled (interruption)")
                return

            if first_chunk:
                logger.info("Inworld TTS TTFA: %.2fs (%s)", perf_counter() - start, self.model_id)
                first_chunk = False

            audio_chunk = self._resample_to_pipeline_sr(audio_chunk)
            audio_chunk = np.concatenate([leftover, audio_chunk])

            n = (len(audio_chunk) // self.blocksize) * self.blocksize
            for i in range(0, n, self.blocksize):
                yield audio_chunk[i : i + self.blocksize]
                total_samples += self.blocksize
            leftover = audio_chunk[n:]

        if len(leftover) > 0:
            yield np.pad(leftover, (0, self.blocksize - len(leftover)))
            total_samples += len(leftover)

        generation_time = perf_counter() - start
        audio_duration = total_samples / PIPELINE_SR
        rtf = audio_duration / generation_time if generation_time > 0 else 0
        logger.info(
            "Inworld TTS generated %.2fs audio in %.2fs (RTF: %.2f, %s)",
            audio_duration,
            generation_time,
            rtf,
            self.model_id,
        )

    def warmup(self) -> None:
        """Open the connection and synthesize a throwaway word.

        The first real turn should not pay the TLS/WebSocket handshake. A failure
        here is logged rather than raised: the pipeline stays up and each turn
        retries (and can fall back to HTTP) on its own.
        """
        logger.info("Warming up %s", self.__class__.__name__)
        start = perf_counter()
        try:
            for _ in self._stream_blocks("Hello.", None):
                pass
            logger.info("%s warmed up in %.2fs", self.__class__.__name__, perf_counter() - start)
        except Exception as e:
            logger.warning("Inworld TTS warmup failed: %s", e)

    # ── pipeline hooks ────────────────────────────────────────────────────────

    def _coalesce_pending_tts_input(self, current_input: TTSInput) -> tuple[str, Optional[str], bool]:
        """Combine already-queued text chunks before the next synthesis call.

        Sending one request for three queued sentences beats three round-trips.
        """
        if not hasattr(self.queue_in, "mutex") or not hasattr(self.queue_in, "queue"):
            return current_input.text, current_input.language_code, False

        text = current_input.text
        language_code = current_input.language_code

        parts = [text.strip()] if text and text.strip() else []
        saw_end_of_response = False

        with self.queue_in.mutex:
            while self.queue_in.queue:
                next_item = self.queue_in.queue[0]
                if is_control_message(next_item, SESSION_END.kind):
                    break
                if isinstance(next_item, bytes) and next_item == PIPELINE_END:
                    break
                if isinstance(next_item, EndOfResponse):
                    saw_end_of_response = True
                    break
                if not isinstance(next_item, TTSInput):
                    break
                if current_input.turn_id != next_item.turn_id or current_input.turn_revision != next_item.turn_revision:
                    break
                if (
                    language_code is not None
                    and next_item.language_code is not None
                    and next_item.language_code != language_code
                ):
                    break

                self.queue_in.queue.popleft()
                if next_item.text.strip():
                    parts.append(next_item.text.strip())
                if language_code is None:
                    language_code = next_item.language_code

        return " ".join(parts).strip(), language_code, saw_end_of_response

    def process(self, tts_input: TTSIn) -> Iterator[TTSOut]:
        speculative_turns = getattr(self, "speculative_turns", None)
        if isinstance(tts_input, EndOfResponse):
            if speculative_turns and not speculative_turns.is_latest_after_reopen_grace(
                tts_input.turn_id,
                tts_input.turn_revision,
            ):
                return
            yield AUDIO_RESPONSE_DONE
            return

        if speculative_turns and not speculative_turns.is_latest_after_reopen_grace(
            tts_input.turn_id,
            tts_input.turn_revision,
        ):
            logger.debug("Dropping stale TTS input for turn=%s rev=%s", tts_input.turn_id, tts_input.turn_revision)
            return
        if speculative_turns:
            speculative_turns.commit(tts_input.turn_id, tts_input.turn_revision)

        coalesced_text, language_code, _saw_end_of_response = self._coalesce_pending_tts_input(tts_input)
        text = coalesced_text or "Hello."

        self._apply_session_overrides(tts_input.runtime_config, tts_input.response)

        console.print(f"[green]ASSISTANT: {text}")

        try:
            first_audio = True
            for audio_chunk in self._stream_blocks(text, language_code):
                if first_audio:
                    self._log_first_audio_latency(tts_input)
                    first_audio = False
                yield audio_chunk
        except Exception as e:
            logger.error(f"Error during Inworld TTS generation: {e}", exc_info=True)

    def _log_first_audio_latency(self, tts_input: TTSInput) -> None:
        if tts_input.speech_stopped_at_s is None:
            return
        latency_s = perf_counter() - tts_input.speech_stopped_at_s
        if latency_s < 0:
            return
        logger.info(
            "Last speech detected to first speech out: %.3fs (turn=%s rev=%s)",
            latency_s,
            tts_input.turn_id,
            tts_input.turn_revision,
        )

    def on_session_end(self) -> None:
        self.voice_id = self._initial_voice_id
        self.model_id = self._initial_model_id
        logger.debug("Inworld TTS session state reset")

    def cleanup(self) -> None:
        if self._ws is not None:
            self._ws.close()
        self._http.close()
        logger.info("Inworld TTS handler cleaned up")
