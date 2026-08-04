"""Shared machinery for the Transformers-backed streaming STT handlers.

Moonshine Streaming and Qwen3-ASR are loaded and driven the same way — a
processor plus a generative model from ``transformers``, fed 16 kHz float32
mono — so the loading, the progressive-streaming integration and the emission
of :class:`PartialTranscription` / :class:`Transcription` live here. Subclasses
supply the model repo, the languages it covers and any generation kwargs.

The handler follows the same contract as
:mod:`speech_to_speech.STT.parakeet_tdt_handler`: progressive VAD chunks yield a
partial transcript for the live display, and the final chunk yields the
transcript the LLM answers.
"""

from __future__ import annotations

import logging
import re
from contextlib import contextmanager
from sys import platform
from threading import Lock
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Iterator, Optional, Sequence

import numpy as np
from rich.console import Console
from rich.text import Text

from speech_to_speech.pipeline.handler_types import STTIn, STTOut
from speech_to_speech.pipeline.messages import PartialTranscription, Transcription
from speech_to_speech.STT.base_stt_handler import BaseSTTHandler
from speech_to_speech.STT.language_detection import detect_language
from speech_to_speech.STT.smart_progressive_streaming import PartialTranscription as ProgressiveStreamPartial

logger = logging.getLogger(__name__)
console = Console()

SAMPLE_RATE = 16000

# Sentence split used to estimate segment boundaries when the model reports no
# timestamps. Deliberately dumb: it only has to be good enough for the
# progressive streamer to freeze text it will not revise.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。！？])\s+")


class _ProgressiveModelAdapter:
    """Presents a handler as the model interface the progressive streamer wants.

    :class:`SmartProgressiveStreamingHandler` decodes a window by calling
    ``model.transcribe(window, timestamps=True)`` and reading
    ``result.timestamp["segment"]``. Neither of these models returns word
    timings, so segment ends are *estimated* by splitting the transcript into
    sentences and apportioning the window's duration by character count. That is
    only used to decide which already-spoken sentences to freeze, so an
    approximate boundary costs a slightly larger re-decode window, never a wrong
    transcript.
    """

    def __init__(self, handler: "HFStreamingSTTHandler") -> None:
        self._handler = handler

    def transcribe(self, audio: np.ndarray, timestamps: bool = False) -> Any:
        text = self._handler._transcribe(audio)
        if not timestamps:
            return SimpleNamespace(text=text, timestamp={})
        return SimpleNamespace(text=text, timestamp={"segment": _estimate_segments(text, len(audio) / SAMPLE_RATE)})


def _estimate_segments(text: str, duration_s: float) -> list[dict[str, Any]]:
    """Split *text* into sentences with end times apportioned by length."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]
    if len(sentences) < 2 or duration_s <= 0:
        return []
    total_chars = sum(len(s) for s in sentences)
    if total_chars == 0:
        return []
    segments: list[dict[str, Any]] = []
    consumed = 0
    for sentence in sentences:
        consumed += len(sentence)
        segments.append({"segment": sentence, "end": duration_s * consumed / total_chars})
    return segments


class HFStreamingSTTHandler(BaseSTTHandler):
    """Base handler for streaming ASR models served through ``transformers``."""

    # Subclass contract.
    DEFAULT_MODEL_NAME: str = ""
    SUPPORTED_LANGUAGES: tuple[str, ...] = ("en",)
    DISPLAY_NAME: str = "HF streaming STT"
    # Extra kwargs merged into every ``model.generate`` call.
    GENERATION_DEFAULTS: dict[str, Any] = {}

    def setup(
        self,
        model_name: Optional[str] = None,
        device: str = "auto",
        compute_type: str = "float16",
        language: Optional[str] = None,
        trust_remote_code: bool = False,
        gen_kwargs: dict[str, Any] = {},
        enable_live_transcription: bool = False,
        live_transcription_update_interval: float = 0.5,
    ) -> None:
        self.model_name = model_name or self.DEFAULT_MODEL_NAME
        self.start_language = language
        self.last_language = language if language else self.SUPPORTED_LANGUAGES[0]
        self.enable_live_transcription = enable_live_transcription
        self.live_transcription_update_interval = live_transcription_update_interval
        self.trust_remote_code = trust_remote_code
        self.gen_kwargs = {**self.GENERATION_DEFAULTS, **(gen_kwargs or {})}
        self.compute_lock = Lock()
        self.sample_rate = SAMPLE_RATE
        self.processing_final = False
        self._live_transcription_active = False
        self._live_turn_key: tuple[str | None, int | None] | None = None

        self.device = self._resolve_device(device)
        self.torch_dtype = self._resolve_dtype(compute_type, self.device)

        logger.info("Loading %s: %s on %s", self.DISPLAY_NAME, self.model_name, self.device)
        self._load_model()

        self.streaming_handler = None
        if self.enable_live_transcription:
            from speech_to_speech.STT.smart_progressive_streaming import SmartProgressiveStreamingHandler

            self.streaming_handler = SmartProgressiveStreamingHandler(
                _ProgressiveModelAdapter(self),
                emission_interval=self.live_transcription_update_interval,
                max_window_size=15.0,
                sentence_buffer=2.0,
            )
            logger.info("Live transcription enabled for %s", self.DISPLAY_NAME)

        self.warmup()

    # ── model loading ─────────────────────────────────────────────────────────

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        if platform == "darwin":
            import torch

            return "mps" if torch.backends.mps.is_available() else "cpu"
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _resolve_dtype(compute_type: str, device: str) -> Any:
        import torch

        if device == "cpu" and compute_type == "float16":
            # Half precision on CPU is slower than float32 where it works at all.
            logger.info("compute_type float16 is not useful on CPU; using float32")
            return torch.float32
        return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}.get(
            compute_type, torch.float32
        )

    def _load_model(self) -> None:
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code,
        )
        self.model = self._load_weights()
        self.model.eval()

    def _load_weights(self) -> Any:
        """Load the generative model, preferring the seq2seq speech auto-class."""
        import transformers

        errors: list[str] = []
        for class_name in ("AutoModelForSpeechSeq2Seq", "AutoModel"):
            auto_class = getattr(transformers, class_name, None)
            if auto_class is None:
                continue
            try:
                return auto_class.from_pretrained(
                    self.model_name,
                    dtype=self.torch_dtype,
                    trust_remote_code=self.trust_remote_code,
                ).to(self.device)
            except Exception as exc:  # try the next auto-class before giving up
                errors.append(f"{class_name}: {type(exc).__name__}: {exc}")
        raise RuntimeError(
            f"Could not load {self.model_name} with transformers. Tried " + "; ".join(errors) + ". "
            "If this architecture ships custom code on the Hub, re-run with trust_remote_code enabled."
        )

    def warmup(self) -> None:
        logger.info("Warming up %s", self.__class__.__name__)
        try:
            self._transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
            logger.info("%s warmed up and ready", self.DISPLAY_NAME)
        except Exception as exc:
            logger.warning("Warmup failed for %s: %s", self.DISPLAY_NAME, exc)

    # ── inference ─────────────────────────────────────────────────────────────

    def _transcribe(self, audio: np.ndarray) -> str:
        """Transcribe one window of 16 kHz float32 mono audio."""
        import torch

        inputs = self.processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in dict(inputs).items()}
        for key, value in inputs.items():
            if hasattr(value, "dtype") and value.dtype.is_floating_point:
                inputs[key] = value.to(self.torch_dtype)

        with torch.inference_mode():
            generated = self.model.generate(**inputs, **self._generation_kwargs())
        return self._decode(generated).strip()

    def _generation_kwargs(self) -> dict[str, Any]:
        kwargs = dict(self.gen_kwargs)
        language = self._requested_language()
        if language and len(self.SUPPORTED_LANGUAGES) > 1:
            kwargs.setdefault("language", language)
        return kwargs

    def _requested_language(self) -> Optional[str]:
        if self.start_language and self.start_language != "auto":
            return self.start_language
        return None

    def _decode(self, generated: Any) -> str:
        decoder = getattr(self.processor, "batch_decode", None) or self.processor.tokenizer.batch_decode
        decoded = decoder(generated, skip_special_tokens=True)
        return decoded[0] if decoded else ""

    def _resolve_language(self, text: str) -> str:
        if self.start_language and self.start_language != "auto":
            return self.start_language
        if len(self.SUPPORTED_LANGUAGES) == 1:
            return self.SUPPORTED_LANGUAGES[0]
        detected = detect_language(text, self.SUPPORTED_LANGUAGES)
        return detected or self.last_language

    # ── pipeline ──────────────────────────────────────────────────────────────

    def process(self, vad_audio: STTIn) -> Iterator[STTOut]:
        process_start_s = perf_counter()
        audio_input = np.asarray(vad_audio.audio, dtype=np.float32)
        audio_duration_s = len(audio_input) / SAMPLE_RATE

        self._prepare_live_transcription_turn(vad_audio.turn_id, vad_audio.turn_revision)

        if self.enable_live_transcription and vad_audio.mode == "progressive":
            yield from self._process_progressive(vad_audio, audio_input)
            return

        logger.info(
            "%s final STT start turn=%s rev=%s audio=%.3fs age=%.3fs",
            self.DISPLAY_NAME,
            vad_audio.turn_id,
            vad_audio.turn_revision,
            audio_duration_s,
            self._item_age_s(vad_audio),
        )

        pred_text = ""
        inference_s = 0.0
        try:
            if self.enable_live_transcription:
                self.processing_final = True
            with self._compute_lock_context("Final", timeout=5.0) as acquired:
                if not acquired:
                    logger.error("%s: failed to acquire compute lock for final transcription", self.DISPLAY_NAME)
                else:
                    inference_start_s = perf_counter()
                    pred_text = self._transcribe_final(audio_input)
                    inference_s = perf_counter() - inference_start_s
        except Exception as exc:
            logger.error("%s inference failed: %s", self.DISPLAY_NAME, exc, exc_info=True)

        language_code = self._resolve_language(pred_text)
        if language_code in self.SUPPORTED_LANGUAGES:
            self.last_language = language_code
        else:
            language_code = self.last_language

        logger.info(
            "%s final STT done turn=%s rev=%s total=%.3fs inference=%.3fs chars=%d",
            self.DISPLAY_NAME,
            vad_audio.turn_id,
            vad_audio.turn_revision,
            perf_counter() - process_start_s,
            inference_s,
            len(pred_text),
        )
        self._clear_live_transcription_line()
        if pred_text.strip():
            console.print(f"[yellow]USER: {pred_text.strip()}")

        if self.enable_live_transcription:
            self.processing_final = False
            self._reset_live_transcription_state(clear_turn=True)

        yield Transcription(
            text=pred_text,
            language_code=language_code,
            turn_id=vad_audio.turn_id,
            turn_revision=vad_audio.turn_revision,
            speech_stopped_at_s=vad_audio.created_at_s,
        )

    def _process_progressive(self, vad_audio: STTIn, audio_input: np.ndarray) -> Iterator[STTOut]:
        """Emit a partial transcript for the live display, or nothing if busy."""
        if self.processing_final:
            logger.debug("Skipping stale progressive update (final audio already received)")
            return
        with self._compute_lock_context("Progressive", timeout=0.01) as acquired:
            if not acquired:
                logger.debug("Skipping progressive update (compute busy)")
                return
            try:
                progressive_text = self._show_progressive_transcription(audio_input)
            except Exception as exc:
                logger.debug("Progressive transcription failed: %s", exc)
                return
        if progressive_text:
            yield PartialTranscription(
                text=progressive_text,
                turn_id=vad_audio.turn_id,
                turn_revision=vad_audio.turn_revision,
            )

    def _transcribe_final(self, audio_input: np.ndarray) -> str:
        """Transcribe the final audio, reusing sentences already frozen live.

        Everything the progressive pass settled on is kept verbatim and only the
        tail is decoded again, so the final turn costs a fraction of a full
        re-transcription on a long utterance.
        """
        streaming_handler = self.streaming_handler
        if streaming_handler is None or not streaming_handler.fixed_sentences:
            return self._transcribe(audio_input)

        self._clear_live_transcription_line()
        fixed_text = " ".join(streaming_handler.fixed_sentences).strip()
        fixed_end_sample = int(streaming_handler.fixed_end_time * SAMPLE_RATE)
        if fixed_end_sample > len(audio_input):
            logger.warning(
                "Ignoring stale progressive fixed text: fixed_end_sample=%d exceeds final audio samples=%d",
                fixed_end_sample,
                len(audio_input),
            )
            return self._transcribe(audio_input)

        if fixed_end_sample < len(audio_input):
            tail = self._transcribe(audio_input[fixed_end_sample:])
            return f"{fixed_text} {tail}".strip() if tail else fixed_text
        return fixed_text

    @property
    def timing_log_level(self) -> int:
        return logging.INFO

    def should_log_timing(self, output: STTOut) -> bool:
        return isinstance(output, Transcription) and self.last_time > self.min_time_to_debug

    # ── locking ───────────────────────────────────────────────────────────────

    @contextmanager
    def _compute_lock_context(self, label: str, timeout: float) -> Iterator[bool]:
        acquired = self.compute_lock.acquire(timeout=timeout)
        try:
            yield acquired
        finally:
            if acquired:
                self.compute_lock.release()

    # ── live transcription display ────────────────────────────────────────────

    def _show_progressive_transcription(self, audio_input: np.ndarray) -> str:
        assert self.streaming_handler is not None
        result = self.streaming_handler.transcribe_incremental(audio_input)
        progressive_text = self._build_progressive_text(result)
        if progressive_text:
            self._print_live_transcription(result, progressive_text)
        return progressive_text

    @staticmethod
    def _build_progressive_text(result: ProgressiveStreamPartial) -> str:
        parts = [part.strip() for part in (result.fixed_text, result.active_text) if part]
        return " ".join(part for part in parts if part).strip()

    def _print_live_transcription(self, result: ProgressiveStreamPartial, progressive_text: str) -> None:
        rich_text = Text("Live: ", style="dim")
        if result.fixed_text:
            rich_text.append(result.fixed_text, style="yellow")
            if result.active_text:
                rich_text.append(" ")
        if result.active_text:
            rich_text.append(result.active_text, style="cyan dim")

        if not bool(getattr(console, "is_terminal", False)):
            console.print(rich_text)
            return

        self._write_live_control("\r\x1b[2K")
        console.print(self._truncate_live_transcription(rich_text), end="")
        self._write_live_control("\r")
        self._live_transcription_active = True

    def _truncate_live_transcription(self, text: Text) -> Text:
        text = text.copy()
        try:
            max_width = max(1, int(getattr(console, "width", 80)) - 1)
        except (TypeError, ValueError):
            max_width = 79
        text.truncate(max_width, overflow="ellipsis")
        return text

    def _clear_live_transcription_line(self) -> None:
        if not self._live_transcription_active:
            return
        self._write_live_control("\r\x1b[2K")
        self._live_transcription_active = False

    @staticmethod
    def _write_live_control(sequence: str) -> None:
        file = getattr(console, "file", None)
        if file is None:
            return
        file.write(sequence)
        file.flush()

    def _prepare_live_transcription_turn(self, turn_id: str | None, turn_revision: int | None) -> None:
        if not self.enable_live_transcription:
            return
        turn_key = (turn_id, turn_revision)
        if self._live_turn_key == turn_key:
            return
        self._reset_live_transcription_state(clear_turn=False)
        self._live_turn_key = turn_key

    def _reset_live_transcription_state(self, clear_turn: bool) -> None:
        self._clear_live_transcription_line()
        if self.streaming_handler is not None:
            self.streaming_handler.reset()
        if clear_turn:
            self._live_turn_key = None

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def cleanup(self) -> None:
        logger.info("Cleaning up %s", self.__class__.__name__)
        for attr in ("model", "processor"):
            if hasattr(self, attr):
                delattr(self, attr)

    def on_session_end(self) -> None:
        super().on_session_end()
        self.last_language = self.start_language if self.start_language else self.SUPPORTED_LANGUAGES[0]
        if self.enable_live_transcription:
            self.processing_final = False
            self._reset_live_transcription_state(clear_turn=True)
        logger.debug("%s session state reset", self.DISPLAY_NAME)


def supported_languages(codes: Sequence[str]) -> tuple[str, ...]:
    """Normalise a language list into the tuple the handlers compare against."""
    return tuple(dict.fromkeys(code.strip().lower() for code in codes if code.strip()))
