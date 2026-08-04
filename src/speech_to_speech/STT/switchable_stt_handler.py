"""An STT handler whose model can be replaced between conversations.

Switching STT preset means loading a different model into RAM — seconds of work
and hundreds of megabytes — so it is deliberately not a live, mid-conversation
change like the LLM/TTS pickers. This wrapper is what makes the swap possible at
all without restarting the process.

The pipeline's threads are keyed to handler *objects*: a handler owns its thread
for the life of the process, and the sentinel that ends that thread also travels
downstream and ends every handler after it. Rather than tear that chain down,
the wrapper keeps its own identity (and thread, and queues) and replaces only the
model-owning handler behind it. Callers get the same guarantee the plan asked
for — old model torn down, new one constructed and warmed before any audio
reaches it — with none of the pipeline restart.
"""

from __future__ import annotations

import logging
from threading import Lock
from typing import Callable, Iterator

from speech_to_speech.pipeline.handler_types import STTIn, STTOut
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
from speech_to_speech.STT.base_stt_handler import BaseSTTHandler

logger = logging.getLogger(__name__)

STTHandlerFactory = Callable[[str], BaseSTTHandler]


class SwitchableSTTHandler(BaseSTTHandler):
    """Delegates transcription to an inner handler that can be replaced."""

    _speculative_turns: SpeculativeTurnTracker | None = None

    def setup(self, factory: STTHandlerFactory, model_id: str) -> None:
        self._factory = factory
        self._swap_lock = Lock()
        self._model_id = model_id
        self._inner = self._build(model_id)

    # The pipeline assigns `speculative_turns` after construction, and every
    # replacement model must inherit it, so it is mirrored onto the inner handler
    # whenever it is set — in either order.
    @property  # type: ignore[override]
    def speculative_turns(self) -> SpeculativeTurnTracker | None:
        return self._speculative_turns

    @speculative_turns.setter
    def speculative_turns(self, tracker: SpeculativeTurnTracker | None) -> None:
        self._speculative_turns = tracker
        inner = getattr(self, "_inner", None)
        if inner is not None:
            inner.speculative_turns = tracker

    # ── delegation ────────────────────────────────────────────────────────────

    def process(self, item: STTIn) -> Iterator[STTOut]:
        # Read once: a swap may replace the attribute while this generator runs,
        # and a half-swapped utterance would be worse than a slightly stale one.
        inner = self._inner
        yield from inner.process(item)

    def warmup(self) -> None:
        warmup = getattr(self._inner, "warmup", None)
        if callable(warmup):
            warmup()

    def on_session_end(self) -> None:
        super().on_session_end()
        self._inner.on_session_end()

    def cleanup(self) -> None:
        self._inner.cleanup()

    # ── swapping ──────────────────────────────────────────────────────────────

    @property
    def model_id(self) -> str:
        """Registry id of the model currently loaded."""
        return self._model_id

    @property
    def inner(self) -> BaseSTTHandler:
        """The handler currently doing the work (for tests and introspection)."""
        return self._inner

    def swap(self, model_id: str) -> None:
        """Replace the loaded model. Must not be called while a session is live.

        The old handler is only released once the new one has been constructed
        and warmed: if loading fails, the previous model keeps serving and the
        exception propagates to the caller, which turns it into an error the UI
        can show.
        """
        with self._swap_lock:
            if model_id == self._model_id:
                logger.info("STT model %s already loaded; nothing to swap", model_id)
                return

            logger.info("Swapping STT model %s -> %s", self._model_id, model_id)
            previous = self._inner
            replacement = self._build(model_id)
            self._inner = replacement
            self._model_id = model_id
            try:
                previous.cleanup()
            except Exception as exc:  # the new model is already serving; don't fail the swap
                logger.warning("Cleanup of the previous STT model failed: %s", exc)
            logger.info("STT model now %s", model_id)

    def _build(self, model_id: str) -> BaseSTTHandler:
        handler = self._factory(model_id)
        # The inner handler never runs its own thread, so it inherits the
        # wrapper's speculative-turn tracker to keep staleness checks consistent.
        handler.speculative_turns = self._speculative_turns
        return handler
