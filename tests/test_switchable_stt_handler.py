"""Unit tests for the swappable STT wrapper.

Switching preset replaces a model that is holding hundreds of megabytes, so the
two behaviours that matter are: the swap actually takes effect for the next
utterance, and a failed load leaves the previous model serving rather than
breaking transcription outright.
"""

from __future__ import annotations

import queue
import threading

import numpy as np
import pytest

from speech_to_speech.pipeline.messages import Transcription, VADAudio
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
from speech_to_speech.STT.base_stt_handler import BaseSTTHandler
from speech_to_speech.STT.switchable_stt_handler import SwitchableSTTHandler


class _FakeSTT(BaseSTTHandler):
    """A handler that transcribes to its own name, so swaps are observable."""

    def setup(self, name: str) -> None:
        self.name = name
        self.cleaned_up = False

    def process(self, item):
        yield Transcription(text=self.name, language_code="en")

    def cleanup(self) -> None:
        self.cleaned_up = True


def _build(model_id: str, *, factory=None) -> SwitchableSTTHandler:
    def default_factory(requested: str) -> BaseSTTHandler:
        return _FakeSTT(threading.Event(), queue.Queue(), queue.Queue(), setup_kwargs={"name": requested})

    return SwitchableSTTHandler(
        threading.Event(),
        queue.Queue(),
        queue.Queue(),
        setup_kwargs={"factory": factory or default_factory, "model_id": model_id},
    )


def _transcribe(handler: SwitchableSTTHandler) -> str:
    return next(iter(handler.process(VADAudio(audio=np.zeros(16, dtype=np.float32))))).text


def test_the_configured_model_serves_before_any_swap():
    handler = _build("parakeet-tdt")

    assert handler.model_id == "parakeet-tdt"
    assert _transcribe(handler) == "parakeet-tdt"


def test_a_swap_changes_which_model_transcribes():
    handler = _build("parakeet-tdt")
    previous = handler.inner

    handler.swap("qwen3-asr")

    assert handler.model_id == "qwen3-asr"
    assert _transcribe(handler) == "qwen3-asr"
    # The model that was holding the memory is released.
    assert previous.cleaned_up is True


def test_swapping_to_the_loaded_model_is_a_no_op():
    handler = _build("parakeet-tdt")
    original = handler.inner

    handler.swap("parakeet-tdt")

    assert handler.inner is original
    assert original.cleaned_up is False


def test_a_failed_load_leaves_the_previous_model_serving():
    def factory(model_id: str) -> BaseSTTHandler:
        if model_id == "broken":
            raise RuntimeError("no such weights")
        return _FakeSTT(threading.Event(), queue.Queue(), queue.Queue(), setup_kwargs={"name": model_id})

    handler = _build("parakeet-tdt", factory=factory)
    original = handler.inner

    with pytest.raises(RuntimeError, match="no such weights"):
        handler.swap("broken")

    assert handler.model_id == "parakeet-tdt"
    assert handler.inner is original
    assert original.cleaned_up is False
    assert _transcribe(handler) == "parakeet-tdt"


def test_a_replacement_inherits_the_speculative_turn_tracker():
    """Staleness checks must keep working across a swap, in either set order."""
    handler = _build("parakeet-tdt")
    tracker = SpeculativeTurnTracker()

    handler.speculative_turns = tracker
    assert handler.inner.speculative_turns is tracker

    handler.swap("qwen3-asr")
    assert handler.inner.speculative_turns is tracker


def test_the_tracker_reaches_a_model_loaded_before_it_was_assigned():
    handler = _build("parakeet-tdt")
    tracker = SpeculativeTurnTracker()

    # The pipeline assigns the tracker after construction; the inner handler
    # built during setup must still receive it.
    handler.speculative_turns = tracker

    assert handler.speculative_turns is tracker
    assert handler.inner.speculative_turns is tracker


def test_session_end_reaches_the_loaded_model():
    handler = _build("parakeet-tdt")
    seen = []
    handler.inner.on_session_end = lambda: seen.append("reset")  # type: ignore[method-assign]

    handler.on_session_end()

    assert seen == ["reset"]
