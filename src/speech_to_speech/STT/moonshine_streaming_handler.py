"""Moonshine Streaming speech-to-text handler.

``moonshine-ai/moonshine-streaming-tiny`` is a 44M-parameter English ASR model
from Moonshine's dedicated streaming family — roughly fourteen times smaller
than Parakeet TDT 0.6B, which makes it the preset to pick when the machine is
small or the CPU is doing everything.

The model ships as a ``transformers`` architecture (``moonshine_streaming``), so
it is loaded and driven through :class:`HFStreamingSTTHandler`: partial
transcripts come from the shared progressive-window path, exactly as they do for
the other presets, so live transcription behaves identically whichever preset is
loaded.

The archived ``archive/STT/moonshine_handler.py`` targeted the original
non-streaming Moonshine release and its own ``moonshine`` package; only the
handler skeleton carried over.
"""

from __future__ import annotations

from speech_to_speech.STT.hf_streaming_stt_handler import HFStreamingSTTHandler

DEFAULT_MODEL_NAME = "moonshine-ai/moonshine-streaming-tiny"


class MoonshineStreamingSTTHandler(HFStreamingSTTHandler):
    """Speech-to-text using Moonshine's streaming family (English only)."""

    DEFAULT_MODEL_NAME = DEFAULT_MODEL_NAME
    DISPLAY_NAME = "Moonshine Streaming"
    # The streaming family is English-only, so there is nothing to detect and
    # every transcript is tagged "en".
    SUPPORTED_LANGUAGES = ("en",)
