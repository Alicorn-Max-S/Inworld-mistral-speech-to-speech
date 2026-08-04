"""Qwen3-ASR speech-to-text handler.

``Qwen/Qwen3-ASR-1.7B`` (Apache-2.0) is the quality end of the ladder: a 2.35B
parameter multilingual model that, unlike the raw accuracy leaders, is built for
streaming rather than offline batch decoding, so it can hold a realtime loop.

Loaded and driven through :class:`HFStreamingSTTHandler`, which gives it the same
progressive live-transcription behaviour as the other presets.
"""

from __future__ import annotations

from speech_to_speech.STT.hf_streaming_stt_handler import HFStreamingSTTHandler

DEFAULT_MODEL_NAME = "Qwen/Qwen3-ASR-1.7B"

# Candidates for text-based language identification. The model card claims 52
# languages; this is the subset we ask lingua to choose between, which is what
# decides the `language_code` attached to a transcript (and therefore the voice
# language sent to TTS). Adding a code here only widens the detector's choices —
# it does not change what the model can transcribe.
DETECTION_LANGUAGES = (
    "en",
    "zh",
    "es",
    "fr",
    "de",
    "it",
    "pt",
    "nl",
    "ru",
    "uk",
    "pl",
    "cs",
    "sk",
    "hu",
    "ro",
    "bg",
    "hr",
    "sl",
    "da",
    "no",
    "sv",
    "fi",
    "et",
    "lv",
    "lt",
    "el",
    "tr",
    "ar",
    "he",
    "fa",
    "hi",
    "bn",
    "ur",
    "ta",
    "te",
    "ja",
    "ko",
    "vi",
    "th",
    "id",
    "ms",
)


class Qwen3ASRSTTHandler(HFStreamingSTTHandler):
    """Speech-to-text using Qwen3-ASR."""

    DEFAULT_MODEL_NAME = DEFAULT_MODEL_NAME
    DISPLAY_NAME = "Qwen3-ASR"
    SUPPORTED_LANGUAGES = DETECTION_LANGUAGES
