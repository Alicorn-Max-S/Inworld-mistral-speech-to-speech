from dataclasses import dataclass, field
from typing import Optional


@dataclass
class InworldTTSHandlerArguments:
    """Arguments for the network-backed Inworld TTS handler.

    Every field is prefixed with ``inworld_tts`` so ``rename_args`` maps it onto
    the matching :meth:`InworldTTSHandler.setup` keyword.
    """

    inworld_tts_api_key: Optional[str] = field(
        default=None,
        metadata={
            "help": "Inworld API key, sent verbatim as 'Authorization: Basic <key>'. Inworld issues the key "
            "already base64-encoded, so it must not be re-encoded. When unset, falls back to the "
            "INWORLD_API_KEY environment variable; startup fails if neither is present."
        },
    )
    inworld_tts_model_id: str = field(
        default="inworld-tts-1.5-mini",
        metadata={
            "help": "Inworld TTS model id. One of 'inworld-tts-1.5-mini' (1B, lowest latency), "
            "'inworld-tts-1.5-max' (8B, highest quality), or 'inworld-tts-2' (research preview). "
            "Default is 'inworld-tts-1.5-mini'."
        },
    )
    inworld_tts_voice_id: str = field(
        default="Ashley",
        metadata={
            "help": "Inworld voice id, e.g. 'Ashley', 'Mark', 'Priya'. See INWORLD_VOICES in "
            "TTS/inworld_tts_handler.py for the full list. Default is 'Ashley'."
        },
    )
    inworld_tts_temperature: float = field(
        default=0.8,
        metadata={"help": "Sampling temperature for Inworld synthesis. Default is 0.8."},
    )
    inworld_tts_sample_rate: int = field(
        default=16000,
        metadata={
            "help": "Sample rate in Hz requested from Inworld as LINEAR16. Defaults to 16000, which matches the "
            "pipeline rate exactly so no resampling is needed. Any other rate is resampled to 16 kHz locally."
        },
    )
    inworld_tts_transport: str = field(
        default="auto",
        metadata={
            "help": "Transport used to reach Inworld. 'ws' keeps a persistent bidirectional WebSocket (lowest "
            "first-audio latency), 'http' streams NDJSON over POST voice:stream, and 'auto' (default) tries "
            "the WebSocket first and falls back to HTTP if it cannot be established."
        },
    )
    inworld_tts_base_url: str = field(
        default="https://api.inworld.ai",
        metadata={"help": "Base URL of the Inworld API. Default is 'https://api.inworld.ai'."},
    )
    inworld_tts_ws_url: Optional[str] = field(
        default=None,
        metadata={
            "help": "Override for the Inworld WebSocket URL. When unset it is derived from the base URL as "
            "'wss://<host>/tts/v1/voice:websocket'."
        },
    )
    inworld_tts_delivery_mode: str = field(
        default="BALANCED",
        metadata={"help": "Inworld delivery mode: 'STABLE', 'BALANCED', or 'CREATIVE'. Default is 'BALANCED'."},
    )
    inworld_tts_apply_text_normalization: str = field(
        default="ON",
        metadata={"help": "Inworld text normalization: 'ON', 'OFF', or 'AUTO'. Default is 'ON'."},
    )
    inworld_tts_connect_timeout_s: float = field(
        default=5.0,
        metadata={"help": "Connect timeout in seconds for Inworld requests. Default is 5.0."},
    )
    inworld_tts_read_timeout_s: float = field(
        default=30.0,
        metadata={"help": "Read timeout in seconds while waiting for the next Inworld audio chunk. Default is 30.0."},
    )
    inworld_tts_max_retries: int = field(
        default=2,
        metadata={
            "help": "How many times a failed synthesis is retried (with a fresh connection) before the turn is "
            "given up on. A dropped connection never stops the pipeline. Default is 2."
        },
    )
    inworld_tts_blocksize: int = field(
        default=512,
        metadata={"help": "The audio chunk size in samples emitted downstream. Default is 512."},
    )
