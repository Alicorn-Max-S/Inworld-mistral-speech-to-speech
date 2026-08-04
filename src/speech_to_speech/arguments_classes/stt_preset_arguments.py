from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class STTPresetHandlerArguments:
    """
    Arguments for the curated local STT presets offered in the demo's Settings
    window: Moonshine Streaming (speed) and Qwen3-ASR (quality). Parakeet TDT,
    the balanced preset in the middle, keeps its own argument class because it
    predates them and has a different backend story (MLX / nano-parakeet).

    Both presets are served through ``transformers`` by the same handler base, so
    they share one argument class rather than two near-identical ones; the flags
    stay prefixed per model.
    """

    moonshine_streaming_model_name: Optional[str] = field(
        default=None,
        metadata={"help": "The Moonshine streaming model to use. Defaults to 'moonshine-ai/moonshine-streaming-tiny'."},
    )
    moonshine_streaming_device: str = field(
        default="auto",
        metadata={
            "help": "Device for the Moonshine streaming model. 'auto' picks MPS on macOS, CUDA when available, "
            "else CPU. Options: 'auto', 'cuda', 'mps', 'cpu'. Default is 'auto'."
        },
    )
    moonshine_streaming_compute_type: str = field(
        default="float16",
        metadata={
            "help": "Compute type for the Moonshine streaming model. Options: 'float16', 'bfloat16', 'float32'. "
            "Forced to float32 on CPU, where half precision is not useful. Default is 'float16'."
        },
    )
    moonshine_streaming_trust_remote_code: bool = field(
        default=False,
        metadata={
            "help": "Allow transformers to execute Moonshine model code downloaded from the Hub. Only needed if "
            "the architecture is not built into the installed transformers version. Default is false."
        },
    )
    qwen3_asr_model_name: Optional[str] = field(
        default=None,
        metadata={"help": "The Qwen3-ASR model to use. Defaults to 'Qwen/Qwen3-ASR-1.7B'."},
    )
    qwen3_asr_device: str = field(
        default="auto",
        metadata={
            "help": "Device for Qwen3-ASR. 'auto' picks MPS on macOS, CUDA when available, else CPU. "
            "Options: 'auto', 'cuda', 'mps', 'cpu'. Default is 'auto'."
        },
    )
    qwen3_asr_compute_type: str = field(
        default="float16",
        metadata={
            "help": "Compute type for Qwen3-ASR. Options: 'float16', 'bfloat16', 'float32'. Forced to float32 on "
            "CPU, where half precision is not useful. Default is 'float16'."
        },
    )
    qwen3_asr_language: Optional[str] = field(
        default=None,
        metadata={
            "help": "Target language code for Qwen3-ASR. Left unset the language is detected from the transcript "
            "so the reply is spoken back in the same language."
        },
    )
    qwen3_asr_trust_remote_code: bool = field(
        default=False,
        metadata={
            "help": "Allow transformers to execute Qwen3-ASR model code downloaded from the Hub. Only needed if "
            "the architecture is not built into the installed transformers version. Default is false."
        },
    )

    def handler_kwargs(self, prefix: str) -> dict[str, Any]:
        """Setup kwargs for one preset, with its flag prefix stripped.

        Plays the role ``rename_args`` plays for the single-handler argument
        classes; done explicitly here because one class carries two prefixes.
        """
        return {key[len(prefix) + 1 :]: value for key, value in vars(self).items() if key.startswith(f"{prefix}_")}
