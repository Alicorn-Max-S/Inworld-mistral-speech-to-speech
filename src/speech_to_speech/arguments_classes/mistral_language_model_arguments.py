from dataclasses import dataclass, field
from typing import Optional

from speech_to_speech.arguments_classes.language_model_base_arguments import LanguageModelBaseArguments


@dataclass
class MistralLanguageModelHandlerArguments(LanguageModelBaseArguments):
    """Arguments for the ``mistral`` LLM backend.

    Mistral's API is Chat-Completions-shaped, so the handler reuses that client;
    only the connection defaults and the reasoning knob are Mistral-specific.
    """

    model_name: str = field(
        default="mistral-small-latest",
        metadata={
            "help": "The Mistral model to use. Mistral's lineup churns, so prefer the '-latest' aliases. "
            "Default is 'mistral-small-latest'."
        },
    )
    mistral_api_key: Optional[str] = field(
        default=None,
        metadata={
            "help": "Mistral API key. When unset, falls back to the MISTRAL_API_KEY environment variable; "
            "startup fails if neither is present."
        },
    )
    mistral_base_url: str = field(
        default="https://api.mistral.ai/v1",
        metadata={"help": "Base URL for the Mistral API. Default is 'https://api.mistral.ai/v1'."},
    )
    mistral_stream: bool = field(
        default=True,
        metadata={
            "help": "Stream the response so the first sentence reaches TTS before generation finishes. Default is True."
        },
    )
    mistral_reasoning_effort: str = field(
        default="none",
        metadata={
            "help": "Thinking level sent as the 'reasoning_effort' request parameter: 'none', 'low', 'medium', "
            "or 'high'. 'none' (the default) omits the parameter entirely — a voice agent should answer, not "
            "deliberate. Not every Mistral model accepts an adjustable level; the API rejects the request when "
            "the selected model does not."
        },
    )
    stream_batch_sentences: int = field(
        default=1,
        metadata={
            "help": "Number of sentences to accumulate before handing a batch to TTS. Defaults to 1 for this "
            "backend so the first sentence reaches Inworld as early as possible."
        },
    )
