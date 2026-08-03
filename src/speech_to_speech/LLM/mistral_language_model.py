"""
Mistral LLM backend.

Mistral serves an OpenAI-compatible ``/v1/chat/completions`` endpoint, so this
handler subclasses :class:`ChatCompletionsApiModelHandler` and inherits its
client, tool-call protocol and history handling. Only two things are genuinely
Mistral-specific:

* ``reasoning_effort`` is a first-class request parameter rather than something
  smuggled through ``extra_body``.
* Reasoning output has to be stripped before it reaches TTS. Mistral emits its
  thinking either as structured ``thinking`` content parts or as a
  ``<think>…</think>`` span ahead of the answer; either one, left alone, gets
  spoken aloud.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from typing import Any, Optional

from openai.types.realtime.realtime_conversation_item_assistant_message import (
    Content as AssistantContent,
)

from speech_to_speech.LLM.base_openai_compatible_language_model import (
    AssistantMessage,
    ProviderEvent,
    TextDelta,
)
from speech_to_speech.LLM.chat_completions_language_model import ChatCompletionsApiModelHandler

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_MODEL_NAME = "mistral-small-latest"

REASONING_EFFORT_LEVELS = ("none", "low", "medium", "high")

# Offline fallback for the model picker. The live list comes from
# ``GET /v1/models``; this is only what to show when that call cannot be made.
MISTRAL_FALLBACK_MODELS: tuple[str, ...] = (
    "mistral-small-latest",
    "mistral-medium-latest",
    "mistral-large-latest",
    "magistral-medium-latest",
    "codestral-latest",
)

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


class MistralAuthError(RuntimeError):
    """Raised when no Mistral API key is configured."""


class _ThinkTagFilter:
    """Removes ``<think>…</think>`` spans from text arriving in fragments.

    A streamed tag is routinely split across deltas (``<thi`` / ``nk>``), so the
    filter holds back any suffix that could still turn out to be the start of a
    tag and releases it once the next fragment settles the question.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._inside = False

    @staticmethod
    def _partial_suffix_len(text: str, tag: str) -> int:
        """Length of the longest suffix of *text* that is a proper prefix of *tag*."""
        for n in range(min(len(text), len(tag) - 1), 0, -1):
            if text.endswith(tag[:n]):
                return n
        return 0

    def feed(self, text: str) -> str:
        """Consume a fragment and return the part safe to speak."""
        if not text:
            return ""
        self._buffer += text
        visible: list[str] = []

        while True:
            if self._inside:
                end = self._buffer.find(_THINK_CLOSE)
                if end == -1:
                    # Still thinking: keep only what might be a partial closing tag.
                    held = self._partial_suffix_len(self._buffer, _THINK_CLOSE)
                    self._buffer = self._buffer[len(self._buffer) - held :] if held else ""
                    break
                self._buffer = self._buffer[end + len(_THINK_CLOSE) :]
                self._inside = False
                continue

            start = self._buffer.find(_THINK_OPEN)
            if start == -1:
                held = self._partial_suffix_len(self._buffer, _THINK_OPEN)
                split = len(self._buffer) - held
                visible.append(self._buffer[:split])
                self._buffer = self._buffer[split:]
                break
            visible.append(self._buffer[:start])
            self._buffer = self._buffer[start + len(_THINK_OPEN) :]
            self._inside = True

        return "".join(visible)

    def flush(self) -> str:
        """Release whatever was held back once the stream is over.

        Text held inside an unterminated ``<think>`` span is discarded: an
        unclosed span is reasoning that never reached its answer.
        """
        if self._inside:
            self._buffer = ""
            self._inside = False
            return ""
        rest, self._buffer = self._buffer, ""
        return rest


def _answer_text(content: Any) -> str:
    """Flatten Mistral message content down to the part meant to be spoken.

    Content is a plain string on the simple path, but a reasoning model sends a
    list of parts in which the thinking is its own ``thinking`` entry alongside
    the ``text`` entries that make up the answer.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        logger.debug("Ignoring Mistral content of unexpected type %s", type(content).__name__)
        return ""

    texts: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            dump = getattr(part, "model_dump", None)
            part = dump() if callable(dump) else {}
        if part.get("type") == "thinking" or "thinking" in part:
            continue
        text = part.get("text")
        if isinstance(text, str):
            texts.append(text)
    return "".join(texts)


class MistralApiModelHandler(ChatCompletionsApiModelHandler):
    """LLM handler for the Mistral API."""

    def setup(  # type: ignore[override]
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        reasoning_effort: str = "none",
        stream_batch_sentences: int = 1,
        **kwargs: Any,
    ) -> None:
        self.reasoning_effort = self._resolve_reasoning_effort(reasoning_effort)
        super().setup(
            model_name=model_name or DEFAULT_MODEL_NAME,
            api_key=self._resolve_api_key(api_key),
            base_url=base_url or DEFAULT_BASE_URL,
            stream_batch_sentences=stream_batch_sentences,
            **kwargs,
        )
        logger.info(
            "Mistral LLM ready: model=%s reasoning_effort=%s stream=%s",
            self.model_name,
            self.reasoning_effort,
            self.stream,
        )

    @staticmethod
    def _resolve_api_key(api_key: Optional[str]) -> str:
        """Resolve the key from the flag then the environment, failing loudly.

        A missing key must stop startup rather than surface as a 401 in the
        middle of a conversation.
        """
        resolved = (api_key or os.environ.get("MISTRAL_API_KEY") or "").strip()
        if not resolved:
            raise MistralAuthError(
                "No Mistral API key configured. Set MISTRAL_API_KEY in the environment (or a .env file), "
                "or pass --mistral_api_key."
            )
        return resolved

    @staticmethod
    def _resolve_reasoning_effort(reasoning_effort: Optional[str]) -> str:
        normalized = str(reasoning_effort or "none").strip().lower()
        if normalized not in REASONING_EFFORT_LEVELS:
            raise ValueError(
                f"Unsupported mistral_reasoning_effort value {reasoning_effort!r}. "
                f"Supported values: {', '.join(REASONING_EFFORT_LEVELS)}"
            )
        return normalized

    @classmethod
    def _build_extra_body(
        cls,
        base_url: Optional[str],
        disable_thinking: bool,
        reasoning_effort: Optional[str],
    ) -> Optional[dict[str, Any]]:
        """Mistral needs no ``extra_body``.

        The base class uses it to reach providers that only disable reasoning via
        ``chat_template_kwargs``; Mistral takes ``reasoning_effort`` as a real
        request parameter instead (see :meth:`_build_optional_kwargs`), and
        sending unknown body keys risks a 422.
        """
        return None

    # ── base hooks ──────────────────────────────────────────────────────────--

    def _build_optional_kwargs(self, req_tools: Any, req_tool_choice: Any) -> dict[str, Any]:
        optional_kwargs = super()._build_optional_kwargs(req_tools, req_tool_choice)
        if self.reasoning_effort != "none":
            # Omitted rather than sent as "none" so models without an adjustable
            # reasoning level accept the request unchanged.
            optional_kwargs["reasoning_effort"] = self.reasoning_effort
        return optional_kwargs

    def _iter_events(self, api_response: Any) -> Iterator[ProviderEvent]:
        """Map the Mistral response to provider events with reasoning removed.

        Two passes, because the two shapes of reasoning live at different levels:
        structured ``thinking`` parts are dropped from the raw payload before the
        base class ever sees them, and ``<think>`` spans are filtered out of the
        normalised text events afterwards.
        """
        normalized = self._drop_thinking_parts(api_response)
        yield from self._filter_think_spans(super()._iter_events(normalized))

    def _drop_thinking_parts(self, api_response: Any) -> Any:
        if self.stream:
            return self._drop_thinking_parts_stream(api_response)
        return self._drop_thinking_parts_response(api_response)

    @staticmethod
    def _drop_thinking_parts_stream(api_response: Any) -> Iterator[Any]:
        """Rewrite each chunk's ``delta.content`` down to plain answer text.

        The base class expects a string there; a reasoning model sends a list of
        content parts, which would otherwise be concatenated onto the assistant
        text as-is.
        """
        for chunk in api_response:
            choices = getattr(chunk, "choices", None)
            if choices:
                delta = getattr(choices[0], "delta", None)
                if delta is not None and not isinstance(getattr(delta, "content", None), (str, type(None))):
                    delta.content = _answer_text(delta.content) or None
            yield chunk

    @staticmethod
    def _drop_thinking_parts_response(api_response: Any) -> Any:
        choices = getattr(api_response, "choices", None)
        if choices:
            message = getattr(choices[0], "message", None)
            if message is not None and not isinstance(getattr(message, "content", None), (str, type(None))):
                message.content = _answer_text(message.content) or None
        return api_response

    @staticmethod
    def _filter_think_spans(events: Iterator[ProviderEvent]) -> Iterator[ProviderEvent]:
        """Strip ``<think>…</think>`` from text events, including across deltas.

        The assistant message written back to history is filtered too, so a
        follow-up turn is not re-primed with the model's own reasoning.
        """
        think = _ThinkTagFilter()

        for event in events:
            if isinstance(event, TextDelta):
                visible = think.feed(event.text)
                if visible:
                    yield TextDelta(text=visible)
                continue

            # Any non-text event ends the run of deltas, so release what was held.
            tail = think.flush()
            if tail:
                yield TextDelta(text=tail)

            if isinstance(event, AssistantMessage):
                filtered = _ThinkTagFilter()
                content: list[AssistantContent] = []
                for part in event.content:
                    text = filtered.feed(part.text or "") + filtered.flush()
                    if text.strip():
                        content.append(part.model_copy(update={"text": text}))
                if content:
                    yield AssistantMessage(content=content)
                continue

            yield event

        tail = think.flush()
        if tail:
            yield TextDelta(text=tail)

    def on_session_end(self) -> None:
        logger.debug("Mistral language model session state reset")
