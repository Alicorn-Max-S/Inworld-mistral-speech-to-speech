"""Unit tests for the Mistral LLM backend.

The point of most of these is one guarantee: reasoning output must never reach
the TTS queue. Mistral emits its thinking either as structured ``thinking``
content parts or as a ``<think>…</think>`` span ahead of the answer, and both
would otherwise be spoken aloud.

No GPU and no live server: the OpenAI client is faked at the module level, so
the parse/filter logic runs purely in-process.
"""

from __future__ import annotations

import queue
import threading
from types import SimpleNamespace

import pytest
from openai.types.realtime.realtime_session_create_request import RealtimeSessionCreateRequest

import speech_to_speech.LLM.base_openai_compatible_language_model as base_mod
import speech_to_speech.LLM.chat_completions_language_model as ccm
from speech_to_speech.api.openai_realtime.runtime_config import ModelSelection, RuntimeConfig
from speech_to_speech.LLM.base_openai_compatible_language_model import AssistantMessage, TextDelta
from speech_to_speech.LLM.chat import Chat, make_user_message
from speech_to_speech.LLM.mistral_language_model import (
    DEFAULT_BASE_URL,
    MistralApiModelHandler,
    MistralAuthError,
    _answer_text,
    _ThinkTagFilter,
)
from speech_to_speech.pipeline.messages import (
    EndOfResponse,
    GenerateResponseRequest,
    LLMResponseChunk,
    TokenUsage,
)

# ── Fakes ────────────────────────────────────────────────────────────────────


class _FakeStream:
    """Iterable stand-in for openai.Stream; yields preset chunks."""

    def __init__(self, chunks):
        self._chunks = chunks

    def __iter__(self):
        return iter(self._chunks)

    def close(self):
        pass


# Make the handler's ``isinstance(resp, Stream)`` check recognise our fake.
ccm.Stream = _FakeStream


class _FakeCompletions:
    def __init__(self):
        self.next_result = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.next_result

    @property
    def last_kwargs(self):
        return self.calls[-1] if self.calls else None


class _FakeClient:
    def __init__(self, *a, **k):
        self.init_kwargs = k
        self.chat = SimpleNamespace(completions=_FakeCompletions())

    def with_options(self, **kwargs):
        return self


def _make_handler(stream=True, **overrides):
    """Build a handler whose warmup hits the fake client (no network)."""
    kwargs = dict(model_name="mistral-small-latest", api_key="k", stream=stream, compact_history=False)
    kwargs.update(overrides)
    orig_openai = base_mod.OpenAI
    base_mod.OpenAI = _FakeClient
    try:
        return MistralApiModelHandler(threading.Event(), queue.Queue(), queue.Queue(), setup_kwargs=kwargs)
    finally:
        base_mod.OpenAI = orig_openai


def _chunk(content=None, tool_calls=None, usage=None):
    choices = []
    if content is not None or tool_calls is not None:
        choices = [SimpleNamespace(delta=SimpleNamespace(content=content, tool_calls=tool_calls), finish_reason=None)]
    return SimpleNamespace(choices=choices, usage=usage)


def _drive(handler, user="Hallo"):
    """Run one turn and return everything that would reach TTS."""
    chat = Chat(10)
    chat.add_item(make_user_message(user))
    rc = RuntimeConfig(chat=chat, session=RealtimeSessionCreateRequest(type="realtime", instructions="Be brief."))
    req = GenerateResponseRequest(runtime_config=rc, response=None, language_code="en", turn_id="t", turn_revision=0)

    # Each chunk is one sentence batch, so join them the way the TTS stage sees them.
    parts, usage, end = [], None, None
    for out in handler.process(req):
        if isinstance(out, LLMResponseChunk):
            parts.append(out.text)
        elif isinstance(out, TokenUsage):
            usage = (out.input_tokens, out.output_tokens)
        elif isinstance(out, EndOfResponse):
            end = out
    return " ".join(p for p in parts if p), usage, chat, end


# ── <think> span filtering ───────────────────────────────────────────────────


def test_think_filter_removes_a_whole_span():
    f = _ThinkTagFilter()
    assert f.feed("<think>plan the answer</think>Hello there.") == "Hello there."
    assert f.flush() == ""


def test_think_filter_handles_a_tag_split_across_fragments():
    f = _ThinkTagFilter()
    # The opening tag arrives in three pieces, so nothing may be released early.
    assert f.feed("<th") == ""
    assert f.feed("ink>secret") == ""
    assert f.feed(" reasoning</thi") == ""
    assert f.feed("nk>Answer.") == "Answer."
    assert f.flush() == ""


def test_think_filter_releases_held_back_text_that_was_not_a_tag():
    f = _ThinkTagFilter()
    # "<" could have started "<think>", so it is held until the next fragment.
    assert f.feed("a <") == "a "
    assert f.feed("b") == "<b"
    assert f.flush() == ""


def test_think_filter_flush_releases_a_trailing_partial_tag():
    f = _ThinkTagFilter()
    assert f.feed("done <thi") == "done "
    assert f.flush() == "<thi"


def test_think_filter_discards_an_unterminated_span():
    f = _ThinkTagFilter()
    assert f.feed("<think>still reasoning when the stream died") == ""
    assert f.flush() == ""


def test_think_filter_handles_multiple_spans():
    f = _ThinkTagFilter()
    assert f.feed("<think>a</think>One. <think>b</think>Two.") == "One. Two."


# ── structured thinking parts ────────────────────────────────────────────────


def test_answer_text_drops_thinking_parts():
    content = [
        {"type": "thinking", "thinking": [{"type": "text", "text": "deliberating"}]},
        {"type": "text", "text": "Hello "},
        {"type": "text", "text": "there."},
    ]
    assert _answer_text(content) == "Hello there."


def test_answer_text_passes_plain_strings_through():
    assert _answer_text("Hello.") == "Hello."
    assert _answer_text(None) == ""
    assert _answer_text(object()) == ""


# ── end-to-end: nothing reasoning-shaped reaches TTS ─────────────────────────


def test_streamed_think_span_never_reaches_the_tts_output():
    handler = _make_handler()
    handler.client.chat.completions.next_result = _FakeStream(
        [
            _chunk(content="<think>The user said hallo. "),
            _chunk(content="I should greet them.</think>"),
            _chunk(content="Hi! How can I help?"),
            _chunk(usage=SimpleNamespace(prompt_tokens=7, completion_tokens=5)),
        ]
    )

    text, usage, chat, end = _drive(handler)

    assert "think" not in text
    assert "greet them" not in text
    assert text.strip() == "Hi! How can I help?"
    assert usage == (7, 5)
    assert end is not None and end.error is None


def test_streamed_structured_thinking_parts_never_reach_the_tts_output():
    handler = _make_handler()
    handler.client.chat.completions.next_result = _FakeStream(
        [
            _chunk(content=[{"type": "thinking", "thinking": [{"type": "text", "text": "deliberating"}]}]),
            _chunk(content=[{"type": "text", "text": "Bonjour."}]),
        ]
    )

    text, _usage, _chat, _end = _drive(handler)

    assert text.strip() == "Bonjour."
    assert "deliberating" not in text


def test_history_write_back_is_also_stripped_of_reasoning():
    """A leaked <think> span in history would re-prime the model on the next turn."""
    handler = _make_handler()
    handler.client.chat.completions.next_result = _FakeStream(
        [
            _chunk(content="<think>hidden</think>Visible answer."),
        ]
    )

    _text, _usage, chat, _end = _drive(handler)

    written = str([item.get("content") for item in chat.to_transformers_chat() if item.get("role") == "assistant"])
    assert "hidden" not in written
    assert "Visible answer." in written


def test_non_streaming_structured_thinking_is_stripped():
    handler = _make_handler(stream=False)
    handler.client.chat.completions.next_result = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=[
                        {"type": "thinking", "thinking": [{"type": "text", "text": "deliberating"}]},
                        {"type": "text", "text": "Short answer."},
                    ],
                    tool_calls=[],
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2),
    )

    text, usage, _chat, _end = _drive(handler)

    assert text.strip() == "Short answer."
    assert usage == (3, 2)


def test_filter_passes_non_text_events_through_unchanged():
    usage_event = SimpleNamespace(kind="usage")
    events = iter([TextDelta(text="<think>x</think>Hi."), usage_event])

    out = list(MistralApiModelHandler._filter_think_spans(events))

    assert out[0] == TextDelta(text="Hi.")
    assert out[-1] is usage_event


def test_filter_drops_an_assistant_message_that_was_only_reasoning():
    events = iter(
        [
            TextDelta(text="<think>only thinking</think>"),
            AssistantMessage(content=[{"type": "output_text", "text": "<think>only thinking</think>"}]),
        ]
    )

    out = list(MistralApiModelHandler._filter_think_spans(events))

    assert out == []


# ── reasoning_effort plumbing ────────────────────────────────────────────────


def test_reasoning_effort_none_is_omitted_from_the_request():
    handler = _make_handler()
    handler.client.chat.completions.next_result = _FakeStream([_chunk(content="Hi.")])

    _drive(handler)

    assert "reasoning_effort" not in handler.client.chat.completions.last_kwargs


def test_reasoning_effort_is_sent_as_a_request_parameter_when_set():
    handler = _make_handler(reasoning_effort="high")
    handler.client.chat.completions.next_result = _FakeStream([_chunk(content="Hi.")])

    _drive(handler)

    assert handler.client.chat.completions.last_kwargs["reasoning_effort"] == "high"


def test_no_extra_body_is_sent_to_mistral():
    """chat_template_kwargs is a vLLM-ism; Mistral can reject unknown body keys."""
    handler = _make_handler()
    handler.client.chat.completions.next_result = _FakeStream([_chunk(content="Hi.")])

    _drive(handler)

    assert handler.client.chat.completions.last_kwargs["extra_body"] is None


def test_unknown_reasoning_effort_is_rejected_at_startup():
    with pytest.raises(ValueError, match="mistral_reasoning_effort"):
        _make_handler(reasoning_effort="turbo")


# ── configuration ────────────────────────────────────────────────────────────


def test_missing_api_key_fails_fast_with_an_actionable_message(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(MistralAuthError, match="MISTRAL_API_KEY"):
        _make_handler(api_key=None)


def test_api_key_falls_back_to_the_environment(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "from-env")
    handler = _make_handler(api_key=None)

    assert handler.client.init_kwargs["api_key"] == "from-env"


def test_base_url_defaults_to_the_mistral_api():
    handler = _make_handler()

    assert handler.client.init_kwargs["base_url"] == DEFAULT_BASE_URL


def test_stream_batch_sentences_defaults_to_one():
    handler = _make_handler()

    assert handler.stream_batch_sentences == 1


# ── session model selection ──────────────────────────────────────────────────
# The Settings window changes the model and the thinking level mid-conversation,
# so the handler reads both per turn instead of latching them at connect.


def _drive_with_selection(handler, **selection):
    """Run one turn with a session that picked its own model / thinking level."""
    chat = Chat(10)
    chat.add_item(make_user_message("Hallo"))
    rc = RuntimeConfig(
        chat=chat,
        session=RealtimeSessionCreateRequest(type="realtime", instructions="Be brief."),
        models=ModelSelection(**selection),
    )
    req = GenerateResponseRequest(runtime_config=rc, response=None, language_code="en", turn_id="t", turn_revision=0)
    return [out for out in handler.process(req)]


def test_the_session_model_is_used_for_the_request():
    handler = _make_handler(stream=False)
    handler._reasoning_support = {"mistral-medium-latest": True}

    _drive_with_selection(handler, llm_model="mistral-medium-latest")

    assert handler.client.chat.completions.last_kwargs["model"] == "mistral-medium-latest"


def test_the_session_thinking_level_is_sent_as_a_request_parameter():
    handler = _make_handler(stream=False)
    handler._reasoning_support = {"mistral-small-latest": True}

    _drive_with_selection(handler, reasoning_effort="high")

    assert handler.client.chat.completions.last_kwargs["reasoning_effort"] == "high"


def test_thinking_off_omits_the_parameter_entirely():
    """Models without an adjustable level reject the parameter, so don't send it."""
    handler = _make_handler(stream=False)

    _drive_with_selection(handler, reasoning_effort="none")

    assert "reasoning_effort" not in handler.client.chat.completions.last_kwargs


def test_asking_a_non_reasoning_model_to_think_is_an_error_not_a_silent_drop():
    handler = _make_handler(stream=False)
    handler._reasoning_support = {"codestral-latest": False}
    handler.client.chat.completions.calls.clear()  # drop the warmup call

    outputs = _drive_with_selection(handler, llm_model="codestral-latest", reasoning_effort="high")

    end = next(o for o in outputs if isinstance(o, EndOfResponse))
    assert end.error is not None
    assert "codestral-latest" in end.error
    assert "reasoning_effort" in end.error
    # Nothing was sent upstream, and nothing was spoken.
    assert handler.client.chat.completions.calls == []
    assert not [o for o in outputs if isinstance(o, LLMResponseChunk)]


def test_a_non_reasoning_model_is_fine_as_long_as_thinking_stays_off():
    handler = _make_handler(stream=False)
    handler._reasoning_support = {"codestral-latest": False}

    outputs = _drive_with_selection(handler, llm_model="codestral-latest", reasoning_effort="none")

    end = next(o for o in outputs if isinstance(o, EndOfResponse))
    assert end.error is None
    assert handler.client.chat.completions.last_kwargs["model"] == "codestral-latest"


def test_an_unreachable_model_list_lets_the_request_through_rather_than_guessing():
    """The fake client has no models endpoint, so capabilities are unknown."""
    handler = _make_handler(stream=False)

    outputs = _drive_with_selection(handler, reasoning_effort="high")

    end = next(o for o in outputs if isinstance(o, EndOfResponse))
    assert end.error is None
    assert handler.client.chat.completions.last_kwargs["reasoning_effort"] == "high"


def test_an_unset_selection_keeps_the_models_configured_at_startup():
    handler = _make_handler(stream=False, model_name="mistral-large-latest")

    _drive_with_selection(handler)

    assert handler.client.chat.completions.last_kwargs["model"] == "mistral-large-latest"


def test_the_next_session_starts_from_the_configured_model_again():
    handler = _make_handler(stream=False, model_name="mistral-small-latest")
    handler._reasoning_support = {"mistral-large-latest": True, "mistral-small-latest": True}
    _drive_with_selection(handler, llm_model="mistral-large-latest", reasoning_effort="high")

    handler.on_session_end()

    assert handler.model_name == "mistral-small-latest"
    assert handler.reasoning_effort == "none"


def test_reasoning_capability_is_read_from_the_live_model_list():
    handler = _make_handler()
    handler.client.models = SimpleNamespace(
        list=lambda: [
            SimpleNamespace(model_dump=lambda: {"id": "magistral-medium-2601", "capabilities": {"reasoning": True}}),
            SimpleNamespace(model_dump=lambda: {"id": "codestral-2601", "capabilities": {"reasoning": False}}),
        ]
    )

    assert handler._model_supports_reasoning("magistral-medium-2601") is True
    assert handler._model_supports_reasoning("codestral-2601") is False
    # `-latest` aliases are often absent from the listing; the shipped list
    # covers them so a valid pick isn't reported as incapable.
    assert handler._model_supports_reasoning("mistral-medium-latest") is True
