"""Unit tests for the `s2s` model-selection block of `session.update`.

The Settings window changes the LLM model, the thinking level and the TTS model
mid-conversation, and this is the wire path that carries them. What matters is
that a partial update doesn't reset the picks the client didn't send, that a bad
value is refused rather than half-applied, and that our own block doesn't leak
into the Realtime session state we echo back.
"""

from __future__ import annotations

from openai.types.realtime import RealtimeErrorEvent
from openai.types.realtime.session_update_event import SessionUpdateEvent

from speech_to_speech.api.openai_realtime.runtime_config import (
    S2S_SESSION_NAMESPACE,
    ModelSelection,
    RuntimeConfig,
)


def _update(**session_fields) -> SessionUpdateEvent:
    session_fields.setdefault("type", "realtime")
    return SessionUpdateEvent(type="session.update", session=session_fields)  # type: ignore[arg-type]


class TestModelSelectionOverTheWire:
    def test_a_full_block_lands_on_the_runtime_config(self, service, conn_id, runtime_config):
        service.handle_session_update(
            conn_id,
            _update(
                s2s={
                    "llm_model": "mistral-medium-latest",
                    "reasoning_effort": "low",
                    "tts_model": "inworld-tts-1.5-max",
                    "tts_voice": "Ashley",
                }
            ),
        )

        assert runtime_config.models.llm_model == "mistral-medium-latest"
        assert runtime_config.models.reasoning_effort == "low"
        assert runtime_config.models.tts_model == "inworld-tts-1.5-max"
        assert runtime_config.models.tts_voice == "Ashley"

    def test_a_partial_update_keeps_the_picks_it_did_not_mention(self, service, conn_id, runtime_config):
        service.handle_session_update(
            conn_id,
            _update(s2s={"llm_model": "mistral-large-latest", "tts_model": "inworld-tts-2"}),
        )
        service.handle_session_update(conn_id, _update(s2s={"tts_model": "inworld-tts-1.5-mini"}))

        assert runtime_config.models.tts_model == "inworld-tts-1.5-mini"
        # Changing the voice model must not silently reset the language model.
        assert runtime_config.models.llm_model == "mistral-large-latest"

    def test_an_update_without_the_block_leaves_the_picks_alone(self, service, conn_id, runtime_config):
        service.handle_session_update(conn_id, _update(s2s={"llm_model": "mistral-medium-latest"}))
        service.handle_session_update(conn_id, _update(instructions="Be brief."))

        assert runtime_config.session.instructions == "Be brief."
        assert runtime_config.models.llm_model == "mistral-medium-latest"

    def test_an_unknown_thinking_level_is_refused_rather_than_applied(self, service, conn_id, runtime_config):
        error = service.handle_session_update(conn_id, _update(s2s={"reasoning_effort": "extreme"}))

        assert isinstance(error, RealtimeErrorEvent)
        assert error.error.type == "invalid_model_selection"
        assert runtime_config.models.reasoning_effort is None

    def test_an_unknown_field_is_refused(self, service, conn_id, runtime_config):
        """Typos must surface, not be dropped into a black hole."""
        error = service.handle_session_update(conn_id, _update(s2s={"llm_modell": "mistral-medium-latest"}))

        assert isinstance(error, RealtimeErrorEvent)
        assert runtime_config.models.llm_model is None

    def test_a_rejected_block_does_not_apply_the_rest_of_the_update(self, service, conn_id, runtime_config):
        service.handle_session_update(conn_id, _update(instructions="Original."))

        service.handle_session_update(conn_id, _update(instructions="Changed.", s2s={"reasoning_effort": "nope"}))

        assert runtime_config.session.instructions == "Original."

    def test_the_vendor_block_never_becomes_part_of_the_session(self, service, conn_id, runtime_config):
        """It is our extension, not Realtime session state to echo back."""
        service.handle_session_update(conn_id, _update(s2s={"llm_model": "mistral-medium-latest"}))

        dumped = runtime_config.session.model_dump()
        assert S2S_SESSION_NAMESPACE not in dumped
        assert getattr(runtime_config.session, S2S_SESSION_NAMESPACE, None) is None

    def test_the_voice_keeps_flowing_through_the_standard_field(self, service, conn_id, runtime_config):
        service.handle_session_update(
            conn_id,
            _update(audio={"output": {"voice": "Ashley"}}, s2s={"tts_model": "inworld-tts-1.5-max"}),
        )

        assert runtime_config.session.audio.output.voice == "Ashley"
        assert runtime_config.models.tts_model == "inworld-tts-1.5-max"


class TestApplyModelSelection:
    def test_unset_fields_are_not_written(self):
        cfg = RuntimeConfig()
        cfg.apply_model_selection(ModelSelection(llm_model="a", reasoning_effort="high"))

        cfg.apply_model_selection(ModelSelection.model_validate({"tts_model": "b"}))

        assert cfg.models.llm_model == "a"
        assert cfg.models.reasoning_effort == "high"
        assert cfg.models.tts_model == "b"

    def test_a_fresh_config_defaults_to_the_servers_own_models(self):
        cfg = RuntimeConfig()

        assert cfg.models.llm_model is None
        assert cfg.models.reasoning_effort is None
        assert cfg.models.tts_model is None
        assert cfg.models.tts_voice is None
