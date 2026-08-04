from __future__ import annotations

import logging
from typing import Optional

from openai.types.realtime import (
    RealtimeErrorEvent,
    SessionCreatedEvent,
    SessionUpdateEvent,
)
from openai.types.realtime.realtime_transcription_session_create_request import (
    RealtimeTranscriptionSessionCreateRequest,
)
from pydantic import ValidationError

from speech_to_speech.api.openai_realtime.handlers.base import RealtimeBaseHandler
from speech_to_speech.api.openai_realtime.runtime_config import (
    S2S_SESSION_NAMESPACE,
    ModelSelection,
    RuntimeConfig,
)

logger = logging.getLogger(__name__)


class SessionHandler(RealtimeBaseHandler):
    """Owns session lifecycle: config updates and session.created events."""

    def handle_session_update(self, conn_id: str, event: SessionUpdateEvent) -> Optional[RealtimeErrorEvent]:
        """Apply session config changes.

        Only ``RealtimeSessionCreateRequest`` sessions are accepted;
        ``RealtimeTranscriptionSessionCreateRequest`` sessions not yet supported.
        Incoming fields are deep-merged into the existing session so that
        partial updates preserve previously-set values.
        """
        s = event.session
        if s is None:
            return None

        if isinstance(s, RealtimeTranscriptionSessionCreateRequest):
            return self.make_error(
                message="Only 'realtime' session type is supported; transcription sessions are not.",
                _type="invalid_session_type",
            )

        model = getattr(s, "model", None)
        if model is not None:
            logger.info(f"Session model set to: {model}")

        cfg = self._state(conn_id).runtime_config
        error = self._apply_model_selection(cfg, s)
        if error is not None:
            return error

        current = cfg.session
        if current is None:
            cfg.session = s
        else:
            cfg.apply_session_update(s)
        logger.info("Session configuration updated")
        return None

    def _apply_model_selection(
        self,
        cfg: RuntimeConfig,
        session: object,
    ) -> Optional[RealtimeErrorEvent]:
        """Merge the vendor-namespaced ``s2s`` model picks, if the client sent any.

        The block is taken off the session before the rest is merged: it is our
        own extension, not part of the Realtime session state, and echoing it
        back in ``session.created`` would suggest otherwise.
        """
        extra = getattr(session, "model_extra", None) or {}
        if S2S_SESSION_NAMESPACE not in extra:
            return None

        payload = extra.pop(S2S_SESSION_NAMESPACE)
        # Keep `model_fields_set` consistent with the dict we just popped from,
        # so the merge below doesn't try to copy a field that no longer exists.
        getattr(session, "__pydantic_fields_set__", set()).discard(S2S_SESSION_NAMESPACE)

        try:
            selection = ModelSelection.model_validate(payload)
        except ValidationError as exc:
            logger.info("Rejected %s model selection: %s", S2S_SESSION_NAMESPACE, exc)
            return self.make_error(
                message=f"Invalid '{S2S_SESSION_NAMESPACE}' model selection: {exc.errors()[0].get('msg', exc)}",
                _type="invalid_model_selection",
            )

        cfg.apply_model_selection(selection)
        logger.info(
            "Model selection updated: %s",
            selection.model_dump(exclude_none=True, exclude_unset=True),
        )
        return None

    def build_session_created(self, conn_id: str) -> SessionCreatedEvent:
        """Build a SessionCreatedEvent populated with the current config."""
        cfg = self._state(conn_id).runtime_config
        # The OpenAI GA protocol includes the session id in session.created.
        # The SDK model has no `id` field but allows extras, and model_dump()
        # carries them onto the wire.
        session = cfg.session.model_copy(update={"id": conn_id})
        return SessionCreatedEvent(
            type="session.created",
            event_id=self._next_event_id(),
            session=session,
        )
