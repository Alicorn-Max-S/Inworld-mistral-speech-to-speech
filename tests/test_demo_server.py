import importlib
import json
import sys
from pathlib import Path

import pytest

DEMO_DIR = Path(__file__).resolve().parents[1] / "demo"
sys.path.insert(0, str(DEMO_DIR))
demo_auth = importlib.import_module("auth")
demo_server = importlib.import_module("server")


def test_current_access_token_normalizes_oauth_token(monkeypatch):
    monkeypatch.setattr(
        demo_auth,
        "current_oauth",
        lambda request: {"access_token": "  hf_user_token  "},
    )

    assert demo_auth.current_access_token(object()) == "hf_user_token"


def test_current_access_token_rejects_missing_or_empty_token(monkeypatch):
    monkeypatch.setattr(demo_auth, "current_oauth", lambda request: None)
    assert demo_auth.current_access_token(object()) is None

    monkeypatch.setattr(demo_auth, "current_oauth", lambda request: {"access_token": "  "})
    assert demo_auth.current_access_token(object()) is None


def test_load_balancer_headers_forward_signed_in_user_token(monkeypatch):
    monkeypatch.setattr(
        demo_server.auth,
        "current_access_token",
        lambda request: "hf_user_token",
    )

    assert demo_server._load_balancer_headers(object()) == {
        "Content-Type": "application/json",
        "User-Agent": "speech-to-speech-demo",
        "X-Reachy-Mini-Authorization": "Bearer hf_user_token",
    }


def test_load_balancer_headers_keep_anonymous_requests_credential_free(monkeypatch):
    monkeypatch.setattr(demo_server.auth, "current_access_token", lambda request: None)

    headers = demo_server._load_balancer_headers(object())

    assert headers == {
        "Content-Type": "application/json",
        "User-Agent": "speech-to-speech-demo",
    }


# ── Model pickers ────────────────────────────────────────────────────────────


def test_the_mistral_fallback_list_matches_the_package():
    """The demo container can't import the package, so the copy is asserted here."""
    from speech_to_speech.LLM.mistral_language_model import (
        MISTRAL_FALLBACK_MODELS,
        MISTRAL_FALLBACK_REASONING_MODELS,
    )

    assert demo_server.MISTRAL_FALLBACK_MODELS == MISTRAL_FALLBACK_MODELS
    assert demo_server.MISTRAL_FALLBACK_REASONING_MODELS == MISTRAL_FALLBACK_REASONING_MODELS


def test_chat_capable_filters_out_the_non_conversational_models():
    assert demo_server._chat_capable({"capabilities": {"completion_chat": True}}) is True
    assert demo_server._chat_capable({"capabilities": {"completion_chat": False}}) is False
    # An entry that reports nothing is kept: an extra option beats a missing one.
    assert demo_server._chat_capable({}) is True


def test_the_fallback_list_marks_which_models_can_think():
    models = demo_server._fallback_mistral_models()
    by_id = {m["id"]: m["reasoning"] for m in models}

    assert by_id["mistral-small-latest"] is True
    assert by_id["codestral-latest"] is False


def test_bar_fills_are_ratios_of_the_best_measured_model():
    """Same arithmetic as the package: a sixth of the throughput, a sixth of the bar."""
    payload = demo_server._with_bars(
        {
            "models": [
                {"id": "fast", "rtfx": 3000.0, "wer": 5.0, "preset": "speed", "handler": "fast"},
                {"id": "slow", "rtfx": 500.0, "wer": 20.0, "preset": "quality", "handler": "slow"},
            ]
        }
    )
    by_id = {m["id"]: m["bars"] for m in payload["models"]}

    assert by_id["fast"] == {"speed": 100.0, "accuracy": 100.0}
    assert by_id["slow"]["speed"] == pytest.approx(16.7, abs=0.05)
    assert by_id["slow"]["accuracy"] == 25.0


def test_an_unmeasured_model_gets_no_bar():
    payload = demo_server._with_bars(
        {"models": [{"id": "known", "rtfx": 100.0, "wer": 5.0}, {"id": "unknown", "rtfx": None, "wer": None}]}
    )
    by_id = {m["id"]: m["bars"] for m in payload["models"]}

    assert by_id["unknown"] == {"speed": None, "accuracy": None}


def test_only_models_with_a_handler_are_offered_as_presets():
    payload = demo_server._with_bars(
        {
            "models": [
                {"id": "usable", "preset": "speed", "handler": "usable"},
                {"id": "comparison-only", "preset": None, "handler": None},
            ]
        }
    )

    assert payload["presets"] == ["usable"]


def test_the_demo_bars_agree_with_the_package_on_the_shipped_registry():
    """Two implementations of the same arithmetic must not drift apart."""
    import json

    from speech_to_speech.STT.model_registry import DEFAULT_REGISTRY_PATH, STTModelRegistry

    raw = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
    demo_bars = {m["id"]: m["bars"] for m in demo_server._with_bars(raw)["models"]}

    registry = STTModelRegistry.load()
    for model in registry.models:
        bars = registry.bars(model)
        assert demo_bars[model.id] == {"speed": bars.speed, "accuracy": bars.accuracy}


def test_the_registry_endpoint_serves_the_shipped_presets():
    body = json.loads(demo_server.stt_models().body)

    assert body["available"] is True
    assert set(body["presets"]) == {"moonshine-streaming", "parakeet-tdt", "qwen3-asr"}


def test_the_registry_endpoint_says_so_when_the_file_is_missing(monkeypatch):
    monkeypatch.setattr(demo_server, "STT_REGISTRY_CANDIDATES", ["/nonexistent/stt_models.json"])

    body = json.loads(demo_server.stt_models().body)

    assert body["available"] is False
    assert body["models"] == []


async def test_the_model_list_falls_back_when_no_key_is_configured(monkeypatch):
    monkeypatch.setattr(demo_server, "MISTRAL_API_KEY", "")

    body = json.loads((await demo_server.mistral_models()).body)

    assert body["source"] == "fallback"
    assert body["reason"] == "no-key"
    assert [m["id"] for m in body["models"]] == list(demo_server.MISTRAL_FALLBACK_MODELS)


def test_the_stt_swap_targets_the_pinned_server_at_its_root():
    assert (
        demo_server._s2s_http_url("ws://localhost:8080/v1/realtime", "/v1/stt/model")
        == "http://localhost:8080/v1/stt/model"
    )
    assert demo_server._s2s_http_url("localhost:8080", "/v1/stt/model") == "http://localhost:8080/v1/stt/model"
    assert (
        demo_server._s2s_http_url("wss://example.com/v1/realtime", "/v1/stt/model")
        == "https://example.com/v1/stt/model"
    )


async def test_the_stt_swap_is_unavailable_without_a_pinned_server(monkeypatch):
    """Forwarding to a client-supplied target would make this an open proxy."""
    monkeypatch.setattr(demo_server, "SPEECH_TO_SPEECH_URL", "")

    with pytest.raises(demo_server.HTTPException) as excinfo:
        await demo_server.stt_model(demo_server.STTModelRequest(model="qwen3-asr"))

    assert excinfo.value.status_code == 404
