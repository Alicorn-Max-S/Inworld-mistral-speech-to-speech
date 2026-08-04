"""Unit tests for the STT model registry and its bar arithmetic.

The bars in the demo's Settings window are the user-visible claim that one
preset is faster or more accurate than another, so the arithmetic behind them is
tested directly: the fill is a ratio, and an unmeasured model gets no fill at
all rather than a flattering default.
"""

from __future__ import annotations

import json

import pytest

from speech_to_speech.s2s_pipeline import STT_PRESET_IDS
from speech_to_speech.STT.model_registry import PRESET_ORDER, STTModel, STTModelRegistry


def _model(model_id: str, **overrides) -> STTModel:
    fields = dict(
        id=model_id,
        label=model_id,
        hf_repo=f"org/{model_id}",
        params_m=100.0,
        languages=1,
        license="MIT",
        streaming="native",
        realtime=True,
        preset="speed",
        handler=model_id,
    )
    fields.update(overrides)
    return STTModel(**fields)


# ── bar arithmetic ───────────────────────────────────────────────────────────


def test_a_model_with_a_sixth_of_the_throughput_fills_a_sixth_of_the_bar():
    registry = STTModelRegistry([_model("fast", rtfx=3000.0), _model("slow", rtfx=500.0)])

    assert registry.bars(registry.get("fast")).speed == 100.0
    # 500 / 3000 = 1/6.
    assert registry.bars(registry.get("slow")).speed == pytest.approx(16.7, abs=0.05)


def test_accuracy_bar_inverts_the_error_rate():
    registry = STTModelRegistry([_model("good", wer=5.0), _model("bad", wer=20.0)])

    assert registry.bars(registry.get("good")).accuracy == 100.0
    # Four times the errors is a quarter of the bar.
    assert registry.bars(registry.get("bad")).accuracy == 25.0


def test_an_unmeasured_model_gets_no_bar_rather_than_a_default_one():
    registry = STTModelRegistry([_model("measured", rtfx=100.0, wer=5.0), _model("unmeasured")])

    bars = registry.bars(registry.get("unmeasured"))
    assert bars.speed is None
    assert bars.accuracy is None


def test_bars_are_none_for_everyone_when_nothing_has_been_measured():
    registry = STTModelRegistry([_model("a"), _model("b")])

    for model in registry.models:
        assert registry.bars(model) == registry.bars(registry.get("a"))
        assert registry.bars(model).speed is None


def test_non_positive_figures_are_treated_as_missing():
    """A zero or negative rate is a broken measurement, not a slow model."""
    registry = STTModelRegistry.from_dict(
        {"models": [_model("ok", rtfx=100.0).to_dict(), {**_model("broken").to_dict(), "rtfx": 0, "wer": -1}]}
    )

    broken = registry.get("broken")
    assert broken.rtfx is None
    assert broken.wer is None
    assert registry.bars(broken).speed is None


def test_payload_carries_both_the_raw_figures_and_the_bars():
    """The UI prints the real numbers beside every bar, so both must ship."""
    registry = STTModelRegistry([_model("a", rtfx=3000.0, wer=6.0), _model("b", rtfx=1500.0, wer=12.0)])

    payload = registry.to_payload()
    by_id = {m["id"]: m for m in payload["models"]}

    assert by_id["b"]["rtfx"] == 1500.0
    assert by_id["b"]["wer"] == 12.0
    assert by_id["b"]["bars"] == {"speed": 50.0, "accuracy": 50.0}


# ── measurements ─────────────────────────────────────────────────────────────


def test_recording_a_measurement_stamps_the_device_and_drops_the_citation():
    registry = STTModelRegistry([_model("a", rtfx=3332.7, wer=6.32, measured_on="leaderboard", source="cited")])

    updated = registry.with_measurement("a", rtfx=800.0, wer=7.5, measured_on="laptop (cpu)")

    assert updated.get("a").rtfx == 800.0
    assert updated.get("a").wer == 7.5
    assert updated.get("a").measured_on == "laptop (cpu)"
    # The leaderboard citation no longer describes these numbers.
    assert updated.get("a").source is None
    # The original is untouched — the registry is a value, not a mutable store.
    assert registry.get("a").rtfx == 3332.7


def test_a_run_without_reference_transcripts_keeps_the_known_wer():
    registry = STTModelRegistry([_model("a", rtfx=3332.7, wer=6.32, measured_on="leaderboard")])

    updated = registry.with_measurement("a", rtfx=800.0, wer=None, measured_on="laptop")

    assert updated.get("a").rtfx == 800.0
    assert updated.get("a").wer == 6.32


def test_saving_preserves_the_explanatory_comment(tmp_path):
    path = tmp_path / "stt_models.json"
    path.write_text(
        json.dumps({"$comment": ["why these numbers are null"], "schema_version": 1, "models": []}),
        encoding="utf-8",
    )

    STTModelRegistry([_model("a")]).save(path)

    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["$comment"] == ["why these numbers are null"]
    assert [m["id"] for m in written["models"]] == ["a"]


def test_an_unknown_id_names_what_is_available():
    registry = STTModelRegistry([_model("a"), _model("b")])

    with pytest.raises(KeyError, match="a, b"):
        registry.get("nope")


# ── the shipped registry ─────────────────────────────────────────────────────


def test_the_shipped_presets_match_the_pipeline_ladder():
    """The registry and the CLI must offer the same three presets."""
    registry = STTModelRegistry.load()

    assert set(m.id for m in registry.presets()) == set(STT_PRESET_IDS)


def test_every_shipped_preset_is_buildable_and_ordered_fastest_first():
    registry = STTModelRegistry.load()
    presets = registry.presets()

    assert [m.preset for m in presets] == list(PRESET_ORDER)
    for model in presets:
        assert model.handler, f"{model.id} claims a preset slot but has no handler"
        assert model.realtime, f"{model.id} is offered as a preset but is not realtime-capable"


def test_comparison_only_entries_are_listed_but_never_offered():
    """Granite/Cohere are in the registry to show the cost of their accuracy."""
    registry = STTModelRegistry.load()
    comparison = [m for m in registry.models if not m.selectable]

    assert comparison, "the registry should keep the non-realtime models for comparison"
    for model in comparison:
        assert model.id not in registry.selectable_ids()
        assert model.notes, f"{model.id} is listed without saying why it isn't a preset"


def test_shipped_figures_are_either_cited_or_absent():
    """No entry may carry a number nobody can trace."""
    registry = STTModelRegistry.load()

    for model in registry.models:
        if model.wer is None and model.rtfx is None:
            assert model.measured_on is None
            continue
        assert model.measured_on, f"{model.id} has figures but no record of where they came from"
        if model.measured_on == "leaderboard":
            assert model.source, f"{model.id} cites the leaderboard without saying which numbers"
