"""Registry of the local STT models the pipeline can run.

The registry is the single source of truth behind three things: the preset cards
in the demo's Settings window, the ``/v1/stt/models`` endpoint, and the
``--models all`` mode of ``scripts/benchmark_stt.py``.

The bars the UI draws are computed here rather than in JavaScript, and they are
computed *linearly* from measured numbers so their length means something:

* speed     — ``100 * rtfx / max(rtfx)``. A model with a sixth of the fastest
  model's throughput fills a sixth of the bar.
* accuracy  — ``100 * min(wer) / wer``. WER is an error rate, so the best model
  is the one with the smallest number and the ratio is inverted.

A model whose ``wer``/``rtfx`` has never been measured gets ``None``, not a
guess: the UI renders "not measured" and points at ``make bench-stt``. Seeded
figures come from the Open ASR Leaderboard and carry their citation in
``source``; ``make bench-stt`` replaces them with numbers from the local device.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Optional

DEFAULT_REGISTRY_PATH = Path(__file__).with_name("stt_models.json")

# Order the preset cards appear in, fastest first.
PRESET_ORDER = ("speed", "balanced", "quality")


@dataclass(frozen=True)
class STTModel:
    """One entry in the registry."""

    id: str
    label: str
    hf_repo: str
    params_m: float
    languages: int
    license: str
    streaming: str
    realtime: bool
    # None for entries listed only for comparison (no handler ships for them).
    preset: Optional[str] = None
    handler: Optional[str] = None
    # Word error rate in percent (lower is better) and real-time factor (higher
    # is faster). None until measured — never a placeholder.
    wer: Optional[float] = None
    rtfx: Optional[float] = None
    # "leaderboard", or the device the local benchmark ran on. None when unmeasured.
    measured_on: Optional[str] = None
    source: Optional[str] = None
    notes: str = ""

    @property
    def selectable(self) -> bool:
        """Whether a handler exists for this model, i.e. the UI may offer it."""
        return self.handler is not None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "STTModel":
        return cls(
            id=str(raw["id"]),
            label=str(raw["label"]),
            hf_repo=str(raw["hf_repo"]),
            params_m=float(raw["params_m"]),
            languages=int(raw["languages"]),
            license=str(raw["license"]),
            streaming=str(raw["streaming"]),
            realtime=bool(raw["realtime"]),
            preset=_opt_str(raw.get("preset")),
            handler=_opt_str(raw.get("handler")),
            wer=_opt_float(raw.get("wer")),
            rtfx=_opt_float(raw.get("rtfx")),
            measured_on=_opt_str(raw.get("measured_on")),
            source=_opt_str(raw.get("source")),
            notes=str(raw.get("notes") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "preset": self.preset,
            "handler": self.handler,
            "hf_repo": self.hf_repo,
            "params_m": self.params_m,
            "languages": self.languages,
            "license": self.license,
            "streaming": self.streaming,
            "realtime": self.realtime,
            "wer": self.wer,
            "rtfx": self.rtfx,
            "measured_on": self.measured_on,
            "source": self.source,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class Bars:
    """Bar fills in percent, or None where the figure has not been measured."""

    speed: Optional[float]
    accuracy: Optional[float]


def _opt_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _opt_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    number = float(value)
    # A non-positive rate is not a measurement; treat it as missing rather than
    # letting it divide the bar math.
    return number if number > 0 else None


def _clamp_percent(value: float) -> float:
    return round(max(0.0, min(100.0, value)), 1)


class STTModelRegistry:
    """An immutable view over the registry file."""

    def __init__(self, models: Iterable[STTModel], schema_version: int = 1) -> None:
        self.models: tuple[STTModel, ...] = tuple(models)
        self.schema_version = schema_version
        self._by_id = {model.id: model for model in self.models}

    # ── loading / saving ──────────────────────────────────────────────────────

    @classmethod
    def load(cls, path: Path | str | None = None) -> "STTModelRegistry":
        registry_path = Path(path) if path is not None else DEFAULT_REGISTRY_PATH
        raw = json.loads(registry_path.read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "STTModelRegistry":
        return cls(
            models=[STTModel.from_dict(entry) for entry in raw.get("models", [])],
            schema_version=int(raw.get("schema_version", 1)),
        )

    def save(self, path: Path | str | None = None) -> None:
        """Write the registry back, preserving the file's leading `$comment`."""
        registry_path = Path(path) if path is not None else DEFAULT_REGISTRY_PATH
        preserved: dict[str, Any] = {}
        if registry_path.exists():
            existing = json.loads(registry_path.read_text(encoding="utf-8"))
            if isinstance(existing.get("$comment"), list):
                preserved["$comment"] = existing["$comment"]
        payload = {
            **preserved,
            "schema_version": self.schema_version,
            "models": [model.to_dict() for model in self.models],
        }
        registry_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # ── lookups ───────────────────────────────────────────────────────────────

    def get(self, model_id: str) -> STTModel:
        try:
            return self._by_id[model_id]
        except KeyError:
            known = ", ".join(sorted(self._by_id)) or "(registry is empty)"
            raise KeyError(f"Unknown STT model id {model_id!r}. Known ids: {known}") from None

    def find(self, model_id: str) -> Optional[STTModel]:
        return self._by_id.get(model_id)

    def presets(self) -> list[STTModel]:
        """The curated ladder, fastest first. Comparison-only entries excluded."""
        chosen = [m for m in self.models if m.preset in PRESET_ORDER and m.selectable]
        return sorted(chosen, key=lambda m: PRESET_ORDER.index(str(m.preset)))

    def selectable_ids(self) -> tuple[str, ...]:
        return tuple(m.id for m in self.models if m.selectable)

    # ── bar math ──────────────────────────────────────────────────────────────

    def _best_rtfx(self) -> Optional[float]:
        measured = [m.rtfx for m in self.models if m.rtfx is not None]
        return max(measured) if measured else None

    def _best_wer(self) -> Optional[float]:
        measured = [m.wer for m in self.models if m.wer is not None]
        return min(measured) if measured else None

    def bars(self, model: STTModel) -> Bars:
        """Bar fills for one model, relative to the best measured entry.

        Both are strict ratios: half the throughput is half the bar, twice the
        error rate is half the bar. Unmeasured figures stay None.
        """
        best_rtfx = self._best_rtfx()
        best_wer = self._best_wer()
        speed = None
        if model.rtfx is not None and best_rtfx:
            speed = _clamp_percent(100.0 * model.rtfx / best_rtfx)
        accuracy = None
        if model.wer is not None and best_wer:
            accuracy = _clamp_percent(100.0 * best_wer / model.wer)
        return Bars(speed=speed, accuracy=accuracy)

    # ── serialisation for the API / UI ────────────────────────────────────────

    def to_payload(self) -> dict[str, Any]:
        """The shape ``GET /v1/stt/models`` and ``GET /api/stt-models`` return.

        Bars ship pre-computed alongside the raw ``wer``/``rtfx`` so the front-end
        can print the real numbers next to every bar without doing arithmetic of
        its own.
        """
        models = []
        for model in self.models:
            bars = self.bars(model)
            models.append({**model.to_dict(), "bars": {"speed": bars.speed, "accuracy": bars.accuracy}})
        return {
            "schema_version": self.schema_version,
            "presets": [m.id for m in self.presets()],
            "models": models,
        }

    # ── measurements ──────────────────────────────────────────────────────────

    def with_measurement(
        self,
        model_id: str,
        *,
        rtfx: Optional[float] = None,
        wer: Optional[float] = None,
        measured_on: str,
    ) -> "STTModelRegistry":
        """Return a copy with one model's measured figures replaced.

        Only the figures actually passed are overwritten: a benchmark run that
        measured throughput but had no reference transcripts leaves ``wer``
        alone rather than blanking a known number.
        """
        target = self.get(model_id)
        updated = replace(
            target,
            rtfx=rtfx if rtfx is not None else target.rtfx,
            wer=wer if wer is not None else target.wer,
            measured_on=measured_on,
            source=None if rtfx is not None or wer is not None else target.source,
        )
        return STTModelRegistry(
            models=[updated if m.id == model_id else m for m in self.models],
            schema_version=self.schema_version,
        )
