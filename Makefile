# Convenience targets. Everything here is a thin wrapper around a command you
# can also run by hand; nothing is hidden behind make.

PYTHON ?= python
# Directory of .wav clips used to measure STT accuracy/throughput. Each clip may
# have a sibling .txt holding its reference transcript; clips without one still
# contribute to RTFx, they just can't contribute to WER.
CLIPS ?= clips
STT_REGISTRY ?= src/speech_to_speech/STT/stt_models.json
ITERATIONS ?= 3

.PHONY: bench-stt bench-tts lint typecheck test

## Measure every curated STT preset on this machine and write the numbers the
## demo's speed/accuracy bars are drawn from back into the registry.
bench-stt:
	$(PYTHON) scripts/benchmark_stt.py --models all --clips $(CLIPS) --json $(STT_REGISTRY) --iterations $(ITERATIONS)

## First-audio latency for the configured TTS backend.
bench-tts:
	$(PYTHON) scripts/benchmark_tts.py

lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

typecheck:
	mypy src/

test:
	pytest tests/ -q
