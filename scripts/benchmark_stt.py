"""
STT Benchmarking Script

This script benchmarks different Speech-to-Text (STT) handlers to compare their performance.
Measures: inference time, warmup time, memory usage, and transcription quality.

Two modes:

*Ad-hoc* — time named handlers on one clip:

    python benchmark_stt.py --audio_file path/to/audio.wav --iterations 10
    python benchmark_stt.py --audio_file path/to/audio.wav --handlers whisper mlx-audio-whisper

*Registry* — measure the curated presets and write the numbers the demo's
speed/accuracy bars are drawn from back into the registry:

    python benchmark_stt.py --models all --json src/speech_to_speech/STT/stt_models.json --clips clips/

Every clip is a .wav; a sibling .txt with the same stem is its reference
transcript, and WER is only reported for clips that have one. RTFx is total
audio seconds divided by total inference seconds, so it is directly comparable
with the Open ASR Leaderboard figure the registry ships as its seed. Results are
stamped with `measured_on` naming this machine, replacing the leaderboard
citation for that model — the bars then describe the hardware you actually run.
"""

import argparse
import json
import logging
import platform
import re
import socket
import time
from pathlib import Path
from queue import Queue
from threading import Event
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

from speech_to_speech.pipeline.messages import Transcription, VADAudio

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class BenchmarkResult:
    """Stores benchmark results for a single STT handler."""

    def __init__(self, handler_name: str):
        self.handler_name = handler_name
        self.warmup_time = 0.0
        self.inference_times: list[float] = []
        self.time_to_first_token: list[float] = []
        self.transcriptions: list[str] = []
        self.errors: list[str] = []

    def add_inference(self, time_taken: float, transcription: Any, ttft: Optional[float] = None):
        self.inference_times.append(time_taken)
        self.transcriptions.append(transcription)
        if ttft is not None:
            self.time_to_first_token.append(ttft)

    def add_error(self, error: str):
        self.errors.append(error)

    def get_stats(self) -> Dict[str, Any]:
        """Calculate statistics from benchmark results."""
        if not self.inference_times:
            return {
                "handler": self.handler_name,
                "status": "failed",
                "errors": self.errors,
            }

        stats = {
            "handler": self.handler_name,
            "warmup_time": self.warmup_time,
            "avg_inference_time": np.mean(self.inference_times),
            "min_inference_time": np.min(self.inference_times),
            "max_inference_time": np.max(self.inference_times),
            "std_inference_time": np.std(self.inference_times),
            "total_iterations": len(self.inference_times),
            "errors": self.errors,
            "sample_transcription": self.transcriptions[0] if self.transcriptions else None,
        }

        # Add time to first token stats if available
        if self.time_to_first_token:
            stats["avg_time_to_first_token"] = np.mean(self.time_to_first_token)
            stats["min_time_to_first_token"] = np.min(self.time_to_first_token)
            stats["max_time_to_first_token"] = np.max(self.time_to_first_token)
            stats["std_time_to_first_token"] = np.std(self.time_to_first_token)

        return stats


def load_audio(audio_path: str) -> np.ndarray:
    """Load audio file and return as numpy array."""
    logger.info(f"Loading audio from: {audio_path}")
    audio, sample_rate = sf.read(audio_path)

    # Convert to mono if stereo
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)

    # Resample to 16kHz if needed (most whisper models expect 16kHz)
    if sample_rate != 16000:
        logger.warning(f"Audio sample rate is {sample_rate}Hz, resampling to 16000Hz")
        try:
            import librosa
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
        except ImportError:
            logger.error("librosa not installed. Please install it with: pip install librosa")
            logger.error("Attempting scipy resampling as fallback...")
            from scipy import signal
            # Calculate resampling ratio
            num_samples = int(len(audio) * 16000 / sample_rate)
            audio = signal.resample(audio, num_samples)

    return audio.astype(np.float32)


def benchmark_handler(
    handler_name: str,
    audio: np.ndarray,
    iterations: int,
    handler_kwargs: Optional[Dict[str, Any]] = None
) -> BenchmarkResult:
    """Benchmark a single STT handler."""
    logger.info(f"Benchmarking {handler_name}...")
    result = BenchmarkResult(handler_name)

    try:
        # Create queues and events for handler
        stop_event = Event()
        queue_in: Queue[Any] = Queue()
        queue_out: Queue[Any] = Queue()

        handler: Any = None
        if handler_name == "whisper":
            from speech_to_speech.STT.whisper_stt_handler import WhisperSTTHandler
            setup_kwargs = handler_kwargs or {
                "model_name": "distil-whisper/distil-large-v3",
                "device": "cuda",
                "torch_dtype": "float16",
            }
            handler = WhisperSTTHandler(
                stop_event,
                queue_in=queue_in,
                queue_out=queue_out,
                setup_kwargs=setup_kwargs
            )

        elif handler_name == "whisper-mlx":
            from speech_to_speech.STT.lightning_whisper_mlx_handler import LightningWhisperSTTHandler
            setup_kwargs = handler_kwargs or {
                "model_name": "large-v3",
                "device": "mps",
            }
            handler = LightningWhisperSTTHandler(
                stop_event,
                queue_in=queue_in,
                queue_out=queue_out,
                setup_kwargs=setup_kwargs
            )

        elif handler_name == "mlx-audio-whisper":
            from speech_to_speech.STT.mlx_audio_whisper_handler import MLXAudioWhisperSTTHandler
            setup_kwargs = handler_kwargs or {
                "model_name": "mlx-community/whisper-large-v3-turbo",
            }
            handler = MLXAudioWhisperSTTHandler(
                stop_event,
                queue_in=queue_in,
                queue_out=queue_out,
                setup_kwargs=setup_kwargs
            )

        elif handler_name == "faster-whisper":
            from speech_to_speech.STT.faster_whisper_handler import FasterWhisperSTTHandler
            setup_kwargs = handler_kwargs or {
                "model_name": "large-v3",
                "device": "auto",
                "compute_type": "float16",
            }
            handler = FasterWhisperSTTHandler(
                stop_event,
                queue_in=queue_in,
                queue_out=queue_out,
                setup_kwargs=setup_kwargs
            )

        elif handler_name == "moonshine":
            from archive.STT.moonshine_handler import MoonshineSTTHandler
            handler = MoonshineSTTHandler(
                stop_event,
                queue_in=queue_in,
                queue_out=queue_out,
            )

        elif handler_name == "parakeet-tdt":
            from speech_to_speech.STT.parakeet_tdt_handler import ParakeetTDTSTTHandler
            setup_kwargs = handler_kwargs or {
                "device": "mps",
                "enable_live_transcription": False,
            }
            handler = ParakeetTDTSTTHandler(
                stop_event,
                queue_in=queue_in,
                queue_out=queue_out,
                setup_kwargs=setup_kwargs
            )

        elif handler_name == "parakeet-tdt-progressive":
            from speech_to_speech.STT.parakeet_tdt_handler import ParakeetTDTSTTHandler
            setup_kwargs = handler_kwargs or {
                "device": "mps",
                "enable_live_transcription": True,
                "live_transcription_update_interval": 0.25,
            }
            handler = ParakeetTDTSTTHandler(
                stop_event,
                queue_in=queue_in,
                queue_out=queue_out,
                setup_kwargs=setup_kwargs
            )
        else:
            raise ValueError(f"Unknown handler: {handler_name}")

        # Warmup is done in handler setup
        logger.info(f"Handler {handler_name} initialized and warmed up")

        # Additional warmup on the actual audio (excluded from timings)
        for _ in handler.process(VADAudio(audio=audio)):
            pass

        # Run benchmark iterations
        for i in range(iterations):
            logger.info(f"Iteration {i+1}/{iterations} for {handler_name}")

            start_time = time.perf_counter()

            # Process audio
            transcription = None
            time_to_first_token = None
            first_output = True

            for output in handler.process(VADAudio(audio=audio)):
                # Measure time to first token
                if first_output:
                    time_to_first_token = time.perf_counter() - start_time
                    first_output = False

                if isinstance(output, tuple):
                    transcription = output[0]  # (text, language)
                else:
                    transcription = output

            end_time = time.perf_counter()

            time_taken = end_time - start_time
            result.add_inference(time_taken, transcription, time_to_first_token)

            ttft_str = f", TTFT: {time_to_first_token:.4f}s" if time_to_first_token else ""
            text_preview = str(transcription)[:50] if transcription is not None else "(none)"
            logger.info(f"  Time: {time_taken:.4f}s{ttft_str}, Text: {text_preview}...")

        # Cleanup
        handler.cleanup()
        stop_event.set()

    except Exception as e:
        logger.error(f"Error benchmarking {handler_name}: {e}", exc_info=True)
        result.add_error(str(e))

    return result


def print_results(results: List[BenchmarkResult]):
    """Print benchmark results in a formatted table."""
    print("\n" + "="*80)
    print("BENCHMARK RESULTS")
    print("="*80)

    for result in results:
        stats = result.get_stats()
        print(f"\nHandler: {stats['handler']}")
        print("-" * 80)

        if stats.get("status") == "failed":
            print("  Status: FAILED")
            print(f"  Errors: {stats['errors']}")
            continue

        print(f"  Warmup Time:          {stats['warmup_time']:.4f}s")
        print(f"  Avg Inference Time:   {stats['avg_inference_time']:.4f}s")
        print(f"  Min Inference Time:   {stats['min_inference_time']:.4f}s")
        print(f"  Max Inference Time:   {stats['max_inference_time']:.4f}s")
        print(f"  Std Deviation:        {stats['std_inference_time']:.4f}s")

        # Print time to first token stats if available
        if 'avg_time_to_first_token' in stats:
            print("\n  Time to First Token:")
            print(f"    Avg TTFT:           {stats['avg_time_to_first_token']:.4f}s")
            print(f"    Min TTFT:           {stats['min_time_to_first_token']:.4f}s")
            print(f"    Max TTFT:           {stats['max_time_to_first_token']:.4f}s")
            print(f"    Std TTFT:           {stats['std_time_to_first_token']:.4f}s")

        print(f"\n  Total Iterations:     {stats['total_iterations']}")
        print(f"  Sample Transcription: {stats['sample_transcription']}")

        if stats['errors']:
            print(f"  Errors: {stats['errors']}")

    # Comparison table
    print("\n" + "="*80)
    print("COMPARISON (Average Inference Time)")
    print("="*80)

    successful_results = [r for r in results if r.inference_times]
    if successful_results:
        sorted_results = sorted(successful_results, key=lambda x: np.mean(x.inference_times))

        fastest = sorted_results[0]
        fastest_time = np.mean(fastest.inference_times)

        for result in sorted_results:
            avg_time = np.mean(result.inference_times)
            speedup = avg_time / fastest_time
            print(f"  {result.handler_name:25s}: {avg_time:.4f}s  ({speedup:.2f}x slower than fastest)")


def save_results(results: List[BenchmarkResult], output_file: str):
    """Save benchmark results to JSON file."""
    data = {
        "results": [r.get_stats() for r in results],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)

    logger.info(f"Results saved to: {output_file}")


# ── Registry mode ───────────────────────────────────────────────────────────
# Measures the curated presets and writes RTFx / WER back into stt_models.json,
# which is the only thing the demo's bars are computed from.

_PUNCTUATION = re.compile(r"[^\w\s']", flags=re.UNICODE)


def normalize_for_wer(text: str) -> List[str]:
    """Lowercase, drop punctuation, collapse whitespace — then split to words."""
    cleaned = _PUNCTUATION.sub(" ", text.lower())
    return cleaned.split()


def word_error_rate(reference: str, hypothesis: str) -> Optional[float]:
    """Standard WER in percent, or None when the reference is empty."""
    ref = normalize_for_wer(reference)
    hyp = normalize_for_wer(hypothesis)
    if not ref:
        return None

    # Levenshtein over words, one row at a time.
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, start=1):
        current = [i]
        for j, hyp_word in enumerate(hyp, start=1):
            substitution = previous[j - 1] + (ref_word != hyp_word)
            current.append(min(previous[j] + 1, current[j - 1] + 1, substitution))
        previous = current
    return 100.0 * previous[-1] / len(ref)


def load_clips(clips_dir: str) -> List[Tuple[str, np.ndarray, Optional[str]]]:
    """Load every .wav under *clips_dir*, pairing each with its .txt reference."""
    directory = Path(clips_dir)
    if not directory.is_dir():
        raise SystemExit(f"--clips must be a directory of .wav files: {clips_dir}")

    clips = []
    for wav_path in sorted(directory.glob("*.wav")):
        reference_path = wav_path.with_suffix(".txt")
        reference = reference_path.read_text(encoding="utf-8").strip() if reference_path.exists() else None
        clips.append((wav_path.stem, load_audio(str(wav_path)), reference))
    if not clips:
        raise SystemExit(f"No .wav files found in {clips_dir}")
    return clips


def device_label(device: Optional[str]) -> str:
    """A human-readable name for the machine these numbers describe."""
    host = socket.gethostname()
    if device and device != "auto":
        return f"{host} ({device})"
    try:
        import torch

        if torch.cuda.is_available():
            return f"{host} (cuda: {torch.cuda.get_device_name(0)})"
        if platform.system() == "Darwin" and torch.backends.mps.is_available():
            return f"{host} (mps: {platform.machine()})"
    except Exception:
        pass
    return f"{host} ({platform.machine()})"


def _build_registry_handler(model_id: str, device: Optional[str]) -> Any:
    """Build one preset exactly as the pipeline would, live transcription off."""
    from speech_to_speech.arguments_classes.module_arguments import ModuleArguments
    from speech_to_speech.arguments_classes.parakeet_tdt_arguments import ParakeetTDTSTTHandlerArguments
    from speech_to_speech.arguments_classes.stt_preset_arguments import STTPresetHandlerArguments
    from speech_to_speech.s2s_pipeline import build_stt_preset_handler

    parakeet_kwargs = ParakeetTDTSTTHandlerArguments()
    preset_kwargs = STTPresetHandlerArguments()
    if device:
        parakeet_kwargs.parakeet_tdt_device = device
        preset_kwargs.moonshine_streaming_device = device
        preset_kwargs.qwen3_asr_device = device

    return build_stt_preset_handler(
        model_id,
        # Live transcription is a display feature; measuring it would mix the
        # progressive passes into the final-turn timing.
        module_kwargs=ModuleArguments(stt=model_id, enable_live_transcription=False),
        stop_event=Event(),
        spoken_prompt_queue=Queue(),
        text_prompt_queue=Queue(),
        parakeet_tdt_stt_handler_kwargs=parakeet_kwargs,
        stt_preset_handler_kwargs=preset_kwargs,
    )


def benchmark_registry_model(
    model_id: str,
    clips: Sequence[Tuple[str, np.ndarray, Optional[str]]],
    iterations: int,
    device: Optional[str],
) -> Dict[str, Any]:
    """Measure RTFx (and WER where references exist) for one registry model."""
    logger.info("Measuring %s ...", model_id)
    handler = _build_registry_handler(model_id, device)

    total_audio_s = 0.0
    total_inference_s = 0.0
    wers: List[float] = []
    try:
        # One untimed pass per clip so lazy graph/kernel compilation is not
        # charged to the first measured iteration.
        for _, audio, _ in clips:
            for _ in handler.process(VADAudio(audio=audio)):
                pass

        for iteration in range(iterations):
            for name, audio, reference in clips:
                start = time.perf_counter()
                text = ""
                for output in handler.process(VADAudio(audio=audio)):
                    if isinstance(output, Transcription):
                        text = output.text
                elapsed = time.perf_counter() - start

                total_audio_s += len(audio) / 16000
                total_inference_s += elapsed
                if reference and iteration == 0:
                    clip_wer = word_error_rate(reference, text)
                    if clip_wer is not None:
                        wers.append(clip_wer)
                        logger.info("  %s / %s: %.2fs, WER %.2f%%", model_id, name, elapsed, clip_wer)
                    continue
                logger.info("  %s / %s: %.2fs", model_id, name, elapsed)
    finally:
        handler.cleanup()

    rtfx = total_audio_s / total_inference_s if total_inference_s > 0 else None
    wer = sum(wers) / len(wers) if wers else None
    logger.info(
        "%s: RTFx %s, WER %s",
        model_id,
        f"{rtfx:.1f}" if rtfx else "n/a",
        f"{wer:.2f}%" if wer is not None else "n/a (no reference transcripts)",
    )
    return {"model_id": model_id, "rtfx": rtfx, "wer": wer, "audio_s": total_audio_s}


def run_registry_benchmark(
    model_ids: Sequence[str],
    clips_dir: str,
    iterations: int,
    registry_path: Optional[str],
    device: Optional[str],
) -> None:
    from speech_to_speech.STT.model_registry import STTModelRegistry

    registry = STTModelRegistry.load(registry_path)
    if list(model_ids) == ["all"]:
        model_ids = registry.selectable_ids()

    unknown = [m for m in model_ids if registry.find(m) is None]
    if unknown:
        raise SystemExit(f"Unknown model id(s): {', '.join(unknown)}. Known: {', '.join(registry.selectable_ids())}")

    clips = load_clips(clips_dir)
    logger.info(
        "Measuring %d model(s) over %d clip(s) x %d iteration(s)",
        len(model_ids),
        len(clips),
        iterations,
    )
    if not any(reference for _, _, reference in clips):
        logger.warning(
            "No .txt reference transcripts alongside the clips — WER stays unmeasured "
            "and the accuracy bars will keep showing 'not measured'."
        )

    measured_on = device_label(device)
    results = []
    for model_id in model_ids:
        try:
            result = benchmark_registry_model(model_id, clips, iterations, device)
        except Exception as exc:
            logger.error("Skipping %s: %s", model_id, exc, exc_info=True)
            continue
        results.append(result)
        registry = registry.with_measurement(
            model_id,
            rtfx=result["rtfx"],
            wer=result["wer"],
            measured_on=measured_on,
        )

    if not results:
        raise SystemExit("Nothing was measured; the registry is unchanged.")

    if registry_path:
        registry.save(registry_path)
        logger.info("Wrote measurements for %d model(s) to %s", len(results), registry_path)
    else:
        logger.info("No --json path given; measurements were not written back.")

    print("\n" + "=" * 80)
    print(f"REGISTRY MEASUREMENTS ({measured_on})")
    print("=" * 80)
    for model in registry.models:
        if model.id not in {r["model_id"] for r in results}:
            continue
        bars = registry.bars(model)
        speed = f"{bars.speed:.0f}%" if bars.speed is not None else "not measured"
        accuracy = f"{bars.accuracy:.0f}%" if bars.accuracy is not None else "not measured"
        print(f"\n  {model.label} ({model.id})")
        print(f"    RTFx: {model.rtfx:.1f}" if model.rtfx else "    RTFx: not measured")
        print(f"    WER:  {model.wer:.2f}%" if model.wer is not None else "    WER:  not measured")
        print(f"    bars: speed {speed}, accuracy {accuracy}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark STT handlers")
    parser.add_argument(
        "--audio_file",
        type=str,
        help="Path to audio file for benchmarking (ad-hoc mode)"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help="Registry model ids to measure, or 'all'. Selects registry mode."
    )
    parser.add_argument(
        "--clips",
        type=str,
        default="clips",
        help="Directory of .wav clips (with optional matching .txt references) for registry mode"
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help="Registry file to update with the measured RTFx/WER (registry mode)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run the models on ('cuda', 'mps', 'cpu'). Defaults to each handler's auto-detection."
    )
    parser.add_argument(
        "--handlers",
        nargs="+",
        default=["whisper", "whisper-mlx", "mlx-audio-whisper", "faster-whisper", "parakeet-tdt", "parakeet-tdt-progressive"],
        help="List of handlers to benchmark (default: all)"
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=5,
        help="Number of iterations per handler (default: 5)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="stt_benchmark_results.json",
        help="Output JSON file for results (default: stt_benchmark_results.json)"
    )

    args = parser.parse_args()

    if args.models:
        run_registry_benchmark(args.models, args.clips, args.iterations, args.json, args.device)
        logger.info("Benchmarking complete!")
        return

    if not args.audio_file:
        parser.error("one of --audio_file (ad-hoc mode) or --models (registry mode) is required")

    # Validate audio file exists
    if not Path(args.audio_file).exists():
        logger.error(f"Audio file not found: {args.audio_file}")
        return

    # Load audio
    audio = load_audio(args.audio_file)
    logger.info(f"Audio loaded: {len(audio)} samples, {len(audio)/16000:.2f}s duration")

    # Run benchmarks
    results = []
    for handler_name in args.handlers:
        result = benchmark_handler(handler_name, audio, args.iterations)
        results.append(result)

    # Print and save results
    print_results(results)
    save_results(results, args.output)

    logger.info("Benchmarking complete!")


if __name__ == "__main__":
    main()
