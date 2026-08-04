"""Text-based language identification shared by the multilingual STT handlers.

Detectors are built lazily and cached per language set: building one preloads
lingua's models, which costs seconds, and a handler that never sees multilingual
audio should not pay for it at import time.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

try:
    from lingua import Language, LanguageDetectorBuilder

    LINGUA_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only where lingua is absent
    LINGUA_AVAILABLE = False

# lingua names Norwegian by its Bokmål code.
_LINGUA_CODE_MAP = {"no": "nb"}
_LINGUA_CODE_MAP_REVERSED = {v: k for k, v in _LINGUA_CODE_MAP.items()}

# Below this many characters language ID is noise, and a wrong switch is worse
# than keeping the previous language.
MIN_CHARS_FOR_DETECTION = 20


@lru_cache(maxsize=8)
def _detector_for(codes: tuple[str, ...]) -> Optional[Any]:
    if not LINGUA_AVAILABLE:
        return None
    iso_to_language = {
        language.iso_code_639_1.name.lower(): language
        for language in Language.all()
        if language.iso_code_639_1 is not None
    }
    languages = [
        iso_to_language[_LINGUA_CODE_MAP.get(code, code)]
        for code in codes
        if _LINGUA_CODE_MAP.get(code, code) in iso_to_language
    ]
    if len(languages) < 2:
        # lingua needs at least two candidates; a single-language model has
        # nothing to detect anyway.
        return None
    return LanguageDetectorBuilder.from_languages(*languages).with_preloaded_language_models().build()


def detect_language(text: str, supported: Sequence[str]) -> Optional[str]:
    """Best-effort ISO-639-1 code for *text*, restricted to *supported*.

    Returns None when lingua is unavailable, the text is too short to judge, or
    the detector has no opinion — callers keep their previous language in that
    case rather than guessing.
    """
    if not text or len(text.strip()) < MIN_CHARS_FOR_DETECTION:
        return None
    detector = _detector_for(tuple(supported))
    if detector is None:
        if not LINGUA_AVAILABLE:
            logger.debug("lingua-language-detector not installed; skipping language detection")
        return None
    detected = detector.detect_language_of(text)
    if detected is None:
        return None
    code = detected.iso_code_639_1.name.lower()
    return _LINGUA_CODE_MAP_REVERSED.get(code, code)
