"""Whisper decoding: one encoder pass, restricted language choice, dual decode (§8.5)."""

import logging
import math
from typing import NamedTuple

import mlx.core as mx
import numpy as np
from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
from mlx_whisper.decoding import DecodingOptions, decode
from mlx_whisper.load_models import load_model
from mlx_whisper.tokenizer import get_tokenizer

from .filters import script_ok
from .models import whisper_path

log = logging.getLogger(__name__)

SURE = 0.8  # below this top language probability, decode both candidates
SHORT_S = 1.0  # ... and always for speech shorter than this
PRIOR_WEIGHT = 0.15
# In a dual decode, Whisper's per-token confidence alone picks fluent nonsense in the wrong language
# ("아니, 괜찮아." → "Annie, Quentana."); the language evidence (detection mixed with the speaker's
# history) counts too, in log space.
LANGUAGE_WEIGHT = 0.5
RETRY_TEMPERATURE = 0.4


class Hypothesis(NamedTuple):
    text: str
    tokens: tuple
    language: str
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float


class WhisperASR:
    """mlx-whisper with precomputed encoder features reused across decodes."""

    def __init__(self):
        self.model = load_model(whisper_path(), dtype=mx.float16)
        self.tokenizer = get_tokenizer(True, num_languages=self.model.num_languages)

    def encode(self, audio: np.ndarray) -> mx.array:
        mel = log_mel_spectrogram(audio, n_mels=self.model.dims.n_mels, padding=N_SAMPLES)
        mel = pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16)
        features = self.model.embed_audio(mel[None])[0]
        mx.eval(features)
        return features

    def language_probs(self, features: mx.array, languages) -> dict[str, float]:
        """Softmax over the allowed language tokens at the start-of-transcript step."""
        logits = self.model.logits(mx.array([[self.tokenizer.sot]]), features[None])[0, 0]
        ids = mx.array([self.tokenizer.to_language_token(lang) for lang in languages])
        return dict(zip(languages, np.array(mx.softmax(logits[ids].astype(mx.float32))).tolist()))

    def decode(self, features: mx.array, language: str, temperature: float) -> Hypothesis:
        # (1500, n_state) features make mlx-whisper skip its own encoder pass.
        options = DecodingOptions(language=language, temperature=temperature, without_timestamps=True)
        r = decode(self.model, features, options)
        return Hypothesis(r.text, tuple(r.tokens), language, r.avg_logprob, r.no_speech_prob, r.compression_ratio)


def decode_with_fallback(asr, features, language: str) -> Hypothesis:
    """Temperature 0.0, then 0.4 for a looping or unsure decode that is not silence."""
    hyp = asr.decode(features, language, 0.0)
    if (hyp.compression_ratio > 2.4 or hyp.avg_logprob < -1.0) and hyp.no_speech_prob <= 0.6:
        hyp = asr.decode(features, language, RETRY_TEMPERATURE)
    log.debug("decoded %s: logprob %.2f no-speech %.2f %r", language, hyp.avg_logprob, hyp.no_speech_prob, hyp.text)
    return hyp


def _mix(probs: dict, prior: dict | None) -> dict:
    if not prior:
        return probs
    return {lang: (1 - PRIOR_WEIGHT) * p + PRIOR_WEIGHT * prior.get(lang, 0.0) for lang, p in probs.items()}


def _score(hyp: Hypothesis, probs: dict) -> float:
    return hyp.avg_logprob + LANGUAGE_WEIGHT * math.log(max(probs[hyp.language], 1e-6))


def transcribe(asr, audio, speech_seconds: float, languages, prior: dict | None = None):
    """Final decode. Returns (hypothesis or None, probability of its language)."""
    features = asr.encode(audio)
    probs = _mix(asr.language_probs(features, languages), prior)
    log.debug("%.2f s of speech, language probabilities %s", speech_seconds, probs)
    ranked = sorted(languages, key=probs.get, reverse=True)[:2]
    candidates = (decode_with_fallback(asr, features, lang) for lang in ranked)
    valid = (h for h in candidates if script_ok(h.text, h.language))
    if probs[ranked[0]] < SURE or speech_seconds < SHORT_S:  # one language: max of one
        best = max(valid, key=lambda h: _score(h, probs), default=None)
    else:
        best = next(valid, None)
    return best, (probs[best.language] if best else 0.0)


def transcribe_partial(asr, audio, languages, locked: str | None, abandon=lambda: False) -> Hypothesis | None:
    """Cheap live decode in the locked language (detected on the first partial).

    Returns None when `abandon()` turns true during the encoder pass (a final is waiting).
    """
    features = asr.encode(audio)
    if abandon():
        return None
    if locked is None:
        probs = asr.language_probs(features, languages)
        locked = max(languages, key=probs.get)
    hyp = asr.decode(features, locked, 0.0)
    return hyp if script_ok(hyp.text, locked) else hyp._replace(text="")
