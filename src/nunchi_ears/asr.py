"""Whisper decoding: one encoder pass, restricted language choice, dual decode (§8.5)."""

import logging
import math
from typing import NamedTuple

import mlx.core as mx
import mlx_whisper.decoding as _decoding
import numpy as np
from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
from mlx_whisper.decoding import DecodingOptions, decode
from mlx_whisper.load_models import load_model
from mlx_whisper.tokenizer import get_tokenizer

from .filters import collapse_loops, leak, script_ok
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
MIN_CTX_S = 8.0  # smallest encoder window, in seconds
TOKENS_PER_S = 15  # real fast Korean speech runs past 8 tokens per second
TOKENS_BASE = 10
RETRY_MIN_S = 1.0
PROMPT_TOKENS = 100  # whole pieces only, so the prompt never spills past mlx-whisper's window


_original_features = _decoding.DecodingTask._get_audio_features


def _features_as_given(self, mel):
    """Trimmed-encoder features have n_audio_ctx below 1500 frames and mlx-whisper would re-encode them."""
    return mel if mel.shape[-1] == self.model.dims.n_audio_state else _original_features(self, mel)


_decoding.DecodingTask._get_audio_features = _features_as_given


def window_frames(samples: int) -> int:
    """Mel frames (10 ms) of the trimmed encoder window: the audio plus 1 s, at least MIN_CTX_S, at most 30 s; even."""
    frames = min(N_FRAMES, max(int((samples / 16000 + 1.0) * 100), int(MIN_CTX_S * 100)))
    return frames // 2 * 2


class Hypothesis(NamedTuple):
    text: str
    tokens: tuple
    language: str
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float
    capped: bool = False


class Transcript(NamedTuple):
    hypothesis: Hypothesis | None
    probability: float
    retried: bool


class WhisperASR:
    """mlx-whisper with precomputed encoder features reused across decodes."""

    def __init__(self):
        self.model = load_model(whisper_path(), dtype=mx.float16)
        self.tokenizer = get_tokenizer(True, num_languages=self.model.num_languages)
        self._positions = self.model.encoder._positional_embedding

    def encode(self, audio: np.ndarray, full: bool = False) -> mx.array:
        if full:
            mel = log_mel_spectrogram(audio, n_mels=self.model.dims.n_mels, padding=N_SAMPLES)
            mel = pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16)
            features = self.model.embed_audio(mel[None])[0]
            mx.eval(features)
            return features
        # Pad with silence before the log-mel, as the full window does: zero-filled mel frames are not silence.
        mel = log_mel_spectrogram(audio, n_mels=self.model.dims.n_mels, padding=N_SAMPLES)
        frames = window_frames(len(audio))
        mel = pad_or_trim(mel, frames, axis=-2).astype(mx.float16)
        # The GPU worker is single-threaded, so swapping the embedding for one call is safe.
        self.model.encoder._positional_embedding = self._positions[: frames // 2]
        try:
            features = self.model.embed_audio(mel[None])[0]
            mx.eval(features)
        finally:
            self.model.encoder._positional_embedding = self._positions
        return features

    def language_probs(self, features: mx.array, languages) -> dict[str, float]:
        """Softmax over the allowed language tokens at the start-of-transcript step."""
        logits = self.model.logits(mx.array([[self.tokenizer.sot]]), features[None])[0, 0]
        ids = mx.array([self.tokenizer.to_language_token(lang) for lang in languages])
        return dict(zip(languages, np.array(mx.softmax(logits[ids].astype(mx.float32))).tolist()))

    def prompt(self, terms) -> str | None:
        """The listed pieces joined with ", ", while the encoded length stays under PROMPT_TOKENS."""
        parts: list[str] = []
        for term in terms:
            candidate = ", ".join(parts + [term])
            if len(self.tokenizer.encode(candidate)) >= PROMPT_TOKENS:
                break
            parts.append(term)
        return ", ".join(parts) or None

    def no_speech(self, features: mx.array) -> float:
        """Promptless no-speech probability at start-of-transcript."""
        logits = self.model.logits(mx.array([[self.tokenizer.sot]]), features[None])[0, 0]
        return float(mx.softmax(logits.astype(mx.float32))[self.tokenizer.no_speech])

    def decode(self, features: mx.array, language: str, temperature: float, max_tokens=None,
               prompt=None) -> Hypothesis:
        # (1500, n_state) features make mlx-whisper skip its own encoder pass.
        options = DecodingOptions(language=language, temperature=temperature, without_timestamps=True,
                                  prompt=prompt,
                                  **({"sample_len": max_tokens} if max_tokens is not None else {}))
        r = decode(self.model, features, options)
        no_speech = self.no_speech(features) if prompt else r.no_speech_prob
        return Hypothesis(r.text, tuple(r.tokens), language, r.avg_logprob, no_speech, r.compression_ratio)


def token_cap(speech_seconds: float) -> int:
    return int(TOKENS_PER_S * speech_seconds + TOKENS_BASE)


def cut_repeat(tokens) -> tuple:
    """The trimmed encoder failure mode is repeating the whole sentence."""
    for p in range(1, len(tokens) // 2 + 1):
        if tokens[p:2 * p] == tokens[:p]:
            return tuple(tokens[:p])
    return tuple(tokens)


def unloop(tokens) -> tuple:
    """A trimmed decode either repeats the whole sentence or, when the audio was cut mid-word, its last words."""
    return tuple(collapse_loops(cut_repeat(tokens)))


def decode_with_fallback(asr, features, language: str, max_tokens=None, terms=(), prompt=None) -> Hypothesis:
    """Temperature 0.0, then 0.4 for a looping or unsure decode that is not silence or a leak."""
    cap = {"max_tokens": max_tokens} if max_tokens is not None else {}
    hyp = asr.decode(features, language, 0.0, prompt=prompt, **cap)
    unsure = hyp.compression_ratio > 2.4 or hyp.avg_logprob < -1.0
    if unsure and hyp.no_speech_prob <= 0.6 and not leak(hyp.text, hyp.avg_logprob, terms):
        hyp = asr.decode(features, language, RETRY_TEMPERATURE, prompt=prompt, **cap)
    if max_tokens is not None:
        tokens = unloop(hyp.tokens)
        # A repeat cut cleanly is fine; only a decode still at the cap after the cut has looped.
        hyp = hyp._replace(text=asr.tokenizer.decode(tokens), tokens=tokens, capped=len(tokens) >= max_tokens)
    log.debug("decoded %s: logprob %.2f no-speech %.2f %r", language, hyp.avg_logprob, hyp.no_speech_prob, hyp.text)
    return hyp


def _mix(probs: dict, prior: dict | None) -> dict:
    if not prior:
        return probs
    return {lang: (1 - PRIOR_WEIGHT) * p + PRIOR_WEIGHT * prior.get(lang, 0.0) for lang, p in probs.items()}


def _score(hyp: Hypothesis, probs: dict) -> float:
    return hyp.avg_logprob + LANGUAGE_WEIGHT * math.log(max(probs[hyp.language], 1e-6))


def transcribe(asr, audio, speech_seconds: float, languages, prior: dict | None = None,
               terms=()) -> Transcript:
    """Final decode within a token cap, redone on the full window if it looped."""
    prompt = asr.prompt(terms)
    best, probability = _final(asr, asr.encode(audio), speech_seconds, languages, prior,
                               token_cap(speech_seconds), terms, prompt)
    # Loops are already collapsed (unloop); only a decode still at the cap is redone.
    if best is not None and speech_seconds >= RETRY_MIN_S and best.capped:
        log.info("trimmed decode hit the token cap (%.2f s of speech); redone with the full window", speech_seconds)
        best, probability = _final(asr, asr.encode(audio, full=True), speech_seconds, languages, prior,
                                   None, terms, prompt)
        return Transcript(best, probability, True)
    return Transcript(best, probability, False)


def _final(asr, features, speech_seconds: float, languages, prior: dict | None, max_tokens,
           terms=(), prompt=None):
    probs = _mix(asr.language_probs(features, languages), prior)
    log.debug("%.2f s of speech, language probabilities %s", speech_seconds, probs)
    ranked = sorted(languages, key=probs.get, reverse=True)[:2]
    candidates = (decode_with_fallback(asr, features, lang, max_tokens, terms, prompt) for lang in ranked)
    valid = (h for h in candidates if script_ok(h.text, h.language, terms))
    if probs[ranked[0]] < SURE or speech_seconds < SHORT_S:  # one language: max of one
        best = max(valid, key=lambda h: _score(h, probs), default=None)
    else:
        best = next(valid, None)
    return best, (probs[best.language] if best else 0.0)


def transcribe_partial(asr, audio, languages, locked: str | None, abandon=lambda: False,
                       terms=()) -> Hypothesis | None:
    """Cheap live decode in the locked language (detected on the first partial).

    Returns None when `abandon()` turns true during the encoder pass (a final is waiting).
    """
    prompt = asr.prompt(terms)
    features = asr.encode(audio)
    if abandon():
        return None
    if locked is None:
        probs = asr.language_probs(features, languages)
        locked = max(languages, key=probs.get)
    hyp = asr.decode(features, locked, 0.0, max_tokens=token_cap(len(audio) / 16000), prompt=prompt)
    tokens = unloop(hyp.tokens)
    hyp = hyp._replace(text=asr.tokenizer.decode(tokens), tokens=tokens)
    return hyp if script_ok(hyp.text, locked, terms) else hyp._replace(text="")
