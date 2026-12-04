"""Whisper decoding: one encoder pass, restricted language choice, dual decode (§8.5)."""

import logging
import math
from functools import partial
from typing import NamedTuple

import mlx.core as mx
import mlx_whisper.decoding as _decoding
import numpy as np
from mlx_whisper.audio import N_FRAMES, N_SAMPLES, SAMPLE_RATE, log_mel_spectrogram, pad_or_trim
from mlx_whisper.decoding import DecodingOptions, decode
from mlx_whisper.load_models import load_model
from mlx_whisper.tokenizer import get_tokenizer

from .filters import collapse_loops, density, hallucination, script_ok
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
SHORT_WINDOW_S = 1.5  # a final with less speech than this is encoded on the longer window below
SHORT_MIN_CTX_S = 16.0  # on 8 s, short Korean lines lost their first syllable (서울 for 무서울)
TOKENS_PER_S = 15  # real fast Korean speech runs past 8 tokens per second
TOKENS_BASE = 10
RETRY_MIN_S = 1.0
FLAG_MIN_S = 2.0  # lines with less speech are never flagged
FLAG_DENSITY = 2.0  # spoken units per second of speech; real lines have a median of 5.1
SPLIT_PAUSE_S = 0.15  # a pause between speech runs this long or longer can be cut
SPLIT_MAX_CUTS = 2  # at most 3 pieces
SPLIT_MIN_PIECE_S = 1.0  # a piece with less audio stays with its neighbour


_original_features = _decoding.DecodingTask._get_audio_features


def _features_as_given(self, mel):
    """Trimmed-encoder features have n_audio_ctx below 1500 frames and mlx-whisper would re-encode them."""
    return mel if mel.shape[-1] == self.model.dims.n_audio_state else _original_features(self, mel)


_decoding.DecodingTask._get_audio_features = _features_as_given


def window_frames(samples: int, min_s: float = MIN_CTX_S) -> int:
    """Mel frames (10 ms) of the trimmed encoder window: the audio plus 1 s, at least min_s, at most 30 s; even."""
    frames = min(N_FRAMES, max(int((samples / 16000 + 1.0) * 100), int(min_s * 100)))
    return frames // 2 * 2


class Hypothesis(NamedTuple):
    text: str
    tokens: tuple
    language: str
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float
    capped: bool = False
    unsure: bool = False  # the temperature-0 decode was unsure, whether or not the 0.4 retry ran


class Transcript(NamedTuple):
    hypothesis: Hypothesis | None
    probability: float
    retried: bool


class LinePiece(NamedTuple):
    transcript: Transcript
    speech_seconds: float
    offset: float  # seconds from audio[0]
    flag: str | None = None  # why the line was flagged: "no_text", "capped", "unsure" or "density"; None if it was not
    split: bool = False  # the piece comes from an accepted split


class WhisperASR:
    """mlx-whisper with precomputed encoder features reused across decodes."""

    def __init__(self):
        self.model = load_model(whisper_path(), dtype=mx.float16)
        self.tokenizer = get_tokenizer(True, num_languages=self.model.num_languages)
        self._positions = self.model.encoder._positional_embedding

    def encode(self, audio: np.ndarray, full: bool = False, min_s: float = MIN_CTX_S) -> mx.array:
        if full:
            mel = log_mel_spectrogram(audio, n_mels=self.model.dims.n_mels, padding=N_SAMPLES)
            mel = pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16)
            features = self.model.embed_audio(mel[None])[0]
            mx.eval(features)
            return features
        # Pad with silence before the log-mel, as the full window does: zero-filled mel frames are not silence.
        mel = log_mel_spectrogram(audio, n_mels=self.model.dims.n_mels, padding=N_SAMPLES)
        frames = window_frames(len(audio), min_s)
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

    def decode(self, features: mx.array, language: str, temperature: float, max_tokens=None) -> Hypothesis:
        # (1500, n_state) features make mlx-whisper skip its own encoder pass.
        options = DecodingOptions(language=language, temperature=temperature, without_timestamps=True,
                                  **({"sample_len": max_tokens} if max_tokens is not None else {}))
        r = decode(self.model, features, options)
        return Hypothesis(r.text, tuple(r.tokens), language, r.avg_logprob, r.no_speech_prob, r.compression_ratio)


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


def decode_with_fallback(asr, features, language: str, max_tokens=None) -> Hypothesis:
    """Temperature 0.0, then 0.4 for a looping or unsure decode that is not silence."""
    cap = {"max_tokens": max_tokens} if max_tokens is not None else {}
    hyp = asr.decode(features, language, 0.0, **cap)
    unsure = hyp.compression_ratio > 2.4 or hyp.avg_logprob < -1.0
    if unsure and hyp.no_speech_prob <= 0.6:
        hyp = asr.decode(features, language, RETRY_TEMPERATURE, **cap)
    hyp = hyp._replace(unsure=unsure)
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


def _min_window(speech_seconds: float) -> float:
    return SHORT_MIN_CTX_S if speech_seconds < SHORT_WINDOW_S else MIN_CTX_S


def _trimmed(asr, audio, speech_seconds, languages, prior, terms, min_s=None):
    """One trimmed encode (phase 0 window rule unless min_s is given) and the capped final decode: (best, probability)."""
    min_s = _min_window(speech_seconds) if min_s is None else min_s
    return _final(asr, asr.encode(audio, min_s=min_s), speech_seconds, languages, prior,
                  token_cap(speech_seconds), terms)


def line_flag(hyp, speech_seconds: float) -> str | None:
    """Why a first transcript looks broken, before any hallucination guard; None for a line under 2 s."""
    if speech_seconds < FLAG_MIN_S:
        return None
    if hyp is None:
        return "no_text"
    if hyp.capped:
        return "capped"
    if hyp.unsure:
        return "unsure"
    if density(hyp.text, speech_seconds) < FLAG_DENSITY:
        return "density"
    return None


def split_line(speech_runs, duration: float) -> list[tuple[float, float, float]]:
    """(start, end, speech seconds) pieces cut in the middle of the 2 longest pauses of 0.15 s or more.

    Cuts are made longest pause first; a cut that would leave a piece with under 1 s of audio is not made,
    so a short piece stays with its neighbour. Fewer than 2 pieces: [].
    """
    pauses = sorted(((b[0] - a[1], i + 1) for i, (a, b) in enumerate(zip(speech_runs, speech_runs[1:]))
                     if b[0] - a[1] >= SPLIT_PAUSE_S), reverse=True)[:SPLIT_MAX_CUTS]
    firsts = [0]  # index of the first run of each piece
    for _, first in pauses:
        candidate = sorted(firsts + [first])
        if min(end - start for start, end, _ in _pieces(speech_runs, candidate, duration)) >= SPLIT_MIN_PIECE_S:
            firsts = candidate
    return _pieces(speech_runs, firsts, duration) if len(firsts) > 1 else []


def _pieces(speech_runs, firsts, duration) -> list[tuple[float, float, float]]:
    """(start, end, speech seconds) of the pieces that start at these run indexes, cut in the middle of each pause.

    Speech runs from the start of the first run of a piece to the end of its last, like Utterance.speech_seconds.
    """
    edges = [0.0] + [(speech_runs[i - 1][1] + speech_runs[i][0]) / 2 for i in firsts[1:]] + [duration]
    lasts = [i - 1 for i in firsts[1:]] + [len(speech_runs) - 1]
    return [(edges[k], edges[k + 1], speech_runs[last][1] - speech_runs[first][0])
            for k, (first, last) in enumerate(zip(firsts, lasts))]


def _piece_transcript(trimmed, clip, speech_seconds) -> Transcript | None:
    """A piece decoded on its own trimmed window, never retried; None when the hallucination guard drops it."""
    # 8 s even for a short piece: each 16 s pass doubled the encoder time of a split line (#61: +4.6 s)
    best, probability = trimmed(clip, speech_seconds, min_s=MIN_CTX_S)
    reason = "script" if best is None else hallucination(best.text, best.tokens, speech_seconds, best.avg_logprob,
                                                         best.no_speech_prob)
    if reason:
        log.debug("split piece dropped (%s): %r", reason, best and best.text)
        return None
    return Transcript(best._replace(text=best.text.strip()), probability, False)


def _split(trimmed, audio, speech_runs, reason, abandon) -> list[LinePiece] | None:
    """The pieces that survive the guard, in order; None when abandon() turns true before a piece."""
    pieces = []
    for start, end, seconds in split_line(speech_runs, len(audio) / SAMPLE_RATE):
        if abandon():
            return None
        transcript = _piece_transcript(trimmed, audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)], seconds)
        if transcript is not None:
            pieces.append(LinePiece(transcript, seconds, start, reason, True))
    return pieces


def _accepted(reason: str, first, pieces) -> bool:
    """Any surviving piece will do, except for a line flagged for density alone: a piece must change language."""
    if reason != "density":
        return bool(pieces)
    return any(piece.transcript.hypothesis.language != first.language for piece in pieces)


def _retried(asr, audio, first: Transcript, speech_seconds, languages, prior, terms) -> Transcript:
    """Today's path: a decode still at the cap with 1 s or more of speech is redone on the full window."""
    # Loops are already collapsed (unloop); only a decode still at the cap is redone.
    if first.hypothesis is None or speech_seconds < RETRY_MIN_S or not first.hypothesis.capped:
        return first
    log.info("trimmed decode hit the token cap (%.2f s of speech); redone with the full window", speech_seconds)
    best, probability = _final(asr, asr.encode(audio, full=True), speech_seconds, languages, prior, None, terms)
    return Transcript(best, probability, True)


def transcribe_line(asr, audio, speech_seconds: float, languages, prior: dict | None = None, terms=(),
                    speech_runs=(), abandon=lambda: False) -> list[LinePiece]:
    """A final line: trimmed decode, flag, split at its pauses, else the full-window retry (phase 1).

    Only a line with speech runs and 2 s or more of speech is flagged; the flag is computed on the first
    transcript before any guard. An accepted split returns its surviving pieces and is never retried; otherwise
    one piece, the first transcript, is retried on the full window when capped.
    """
    trimmed = partial(_trimmed, asr, languages=languages, prior=prior, terms=terms)
    first = Transcript(*trimmed(audio, speech_seconds), False)
    reason = line_flag(first.hypothesis, speech_seconds) if speech_runs else None
    if reason:
        pieces = _split(trimmed, audio, speech_runs, reason, abandon)
        if pieces is None:
            return [LinePiece(first, speech_seconds, 0.0, reason)]
        if _accepted(reason, first.hypothesis, pieces):
            log.info("split x%d (%s), flagged %s", len(pieces),
                     ", ".join(piece.transcript.hypothesis.language for piece in pieces), reason)
            return pieces
    transcript = _retried(asr, audio, first, speech_seconds, languages, prior, terms)
    return [LinePiece(transcript, speech_seconds, 0.0, reason)]


def transcribe(asr, audio, speech_seconds: float, languages, prior: dict | None = None,
               terms=()) -> Transcript:
    """Final decode within a token cap, redone on the full window if it looped."""
    return transcribe_line(asr, audio, speech_seconds, languages, prior, terms)[0].transcript


def _final(asr, features, speech_seconds: float, languages, prior: dict | None, max_tokens, terms=()):
    probs = _mix(asr.language_probs(features, languages), prior)
    log.debug("%.2f s of speech, language probabilities %s", speech_seconds, probs)
    ranked = sorted(languages, key=probs.get, reverse=True)[:2]
    candidates = (decode_with_fallback(asr, features, lang, max_tokens) for lang in ranked)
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
    features = asr.encode(audio)
    if abandon():
        return None
    if locked is None:
        probs = asr.language_probs(features, languages)
        locked = max(languages, key=probs.get)
    hyp = asr.decode(features, locked, 0.0, max_tokens=token_cap(len(audio) / 16000))
    tokens = unloop(hyp.tokens)
    hyp = hyp._replace(text=asr.tokenizer.decode(tokens), tokens=tokens)
    return hyp if script_ok(hyp.text, locked, terms) else hyp._replace(text="")
