"""Audio stream → utterances → speakers + Whisper → protocol segments (design §8)."""

import asyncio
import itertools
import logging
import threading
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np
import soxr

from .asr import transcribe_line, transcribe_partial
from .diarize import split_turns
from .filters import hallucination
from .protocol import Hello
from .speakers import MAX_EXEMPLARS, MIN_EMBED_S, SHORT_EMBED_S, SHORT_JOIN, SpeakerRegistry, inherited_speaker
from .vad import SR, WINDOW, Ended, Resumed, Segmenter, Speculated, Started, Utterance
from .voices import VoiceStore
from .worker import GpuWorker

log = logging.getLogger(__name__)

PEAK = 10 ** (-3 / 20)  # -3 dBFS
_now = time.monotonic  # wall clock for the cost of a partial
PARTIAL_FROM_S = 1.0
PARTIAL_MIN_GAP_S = 0.6
PARTIAL_MAX_FALLING_S = 0.15
SPLIT_FROM_S = 2.0


def peak_normalise(audio: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    return audio * (PEAK / peak) if peak > 1e-4 else audio


def segment_message(seg_id, speaker, role, language, text, final, name=None) -> dict:
    message = {"type": "segment", "id": seg_id, "speaker": speaker, "role": role,
               "language": language, "text": text, "final": final}
    if name is not None:
        message["name"] = name
    return message


class Engine:
    """Process-wide: models, the GPU worker, speaker clusters and segment ids."""

    def __init__(self, asr, make_gate, embedder, diarizer=None, worker=None,
                 voices: VoiceStore | None = None):
        self.asr = asr
        self.make_gate = make_gate
        self.embedder = embedder
        self.diarizer = diarizer
        self.voices = voices
        self.registry = SpeakerRegistry(voices.voices if voices is not None else ())
        self.aliases: dict[str, str] = {}  # old label -> current label, for this process
        self.worker = worker or GpuWorker()
        self._ids = itertools.count(1)

    def next_id(self) -> str:
        return str(next(self._ids))

    def open(self, hello: Hello, emit, trace: bool = False) -> "AudioStream":
        """`trace` also emits a `line` message per decoded line, for the recording only (never for the phone)."""
        return AudioStream(self, hello, emit, trace)

    def voice_listing(self) -> list[dict] | None:
        return None if self.voices is None else self.voices.listing()

    def resolve_alias(self, label: str | None) -> str | None:
        """Follow a merge chain so no emission carries a label that has moved."""
        seen = set()
        while label in self.aliases and label not in seen:
            seen.add(label)
            label = self.aliases[label]
        return label

    def speaker_name(self, label: str | None) -> str | None:
        if self.voices is None or not _is_voice_id(label):
            return None
        return self.voices.name_of(label)

    def control(self, kind: str, speaker: str, name: str | None, emit):
        """Queue a remember/rename/forget on the GPU worker, ordered with finals."""
        self.worker.submit_final(lambda: self._control(kind, speaker, name, emit))

    def _control(self, kind: str, speaker: str, name: str | None, emit):
        label = self.resolve_alias(speaker)
        handler = {"remember": self._remember, "rename": self._rename, "forget": self._forget}.get(kind)
        if handler is None:
            return
        if self.voices is None:
            emit({"type": "voices", "error": "off"})
            return
        if handler(label, name, emit):
            emit({"type": "voices", "voices": self.voices.listing()})

    def _remember(self, label: str, name: str | None, emit) -> bool:
        if _is_voice_id(label):
            return self._rename(label, name, emit)
        if not self.registry.can_remember(label):
            emit({"type": "voices", "error": "too_short"})
            return False
        duplicate = self.registry.duplicate_of(label)
        if duplicate is not None:
            return self._fold(label, duplicate, emit)
        return self._add_voice(label, name, emit)

    def _fold(self, label: str, duplicate: str, emit) -> bool:
        """A second cluster of a remembered person joins the existing voice, name and all."""
        # Save first: the registry merges only once the Mac has the merged voice.
        exemplars = (self.registry.exemplars_of(duplicate) + self.registry.exemplars_of(label))[-MAX_EXEMPLARS:]
        votes = Counter(self.registry.votes_of(duplicate)) + Counter(self.registry.votes_of(label))
        if not self._save(lambda: self.voices.replace_exemplars(duplicate, exemplars, dict(votes)), emit):
            return False
        self.registry.fold(label, duplicate)
        self.aliases[label] = duplicate
        emit({"type": "speakers", "merge": {label: duplicate}})
        return True

    def _add_voice(self, label: str, name: str | None, emit) -> bool:
        try:
            voice = self.voices.add(name, self.registry.exemplars_of(label), self.registry.votes_of(label))
        except ValueError as problem:  # "full", or exemplars the store refuses ("empty", "dimension")
            full = str(problem) == "full"
            if not full:
                log.warning("voice not remembered: %s", problem)
            emit({"type": "voices", "error": "full" if full else "save"})
            return False
        except OSError:
            log.exception("saving voice memory failed")
            emit({"type": "voices", "error": "save"})
            return False
        self.registry.promote(label, voice.id)
        self.aliases[label] = voice.id
        emit({"type": "speakers", "merge": {label: voice.id}})
        return True

    def _rename(self, label: str, name: str | None, emit) -> bool:
        if not _is_voice_id(label):
            log.info("rename for unknown label %r ignored", label)
            return False
        try:
            self.voices.rename(label, name)
        except KeyError:
            log.info("rename for unknown voice %r ignored", label)
            return False
        except OSError:
            log.exception("saving voice memory failed")
            emit({"type": "voices", "error": "save"})
            return False
        return True

    def _forget(self, label: str, name: str | None, emit) -> bool:
        if not _is_voice_id(label):
            log.info("forget for unknown voice %r ignored", label)
            return False
        try:
            removed = self.voices.remove(label)
        except OSError:
            log.exception("saving voice memory failed")
            emit({"type": "voices", "error": "save"})
            return False
        new_label = self.registry.demote(label) if removed else None
        if new_label is None:
            log.info("forget for unknown voice %r ignored", label)
            return False
        self.aliases[label] = new_label
        emit({"type": "speakers", "merge": {label: new_label}})
        return True

    def _save(self, action, emit) -> bool:
        try:
            action()
        except OSError:
            log.exception("saving voice memory failed")
            emit({"type": "voices", "error": "save"})
            return False
        return True


def _is_voice_id(label: str | None) -> bool:
    return isinstance(label, str) and label.startswith("v") and label[1:].isdigit()


class FinalJob:
    """A final decode, emitted piece by piece once the utterance is committed.

    A speculative final starts at 300 ms of silence; if speech resumes before
    the cut it is cancelled, otherwise the cut commits it.
    """

    def __init__(self, compute, emit):
        self._compute, self._emit = compute, emit  # compute() yields one list of messages per piece
        self._lock = threading.Lock()
        self._messages: list[dict] = []
        self._committed = self.cancelled = False

    def __call__(self):  # GPU worker thread
        if self.cancelled:
            return
        for batch in self._compute():  # lazy: each step decodes one piece
            with self._lock:
                if self.cancelled:
                    return
                self._messages += batch
                self._send(batch if self._committed else [])

    def commit(self):  # event loop thread
        with self._lock:
            self._committed = True
            self._send([] if self.cancelled else self._messages)

    def cancel(self):
        with self._lock:
            self.cancelled = True

    def _send(self, messages):
        for message in messages:
            self._emit(message)


@dataclass
class _Utterance:
    seg_id: str
    final: FinalJob | None = None
    language: str | None = None  # locked by the first partial
    partial_shown: bool = False
    speaker: str | None = None
    speaker_known: bool = False


@dataclass(frozen=True)
class _Piece:
    audio: np.ndarray
    speech_seconds: float
    start: float  # stream time of the piece start
    end: float
    speech_runs: tuple = ()  # VAD speech runs; only the whole utterance has them, turn pieces are never split


def line_message(seg_id: str, piece: _Piece, speaker: str | None, parts, reasons, asr_seconds: float,
                 waited: float) -> dict:
    """How a line was decoded, for the recording: times are stream seconds, so they point into the WAV."""
    return {"type": "line", "id": seg_id, "start": round(piece.start, 3), "end": round(piece.end, 3),
            "speech_seconds": round(piece.speech_seconds, 3), "speaker": speaker,
            "flag": parts[0].flag, "split": parts[0].split, "retried": parts[0].transcript.retried,
            "asr_seconds": round(asr_seconds, 3), "waited_seconds": round(waited, 3),
            "pieces": [_piece_record(part, reason) for part, reason in zip(parts, reasons)]}


def _piece_record(part, reason: str | None) -> dict:
    """A piece's text, and why it was dropped (`script`: no candidate language gave a valid text)."""
    hyp = part.transcript.hypothesis
    return {"language": hyp and hyp.language, "text": hyp and hyp.text,
            "speech_seconds": round(part.speech_seconds, 3),
            "probability": round(part.transcript.probability, 3),
            "avg_logprob": hyp and round(hyp.avg_logprob, 3),
            "no_speech_prob": hyp and round(hyp.no_speech_prob, 3), "dropped": reason}


class AudioStream:
    """One client's audio. feed/finish/close run on the event loop; jobs on the worker."""

    def __init__(self, engine: Engine, hello: Hello, emit, trace: bool = False):
        self._engine, self._hello, self._emit, self._trace = engine, hello, emit, trace
        self._resampler = soxr.ResampleStream(hello.sample_rate, SR, 1, dtype="float32")
        self._gate = engine.make_gate()
        self._segmenter = Segmenter()
        self._pending = np.array([], np.float32)
        self._utterances: dict[int, _Utterance] = {}
        self._closed = False
        self._last_partial_at = -1e9
        self._partial_cost = 0.0
        self._last_speaker: str | None = None  # worker thread only
        self._last_end = float("-inf")

    # --- event loop thread -------------------------------------------------

    def feed(self, pcm: bytes):
        if self._closed:
            return
        samples = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
        audio = np.concatenate([self._pending, self._resampler.resample_chunk(samples)])
        count = len(audio) // WINDOW
        for window in np.split(audio[:count * WINDOW], count) if count else ():
            for event in self._segmenter.push(window, self._gate(window)):
                self._on_event(event)
        self._pending = audio[count * WINDOW:]
        self._maybe_partial()

    async def finish(self):
        """Close the open utterance and wait until every final is emitted."""
        for event in self._segmenter.flush():
            self._on_event(event)
        loop = asyncio.get_running_loop()
        done = loop.create_future()
        self._engine.worker.submit_final(lambda: loop.call_soon_threadsafe(done.set_result, None))
        await done

    def close(self):
        self._closed = True

    def _on_event(self, event):
        match event:
            case Started(uid):
                self._utterances[uid] = _Utterance(self._engine.next_id())
            case Speculated(uid, utterance):
                self._submit_final(self._utterances[uid], utterance)
            case Resumed(uid):
                state = self._utterances[uid]
                state.final.cancel()
                state.final = None
            case Ended(uid, utterance):
                state = self._utterances.pop(uid)
                (state.final or self._submit_final(state, utterance)).commit()

    def _submit_final(self, state: _Utterance, utterance: Utterance) -> FinalJob:
        queued = _now()
        job = FinalJob(lambda: self._final_messages(state, utterance, queued, lambda: job.cancelled), self._emit)
        state.final = job
        self._engine.worker.submit_final(self._guarded(job))
        return job

    def _guarded(self, job):
        def run():
            if not self._closed:
                job()
        return run

    def _maybe_partial(self):
        seg = self._segmenter
        state = self._utterances.get(seg.uid) if seg.active else None
        if (state is None or state.final is not None or seg.speech_seconds < PARTIAL_FROM_S
                or seg.silence_seconds >= PARTIAL_MAX_FALLING_S or self._engine.worker.has_finals()):
            return
        now = seg.time  # audio arrives in real time, so stream time paces partials
        if now - self._last_partial_at < max(PARTIAL_MIN_GAP_S, 2 * self._partial_cost):
            return
        self._last_partial_at = now
        audio, seconds = seg.audio(), seg.speech_seconds
        self._engine.worker.submit_partial(self._guarded(lambda: self._partial(state, audio, seconds)))

    # --- GPU worker thread -------------------------------------------------

    def _named(self, seg_id, speaker, role, language, text, final) -> dict:
        return segment_message(seg_id, speaker, role, language, text, final,
                               self._engine.speaker_name(speaker))

    def _partial(self, state: _Utterance, audio: np.ndarray, seconds: float):
        if state.final is not None:
            return  # stale: the final is already on its way
        started = _now()
        audio = peak_normalise(audio)
        hyp = transcribe_partial(self._engine.asr, audio, self._hello.languages, state.language,
                                 abandon=lambda: state.final is not None or self._engine.worker.has_finals(),
                                 terms=self._hello.terms)
        if hyp is None:
            return
        state.language = hyp.language
        if state.final is None and not hallucination(hyp.text, hyp.tokens, seconds, hyp.avg_logprob,
                                                      hyp.no_speech_prob):
            if not state.speaker_known:
                state.speaker = self._engine.registry.match(self._engine.embedder(audio))
                state.speaker_known = True
            speaker = self._engine.resolve_alias(state.speaker)
            role = self._engine.registry.role(speaker, self._hello.owner_languages)
            state.partial_shown = True
            self._emit(self._named(state.seg_id, speaker, role, hyp.language, hyp.text, False))
        self._partial_cost = _now() - started

    def _final_messages(self, state: _Utterance, utterance: Utterance, queued: float,
                        abandon=lambda: False):
        """Yield the messages of each piece as soon as it is decoded."""
        log.debug("final %s: waited %.2f s", state.seg_id, _now() - queued)
        for i, piece in enumerate(self._pieces(utterance)):
            seg_id = state.seg_id if i == 0 else self._engine.next_id()
            messages, line = self._final_piece(seg_id, piece, after_turn=i > 0, queued=queued, abandon=abandon)
            if not messages and i == 0 and state.partial_shown:
                messages = [{"type": "drop", "id": seg_id}]
            yield messages + [line] if self._trace else messages

    def _pieces(self, utterance: Utterance) -> list[_Piece]:
        audio = peak_normalise(utterance.audio)
        whole = [_Piece(audio, utterance.speech_seconds, utterance.end_time - utterance.speech_seconds,
                        utterance.end_time, utterance.speech_runs)]
        if self._engine.diarizer is None or utterance.speech_seconds < SPLIT_FROM_S:
            return whole
        pieces = split_turns(self._engine.diarizer(audio), len(audio) / SR)
        if len(pieces) < 2:
            return whole
        t0 = utterance.start_time
        return [_Piece(audio[int(s * SR):int(e * SR)], speech, t0 + s, t0 + e) for s, e, speech in pieces]

    def _final_piece(self, seg_id: str, piece: _Piece, after_turn: bool, queued: float,
                     abandon=lambda: False) -> tuple[list[dict], dict]:
        """The final segments of a piece, and its `line` message."""
        registry = self._engine.registry
        speaker = self._engine.resolve_alias(self._speaker(piece, after_turn))
        prior = registry.prior(speaker, self._hello.languages)
        started = _now()
        waited = started - queued
        line = transcribe_line(self._engine.asr, piece.audio, piece.speech_seconds, self._hello.languages, prior,
                               terms=self._hello.terms, speech_runs=piece.speech_runs, abandon=abandon)
        asr_seconds = _now() - started
        log.debug("piece %s: %.2f s of speech, speaker %s", seg_id, piece.speech_seconds, speaker)
        reasons = [self._drop_reason(seg_id, part) for part in line]
        kept = [part for part, reason in zip(line, reasons) if reason is None]
        self._record_languages(speaker, kept)
        ids = [seg_id] + [self._engine.next_id() for _ in kept[1:]]
        segments = [self._final_segment(part_id, part, speaker, piece.end, asr_seconds, waited)
                    for part_id, part in zip(ids, kept)]
        return segments, line_message(seg_id, piece, speaker, line, reasons, asr_seconds, waited)

    def _drop_reason(self, seg_id: str, part) -> str | None:
        hyp = part.transcript.hypothesis
        reason = "script" if hyp is None else hallucination(
            hyp.text, hyp.tokens, part.speech_seconds, hyp.avg_logprob, hyp.no_speech_prob)
        if reason:
            log.info("dropped segment %s (%s): %r", seg_id, reason, hyp and hyp.text)
        return reason

    def _record_languages(self, speaker, parts):
        """Vote every surviving piece before any role is read, so a split shares one role."""
        for part in parts:
            # shortcut: a speculative final that is later cancelled has already voted; harmless, same speaker
            self._engine.registry.record_language(speaker, part.transcript.hypothesis.language,
                                                  part.transcript.probability, part.speech_seconds)

    def _final_segment(self, seg_id: str, part, speaker: str | None, end: float,
                       asr_seconds: float, waited: float) -> dict:
        hyp = part.transcript.hypothesis
        self._last_speaker, self._last_end = speaker, end
        role = self._engine.registry.role(speaker, self._hello.owner_languages)
        log.info("final %s: %.2f s speech, speaker %s, role %s, %s, asr %.2f s%s, waited %.2f s",
                 seg_id, part.speech_seconds, speaker, role, hyp.language, asr_seconds,
                 " (retried)" if part.transcript.retried else "", waited)
        return self._named(seg_id, speaker, role, hyp.language, hyp.text, True)

    def _speaker(self, piece: _Piece, after_turn: bool) -> str | None:
        """Short lines match a known voice strictly, else keep the previous speaker unless the turn split changed it."""
        registry = self._engine.registry
        if SHORT_EMBED_S <= piece.speech_seconds < MIN_EMBED_S:
            matched = registry.match(self._engine.embedder(piece.audio), SHORT_JOIN)
            if matched is not None:
                return matched
        if piece.speech_seconds < MIN_EMBED_S:
            previous = None if after_turn else self._last_speaker
            return inherited_speaker(piece.start - self._last_end, previous)
        return registry.assign(self._engine.embedder(piece.audio), piece.speech_seconds, self._hello.max_speakers)
