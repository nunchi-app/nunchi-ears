"""The engines scripts/bench.py can run on one recording, set up as the Nunchi PWA sets them up.

Soniox and Deepgram follow nunchi's src/listen/{cloud,soniox,deepgram}.ts: same options, same rules for closing a
line. Only finished lines are kept. Each engine returns `(lines, problem)`: a stream that breaks keeps its lines.
"""

import asyncio
import json
import time
import wave
from collections import Counter
from dataclasses import dataclass, field
from urllib.parse import urlencode

import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from bench_score import lines_from_trace

FRAME_S = 0.1
FINISH_S = 30.0  # wait this long for the last lines after the audio ends
LID_CHECKPOINTS_S = (0.4, 1.0, 2.0, 5.0)
SONIOX_URL = "wss://stt-rt.soniox.com/transcribe-websocket"
DEEPGRAM_URL = "wss://api.deepgram.com/v1/listen"
KEYTERM_MAX, KEYTERM_CHARS = 20, 300  # as in deepgram.ts


@dataclass(frozen=True)
class Clip:
    pcm: bytes  # Int16 little-endian mono
    rate: int
    languages: tuple[str, ...]  # the family's first, as the PWA sends them
    terms: tuple[str, ...] = ()
    max_speakers: int = 5

    @property
    def duration(self) -> float:
        return len(self.pcm) / 2 / self.rate

    def frames(self) -> list[bytes]:
        step = 2 * int(self.rate * FRAME_S)
        return [self.pcm[i:i + step] for i in range(0, len(self.pcm), step)]


def read_pcm(path, start: float = 0.0, end: float | None = None) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise SystemExit(f"{path}: need mono 16-bit PCM")
        rate, frames = wav.getframerate(), wav.getnframes()
        first = min(int(start * rate), frames)
        last = frames if end is None else min(int(end * rate), frames)
        wav.setpos(first)
        return wav.readframes(max(0, last - first)), rate


async def _feed(clip: Clip, send, started: float, paced: bool):
    """Send each frame when its last sample would have been spoken."""
    loop = asyncio.get_running_loop()
    for i, frame in enumerate(clip.frames()):
        if paced:
            await asyncio.sleep(started + (i + 1) * FRAME_S - loop.time())
        await send(frame)


# --- nunchi-ears -----------------------------------------------------------

async def run_ears(clip: Clip, paced: bool = True, engine=None) -> tuple[list[dict], str | None]:
    """The shipped pipeline: segmenter, turn split, speakers and Whisper, without remembered voices."""
    from nunchi_ears.cli import build_engine
    from nunchi_ears.protocol import Hello

    engine = engine or build_engine(memory=False)
    loop = asyncio.get_running_loop()
    records: list[dict] = []
    started = loop.time()
    # Called on the event loop and on the GPU worker; list.append is atomic.
    stream = engine.open(Hello(clip.rate, clip.languages, clip.max_speakers, clip.terms),
                         lambda msg: records.append({**msg, "t": loop.time() - started if paced else None}),
                         trace=True)

    async def send(frame):
        stream.feed(frame)

    await _feed(clip, send, started, paced)
    await stream.finish()
    return lines_from_trace(records), None


# --- TinyASR (local C API, single thread) ---------------------------------

@dataclass
class _TinyTurn:
    buffer: list[np.ndarray] = field(default_factory=list)
    pushed: int = 0
    checkpoint: int = 0
    session: object = None
    language: str | None = None
    committed: list = field(default_factory=list)
    open_words: list = field(default_factory=list)
    tail_words: list = field(default_factory=list)
    first_partial: float | None = None

    def clear_text(self):
        self.committed.clear()
        self.open_words.clear()
        self.tail_words.clear()
        self.first_partial = None

    def close_session(self):
        if self.session is not None:
            session, self.session = self.session, None
            session.close()


class _TinyStreamer:
    """Feeds one clip through Silero VAD, TinyLID and streaming TinyASR on the caller's thread."""

    def __init__(self, tiny, clip: Clip, make_gate, paced: bool, started: float, clock, tiny_mod, vad_mod):
        self._tiny = tiny
        self._languages = tuple(code.strip().lower() for code in clip.languages)
        self._terms = clip.terms
        self._paced = paced
        self._started = started
        self._clock = clock
        self._mod = tiny_mod
        self._vad = vad_mod
        self._gate = make_gate() if make_gate is not None else vad_mod.SileroGate(tiny.vad_path)
        self._segmenter = vad_mod.Segmenter()
        self._resampler = None
        if clip.rate != tiny_mod.SAMPLE_RATE:
            import soxr
            self._resampler = soxr.ResampleStream(clip.rate, tiny_mod.SAMPLE_RATE, 1, dtype="float32")
        self._pending = np.zeros(0, np.float32)
        self._turn: _TinyTurn | None = None
        self.lines: list[dict] = []

    def feed_frame(self, frame: bytes):
        samples = np.frombuffer(frame, "<i2").astype(np.float32) / 32768.0
        if self._resampler is not None:
            samples = self._resampler.resample_chunk(samples)
        self._push_audio(samples)

    def finish(self) -> list[dict]:
        if self._resampler is not None:
            self._push_audio(self._resampler.resample_chunk(np.zeros(0, np.float32), last=True))
        for event in self._segmenter.flush():
            self._on_event(event)
        self.close()
        return self.lines

    def close(self):
        if self._turn is not None:
            self._turn.close_session()
            self._turn = None

    def _push_audio(self, samples: np.ndarray):
        audio = np.concatenate([self._pending, samples]) if self._pending.size else samples
        window_size = self._vad.WINDOW
        count = len(audio) // window_size
        for index in range(count):
            offset = index * window_size
            self._push_window(audio[offset:offset + window_size])
        self._pending = audio[count * window_size:]

    def _push_window(self, window: np.ndarray):
        events = self._segmenter.push(window, self._gate(window))
        for event in events:
            self._on_event(event)
        boundary = (self._vad.Started, self._vad.Ended)
        if self._turn is not None and not any(isinstance(event, boundary) for event in events):
            self._advance_active(window)

    def _on_event(self, event):
        if isinstance(event, self._vad.Started):
            self._start_turn()
        elif isinstance(event, self._vad.Ended):
            self._end_turn(event.utterance)

    def _start_turn(self):
        initial = self._segmenter.audio()
        turn = _TinyTurn(buffer=[initial] if initial.size else [])
        self._turn = turn
        if len(self._languages) == 1:
            self._open_session(turn, self._languages[0])
            self._push_new(turn, initial)

    def _advance_active(self, window: np.ndarray):
        turn = self._turn
        turn.buffer.append(window)
        if len(self._languages) > 1 and turn.checkpoint < len(LID_CHECKPOINTS_S):
            if self._segmenter.speech_seconds >= LID_CHECKPOINTS_S[turn.checkpoint]:
                turn.checkpoint += 1
                self._detect_and_apply(turn, np.concatenate(turn.buffer), force_end=False)
                return
        if turn.session is not None:
            self._push_new(turn, np.concatenate(turn.buffer))

    def _detect_and_apply(self, turn: _TinyTurn, audio: np.ndarray, force_end: bool):
        detected = self._tiny.detect(audio, self._languages)
        if detected is not None and detected.language != turn.language:
            self._switch_session(turn, detected.language, audio)
        elif not force_end and turn.session is not None:
            self._push_new(turn, audio)

    def _open_session(self, turn: _TinyTurn, language: str):
        session = self._tiny.session(language)
        if self._terms:
            session.set_context(title=" ".join(self._terms))
        turn.session = session
        turn.language = language
        turn.pushed = 0
        turn.clear_text()

    def _switch_session(self, turn: _TinyTurn, language: str, audio: np.ndarray):
        turn.close_session()
        self._open_session(turn, language)
        self._push_new(turn, audio)

    def _push_new(self, turn: _TinyTurn, audio: np.ndarray):
        if len(audio) <= turn.pushed:
            return
        chunk = audio[turn.pushed:]
        turn.pushed = len(audio)
        self._apply_events(turn, turn.session.push(chunk))

    def _apply_events(self, turn: _TinyTurn, events):
        for event in events:
            if isinstance(event, self._mod.Commit):
                turn.committed.extend(event.words)
            elif isinstance(event, self._mod.Replace):
                turn.committed = list(event.words)
            elif isinstance(event, self._mod.Partial):
                turn.open_words = list(event.open)
                turn.tail_words = list(event.tail)
        if self._paced and turn.first_partial is None:
            draft = self._mod.render_words([*turn.committed, *turn.open_words, *turn.tail_words]).strip()
            if draft:
                turn.first_partial = self._clock() - self._started

    def _end_turn(self, utterance):
        turn, self._turn = self._turn, None
        if turn is None:
            return
        try:
            self._finalize_turn(turn, utterance)
        finally:
            turn.close_session()

    def _finalize_turn(self, turn: _TinyTurn, utterance):
        if len(self._languages) > 1:
            self._detect_and_apply(turn, utterance.audio, force_end=True)
        if turn.session is None:
            return  # unresolved turn: never inherit a previous speaker's language
        self._push_new(turn, utterance.audio)
        self._apply_events(turn, turn.session.finish())
        words = turn.committed or [*turn.open_words, *turn.tail_words]
        text = self._mod.render_words(words).strip()
        if not text:
            return
        line = {
            "start": round(utterance.end_time - utterance.speech_seconds, 3),
            "end": round(utterance.end_time, 3),
            "speaker": None,
            "language": turn.language,
            "text": text,
            "received": round(self._clock() - self._started, 3) if self._paced else None,
        }
        if self._paced and turn.first_partial is not None:
            line["first_partial"] = round(turn.first_partial, 3)
        self.lines.append(line)


async def run_tinyasr(clip: Clip, paced: bool = True, engine=None, make_gate=None,
                      info: dict | None = None) -> tuple[list[dict], str | None]:
    """Run local TinyASR with Silero VAD and TinyLID on one thread; never touches the network."""
    from nunchi_ears import tinyasr as tiny_mod
    from nunchi_ears import vad as vad_mod

    owned = engine is None
    if owned:
        boot_started = time.perf_counter()
        tiny = tiny_mod.TinyASR(clip.languages)
        if info is not None:
            info["startup_seconds"] = round(time.perf_counter() - boot_started, 3)
    else:
        tiny = engine
    if info is not None and hasattr(tiny, "provenance"):
        info["provenance"] = tiny.provenance

    loop = asyncio.get_running_loop()
    started = loop.time()
    streamer = _TinyStreamer(tiny, clip, make_gate, paced, started, loop.time, tiny_mod, vad_mod)
    problem = None
    try:
        async def send(frame):
            streamer.feed_frame(frame)

        await _feed(clip, send, started, paced)
        streamer.finish()
    except tiny_mod.TinyASRError as exc:
        problem = str(exc)
    finally:
        streamer.close()
        if owned:
            tiny.close()
    return streamer.lines, problem


# --- cloud -----------------------------------------------------------------

@dataclass(frozen=True)
class Token:
    text: str
    start: float | None = None
    end: float | None = None
    speaker: str | None = None
    language: str | None = None


END = Token("<end>")


@dataclass
class LineBuilder:
    """Final tokens to finished lines: a line closes at <end> or when another person's token arrives."""

    languages: tuple[str, ...]
    lines: list[dict] = field(default_factory=list)
    _open: list[Token] = field(default_factory=list)
    _previous: str | None = None

    def push(self, token: Token, received: float):
        if token is END:
            return self.close(received)
        speaker = self._speaker()
        if speaker and token.speaker and token.speaker != speaker:
            self.close(received)
        self._open.append(token)

    def close(self, received: float):
        tokens, speaker, self._open = self._open, self._speaker(), []
        text = "".join(token.text for token in tokens).strip()
        if not text:
            return
        self._previous = self._language(tokens)
        self.lines.append({"start": min((t.start for t in tokens if t.start is not None), default=received),
                           "end": max((t.end for t in tokens if t.end is not None), default=received),
                           "speaker": speaker, "language": self._previous, "text": text, "received": received})

    def _speaker(self) -> str | None:
        return next((token.speaker for token in self._open if token.speaker), None)

    def _language(self, tokens) -> str:
        """The language with the most characters; one outside the table's languages keeps the previous line's."""
        counts: Counter = Counter()
        for token in tokens:
            if token.language:
                counts[token.language] += len(token.text)
        best = counts.most_common(1)[0][0] if counts else self.languages[0]
        return best if best in self.languages else self._previous or self.languages[0]


class ProviderError(Exception):
    """The provider ended the stream."""


class Soniox:
    first: str
    last = ""

    def __init__(self, clip: Clip, key: str, url: str = SONIOX_URL):
        self.url, self.headers = url, {"Authorization": f"Bearer {key}"}
        self.first = json.dumps({
            "model": "stt-rt-v6", "audio_format": "pcm_s16le", "sample_rate": clip.rate, "num_channels": 1,
            "language_hints": list(clip.languages), "enable_language_identification": True,
            "enable_speaker_diarization": True, "enable_endpoint_detection": True, "max_endpoint_delay_ms": 1000,
            **({"context": {"terms": list(clip.terms)}} if clip.terms else {})}, ensure_ascii=False)

    def read(self, message: dict) -> tuple[list[Token], bool]:
        """The final tokens of a message, and whether the stream has finished."""
        if message.get("error_type"):
            raise ProviderError(f"{message['error_type']}: {message.get('error_message', '')}")
        tokens = [self._token(raw) for raw in message.get("tokens") or []
                  if raw.get("is_final") and raw["text"] != "<fin>"]
        return tokens, bool(message.get("finished"))

    @staticmethod
    def _token(raw: dict) -> Token:
        if raw["text"] == "<end>":
            return END
        start, end, speaker = raw.get("start_ms"), raw.get("end_ms"), raw.get("speaker")
        return Token(raw["text"], None if start is None else start / 1000, None if end is None else end / 1000,
                     None if speaker is None else str(speaker), raw.get("language"))


class Deepgram:
    first = None
    last = json.dumps({"type": "CloseStream"})

    def __init__(self, clip: Clip, key: str, url: str = DEEPGRAM_URL):
        self.headers = {"Authorization": f"Token {key}"}
        # mip_opt_out: the voices are other people's, so Deepgram may not keep them to train its models.
        self.url = f"{url}?" + urlencode([
            ("model", "nova-3"), ("language", "multi"), *(("language_hint", code) for code in clip.languages),
            *(("keyterm", term) for term in self._keyterms(clip.terms)), ("encoding", "linear16"),
            ("sample_rate", clip.rate), ("channels", 1), ("interim_results", "true"), ("endpointing", 100),
            ("utterance_end_ms", 1000), ("diarize", "true"), ("punctuate", "true"), ("mip_opt_out", "true")])
        self._last_final = 0.0
        self._pending: float | None = None

    @staticmethod
    def _keyterms(terms) -> list[str]:
        kept: list[str] = []
        for term in terms[:KEYTERM_MAX]:
            if sum(map(len, kept)) + len(term) > KEYTERM_CHARS:
                break
            kept.append(term)
        return kept

    def read(self, message: dict) -> tuple[list[Token], bool]:
        """The final words of a message, and whether the stream has finished."""
        match message.get("type"):
            case "Results" if message.get("is_final"):
                return self._finals(message), False
            case "UtteranceEnd":
                return self._utterance_end(message.get("last_word_end", -1)), False
            case "Error":
                raise ProviderError(message.get("description") or message.get("message") or "error")
        return [], message.get("type") == "Metadata"

    def _finals(self, message: dict) -> list[Token]:
        words = message["channel"]["alternatives"][0].get("words") or []
        tokens = [self._token(word) for word in words]
        self._last_final = max([self._last_final, *(token.end for token in tokens)])
        if self._pending is None:
            return tokens
        before = sum(token.end <= self._pending for token in tokens)
        self._pending = None
        return [*tokens[:before], END, *tokens[before:]]

    def _utterance_end(self, last_word_end: float) -> list[Token]:
        """An end that comes before its last words are final waits for them."""
        if last_word_end == -1:
            return []
        if last_word_end <= self._last_final:
            return [END]
        self._pending = last_word_end
        return []

    @staticmethod
    def _token(word: dict) -> Token:
        speaker, language = word.get("speaker"), word.get("language")
        return Token(f" {word.get('punctuated_word') or word['word']}", word["start"], word["end"],
                     None if speaker is None else str(speaker + 1), language and language.split("-")[0].lower())


async def run_cloud(service, clip: Clip) -> tuple[list[dict], str | None]:
    """Stream the clip in real time, as the phone would."""
    builder = LineBuilder(clip.languages)
    loop = asyncio.get_running_loop()
    started = loop.time()
    problem = None
    try:
        async with connect(service.url, additional_headers=service.headers, max_size=None) as ws:
            if service.first is not None:
                await ws.send(service.first)
            started = loop.time()
            problem = await _converse(ws, service, clip, builder, started)
    except InvalidStatus as refused:
        problem = f"the server refused the connection: HTTP {refused.response.status_code}"
    except OSError as failed:
        problem = f"no connection: {failed}"
    builder.close(loop.time() - started)
    return builder.lines, problem


async def _converse(ws, service, clip: Clip, builder: LineBuilder, started: float) -> str | None:
    loop = asyncio.get_running_loop()

    async def send():
        await _feed(clip, ws.send, started, paced=True)
        await ws.send(service.last)

    sender = asyncio.create_task(send())
    try:
        async with asyncio.timeout_at(started + clip.duration + FINISH_S):
            finished = False
            while not finished:
                tokens, finished = service.read(json.loads(await ws.recv()))
                for token in tokens:
                    builder.push(token, loop.time() - started)
    except ProviderError as refused:
        return str(refused)
    except TimeoutError:
        return f"no end of stream within {FINISH_S:g} s after the audio"
    except ConnectionClosed as closed:
        return None if sender.done() and not sender.cancelled() and not sender.exception() else f"closed: {closed}"
    finally:
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)
    return None
