"""The engines scripts/bench.py can run on one recording, set up as the Nunchi PWA sets them up.

Soniox and Deepgram follow nunchi's src/listen/{cloud,soniox,deepgram}.ts: same options, same rules for closing a
line. Only finished lines are kept. Each engine returns `(lines, problem)`: a stream that breaks keeps its lines.
"""

import asyncio
import json
import wave
from collections import Counter
from dataclasses import dataclass, field
from urllib.parse import urlencode

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from bench_score import lines_from_trace

FRAME_S = 0.1
FINISH_S = 30.0  # wait this long for the last lines after the audio ends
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
