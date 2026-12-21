"""WebSocket server implementing nunchi-ears protocol v1 (design §7); `/room` goes to the two-phone relay."""

import asyncio
import hmac
import json
import logging
import re
import secrets
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from .auth import AuthThrottle
from .protocol import MAX_FRAME_BYTES, Hello, ProtocolError, bad_request, parse_hello, parse_json
from .recording import Recorder
from .room import ROOM_PATH, Relay
from .voices import clean_name

log = logging.getLogger(__name__)

HOST, PORT = "127.0.0.1", 8765
DEFAULT_ORIGINS = ("https://nunchi-app.github.io", "http://localhost:5173", "http://localhost:4173")
CLOSE_POLICY = 1008
CONTROL_TYPES = frozenset({"remember", "rename", "forget"})
NAMED_CONTROLS = frozenset({"remember", "rename"})
SPEAKER_LABEL = re.compile(r"^v?\d{1,6}$")


class Connection:
    """One authenticated client: an ordered outbox drained by a single sender task."""

    def __init__(self, ws):
        self.ws = ws
        self.stream = None
        self.recorder: Recorder | None = None
        self._outbox: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        # Thread-safe and FIFO for every producer, including the GPU worker thread.
        self.emit = lambda msg: loop.call_soon_threadsafe(self._outbox.put_nowait, msg)
        self._sender = asyncio.create_task(self._send_loop())

    async def _send_loop(self):
        # The recorder closes here, after the queue is drained, so the last finals reach the recording.
        try:
            while (msg := await self._outbox.get()) is not None:
                if self.recorder is not None and msg.get("type") not in ("ready", "pong"):
                    self.recorder.message(msg)
                if msg.get("type") == "line":
                    continue  # how a line was decoded: for the recording only
                try:
                    await self.ws.send(json.dumps(msg, ensure_ascii=False))
                except ConnectionClosed:
                    return
        finally:
            if self.recorder is not None:
                self.recorder.close()

    async def end(self, msg: dict | None = None, code: int = 1000, reason: str = ""):
        """Send everything queued (then `msg`), and close."""
        if msg:
            self.emit(msg)
        self.emit(None)
        await self._sender
        await self.ws.close(code, reason)


class EarsServer:
    def __init__(self, pipeline, token: str, origins=DEFAULT_ORIGINS, throttle: AuthThrottle | None = None,
                 hello_timeout: float = 5.0, ping_timeout: float = 45.0, record_dir: Path | None = None):
        self.pipeline = pipeline
        self.session = secrets.token_hex(4)  # per process: speaker labels survive reconnects
        self._token = token.encode()
        self._origins = list(origins)
        self._throttle = throttle or AuthThrottle()
        self._hello_timeout = hello_timeout
        self._ping_timeout = ping_timeout
        self._record_dir = record_dir
        self._current: Connection | None = None
        self._relay = Relay(self._check_token, ping_timeout)

    def serve(self, host: str = HOST, port: int = PORT):
        return serve(self._handle, host, port, origins=self._origins,
                     max_size=MAX_FRAME_BYTES, ping_interval=None)

    async def _handle(self, ws):
        if urlsplit(ws.request.path).path == ROOM_PATH:
            peer = await self._handshake(ws, lambda raw: self._relay.admit(ws, raw))
            if peer is not None:
                await self._relay.serve(peer)
            return
        hello = await self._handshake(ws, self._admit)
        if hello is None:
            return
        conn = Connection(ws)
        self._replace_current(conn)
        recorder = None
        if self._record_dir is not None:
            recorder = Recorder.open(self._record_dir, self.session, hello.sample_rate)
            recorder.message({"type": "hello", "languages": list(hello.languages),
                              "max_speakers": hello.max_speakers, "terms": list(hello.terms)})
            conn.recorder = recorder
        ready = {"type": "ready", "session": self.session}
        if recorder is not None:
            ready["recording"] = True
        voices = self.pipeline.voice_listing()
        if voices is not None:
            ready["voices"] = voices
        conn.emit(ready)
        try:
            conn.stream = self.pipeline.open(hello, conn.emit, trace=recorder is not None)
            await self._receive(conn)
        except ConnectionClosed:
            pass
        finally:
            if conn.stream is not None:
                conn.stream.close()
            if self._current is conn:
                self._current = None
            conn.emit(None)

    def _replace_current(self, conn: Connection):
        previous, self._current = self._current, conn
        if previous:
            previous.stream.close()
            replaced = ProtocolError("replaced", "listening moved to another device")
            asyncio.create_task(previous.end(replaced.to_message()))

    async def _handshake[T](self, ws, admit: Callable[[str | bytes], T]) -> T | None:
        """The first frame as `admit` reads it; None when it was refused and the socket closed."""
        try:
            raw = await asyncio.wait_for(ws.recv(), self._hello_timeout)
            return admit(raw)
        except TimeoutError:
            await self._reject(ws, bad_request("no hello within the time limit"))
        except ProtocolError as problem:
            await self._reject(ws, problem)
        except ConnectionClosed:
            pass
        return None

    def _admit(self, raw) -> Hello:
        if isinstance(raw, bytes):
            raise bad_request("audio before ready")
        data = parse_json(raw)
        if not data or data.get("type") != "hello":
            raise bad_request("expected hello")
        self._check_token(data.get("token"))
        return parse_hello(data)

    def _check_token(self, token):
        if self._throttle.locked():
            raise ProtocolError("auth", "too many failed attempts; try again in a minute")
        if not hmac.compare_digest(str(token).encode(), self._token):
            self._throttle.record_failure()
            raise ProtocolError("auth", "wrong token")

    @staticmethod
    async def _reject(ws, problem: ProtocolError):
        try:
            await ws.send(json.dumps(problem.to_message()))
            await ws.close(CLOSE_POLICY, problem.code)
        except ConnectionClosed:
            pass

    async def _receive(self, conn: Connection):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._ping_timeout
        while True:
            try:
                msg = await asyncio.wait_for(conn.ws.recv(), max(0.0, deadline - loop.time()))
            except TimeoutError:
                return await conn.end(reason="ping timeout")
            try:
                if await self._dispatch(conn, msg):
                    deadline = loop.time() + self._ping_timeout
            except ProtocolError as problem:
                return await conn.end(problem.to_message(), CLOSE_POLICY, problem.code)
            except _Bye:
                return await conn.end(reason="bye")
            except Exception:
                log.exception("internal error")
                return await conn.end(ProtocolError("internal", "server error").to_message(), 1011, "internal")

    async def _dispatch(self, conn: Connection, msg) -> bool:
        """Handle one message; True when it was a ping."""
        if isinstance(msg, bytes):
            if len(msg) % 2:
                raise bad_request("audio frames are Int16: even length")
            conn.stream.feed(msg)
            if conn.recorder is not None:
                conn.recorder.audio(msg)
            return False
        data = parse_json(msg) or {}
        kind = data.get("type")
        if kind == "ping":
            conn.emit({"type": "pong", "t": data.get("t")})
            return True
        if kind == "bye":
            await conn.stream.finish()
            raise _Bye
        if kind in CONTROL_TYPES:
            self._control(conn, kind, data)
            return False
        raise bad_request(f"unexpected message type {kind!r}")

    def _control(self, conn: Connection, kind: str, data: dict):
        """Validate a voice-memory message; a stale tap is logged and ignored, never a bad_request."""
        if conn is not self._current:
            log.info("ignoring %s from a replaced connection", kind)
            return
        speaker = data.get("speaker")
        if not isinstance(speaker, str) or not SPEAKER_LABEL.fullmatch(speaker):
            log.info("ignoring %s with a bad speaker %r", kind, speaker)
            return
        name = clean_name(data.get("name")) if kind in NAMED_CONTROLS else None
        if kind in NAMED_CONTROLS and name is None:
            log.info("ignoring %s with a bad name", kind)
            return
        self.pipeline.control(kind, speaker, name, conn.emit)


class _Bye(Exception):
    pass
