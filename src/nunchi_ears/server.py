"""WebSocket server implementing nunchi-ears protocol v1 (design §7)."""

import asyncio
import hmac
import json
import logging
import secrets

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from .auth import AuthThrottle
from .protocol import MAX_FRAME_BYTES, Hello, ProtocolError, bad_request, parse_hello, parse_json

log = logging.getLogger(__name__)

HOST, PORT = "127.0.0.1", 8765
DEFAULT_ORIGINS = ("https://nunchi-app.github.io", "http://localhost:5173", "http://localhost:4173")
CLOSE_POLICY = 1008


class Connection:
    """One authenticated client: an ordered outbox drained by a single sender task."""

    def __init__(self, ws):
        self.ws = ws
        self.stream = None
        self._outbox: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        # Thread-safe and FIFO for every producer, including the GPU worker thread.
        self.emit = lambda msg: loop.call_soon_threadsafe(self._outbox.put_nowait, msg)
        self._sender = asyncio.create_task(self._send_loop())

    async def _send_loop(self):
        while (msg := await self._outbox.get()) is not None:
            try:
                await self.ws.send(json.dumps(msg, ensure_ascii=False))
            except ConnectionClosed:
                return

    async def end(self, msg: dict | None = None, code: int = 1000, reason: str = ""):
        """Send everything queued (then `msg`), and close."""
        if msg:
            self.emit(msg)
        self.emit(None)
        await self._sender
        await self.ws.close(code, reason)


class EarsServer:
    def __init__(self, pipeline, token: str, origins=DEFAULT_ORIGINS, throttle: AuthThrottle | None = None,
                 hello_timeout: float = 5.0, ping_timeout: float = 45.0):
        self.pipeline = pipeline
        self.session = secrets.token_hex(4)  # per process: speaker labels survive reconnects
        self._token = token.encode()
        self._origins = list(origins)
        self._throttle = throttle or AuthThrottle()
        self._hello_timeout = hello_timeout
        self._ping_timeout = ping_timeout
        self._current: Connection | None = None

    def serve(self, host: str = HOST, port: int = PORT):
        return serve(self._handle, host, port, origins=self._origins,
                     max_size=MAX_FRAME_BYTES, ping_interval=None)

    async def _handle(self, ws):
        hello = await self._handshake(ws)
        if hello is None:
            return
        conn = Connection(ws)
        self._replace_current(conn)
        conn.emit({"type": "ready", "session": self.session})
        conn.stream = self.pipeline.open(hello, conn.emit)
        try:
            await self._receive(conn)
        except ConnectionClosed:
            pass
        finally:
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

    async def _handshake(self, ws) -> Hello | None:
        try:
            raw = await asyncio.wait_for(ws.recv(), self._hello_timeout)
            return self._admit(raw)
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
        if self._throttle.locked():
            raise ProtocolError("auth", "too many failed attempts; try again in a minute")
        if not hmac.compare_digest(str(data.get("token", "")).encode(), self._token):
            self._throttle.record_failure()
            raise ProtocolError("auth", "wrong token")
        return parse_hello(data)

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

    @staticmethod
    async def _dispatch(conn: Connection, msg) -> bool:
        """Handle one message; True when it was a ping."""
        if isinstance(msg, bytes):
            if len(msg) % 2:
                raise bad_request("audio frames are Int16: even length")
            conn.stream.feed(msg)
            return False
        data = parse_json(msg) or {}
        kind = data.get("type")
        if kind == "ping":
            conn.emit({"type": "pong", "t": data.get("t")})
            return True
        if kind == "bye":
            await conn.stream.finish()
            raise _Bye
        raise bad_request(f"unexpected message type {kind!r}")


class _Bye(Exception):
    pass
