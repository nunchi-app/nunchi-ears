"""The relay for two-phone mode (`/room`): passes sealed messages between the owner's phone and guest phones.

It cannot read them: the key is in the QR code the owner's phone shows, never here. Nothing that passes through is
logged, stored or recorded. Design: nunchi/docs/designs/two_phone_design_draft.md §4.
"""

import asyncio
import json
import logging
import re
from collections import deque
from collections.abc import Callable

from websockets.exceptions import ConnectionClosed

from .protocol import ProtocolError, bad_request, parse_json

log = logging.getLogger(__name__)

ROOM_PATH = "/room"
ROOM_ID = re.compile(r"[A-Za-z0-9_-]{22}")  # 128 bits, base64url
MAX_GUESTS = 8
EVERYONE = 0  # the address byte for every guest; guests are numbered 1 to 255
OUTBOX_MAX_BYTES = 1024 * 1024
ENDED_KEPT = 100
FAREWELL_S = 5.0


class Peer:
    """One phone in the room: a bounded, ordered outbox drained by a single sender task."""

    def __init__(self, ws, number: int | None = None):
        self.ws = ws
        self.number = number  # None for the owner's phone
        self._outbox: asyncio.Queue = asyncio.Queue()
        self._waiting = 0
        self._closing = False
        self._sender = asyncio.create_task(self._send_loop())

    def send(self, frame: str | bytes):
        if self._closing:
            return
        self._waiting += len(frame)
        if self._waiting > OUTBOX_MAX_BYTES:
            return self._drop()
        self._outbox.put_nowait(frame)

    def tell(self, message: dict):
        self.send(json.dumps(message))

    def end(self, problem: ProtocolError):
        """Send what is queued, then the reason, and close."""
        if self._closing:
            return
        self.tell(problem.to_message())
        self._closing = True
        self._outbox.put_nowait(None)

    async def finished(self):
        """Give the last frames a moment to leave, then stop sending."""
        if not self._closing:
            self._sender.cancel()
        await asyncio.wait([self._sender], timeout=FAREWELL_S)
        self._sender.cancel()

    def _drop(self):
        """A phone that cannot keep up: cut it off. It comes back and gets a fresh view."""
        self._closing = True
        self._sender.cancel()
        self.ws.transport.abort()
        log.info("dropped a phone that fell behind")

    async def _send_loop(self):
        try:
            while (frame := await self._outbox.get()) is not None:
                await self.ws.send(frame)
                self._waiting -= len(frame)
            await self.ws.close()
        except ConnectionClosed:
            pass


class Room:
    def __init__(self, room_id: str):
        self.id = room_id
        self.host: Peer | None = None
        self.guests: dict[int, Peer] = {}
        self._last = 0

    def free_number(self) -> int:
        """The next number not in use; one that was just left is not given out again soon."""
        while True:
            self._last = self._last % 255 + 1
            if self._last not in self.guests:
                return self._last

    def tell_guests(self, message: dict):
        for guest in self.guests.values():
            guest.tell(message)


class Relay:
    """One room at a time. Everything here runs on the event loop, so no step can be interrupted half-way."""

    def __init__(self, check_token: Callable[[object], None], ping_timeout: float):
        self._check_token = check_token  # raises ProtocolError
        self._ping_timeout = ping_timeout
        self._room: Room | None = None
        self._ended: deque[str] = deque(maxlen=ENDED_KEPT)

    def admit(self, ws, raw) -> Peer:
        """The first frame. A wrong room is no failed login: a forgotten guest page must not lock the owner out."""
        data = parse_json(raw) if isinstance(raw, str) else None
        kind = data.get("type") if data else None
        if kind not in ("host", "guest"):
            raise bad_request("expected host or guest")
        if kind == "host":
            self._check_token(data.get("token"))
        room_id = data.get("room")
        if not isinstance(room_id, str) or not ROOM_ID.fullmatch(room_id):
            raise bad_request("room must be 22 base64url characters")
        if room_id in self._ended:
            raise ProtocolError("ended", "this conversation has ended")
        return self._admit_host(ws, room_id) if kind == "host" else self._admit_guest(ws, room_id)

    def _admit_host(self, ws, room_id: str) -> Peer:
        if self._room is not None and self._room.id != room_id:
            self._end()
        if self._room is None:
            self._room = Room(room_id)
            log.info("two-phone room opened")
        room, peer = self._room, Peer(ws)
        previous, room.host = room.host, peer
        if previous is not None:
            previous.end(ProtocolError("replaced", "the room moved to another connection"))
        peer.tell({"type": "room", "guests": sorted(room.guests)})
        room.tell_guests({"type": "host", "online": True})
        return peer

    def _admit_guest(self, ws, room_id: str) -> Peer:
        room = self._room
        if room is None or room.id != room_id:
            raise ProtocolError("no_room", "no such room")
        if len(room.guests) >= MAX_GUESTS:
            raise ProtocolError("full", f"{MAX_GUESTS} phones are already connected")
        peer = Peer(ws, room.free_number())
        room.guests[peer.number] = peer
        peer.tell({"type": "room", "host": room.host is not None})
        self._tell_host({"type": "guest", "id": peer.number, "online": True})
        log.info("a phone joined the room (%d connected)", len(room.guests))
        return peer

    async def serve(self, peer: Peer):
        """Forward this phone's messages until it leaves."""
        try:
            await self._receive(peer)
        except ConnectionClosed:
            pass
        except ProtocolError as problem:
            peer.end(problem)
        finally:
            self._leave(peer)
            await peer.finished()

    async def _receive(self, peer: Peer):
        while True:
            try:
                async with asyncio.timeout(self._ping_timeout):
                    frame = await peer.ws.recv()
            except TimeoutError:
                return
            if self._present(peer):  # not after `end` or `replaced`, while the socket is still closing
                self._forward(peer, frame) if isinstance(frame, bytes) else self._command(peer, frame)

    def _forward(self, peer: Peer, sealed: bytes):
        room = self._room
        if peer.number is not None:
            if room.host is not None:
                room.host.send(bytes([peer.number]) + sealed)
            return
        if not sealed:
            raise bad_request("a message from the host starts with a guest number")
        number, sealed = sealed[0], sealed[1:]
        # A copy of the list: a phone that falls behind is dropped while we go through it.
        targets = list(room.guests.values()) if number == EVERYONE else [room.guests.get(number)]
        for guest in filter(None, targets):
            guest.send(sealed)

    def _command(self, peer: Peer, raw: str):
        data = parse_json(raw) or {}
        kind = data.get("type")
        if kind == "ping":
            peer.tell({"type": "pong", "t": data.get("t")})
        elif kind == "end" and peer.number is None:
            self._end()
        else:
            raise bad_request("unexpected message type")

    def _present(self, peer: Peer) -> bool:
        room = self._room
        return room is not None and (room.host is peer or room.guests.get(peer.number) is peer)

    def _leave(self, peer: Peer):
        if not self._present(peer):
            return
        room = self._room
        if peer.number is None:
            room.host = None
            room.tell_guests({"type": "host", "online": False})
        else:
            del room.guests[peer.number]
            self._tell_host({"type": "guest", "id": peer.number, "online": False})
            log.info("a phone left the room (%d connected)", len(room.guests))

    def _tell_host(self, message: dict):
        if self._room.host is not None:
            self._room.host.tell(message)

    def _end(self):
        """Close the room for good: its id never opens again while this server runs."""
        room, self._room = self._room, None
        self._ended.append(room.id)
        for peer in filter(None, [*room.guests.values(), room.host]):
            peer.end(ProtocolError("ended", "this conversation has ended"))
        log.info("two-phone room ended")
