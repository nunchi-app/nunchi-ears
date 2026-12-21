"""The two-phone relay (`/room`) against a real server with real sockets."""

import asyncio
import json
import logging
import secrets
from contextlib import asynccontextmanager

import pytest
from test_server import ORIGIN, TOKEN, eventually, expect_error_then_close, recv_json, run, say_hello
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from nunchi_ears import room as relay
from nunchi_ears.auth import AuthThrottle

ROOM, OTHER = "r" * 22, "o" * 22
QUIET_S = 0.15


@asynccontextmanager
async def phone(url, kind, room=ROOM, **first):
    """A phone that sent its first frame; the answer is still to be read."""
    async with connect(url + relay.ROOM_PATH, origin=ORIGIN, max_size=None) as ws:
        token = {"token": TOKEN} if kind == "host" else {}
        await ws.send(json.dumps({"type": kind, "room": room, **token, **first}))
        yield ws


@asynccontextmanager
async def table(url, guests=1):
    """The owner's phone and some guest phones, all greeted."""
    async with phone(url, "host") as host:
        assert await recv_json(host) == {"type": "room", "guests": []}
        async with _guests(url, host, guests) as phones:
            yield host, phones


@asynccontextmanager
async def _guests(url, host, count):
    if count == 0:
        yield []
        return
    async with phone(url, "guest") as guest:
        assert await recv_json(guest) == {"type": "room", "host": True}
        assert (await recv_json(host))["online"] is True
        async with _guests(url, host, count - 1) as rest:
            yield [guest, *rest]


async def hears_nothing(ws):
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(QUIET_S):
            pytest.fail(f"unexpected {await ws.recv()!r}")


def test_host_messages_reach_everyone_or_one_guest_without_the_number():
    async def scenario(url, pipeline, server):
        async with table(url, guests=2) as (host, (first, second)):
            await host.send(b"\x00to all")
            await host.send(b"\x02to two")
            await host.send(b"\x09to nobody")
            await host.send(b"\x00end")
            return [await first.recv() for _ in range(2)], [await second.recv() for _ in range(3)]

    assert run(scenario) == ([b"to all", b"end"], [b"to all", b"to two", b"end"])


def test_guest_messages_reach_only_the_host_with_the_guests_number():
    async def scenario(url, pipeline, server):
        async with table(url, guests=2) as (host, (first, second)):
            await second.send(b"hi")
            await first.send(b"")
            got = {await host.recv(), await host.recv()}
            await hears_nothing(first)
            return got

    assert run(scenario) == {b"\x02hi", b"\x01"}


def test_the_host_hears_who_joins_and_leaves():
    async def scenario(url, pipeline, server):
        async with phone(url, "host") as host:
            await recv_json(host)
            async with phone(url, "guest"):
                joined = await recv_json(host)
            return joined, await recv_json(host)

    assert run(scenario) == ({"type": "guest", "id": 1, "online": True}, {"type": "guest", "id": 1, "online": False})


def test_guests_stay_while_the_host_is_away_and_hear_it_return():
    async def scenario(url, pipeline, server):
        async with phone(url, "host") as host:
            await recv_json(host)
            async with phone(url, "guest") as guest:
                await recv_json(guest)
                await host.close()
                heard = [await recv_json(guest)]
                await guest.send(b"said to nobody")
                async with phone(url, "guest") as late:
                    heard.append(await recv_json(late))
                    async with phone(url, "host") as back:
                        heard += [await recv_json(back), await recv_json(guest)]
                        await back.send(b"\x00view")
                        heard += [await guest.recv(), await late.recv() and await late.recv()]
                        await hears_nothing(back)
                return heard

    assert run(scenario) == [
        {"type": "host", "online": False},
        {"type": "room", "host": False},
        {"type": "room", "guests": [1, 2]},
        {"type": "host", "online": True},
        b"view",
        b"view",
    ]


def test_a_second_connection_of_the_host_replaces_the_first_and_silences_it():
    async def scenario(url, pipeline, server):
        async with table(url) as (old, (guest,)):
            old.transport.pause_reading()  # it has not heard yet that it was replaced
            async with phone(url, "host") as new:
                assert await recv_json(new) == {"type": "room", "guests": [1]}
                await old.send(b"\x00from the old one")
                await old.send(json.dumps({"type": "end"}))
                await asyncio.sleep(QUIET_S)
                old.transport.resume_reading()
                await expect_error_then_close(old, "replaced")
                await new.send(b"\x00from the new one")
                assert await recv_json(guest) == {"type": "host", "online": True}
                return await guest.recv()

    assert run(scenario) == b"from the new one"


def test_end_closes_the_room_for_good():
    async def scenario(url, pipeline, server):
        async with table(url, guests=2) as (host, guests):
            await host.send(b"\x00last words")
            await host.send(json.dumps({"type": "end"}))
            for guest in guests:
                assert await guest.recv() == b"last words"
                await expect_error_then_close(guest, "ended")
            await expect_error_then_close(host, "ended")
        for kind in ("guest", "host"):
            async with phone(url, kind) as late:
                await expect_error_then_close(late, "ended")

    run(scenario)


def test_a_new_room_ends_the_old_one():
    async def scenario(url, pipeline, server):
        async with table(url) as (old, (guest,)):
            async with phone(url, "host", OTHER) as new:
                assert await recv_json(new) == {"type": "room", "guests": []}
                await expect_error_then_close(guest, "ended")
                await expect_error_then_close(old, "ended")
                await hears_nothing(new)
                async with phone(url, "guest", OTHER) as second:
                    return await recv_json(second)

    assert run(scenario) == {"type": "room", "host": True}


def test_a_guest_cannot_end_the_room():
    async def scenario(url, pipeline, server):
        async with table(url, guests=2) as (host, (rude, polite)):
            await rude.send(json.dumps({"type": "end"}))
            await expect_error_then_close(rude, "bad_request")
            assert await recv_json(host) == {"type": "guest", "id": 1, "online": False}
            await host.send(b"\x00still here")
            return await polite.recv()

    assert run(scenario) == b"still here"


def test_at_most_eight_guests_and_a_free_place_is_given_out_again_under_a_new_number():
    async def scenario(url, pipeline, server):
        async with table(url, guests=relay.MAX_GUESTS) as (host, guests):
            async with phone(url, "guest") as ninth:
                await expect_error_then_close(ninth, "full")
            await guests[0].close()
            assert await recv_json(host) == {"type": "guest", "id": 1, "online": False}
            async with phone(url, "guest"):
                return await recv_json(host)

    assert run(scenario) == {"type": "guest", "id": 9, "online": True}


def test_guest_numbers_wrap_around_and_skip_those_in_use():
    room = relay.Room(ROOM)
    room.guests = {1: None, 3: None}
    assert [room.free_number() for _ in range(255)][-3:] == [255, 2, 4]


def test_wrong_rooms_never_lock_the_owner_out():
    async def scenario(url, pipeline, server):
        for _ in range(10):
            async with phone(url, "guest", secrets.token_urlsafe(16)) as lost:
                await expect_error_then_close(lost, "no_room")
        async with connect(url, origin=ORIGIN) as owner:
            return (await say_hello(owner))["type"]

    assert run(scenario, throttle=AuthThrottle()) == "ready"


def test_a_host_needs_the_token_and_wrong_ones_count_as_failed_logins():
    async def scenario(url, pipeline, server):
        for token in ("nope", None, 7, "nope", "nope", "nope"):
            async with phone(url, "host", token=token) as thief:
                await expect_error_then_close(thief, "auth")
        async with phone(url, "guest") as guest:
            await expect_error_then_close(guest, "no_room")  # nothing was opened, and guests are not locked
        async with phone(url, "host") as owner:
            return await expect_error_then_close(owner, "auth")

    assert "minute" in run(scenario, throttle=AuthThrottle())["message"]


def test_a_failed_host_does_not_disturb_the_room():
    async def scenario(url, pipeline, server):
        async with table(url) as (host, (guest,)):
            async with phone(url, "host", OTHER, token="nope") as thief:
                await expect_error_then_close(thief, "auth")
            await host.send(b"\x00fine")
            return await guest.recv()

    assert run(scenario) == b"fine"


@pytest.mark.parametrize(
    "first",
    [
        b"\x00sealed",
        "not json",
        "[]",
        json.dumps({"type": "hello", "token": TOKEN}),
        json.dumps({"type": "guest"}),
        json.dumps({"type": "guest", "room": 5}),
        json.dumps({"type": "guest", "room": "short"}),
        json.dumps({"type": "guest", "room": ROOM + "\n"}),
        json.dumps({"type": "host", "token": TOKEN, "room": "ü" * 22}),
    ],
)
def test_a_bad_first_frame_is_refused(first):
    async def scenario(url, pipeline, server):
        async with connect(url + relay.ROOM_PATH, origin=ORIGIN) as ws:
            await ws.send(first)
            await expect_error_then_close(ws, "bad_request")

    run(scenario)


def test_the_first_frame_must_arrive_in_time():
    async def scenario(url, pipeline, server):
        async with connect(url + relay.ROOM_PATH, origin=ORIGIN) as ws:
            await expect_error_then_close(ws, "bad_request")

    run(scenario, hello_timeout=0.2)


def test_other_origins_are_refused():
    async def scenario(url, pipeline, server):
        with pytest.raises(InvalidStatus) as refused:
            async with connect(url + relay.ROOM_PATH, origin="https://evil.example"):
                pass
        return refused.value.response.status_code

    assert run(scenario) == 403


@pytest.mark.parametrize("frame", [b"", "not json", json.dumps({"type": "hello"})])
def test_a_bad_frame_from_the_host_closes_only_the_host(frame):
    async def scenario(url, pipeline, server):
        async with table(url) as (host, (guest,)):
            await host.send(frame)
            await expect_error_then_close(host, "bad_request")
            return await recv_json(guest)

    assert run(scenario) == {"type": "host", "online": False}


def test_pings_are_answered_and_a_silent_phone_is_closed():
    async def scenario(url, pipeline, server):
        async with table(url) as (host, (guest,)):
            for t in range(5):
                await asyncio.sleep(0.15)
                await host.send(json.dumps({"type": "ping", "t": t}))
                assert (await host_pong(host))["t"] == t
            with pytest.raises(ConnectionClosed):
                await guest.recv()

    async def host_pong(host):
        while (msg := await recv_json(host))["type"] != "pong":
            assert msg == {"type": "guest", "id": 1, "online": False}
        return msg

    run(scenario, ping_timeout=0.3)


def test_a_phone_that_falls_behind_is_cut_off_and_the_others_are_not(monkeypatch):
    monkeypatch.setattr(relay, "OUTBOX_MAX_BYTES", 256 * 1024)
    frame = b"\x00" + secrets.token_bytes(32 * 1024)

    async def scenario(url, pipeline, server):
        async with table(url, guests=2) as (host, (stuck, quick)):
            stuck.transport.pause_reading()  # a phone in a pocket: connected, taking nothing
            received = 0
            for _ in range(400):
                await host.send(frame)
                assert await quick.recv() == frame[1:]
                received += 1
                if len(server._relay._room.guests) == 1:
                    break
            assert await recv_json(host) == {"type": "guest", "id": 1, "online": False}
            async with phone(url, "guest") as again:
                assert await recv_json(again) == {"type": "room", "host": True}
            stuck.transport.abort()
            return received

    assert run(scenario) < 400


def test_listen_and_the_room_do_not_touch_each_other(tmp_path):
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as listen:
            await say_hello(listen)
            async with table(url) as (host, (guest,)):
                await host.send(b"\x00sealed one")
                await guest.recv()
                await listen.send(json.dumps({"type": "ping", "t": 1}))
                assert (await recv_json(listen))["type"] == "pong"
                await host.send(json.dumps({"type": "end"}))
                await expect_error_then_close(guest, "ended")
            await listen.send(b"\x01\x00")
            segment = await recv_json(listen)
        await eventually(lambda: pipeline.streams[0].closed)
        return segment["type"], len(pipeline.streams), pipeline.streams[0].fed

    assert run(scenario, record_dir=tmp_path) == ("segment", 1, [b"\x01\x00"])
    written = b"".join(path.read_bytes() for path in tmp_path.iterdir())
    assert b"sealed one" not in written and ROOM.encode() not in written


def test_messages_and_room_ids_are_never_logged(caplog):
    async def scenario(url, pipeline, server):
        async with table(url) as (host, (guest,)):
            await host.send(b"\x00sealed one")
            await guest.send(b"sealed two")
            await guest.recv()
            await host.recv()
            await guest.send("sealed three")
            await expect_error_then_close(guest, "bad_request")

    with caplog.at_level(logging.INFO, logger="nunchi_ears"):
        run(scenario)
    assert "joined" in caplog.text
    assert "sealed" not in caplog.text and ROOM not in caplog.text


def test_no_sender_is_left_behind():
    async def scenario(url, pipeline, server):
        async with table(url, guests=2) as (host, guests):
            await host.send(json.dumps({"type": "end"}))
            for ws in (host, *guests):
                with pytest.raises(ConnectionClosed):
                    while True:
                        await ws.recv()
        senders = lambda: [t for t in asyncio.all_tasks() if "Peer._send_loop" in repr(t)]
        return await eventually(lambda: not senders())

    assert run(scenario)
