"""Protocol v1 against a real server on an ephemeral port with a fake pipeline."""

import asyncio
import json
import wave
from types import SimpleNamespace

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from nunchi_ears.auth import AuthThrottle
from nunchi_ears.server import EarsServer

TOKEN = "test-token-123"
ORIGIN = "http://localhost:5173"
HELLO = {"type": "hello", "token": TOKEN, "sampleRate": 48000, "languages": ["ko", "en"], "maxSpeakers": 3}


class FakeStream:
    def __init__(self, hello, emit, trace):
        self.hello, self.emit, self.trace = hello, emit, trace
        self.fed = []
        self.closed = False

    def feed(self, pcm):
        if pcm == b"boom":
            raise RuntimeError("pipeline failure")
        self.fed.append(pcm)
        self.emit({"type": "segment", "id": str(len(self.fed)), "speaker": None, "role": None,
                   "language": "ko", "text": "partial", "final": False})

    async def finish(self):
        self.emit({"type": "segment", "id": "99", "speaker": "1", "role": "other",
                   "language": "ko", "text": "끝", "final": True})
        if self.trace:
            self.emit({"type": "line", "id": "99", "flag": None})

    def close(self):
        self.closed = True


class FakePipeline:
    def __init__(self, voices=None):
        self.streams = []
        self.voices = voices
        self.controls = []

    def voice_listing(self):
        return self.voices

    def control(self, kind, speaker, name, emit):
        self.controls.append((kind, speaker, name))

    def open(self, hello, emit, trace=False):
        stream = FakeStream(hello, emit, trace)
        self.streams.append(stream)
        return stream


def run(coro_fn, pipeline=None, **server_kwargs):
    """Start a server on an ephemeral port, run coro_fn(url, pipeline), stop."""

    async def main():
        active = pipeline if pipeline is not None else FakePipeline()
        kwargs = {"token": TOKEN, "origins": [ORIGIN], **server_kwargs}
        server = EarsServer(active, **kwargs)
        async with server.serve(port=0) as ws_server:
            port = ws_server.sockets[0].getsockname()[1]
            return await asyncio.wait_for(coro_fn(f"ws://127.0.0.1:{port}", active, server), 10)

    return asyncio.run(main())


async def eventually(predicate, timeout=2.0):
    """The server finishes its handler just after the client sees the close."""
    for _ in range(int(timeout / 0.01)):
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return predicate()


async def recv_json(ws):
    return json.loads(await ws.recv())


async def say_hello(ws, **overrides):
    await ws.send(json.dumps({**HELLO, **overrides}))
    return await recv_json(ws)


async def expect_error_then_close(ws, code):
    msg = await recv_json(ws)
    assert msg["type"] == "error" and msg["code"] == code, msg
    with pytest.raises(ConnectionClosed):
        await ws.recv()
    return msg


def test_hello_gets_ready_with_the_process_session():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as a:
            first = await say_hello(a)
        async with connect(url, origin=ORIGIN) as b:
            second = await say_hello(b)
        return first, second, pipeline, server

    first, second, pipeline, server = run(scenario)
    assert first == {"type": "ready", "session": server.session}
    assert second["session"] == first["session"]
    hello = pipeline.streams[0].hello
    assert (hello.sample_rate, hello.languages, hello.max_speakers) == (48000, ("ko", "en"), 3)


def test_audio_frames_reach_the_pipeline_and_segments_come_back():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await say_hello(ws)
            await ws.send(b"\x01\x00" * 960)
            segment = await recv_json(ws)
            return segment, pipeline.streams[0].fed

    segment, fed = run(scenario)
    assert segment["type"] == "segment" and segment["final"] is False
    assert fed == [b"\x01\x00" * 960]


def test_ping_gets_pong_with_the_same_t():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await say_hello(ws)
            await ws.send(json.dumps({"type": "ping", "t": 12345}))
            return await recv_json(ws)

    assert run(scenario) == {"type": "pong", "t": 12345}


def test_bye_flushes_finals_then_closes_normally():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await say_hello(ws)
            await ws.send(json.dumps({"type": "bye"}))
            final = await recv_json(ws)
            with pytest.raises(ConnectionClosed) as closed:
                await ws.recv()
            return final, closed.value.rcvd.code, await eventually(lambda: pipeline.streams[0].closed)

    final, code, stream_closed = run(scenario)
    assert final["final"] is True
    assert code == 1000
    assert stream_closed


def test_wrong_token_is_rejected_with_auth_error():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await ws.send(json.dumps({**HELLO, "token": "nope"}))
            await expect_error_then_close(ws, "auth")
        return pipeline.streams

    assert run(scenario) == []


def test_more_than_five_failures_a_minute_lock_auth_even_for_the_right_token():
    async def scenario(url, pipeline, server):
        for _ in range(6):
            async with connect(url, origin=ORIGIN) as ws:
                await ws.send(json.dumps({**HELLO, "token": "nope"}))
                await expect_error_then_close(ws, "auth")
        async with connect(url, origin=ORIGIN) as ws:
            await ws.send(json.dumps(HELLO))
            return await expect_error_then_close(ws, "auth")

    msg = run(scenario, throttle=AuthThrottle())
    assert "minute" in msg["message"]


def test_disallowed_or_missing_origin_is_refused_at_the_handshake():
    async def scenario(url, pipeline, server):
        statuses = []
        for origin in ("https://evil.example", None):
            with pytest.raises(InvalidStatus) as refused:
                async with connect(url, origin=origin):
                    pass
            statuses.append(refused.value.response.status_code)
        return statuses

    assert run(scenario) == [403, 403]


def test_extra_allowed_origin_is_accepted():
    async def scenario(url, pipeline, server):
        async with connect(url, origin="https://tablet.example") as ws:
            return await say_hello(ws)

    assert run(scenario, origins=[ORIGIN, "https://tablet.example"])["type"] == "ready"


def test_hello_must_arrive_within_the_timeout():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            return await expect_error_then_close(ws, "bad_request")

    assert "hello" in run(scenario, hello_timeout=0.2)["message"]


def test_binary_frame_before_ready_closes_the_socket():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await ws.send(b"\x00\x00")
            await expect_error_then_close(ws, "bad_request")
        return pipeline.streams

    assert run(scenario) == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"sampleRate": 0},
        {"sampleRate": "48000"},
        {"languages": []},
        {"languages": ["xx"]},
        {"languages": "ko"},
        {"maxSpeakers": 0},
        {"maxSpeakers": True},
        {"type": "hi"},
    ],
)
def test_invalid_hello_is_a_bad_request(overrides):
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await ws.send(json.dumps({**HELLO, **overrides}))
            await expect_error_then_close(ws, "bad_request")

    run(scenario)


def test_max_speakers_defaults_to_five():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            hello = {k: v for k, v in HELLO.items() if k != "maxSpeakers"}
            await ws.send(json.dumps(hello))
            await recv_json(ws)
            return pipeline.streams[0].hello.max_speakers

    assert run(scenario) == 5


def test_unknown_message_after_ready_is_a_bad_request():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await say_hello(ws)
            await ws.send("not json")
            await expect_error_then_close(ws, "bad_request")

    run(scenario)


def test_odd_length_audio_frame_is_a_bad_request():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await say_hello(ws)
            await ws.send(b"\x00\x00\x00")
            await expect_error_then_close(ws, "bad_request")

    run(scenario)


def test_frames_over_64_kb_close_the_socket():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN, max_size=None) as ws:
            await say_hello(ws)
            await ws.send(b"\x00" * (64 * 1024 + 2))
            with pytest.raises(ConnectionClosed) as closed:
                await ws.recv()
            return closed.value.rcvd.code

    assert run(scenario) == 1009


def test_newest_client_replaces_the_old_one():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as old:
            await say_hello(old)
            async with connect(url, origin=ORIGIN) as new:
                assert (await say_hello(new))["type"] == "ready"
                await expect_error_then_close(old, "replaced")
                await new.send(json.dumps({"type": "ping", "t": 1}))
                pong = await recv_json(new)
        return pong, pipeline.streams[0].closed

    pong, old_stream_closed = run(scenario)
    assert pong == {"type": "pong", "t": 1}
    assert old_stream_closed


def test_failed_hello_does_not_replace_the_current_client():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as owner:
            await say_hello(owner)
            async with connect(url, origin=ORIGIN) as intruder:
                await intruder.send(json.dumps({**HELLO, "token": "nope"}))
                await expect_error_then_close(intruder, "auth")
            await owner.send(json.dumps({"type": "ping", "t": 7}))
            return await recv_json(owner)

    assert run(scenario) == {"type": "pong", "t": 7}


def test_no_ping_within_the_timeout_closes_the_client():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await say_hello(ws)
            with pytest.raises(ConnectionClosed):
                await ws.recv()
        return await eventually(lambda: pipeline.streams[0].closed)

    assert run(scenario, ping_timeout=0.3)


def test_regular_pings_keep_the_client_open():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await say_hello(ws)
            for t in range(5):
                await asyncio.sleep(0.15)
                await ws.send(json.dumps({"type": "ping", "t": t}))
                assert (await recv_json(ws))["t"] == t
        return True

    assert run(scenario, ping_timeout=0.3)


def test_text_is_sent_as_utf_8_not_escaped():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await say_hello(ws)
            await ws.send(json.dumps({"type": "bye"}))
            return await ws.recv()

    assert "끝" in run(scenario)


def test_audio_does_not_count_as_a_ping():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await say_hello(ws)
            with pytest.raises(ConnectionClosed):
                for _ in range(20):
                    await ws.send(b"\x00\x00" * 160)
                    await asyncio.sleep(0.05)
            return pipeline.streams[0].fed

    assert 0 < len(run(scenario, ping_timeout=0.3)) < 20


def test_pipeline_failure_is_an_internal_error():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await say_hello(ws)
            await ws.send(b"boom")
            while (msg := await recv_json(ws))["type"] != "error":
                pass
            with pytest.raises(ConnectionClosed) as closed:
                await ws.recv()
            return msg, closed.value.rcvd.code

    msg, code = run(scenario)
    assert (msg["code"], code) == ("internal", 1011)


def test_recording_keeps_the_frames_and_the_segment_messages(tmp_path):
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            ready = await say_hello(ws)
            await ws.send(b"\x01\x00" * 480)
            partial = await recv_json(ws)
            await ws.send(json.dumps({"type": "ping", "t": 1}))
            pong = await recv_json(ws)
            await ws.send(json.dumps({"type": "bye"}))
            final = await recv_json(ws)
            with pytest.raises(ConnectionClosed):
                await ws.recv()
        return ready, partial, pong, final

    ready, partial, pong, final = run(scenario, record_dir=tmp_path)

    assert set(ready) == {"type", "session", "recording"}
    assert ready["recording"] is True
    assert (partial["type"], final["type"]) == ("segment", "segment")
    assert pong == {"type": "pong", "t": 1}

    with wave.open(str(next(tmp_path.glob("*.wav"))), "rb") as recording:
        assert (recording.getframerate(), recording.getnchannels()) == (48000, 1)
        assert recording.readframes(recording.getnframes()) == b"\x01\x00" * 480

    lines = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).read_text().splitlines()]
    assert lines[0] == {"t": 0.0, "type": "hello", "languages": ["ko", "en"], "max_speakers": 3,
                        "terms": []}
    assert [line["type"] for line in lines] == ["hello", "segment", "segment", "line"]
    assert [line["id"] for line in lines[1:]] == ["1", "99", "99"]
    assert [line["t"] for line in lines[1:]] == [0.01, 0.01, 0.01]


def test_without_record_dir_the_ready_has_no_recording_key_and_nothing_is_written(tmp_path):
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            ready = await say_hello(ws)
            await ws.send(b"\x00\x00" * 10)
            await recv_json(ws)
            await ws.send(json.dumps({"type": "bye"}))
            await recv_json(ws)
        return ready, pipeline.streams[0].trace

    ready, trace = run(scenario, record_dir=None)

    assert "recording" not in ready
    assert trace is False
    assert list(tmp_path.iterdir()) == []


def test_a_failed_hello_creates_no_recording_files(tmp_path):
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await ws.send(json.dumps({**HELLO, "token": "nope"}))
            await expect_error_then_close(ws, "auth")

    run(scenario, record_dir=tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_ready_has_no_voices_key_when_the_engine_has_no_memory():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            return await say_hello(ws)

    assert "voices" not in run(scenario)


def test_ready_lists_remembered_voices_when_memory_is_on():
    remembered = [{"id": "v1", "name": "Yebin"}]

    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            return await say_hello(ws)

    ready = run(scenario, pipeline=FakePipeline(voices=remembered))

    assert ready["voices"] == remembered


def test_remember_rename_and_forget_reach_the_engine_with_clean_names():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await say_hello(ws)
            await ws.send(json.dumps({"type": "remember", "speaker": "2", "name": "  Ye\tbin "}))
            await ws.send(json.dumps({"type": "rename", "speaker": "v1", "name": "Yebin K"}))
            await ws.send(json.dumps({"type": "forget", "speaker": "v1"}))
            await ws.send(json.dumps({"type": "ping", "t": 1}))
            assert (await recv_json(ws))["type"] == "pong"
            return pipeline.controls

    assert run(scenario) == [("remember", "2", "Ye bin"), ("rename", "v1", "Yebin K"),
                             ("forget", "v1", None)]


@pytest.mark.parametrize("message", [
    {"type": "remember", "speaker": 2, "name": "Yebin"},
    {"type": "remember", "speaker": "x1", "name": "Yebin"},
    {"type": "remember", "speaker": "1234567", "name": "Yebin"},
    {"type": "remember", "speaker": "2", "name": ""},
    {"type": "remember", "speaker": "2", "name": "a" * 25},
    {"type": "rename", "speaker": "2"},
    {"type": "forget", "speaker": "nope"},
])
def test_bad_control_messages_are_ignored_and_the_stream_stays_open(message):
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await say_hello(ws)
            await ws.send(json.dumps(message))
            await ws.send(json.dumps({"type": "ping", "t": 5}))
            return pipeline.controls, await recv_json(ws)

    controls, pong = run(scenario)

    assert controls == []
    assert pong == {"type": "pong", "t": 5}


def test_a_control_message_from_a_replaced_connection_is_ignored():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await say_hello(ws)
            stale = SimpleNamespace(emit=lambda msg: None)
            await server._dispatch(stale, json.dumps({"type": "remember", "speaker": "2", "name": "Yebin"}))
            await ws.send(json.dumps({"type": "ping", "t": 9}))
            return pipeline.controls, await recv_json(ws)

    controls, pong = run(scenario)

    assert controls == []
    assert pong == {"type": "pong", "t": 9}


def test_an_unknown_message_type_is_still_a_bad_request():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await say_hello(ws)
            await ws.send(json.dumps({"type": "nope"}))
            await expect_error_then_close(ws, "bad_request")

    run(scenario)


def test_a_control_message_does_not_count_as_a_ping():
    async def scenario(url, pipeline, server):
        async with connect(url, origin=ORIGIN) as ws:
            await say_hello(ws)
            return await server._dispatch(server._current,
                                          json.dumps({"type": "remember", "speaker": "2", "name": "Yebin"}))

    assert run(scenario) is False
