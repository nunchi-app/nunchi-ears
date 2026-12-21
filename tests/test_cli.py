import asyncio
import json
import os
import signal
import subprocess
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
from websockets.asyncio.client import connect

import nunchi_ears.cli as cli
from nunchi_ears.cli import banner, open_voices, pairing_link, parse_args, serve
from nunchi_ears.server import PORT


def test_defaults_and_repeatable_allow_origin():
    args = parse_args(["--allow-origin", "https://a.example", "--allow-origin", "https://b.example"])

    assert (args.port, args.rotate_token) == (PORT, False)
    assert args.allow_origin == ["https://a.example", "https://b.example"]
    assert parse_args(["--rotate-token"]).rotate_token


def test_pairing_link_carries_the_wss_url_and_token_in_the_hash():
    link = pairing_link("wss://quiet-lamp.trycloudflare.com", "tok_en-1")

    parts = urlsplit(link)
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == "https://nunchi-app.github.io/nunchi/"
    assert parse_qs(parts.fragment) == {"ears": ["wss://quiet-lamp.trycloudflare.com"], "token": ["tok_en-1"]}


def test_banner_prints_url_token_link_and_a_qr_code():
    text = banner("wss://quiet-lamp.trycloudflare.com", "tok")

    assert "wss://quiet-lamp.trycloudflare.com" in text
    assert "Token:  tok" in text
    assert pairing_link("wss://quiet-lamp.trycloudflare.com", "tok") in text
    assert "█" in text
    assert "Note" not in text


def test_banner_warns_when_there_is_no_wss_url():
    text = banner("ws://127.0.0.1:8765", "tok")

    assert "the PWA only accepts wss:// URLs" in text
    assert "Install cloudflared, or see the tunnel warnings above" in text


def test_record_flag_defaults_to_off():
    assert parse_args([]).record is None


def test_record_alone_uses_the_default_directory():
    assert parse_args(["--record"]).record == os.path.expanduser("~/nunchi-recordings")


def test_record_takes_a_directory():
    assert parse_args(["--record", "/x"]).record == "/x"


def test_banner_mentions_the_recording_directory_when_recording():
    text = banner("wss://quiet-lamp.trycloudflare.com", "tok", record_dir=Path("/x/rec"))

    assert "Recording to /x/rec (audio stays on this Mac; delete the files to remove it)." in text


def test_banner_leaves_the_recording_line_out_by_default():
    assert "Recording to" not in banner("wss://quiet-lamp.trycloudflare.com", "tok")


class FakeStream:
    def feed(self, pcm): ...
    async def finish(self): ...
    def close(self): ...


class FakeEngine:
    def voice_listing(self):
        return None

    def open(self, hello, emit, trace=False):
        return FakeStream()


class FakeProc:
    terminated = False
    killed = False

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        self.waited_with = timeout
        return 0


async def _run(tunnel, extra_origin):
    stop = asyncio.get_running_loop().create_future()
    args = parse_args(["--port", "0", "--allow-origin", extra_origin])
    ports = []

    def local_only(port):
        ports.append(port)
        return tunnel(port)

    task = asyncio.create_task(serve(args, FakeEngine(), "tok", tunnel=local_only, stop=stop))
    for _ in range(200):
        if ports:
            break
        await asyncio.sleep(0.01)
    async with connect(f"ws://127.0.0.1:{ports[0]}", origin=extra_origin) as ws:
        await ws.send(json.dumps({"type": "hello", "token": "tok", "sampleRate": 48000, "languages": ["ko", "en"]}))
        ready = json.loads(await ws.recv())
    stop.set_result(None)
    await task
    return ready, ports[0]


def test_serve_without_a_tunnel_prints_the_local_url_and_accepts_extra_origins(capsys):
    ready, port = asyncio.run(_run(lambda port: None, "https://tablet.example"))

    assert ready["type"] == "ready"
    assert f"URL:    ws://127.0.0.1:{port}" in capsys.readouterr().out


def test_serve_with_a_tunnel_prints_the_wss_url_and_stops_the_tunnel(capsys):
    proc = FakeProc()

    asyncio.run(_run(lambda port: (proc, "https://quiet-lamp.trycloudflare.com"), "https://tablet.example"))

    assert "URL:    wss://quiet-lamp.trycloudflare.com" in capsys.readouterr().out
    assert proc.terminated
    assert proc.waited_with == cli.TUNNEL_STOP_S  # stopped through stop_tunnel, not a bare terminate
    assert not proc.killed


class DrainingFakeProc(FakeProc):
    def __init__(self):
        self.waits = 0

    def wait(self, timeout=None):
        self.waits += 1
        if self.waits == 1:
            raise subprocess.TimeoutExpired("cloudflared", timeout)
        return 0


def test_stop_tunnel_kills_a_tunnel_that_ignores_terminate():
    proc = DrainingFakeProc()

    cli.stop_tunnel(proc)

    assert proc.terminated
    assert proc.killed


def test_stop_tunnel_waits_two_seconds_for_a_clean_exit():
    proc = FakeProc()

    cli.stop_tunnel(proc)

    assert proc.terminated
    assert not proc.killed
    assert proc.waited_with == 2


def test_a_second_sigterm_cannot_interrupt_the_shutdown():
    original = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGTERM, cli._interrupt_once)
        with pytest.raises(KeyboardInterrupt):
            cli._interrupt_once(signal.SIGTERM, None)
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, original)


def test_main_stops_on_sigterm_like_ctrl_c(monkeypatch, capsys):
    original = signal.getsignal(signal.SIGTERM)
    handlers = []

    async def fake(args, engine, token):
        handlers.append(signal.getsignal(signal.SIGTERM))
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "load_or_create_token", lambda rotate=False: "t" * 32)
    monkeypatch.setattr(cli, "build_engine", lambda: SimpleNamespace(voices=None))
    monkeypatch.setattr(cli, "serve", fake)
    try:
        cli.main([])
    finally:
        signal.signal(signal.SIGTERM, original)

    assert handlers == [cli._interrupt_once]
    assert "Stopped." in capsys.readouterr().out


def test_forget_voices_flag_defaults_to_off():
    assert parse_args([]).forget_voices is False
    assert parse_args(["--forget-voices"]).forget_voices is True


def test_forget_voices_deletes_and_exits_without_loading_models(monkeypatch, capsys):
    monkeypatch.setattr(cli, "forget_all", lambda: True)
    monkeypatch.setattr(cli, "build_engine", lambda: pytest.fail("models were loaded"))

    cli.main(["--forget-voices"])

    assert capsys.readouterr().out.strip() == "Forgot all remembered voices."


def test_forget_voices_refuses_while_a_server_holds_the_lock(monkeypatch, capsys):
    monkeypatch.setattr(cli, "forget_all", lambda: False)
    monkeypatch.setattr(cli, "build_engine", lambda: pytest.fail("models were loaded"))

    cli.main(["--forget-voices"])

    assert capsys.readouterr().out.strip() == "A running nunchi-ears holds the voices; stop it first."


def test_banner_says_how_many_voices_are_remembered():
    text = banner("wss://quiet-lamp.trycloudflare.com", "tok", voice_count=3)

    assert "Voice memory: 3 remembered (forget them all: nunchi-ears --forget-voices)." in text
    assert "Voice memory:" not in banner("wss://quiet-lamp.trycloudflare.com", "tok")


def test_memory_off_message_names_the_lock(monkeypatch, capsys):
    monkeypatch.setattr(cli.VoiceStore, "open", lambda: None)

    assert open_voices() is None
    assert capsys.readouterr().out.strip() == (
        "Voice memory off: another nunchi-ears holds ~/.config/nunchi-ears/voices.lock")


class RecordingStdout:
    """A stdout that records its text and every flush."""

    def __init__(self):
        self.text = ""
        self.flushes = 0

    def write(self, text):
        self.text += text

    def flush(self):
        self.flushes += 1


def test_banner_qr_is_inverted_with_a_quiet_zone():
    text = banner("wss://quiet-lamp.trycloudflare.com", "tok")

    art = [line for line in text.splitlines() if any(ch in line for ch in "█▀▄")]
    assert art and all(line.startswith("█") for line in art[:-1])


def test_open_voices_flushes_the_memory_off_message(monkeypatch):
    monkeypatch.setattr(cli.VoiceStore, "open", lambda: None)
    out = RecordingStdout()
    monkeypatch.setattr("sys.stdout", out)

    assert open_voices() is None

    assert "Voice memory off" in out.text
    assert out.flushes == 1


def test_build_engine_announces_and_flushes_the_model_load(monkeypatch):
    out = RecordingStdout()
    monkeypatch.setattr("sys.stdout", out)
    monkeypatch.setattr(cli, "open_voices", lambda: None)
    monkeypatch.setattr("nunchi_ears.models.ensure_model", lambda name: name)
    windows = []
    fake_asr = SimpleNamespace(encode=lambda audio, min_s: windows.append((len(audio), min_s)) or 0,
                               decode=lambda *args: None)
    monkeypatch.setattr("nunchi_ears.asr.WhisperASR", lambda: fake_asr)
    monkeypatch.setattr("nunchi_ears.diarize.Diarizer", lambda *args: None)
    monkeypatch.setattr("nunchi_ears.speakers.CamppEmbedder", lambda model: None)
    monkeypatch.setattr("nunchi_ears.vad.SileroGate", lambda model: None)
    monkeypatch.setattr("nunchi_ears.pipeline.Engine", lambda *args, **kwargs: "engine")

    assert cli.build_engine() == "engine"

    assert "Loading models" in out.text
    assert out.flushes == 1
    assert windows == [(16000, 8.0), (16000, 16.0)]


def test_serve_flushes_the_banner(monkeypatch):
    out = RecordingStdout()
    monkeypatch.setattr("sys.stdout", out)

    asyncio.run(_run(lambda port: None, "https://tablet.example"))

    assert "URL:    ws://127.0.0.1:" in out.text
    assert out.flushes == 1
