import asyncio
import json
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.client import connect

from nunchi_ears.cli import banner, pairing_link, parse_args, serve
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


class FakeStream:
    def feed(self, pcm): ...
    async def finish(self): ...
    def close(self): ...


class FakeEngine:
    def open(self, hello, emit):
        return FakeStream()


class FakeProc:
    terminated = False

    def terminate(self):
        self.terminated = True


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
