"""`nunchi-ears`: start the server and the optional tunnel, print the pairing details."""

import argparse
import asyncio
import io
import logging
import os
import signal
import subprocess
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import qrcode

from .auth import load_or_create_token
from .server import DEFAULT_ORIGINS, PORT, EarsServer
from .tunnel import start_tunnel
from .voices import VoiceStore, forget_all

PWA_URL = "https://nunchi-app.github.io/nunchi/"
VOICES_LOCK = "~/.config/nunchi-ears/voices.lock"
MEMORY_OFF = f"Voice memory off: another nunchi-ears holds {VOICES_LOCK}"
TUNNEL_STOP_S = 2


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="nunchi-ears", description="Live speech recognition for Nunchi.")
    parser.add_argument("--port", type=int, default=PORT, help=f"local port (default {PORT})")
    parser.add_argument("--allow-origin", action="append", default=[], metavar="ORIGIN",
                        help="also accept WebSocket connections from this Origin (repeatable)")
    parser.add_argument("--rotate-token", action="store_true", help="replace the pairing token")
    parser.add_argument("--record", nargs="?", const=os.path.expanduser("~/nunchi-recordings"),
                        default=None, metavar="DIR",
                        help="record audio and events to DIR (default ~/nunchi-recordings)")
    parser.add_argument("--forget-voices", action="store_true",
                        help="delete every remembered voice and exit")
    return parser.parse_args(argv)


def pairing_link(url: str, token: str) -> str:
    return f"{PWA_URL}#{urlencode({'ears': url, 'token': token})}"


def banner(url: str, token: str, record_dir: Path | None = None,
           voice_count: int | None = None) -> str:
    link = pairing_link(url, token)
    qr = qrcode.QRCode(border=1)
    qr.add_data(link)
    out = io.StringIO()
    qr.print_ascii(out=out, invert=True)
    note = "" if url.startswith("wss://") else (
        "Note: no tunnel, so the phone cannot connect (the PWA only accepts wss:// URLs).\n"
        "      Install cloudflared, or see the tunnel warnings above.\n")
    recording = (f"Recording to {record_dir} (audio stays on this Mac; delete the files to remove it).\n"
                 if record_dir is not None else "")
    memory = (f"Voice memory: {voice_count} remembered (forget them all: nunchi-ears --forget-voices).\n"
              if voice_count is not None else "")
    return (f"\nURL:    {url}\nToken:  {token}\n{recording}{memory}Pairing link:\n  {link}\n"
            f"{note}\n{out.getvalue()}")


def open_voices() -> VoiceStore | None:
    """Open the voice store; say why memory is off when another process holds it."""
    voices = VoiceStore.open()
    if voices is None:
        print(MEMORY_OFF, flush=True)
    return voices


def build_engine(memory: bool = True):
    """Load (and on first run download) every model, and warm up Whisper; `memory` opens the remembered voices."""
    from .asr import MIN_CTX_S, SHORT_MIN_CTX_S, WhisperASR
    from .diarize import Diarizer
    from .models import ensure_model
    from .pipeline import Engine
    from .speakers import CamppEmbedder
    from .vad import SR, SileroGate

    voices = open_voices() if memory else None
    print("Loading models (the first run downloads about 1.7 GB) ...", flush=True)
    vad, speaker, segmentation = (ensure_model(name) for name in ("vad", "speaker", "segmentation"))
    asr = WhisperASR()
    # Short lines are encoded on the 16 s window: compile its Metal kernels now, not on the first short line.
    for min_s in (MIN_CTX_S, SHORT_MIN_CTX_S):
        asr.decode(asr.encode(np.zeros(SR, np.float32), min_s=min_s), "en", 0.0)
    return Engine(asr, lambda: SileroGate(vad), CamppEmbedder(speaker), Diarizer(segmentation, speaker),
                  voices=voices)


def _voice_count(engine) -> int | None:
    voices = getattr(engine, "voices", None)
    return voices.count if voices is not None else None


def stop_tunnel(proc, timeout: float = TUNNEL_STOP_S):
    """Stop cloudflared, kill it if it is still draining connections after timeout seconds."""
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _interrupt_once(signum, frame):
    """The first SIGTERM stops the server like Ctrl+C, later ones are ignored so they cannot cut the cleanup short."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


async def serve(args, engine, token: str, tunnel=start_tunnel, stop=None):
    """Run until `stop` (an awaitable) completes; forever by default."""
    record_dir = Path(args.record) if args.record else None
    server = EarsServer(engine, token, origins=[*DEFAULT_ORIGINS, *args.allow_origin], record_dir=record_dir)
    async with server.serve(port=args.port) as ws_server:
        port = ws_server.sockets[0].getsockname()[1]
        proc, url = await asyncio.to_thread(tunnel, port) or (None, None)
        try:
            ws_url = "wss://" + url.removeprefix("https://") if url else f"ws://127.0.0.1:{port}"
            print(banner(ws_url, token, record_dir, _voice_count(engine)), flush=True)
            await (stop or asyncio.get_running_loop().create_future())
        finally:
            if proc:
                stop_tunnel(proc)


def _forget_voices():
    if forget_all():
        print("Forgot all remembered voices.")
    else:
        print("A running nunchi-ears holds the voices; stop it first.")


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.forget_voices:
        _forget_voices()
        return
    token = load_or_create_token(rotate=args.rotate_token)
    engine = build_engine()
    signal.signal(signal.SIGTERM, _interrupt_once)  # stop the tunnel on kill, as on Ctrl+C; pkill and uv may each send one
    try:
        asyncio.run(serve(args, engine, token))
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        voices = getattr(engine, "voices", None)
        if voices is not None:
            voices.close()
