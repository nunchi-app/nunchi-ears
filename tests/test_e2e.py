"""End to end with the real models: a synthesized dinner streamed in real time.

Run with: uv run pytest -m slow -s tests/test_e2e.py
"""

import asyncio
import json
import resource
import shutil
import subprocess
import time

import numpy as np
import pytest
from websockets.asyncio.client import connect

pytestmark = pytest.mark.slow

RATE = 48000
FRAME = RATE * 40 // 1000  # 40 ms frames, like the PWA's AudioWorklet
ORIGIN = "http://localhost:5173"
TOKEN = "e2e-token"
KO_EDDY = "Eddy (Korece (Güney Kore))"

# (voice, text, language, silence after in seconds); 0.15 s after line 5 is the quick back-to-back turn.
# One sentence per line: TTS pauses of 0.6 s or more after a full stop end an utterance by design (§8.2),
# which would make the number of finals differ from the number of lines.
# Apple's other Korean voices (Grandpa, Reed, ...) share Eddy's base voice: CAM++ scores them 0.55-0.8
# against Eddy, i.e. the same person, so the clip uses three voices that really differ.
SCRIPT = [
    ("Yuna", "오늘 저녁 정말 맛있게 먹었는데 다들 배부르죠?", "ko", 1.2),
    (KO_EDDY, "그래, 이번 주말에는 할머니 댁에 다 같이 가자.", "ko", 1.0),
    ("Samantha", "That sounds great, I would love to visit grandma this weekend.", "en", 3.0),
    (KO_EDDY, "할아버지도 오실 거니까 아침 일찍 출발하자.", "ko", 1.0),
    ("Yuna", "과일 좀 더 먹을래? 사과도 있고 배도 있어.", "ko", 0.15),
    (KO_EDDY, "아니 괜찮아, 벌써 배불러.", "ko", 1.5),
    ("Samantha", "Thank you, everything was delicious.", "en", 2.0),
]


def synthesize(voice, text, workdir, index):
    aiff, raw = workdir / f"{index}.aiff", workdir / f"{index}.f32"
    subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(aiff), "-ar", str(RATE), "-ac", "1",
                    "-f", "f32le", str(raw)], check=True)
    audio = np.fromfile(raw, np.float32)
    loud = np.flatnonzero(np.abs(audio) > 0.01)
    return audio[loud[0]:loud[-1] + 1]


def build_clip(workdir):
    """Return the clip (48 kHz float) and each line's end time in seconds."""
    rng = np.random.default_rng(7)
    noise = lambda seconds: rng.standard_normal(int(seconds * RATE)).astype(np.float32) * 3e-4  # noqa: E731
    parts, ends, t = [noise(1.0)], [], 1.0
    for i, (voice, text, _, gap) in enumerate(SCRIPT):
        speech = synthesize(voice, text, workdir, i) * 0.5
        parts += [speech + noise(len(speech) / RATE), noise(gap)]
        t += len(speech) / RATE
        ends.append(t)
        t += gap
    return np.concatenate(parts), ends


async def stream_clip(url, clip):
    """Send the clip in real time; return (stream start, [(arrival, message)])."""
    received = []
    async with connect(url, origin=ORIGIN, max_size=None) as ws:
        await ws.send(json.dumps({"type": "hello", "token": TOKEN, "sampleRate": RATE,
                                  "languages": ["ko", "en"], "maxSpeakers": 5}))
        assert json.loads(await ws.recv())["type"] == "ready"
        loop = asyncio.get_running_loop()

        async def receive():
            async for raw in ws:
                received.append((loop.time(), json.loads(raw)))

        receiver = asyncio.create_task(receive())
        pcm = (np.clip(clip, -1, 1) * 32767).astype("<i2")
        start = loop.time()
        for k, i in enumerate(range(0, len(pcm), FRAME)):
            await asyncio.sleep(max(0.0, start + k * FRAME / RATE - loop.time()))
            await ws.send(pcm[i:i + FRAME].tobytes())
            if k % 375 == 0:  # every 15 s
                await ws.send(json.dumps({"type": "ping", "t": k}))
        await ws.send(json.dumps({"type": "bye"}))
        await asyncio.wait_for(receiver, 60)
    return start, received


def resolve(label, merges):
    while label in merges:
        label = merges[label]
    return label


@pytest.mark.skipif(not (shutil.which("say") and shutil.which("ffmpeg")), reason="needs macOS say and ffmpeg")
def test_dinner_clip_end_to_end(tmp_path):
    import mlx.core as mx

    from nunchi_ears.cli import build_engine
    from nunchi_ears.server import EarsServer

    clip, ends = build_clip(tmp_path)
    engine = build_engine()

    async def main():
        server = EarsServer(engine, TOKEN, origins=[ORIGIN])
        async with server.serve(port=0) as ws_server:
            port = ws_server.sockets[0].getsockname()[1]
            return await stream_clip(f"ws://127.0.0.1:{port}", clip)

    wall = time.monotonic()
    start, received = asyncio.run(main())
    wall = time.monotonic() - wall

    finals = [(t, m) for t, m in received if m["type"] == "segment" and m["final"]]
    partials = [m for _, m in received if m["type"] == "segment" and not m["final"]]
    merges = {k: v for _, m in received if m["type"] == "speakers" for k, v in m["merge"].items()}
    latencies = [t - (start + end) for (t, _), end in zip(finals, ends)]

    print(f"\nclip {len(clip) / RATE:.1f} s streamed in {wall:.1f} s; {len(partials)} partials, merges {merges}")
    for (t, m), (voice, _, _, _), lat in zip(finals, SCRIPT, latencies):
        print(f"  [{m['id']:>2}] {voice[:8]:8} speaker={m['speaker']} role={m['role']} {m['language']} "
              f"latency={lat:.2f}s  {m['text']}")
    for _, m in finals[len(SCRIPT):]:
        print("  EXTRA", m)
    for _, m in received:
        if m["type"] == "drop":
            print("  drop", m)
    first_partial = {}
    for t, m in received:
        if m["type"] == "segment" and not m["final"]:
            first_partial.setdefault(m["id"], t)
    leads = [start + end - first_partial[m["id"]] for (_, m), end in zip(finals, ends) if m["id"] in first_partial]
    print(f"live captions: {len(leads)} of {len(finals)} lines had a partial, shown "
          + ", ".join(f"{lead:.1f}" for lead in leads) + " s before the line ended")
    print(f"latency p50={np.percentile(latencies, 50):.2f}s p95={np.percentile(latencies, 95):.2f}s "
          f"max={max(latencies):.2f}s")
    print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.2f} GiB, "
          f"peak MLX (Metal) memory {mx.get_peak_memory() / 2**30:.2f} GiB")

    # nothing hallucinated in the silences: exactly one final per spoken line
    assert len(finals) == len(SCRIPT), [m["text"] for _, m in finals]
    assert [m["language"] for _, m in finals] == [lang for _, _, lang, _ in SCRIPT]
    labels = {}
    for (_, m), (voice, _, _, _) in zip(finals, SCRIPT):
        if m["speaker"] is not None:
            labels.setdefault(voice, set()).add(resolve(m["speaker"], merges))
    assert all(len(found) == 1 for found in labels.values()), labels
    assert len({next(iter(found)) for found in labels.values()}) == len(labels) == 3, labels
    assert [m["role"] for (_, m), line in zip(finals, SCRIPT) if line[2] == "en"] == ["owner", "owner"]
