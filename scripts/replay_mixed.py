"""Replay a recording through the shipped segmenter and final decode (phase 0 short-window gate).

Runs on the Mac; recordings stay there.

    python scripts/replay_mixed.py talk.wav --languages ko,en --out new.json
    python scripts/replay_mixed.py talk.wav --languages ko,en --out old.json --baseline
    python scripts/replay_mixed.py --compare old.json new.json
    python scripts/replay_mixed.py --time-encoder
"""

import argparse
import json
import statistics
import time
import wave
from pathlib import Path

import mlx.core as mx
import numpy as np

from nunchi_ears import asr
from nunchi_ears.asr import WhisperASR, transcribe
from nunchi_ears.models import ensure_model
from nunchi_ears.pipeline import peak_normalise
from nunchi_ears.vad import SR, WINDOW, Ended, Segmenter, SileroGate


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wav", nargs="?")
    parser.add_argument("--languages", type=lambda s: tuple(s.split(",")))
    parser.add_argument("--terms", type=lambda s: tuple(s.split(",")) if s else (), default=())
    parser.add_argument("--out")
    parser.add_argument("--baseline", action="store_true",
                        help="decode with the old 8 s window for short lines")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"))
    parser.add_argument("--time-encoder", action="store_true")
    args = parser.parse_args(argv)
    if not (args.compare or args.time_encoder) and not (args.wav and args.languages and args.out):
        parser.error("wav, --languages and --out are required")
    return args


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        if wav.getframerate() != SR or wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise SystemExit(f"{path}: need 16 kHz mono 16-bit PCM")
        data = wav.readframes(wav.getnframes())
    return np.frombuffer(data, "<i2").astype(np.float32) / 32768


def utterances(audio):
    gate = SileroGate(ensure_model("vad"))
    segmenter = Segmenter()
    events = []
    for i in range(len(audio) // WINDOW):
        window = audio[i * WINDOW:(i + 1) * WINDOW]
        events += segmenter.push(window, gate(window))
    events += segmenter.flush()
    return [e for e in events if isinstance(e, Ended)]


def replay(whisper, ended, languages, terms):
    records = []
    for n, event in enumerate(ended):
        u = event.utterance
        mx.random.seed(n)  # reproducible temperature 0.4 retries
        started = time.perf_counter()
        transcript = transcribe(whisper, peak_normalise(u.audio), u.speech_seconds, languages, terms=terms)
        decode_seconds = round(time.perf_counter() - started, 3)
        hyp = transcript.hypothesis
        records.append({
            "n": n, "start": round(u.start_time, 3), "end": round(u.end_time, 3),
            "speech_seconds": u.speech_seconds, "forced": event.forced,
            "language": hyp.language if hyp else None, "text": hyp.text if hyp else None,
            "avg_logprob": hyp.avg_logprob if hyp else None, "retried": transcript.retried,
            "decode_seconds": decode_seconds,
        })
    return records


def compare(path_a, path_b):
    a = json.loads(Path(path_a).read_text(encoding="utf-8"))
    b = json.loads(Path(path_b).read_text(encoding="utf-8"))
    for left, right in zip(a, b):
        if left["text"] != right["text"]:
            print(f"#{left['n']} ({left['speech_seconds']:.2f} s speech): "
                  f"{left['text']!r} != {right['text']!r}")
    for path, records in ((path_a, a), (path_b, b)):
        short = [r["decode_seconds"] for r in records if r["speech_seconds"] < asr.SHORT_WINDOW_S]
        if short:
            print(f"{path}: median decode {statistics.median(short):.3f} s over {len(short)} short finals")
        else:
            print(f"{path}: no finals shorter than {asr.SHORT_WINDOW_S} s")


def time_encoder(whisper):
    clip = np.zeros(SR, np.float32)
    for min_s in (asr.MIN_CTX_S, asr.SHORT_MIN_CTX_S):
        times = []
        for _ in range(10):
            started = time.perf_counter()
            whisper.encode(clip, min_s=min_s)
            times.append(time.perf_counter() - started)
        print(f"{min_s:g} s window: {statistics.median(times):.3f} s")


def main(argv=None):
    args = parse_args(argv)
    if args.compare:
        compare(*args.compare)
        return
    whisper = WhisperASR()
    if args.time_encoder:
        time_encoder(whisper)
        return
    if args.baseline:
        asr.SHORT_MIN_CTX_S = asr.MIN_CTX_S
    records = replay(whisper, utterances(read_wav(args.wav)), args.languages, args.terms)
    Path(args.out).write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(records)} utterances to {args.out}")


if __name__ == "__main__":
    main()
