"""Replay a recording through the shipped segmenter and final decode (phase 1: a broken line is split at
its pauses into language pieces).

Runs on the Mac; recordings stay there.

    python scripts/replay_mixed.py talk.wav --languages ko,en --out new.json
    python scripts/replay_mixed.py talk.wav --languages ko,en --out old.json --baseline
    python scripts/replay_mixed.py talk.wav --languages ko,en --out new.json --seed-offset 100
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
from nunchi_ears.asr import WhisperASR, transcribe_line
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
    parser.add_argument("--seed-offset", type=int, default=0,
                        help="seed of line n is n + K, to see what the temperature 0.4 retries change")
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


def replay(whisper, ended, languages, terms, seed_offset=0):
    records = []
    for n, event in enumerate(ended):
        u = event.utterance
        mx.random.seed(n + seed_offset)  # reproducible temperature 0.4 retries
        started = time.perf_counter()
        pieces = transcribe_line(whisper, peak_normalise(u.audio), u.speech_seconds, languages, terms=terms,
                                 speech_runs=u.speech_runs)
        decode_seconds = round(time.perf_counter() - started, 3)
        records.append(_record(n, event, pieces, decode_seconds))
    return records


def _record(n, event, pieces, decode_seconds):
    """One replay record; the line's fields come from its first piece, text from every piece with a hypothesis."""
    u = event.utterance
    first = pieces[0].transcript
    hyp = first.hypothesis
    texts = [p.transcript.hypothesis.text for p in pieces if p.transcript.hypothesis is not None]
    return {
        "n": n, "start": round(u.start_time, 3), "end": round(u.end_time, 3),
        "speech_seconds": u.speech_seconds, "forced": event.forced,
        "language": hyp.language if hyp else None,
        "text": " ".join(texts) if texts else None,
        "avg_logprob": hyp.avg_logprob if hyp else None, "retried": first.retried,
        "decode_seconds": decode_seconds,
        "flag": pieces[0].flag, "split": pieces[0].split,
        "pieces": [{"language": p.transcript.hypothesis.language if p.transcript.hypothesis else None,
                    "text": p.transcript.hypothesis.text if p.transcript.hypothesis else None,
                    "speech_seconds": round(p.speech_seconds, 3)} for p in pieces],
    }


def _print_file(path, records):
    for r in records:
        if r.get("flag"):
            split = "split" if r.get("split") else "not split"
            pieces = " | ".join(f"[{p['language']}] {p['text']}" for p in r.get("pieces") or [])
            print(f"{path}: #{r['n']} flagged {r['flag']}, {split}: {pieces}")
    dropped = sum(1 for r in records if r["text"] is None)
    print(f"{path}: {dropped} dropped lines")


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
        _print_file(path, records)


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
    records = replay(whisper, utterances(read_wav(args.wav)), args.languages, args.terms,
                     seed_offset=args.seed_offset)
    Path(args.out).write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(records)} utterances to {args.out}")


if __name__ == "__main__":
    main()
