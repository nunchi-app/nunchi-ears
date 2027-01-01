"""Compare speech engines on one recording, and review a recorded dinner.

Recordings hold other people's voices. Everything runs on the Mac and stays there, except `run --engine soniox` or
`deepgram`, which send the audio to that service: ask everyone recorded first, then add --everyone-agreed.

    python scripts/bench.py review ~/nunchi-recordings/2026-12-24_*.jsonl
    python scripts/bench.py run dinner.wav --engine ears --from 600 --to 900 --out ears.json
    python scripts/bench.py labels ears.json --out labels.tsv
    SONIOX_API_KEY=… python scripts/bench.py run dinner.wav --engine soniox --from 600 --to 900 --out soniox.json --everyone-agreed
    python scripts/bench.py score labels.tsv dinner.jsonl ears.json soniox.json --show

`labels` writes the lines of a run as a table to correct by ear: fix `said` and `speaker`, add a row for speech the
engine missed, and delete rows with no speech. `[? maybe this]` marks words you are not sure of. `must_have` lists
the words that matter, separated by commas. Label a whole stretch of talk: scores compare stretches, not lines.
"""

import argparse
import asyncio
import csv
import hashlib
import io
import json
import os
import platform
import subprocess
from pathlib import Path

import bench_engines as engines
import bench_score as score

CLOUD = {"soniox": (engines.Soniox, "SONIOX_API_KEY"), "deepgram": (engines.Deepgram, "DEEPGRAM_API_KEY")}
TIME_KEYS = ("start", "end", "received", "first_partial")


def _split(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    review = commands.add_parser("review", help="flagged lines, dropped lines and delays of a live recording")
    review.add_argument("jsonl", nargs="+")

    run = commands.add_parser("run", help="run one engine on a recording")
    run.add_argument("wav")
    run.add_argument("--engine", required=True, choices=["ears", "tinyasr", *CLOUD])
    run.add_argument("--out", required=True)
    run.add_argument("--from", dest="start", type=score.seconds, default=0.0, metavar="TIME")
    run.add_argument("--to", dest="end", type=score.seconds, metavar="TIME")
    run.add_argument("--languages", type=_split, help="the family's first; default: from the recording's .jsonl")
    run.add_argument("--terms", type=_split, help="the word list; default: from the recording's .jsonl")
    run.add_argument("--max-speakers", type=int, help="default: from the recording's .jsonl")
    run.add_argument("--fast", action="store_true", help="ears only: do not feed in real time (no delays measured)")
    run.add_argument("--everyone-agreed", action="store_true",
                     help="everyone recorded agreed that their voice goes to this cloud service")

    labels = commands.add_parser("labels", help="write a run's lines as a table to correct by ear")
    labels.add_argument("run")
    labels.add_argument("--out", required=True)

    scores = commands.add_parser("score", help="compare runs against the labels")
    scores.add_argument("labels")
    scores.add_argument("runs", nargs="+", help="files from `run`, or the .jsonl of the live recording")
    scores.add_argument("--review", help="private TSV of reviewed line ownership and meaning verdicts")
    scores.add_argument("--show", action="store_true", help="also print what was said and what each run heard")

    args = parser.parse_args(argv)
    if args.command == "run" and args.fast and args.engine != "ears":
        parser.error("--fast is for ears only: streaming engines run in real time")
    return args


def write_new(path, text: str):
    """Transcripts are as private as the recording (0600), and hand-corrected labels are never overwritten."""
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
        file.write(text)


def _must_be_new(path):
    """Checked before a run: an hour of paid streaming must not end in a file error."""
    if Path(path).exists():
        raise SystemExit(f"{path} exists; choose another name or delete it")
    if not Path(path).absolute().parent.is_dir():
        raise SystemExit(f"no directory for {path}")


def recorded_settings(wav) -> dict:
    """The phone's settings: the first line of the recording's .jsonl."""
    path = Path(wav).with_suffix(".jsonl")
    records = score.read_records(path) if path.exists() else []
    return records[0] if records and records[0].get("type") == "hello" else {}


def clip_for(args) -> engines.Clip:
    recorded = recorded_settings(args.wav)
    languages = args.languages or tuple(recorded.get("languages", ()))
    if not languages:
        raise SystemExit(f"no .jsonl with settings next to {args.wav}: add --languages (the family's first)")
    terms = tuple(recorded.get("terms", ())) if args.terms is None else args.terms
    pcm, rate = engines.read_pcm(args.wav, args.start, args.end)
    if not pcm:
        raise SystemExit(f"{args.wav}: no audio between --from and --to")
    return engines.Clip(pcm, rate, languages, terms, args.max_speakers or recorded.get("max_speakers", 5))


def cloud_service(args, clip):
    make, variable = CLOUD[args.engine]
    if not args.everyone_agreed:
        raise SystemExit(f"This sends the voices in {args.wav} to {args.engine}. Ask everyone recorded first, "
                         "then add --everyone-agreed.")
    key = os.environ.get(variable)
    if not key:
        raise SystemExit(f"set {variable}")
    return make(clip, key)


def _hardware_info() -> dict:
    cpu = platform.processor() or platform.machine()
    try:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, check=True, timeout=2)
        brand = out.stdout.decode("utf-8", "replace").strip()
        if brand:
            cpu = brand
    except (OSError, subprocess.SubprocessError):
        pass
    return {"os": platform.system(), "arch": platform.machine(), "cpu": cpu}


def run(args):
    _must_be_new(args.out)
    clip = clip_for(args)
    info: dict = {}
    if args.engine == "ears":
        work = engines.run_ears(clip, paced=not args.fast)
    elif args.engine == "tinyasr":
        work = engines.run_tinyasr(clip, paced=True, info=info)
    else:
        work = engines.run_cloud(cloud_service(args, clip), clip)
    pace = "" if args.fast else ", in real time"
    print(f"{args.engine}: {clip.duration / 60:.1f} min of audio{pace} ...", flush=True)
    lines, problem = asyncio.run(work)
    result = {"engine": args.engine, "wav": Path(args.wav).name,
              "clip_sha256": hashlib.sha256(clip.pcm).hexdigest(),
              "from": args.start, "to": args.start + clip.duration, "sample_rate": clip.rate,
              "languages": list(clip.languages), "terms": list(clip.terms),
              "max_speakers": clip.max_speakers, "paced": not args.fast, "mode": "streaming",
              "hardware": _hardware_info(), **info, "problem": problem,
              "lines": [_in_the_wav(line, args.start) for line in lines]}
    write_new(args.out, json.dumps(result, ensure_ascii=False, indent=1))
    print(f"wrote {len(lines)} lines to {args.out}")
    if problem:
        raise SystemExit(f"{args.engine} stopped early: {problem}")


def _in_the_wav(line: dict, offset: float) -> dict:
    """Times counted from the start of the WAV instead of the start of the clip."""
    return {**line, **{key: round(line[key] + offset, 3) for key in TIME_KEYS if line.get(key) is not None}}


def labels(args):
    _must_be_new(args.out)
    out = io.StringIO()
    table = csv.writer(out, delimiter="\t", lineterminator="\n")
    table.writerow(score.LABEL_COLUMNS)
    lines = sorted(score.read_run(args.run)["lines"], key=lambda line: line["start"])
    table.writerows((round(line["start"], 1), round(line["end"], 1), line["speaker"] or "", line["text"].strip(),
                     "", (line.get("language") or "").strip()) for line in lines)
    write_new(args.out, out.getvalue())
    print(f"wrote {len(lines)} rows to {args.out}; correct them by ear before scoring")


def score_paths(paths) -> dict:
    found = {}
    for path in paths:
        name = Path(path).stem if Path(path).suffix != ".jsonl" else "live"
        if name in found:
            raise SystemExit("two runs have the same name; rename one file")
        found[name] = path
    return found


def scores(args):
    said = score.read_labels(args.labels)
    if not said:
        raise SystemExit(f"{args.labels}: no labelled rows")
    paths = score_paths(args.runs)
    runs = {name: score.read_run(path) for name, path in paths.items()}
    entries = score.read_review(args.review) if args.review else None
    report = score.score_report(said, runs, entries, label_digest=score.file_sha256(args.labels),
                                run_digests={name: score.file_sha256(path) for name, path in paths.items()},
                                review_given=args.review is not None)
    print(score.render_report(report))
    if args.show:
        print("\n" + score.side_by_side(said, runs))


def review(args):
    print(score.review({Path(path).name: score.traced(path) for path in args.jsonl}))


def main(argv=None):
    args = parse_args(argv)
    {"review": review, "run": run, "labels": labels, "score": scores}[args.command](args)


if __name__ == "__main__":
    main()
