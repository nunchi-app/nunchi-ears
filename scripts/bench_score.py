"""Labels and scores for scripts/bench.py. No models and no network, so it runs anywhere.

A run is `{"engine": …, "lines": […]}`; a line is `{start, end, speaker, language, text, received}`, in seconds of
the WAV. `received` is when the finished line arrived, or None when the audio was not fed in real time.
"""

import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LABEL_COLUMNS = ("start", "end", "speaker", "said", "must_have")
STRETCH_GAP_S = 2.0  # labelled rows closer than this are scored as one stretch, so line cuts do not matter
STRETCH_MARGIN_S = 0.5
LONG_S = 2.0  # asr.FLAG_MIN_S: shorter lines are never flagged
FLAG_LIMIT = 0.05  # the held-out check: at most 5 % of the lines of 2 s or more (mixed_language_design_draft.md §8)
UNSURE = "[?"  # `[? maybe this]` in a label matches any words, or none

_TOKEN = re.compile(r"\[\?[^\]]*\]|[가-힣]|\d+|[^\W\d_가-힣]+")


@dataclass(frozen=True)
class Label:
    start: float
    end: float
    speaker: str
    said: str
    must_have: tuple[str, ...] = ()


# --- reading ---------------------------------------------------------------

def seconds(value: str) -> float:
    """`754.5`, `12:34.5` or `1:02:03`."""
    return sum(float(part) * 60 ** i for i, part in enumerate(reversed(value.strip().split(":"))))


def read_labels(path) -> list[Label]:
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    missing = {"start", "end", "said"} - set(rows[0] if rows else ())
    if missing:
        raise SystemExit(f"{path}: no {', '.join(sorted(missing))} column (tab-separated, with a header line)")
    labels = [_label(path, number, row) for number, row in enumerate(rows, 2) if (row["said"] or "").strip()]
    return sorted(labels, key=lambda label: label.start)


def _label(path, number: int, row: dict) -> Label:
    try:
        start, end = seconds(row["start"]), seconds(row["end"])
    except ValueError:
        raise SystemExit(f"{path} line {number}: start and end must be seconds or m:ss, "
                         f"not {row['start']!r} and {row['end']!r}") from None
    return Label(start, end, (row.get("speaker") or "").strip(), row["said"],
                 tuple(word.strip() for word in (row.get("must_have") or "").split(",") if word.strip()))


def read_records(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def lines_from_trace(records) -> list[dict]:
    """The lines nunchi-ears showed, from the `line` entries of a recording (`t` is when the line was sent)."""
    lines: list[dict] = []
    for r in records:
        if r.get("type") == "line":
            lines += [{"start": r["start"], "end": r["end"], "speaker": r["speaker"], "language": piece["language"],
                       "text": piece["text"], "received": r.get("t")} for piece in r["pieces"] if piece["dropped"] is None]
        elif r.get("type") == "speakers":  # a voice was remembered or forgotten: its earlier lines get the new label too
            for line in lines:
                line["speaker"] = r["merge"].get(line["speaker"], line["speaker"])
    return lines


def read_run(path) -> dict:
    """A file from `bench.py run`, or the .jsonl of a live recording."""
    if Path(path).suffix == ".jsonl":
        return {"engine": "live", "lines": lines_from_trace(traced(path))}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def traced(path) -> list[dict]:
    records = read_records(path)
    if not any(r.get("type") == "line" for r in records) and any(r.get("type") == "segment" for r in records):
        raise SystemExit(f"{path}: recorded before nunchi-ears wrote `line` entries; use `bench.py run` on its WAV")
    return records


# --- text ------------------------------------------------------------------

def mixed_tokens(text: str) -> list[str]:
    """Hangul by syllable, other scripts by word (as HiKE scores Korean-English), without case or punctuation."""
    flat = unicodedata.normalize("NFC", text).casefold().replace("\u0307", "").replace("ı", "i")
    return [UNSURE if token.startswith(UNSURE) else token for token in _TOKEN.findall(re.sub("['’]", "", flat))]


def edit_errors(said: list[str], heard: list[str]) -> int:
    """Insertions, deletions and substitutions; an unsure span in `said` takes any number of words for free."""
    ids: dict[str, int] = {}
    words = np.array([ids.setdefault(token, len(ids)) for token in heard], dtype=int)
    steps = np.arange(len(words) + 1)
    row = steps
    for token in said:
        if token == UNSURE:
            row = np.minimum.accumulate(row)
            continue
        matched = row[:-1] + (words != ids.get(token, -1))
        best = np.minimum(row + 1, np.concatenate([[row[0] + 1], matched]))
        row = np.minimum.accumulate(best - steps) + steps
    return int(row[-1])


def contains(heard: list[str], word: str) -> bool:
    """`word` appears as whole Latin words or as Hangul syllables in a row, spaces aside."""
    wanted = mixed_tokens(word)
    return any(heard[i:i + len(wanted)] == wanted for i in range(len(heard) - len(wanted) + 1))


# --- scores ----------------------------------------------------------------

def stretches(labels: list[Label]) -> list[list[Label]]:
    """Labels grouped into stretches of labelled talk; `labels` are in start order."""
    groups: list[list[Label]] = []
    end = float("-inf")
    for label in labels:
        if label.start - end > STRETCH_GAP_S:
            groups.append([])
        groups[-1].append(label)
        end = max(end, label.end)
    return groups


def lines_in(stretch: list[Label], lines: list[dict]) -> list[dict]:
    """The lines whose middle lies in the stretch, in start order."""
    start = min(label.start for label in stretch) - STRETCH_MARGIN_S
    end = max(label.end for label in stretch) + STRETCH_MARGIN_S
    return sorted((line for line in lines if start <= (line["start"] + line["end"]) / 2 <= end),
                  key=lambda line: line["start"])


def text_score(labels: list[Label], lines: list[dict]) -> dict:
    errors = length = found = wanted = 0
    for stretch in stretches(labels):
        said = [token for label in stretch for token in mixed_tokens(label.said)]
        heard = [token for line in lines_in(stretch, lines) for token in mixed_tokens(line["text"])]
        errors += edit_errors(said, heard)
        length += sum(token != UNSURE for token in said)
        must = [word for label in stretch for word in label.must_have]
        wanted += len(must)
        found += sum(contains(heard, word) for word in must)
    return {"mer": errors / length if length else None, "found": found, "wanted": wanted}


def _overlaps(labels: list[Label], lines: list[dict]):
    for label in labels:
        for line in lines:
            shared = min(label.end, line["end"]) - max(label.start, line["start"])
            if label.speaker and shared > 0:
                yield label.speaker, line["speaker"], shared


def speaker_score(labels: list[Label], lines: list[dict]) -> dict:
    """Shares of labelled speech under the right person, the wrong one, or no label.

    Each engine label counts as the person it covers most, as when the owner names it on the phone. So one person
    under two labels is right (see `labels`), and two people under one label are not.
    """
    shared: dict = defaultdict(Counter)
    for person, label, duration in _overlaps(labels, lines):
        shared[label][person] += duration
    total = sum(sum(people.values()) for people in shared.values())
    if not total:
        return {"right": None, "wrong": None, "none": None, "labels": {}}
    none = sum(shared.pop(None, Counter()).values())
    owners = {label: people.most_common(1)[0] for label, people in shared.items()}
    right = sum(duration for _, duration in owners.values())
    return {"right": right / total, "wrong": (total - none - right) / total, "none": none / total,
            "labels": dict(Counter(person for person, _ in owners.values()))}


def latency(lines: list[dict]) -> dict:
    """Seconds from the end of speech to the finished line."""
    waits = [line["received"] - line["end"] for line in lines if line.get("received") is not None]
    if not waits:
        return {"p50": None, "p95": None}
    return {"p50": float(np.percentile(waits, 50)), "p95": float(np.percentile(waits, 95))}


# --- reports ---------------------------------------------------------------

def _share(value) -> str:
    return "-" if value is None else f"{100 * value:.1f} %"


def _secs(value) -> str:
    return "-" if value is None else f"{value:.2f} s"


def score_table(labels: list[Label], runs: dict[str, dict]) -> str:
    rows = [("run", "error rate", "must have", "speaker right", "wrong", "none", "p50", "p95")]
    notes = []
    for name, run in runs.items():
        text, who, wait = text_score(labels, run["lines"]), speaker_score(labels, run["lines"]), latency(run["lines"])
        rows.append((name, _share(text["mer"]), f"{text['found']}/{text['wanted']}", _share(who["right"]),
                     _share(who["wrong"]), _share(who["none"]), _secs(wait["p50"]), _secs(wait["p95"])))
        notes += [f"{name}: {person} has {count} labels" for person, count in who["labels"].items() if count > 1]
        notes += [f"{name}: stopped early ({run['problem']})"] if run.get("problem") else []
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    table = ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows]
    return "\n".join(table + notes)


def side_by_side(labels: list[Label], runs: dict[str, dict]) -> str:
    out = []
    for stretch in stretches(labels):
        out.append(f"{clock(stretch[0].start)}  said: " + " / ".join(label.said.strip() for label in stretch))
        out += [f"    {name}: " + " / ".join(line["text"] for line in lines_in(stretch, run["lines"]))
                for name, run in runs.items()]
    return "\n".join(out)


def clock(value: float) -> str:
    minutes, rest = divmod(round(value, 1), 60)
    return f"{int(minutes)}:{rest:04.1f}"


def review(recordings: dict[str, list[dict]]) -> str:
    """The held-out check over the recordings of one dinner (each reconnect of the phone starts a new one)."""
    lines = [(name, r) for name, records in recordings.items() for r in records if r.get("type") == "line"]
    if not lines:
        return "no lines"
    dropped = [(name, r) for name, r in lines if all(piece["dropped"] for piece in r["pieces"])]
    long = [r for _, r in lines if r["speech_seconds"] >= LONG_S]
    flagged = [(name, r) for name, r in lines if r["flag"]]
    share = len(flagged) / len(long) if long else 0.0
    wait = latency([line for records in recordings.values() for line in lines_from_trace(records)])
    reasons = Counter(r["pieces"][0]["dropped"] for _, r in dropped)
    detail = f" ({', '.join(f'{reason} {count}' for reason, count in reasons.most_common())})" if reasons else ""
    out = [f"lines: {len(lines)}, dropped {len(dropped)}{detail}",
           f"lines of {LONG_S:g} s or more: {len(long)}, flagged {len(flagged)} = {_share(share)} "
           f"(limit {_share(FLAG_LIMIT)}): {'pass' if share <= FLAG_LIMIT else 'FAIL'}",
           f"end of speech to caption: p50 {_secs(wait['p50'])}, p95 {_secs(wait['p95'])}"]
    out += _section("flagged lines, to be read by the owner", flagged)
    out += _section("dropped lines", dropped)
    return "\n".join(out)


def _section(title: str, entries) -> list[str]:
    out, current = ([f"\n{title}:"] if entries else []), None
    for name, r in entries:
        if name != current:
            out.append(f"  {name}")
            current = name
        state = [r["flag"] and f"flagged {r['flag']}, {'split' if r['split'] else 'not split'}"]
        state += [piece["dropped"] and f"dropped {piece['dropped']}" for piece in r["pieces"][:1]]
        out.append(f"    {clock(r['start'])}  {r['speech_seconds']:.1f} s  speaker {r['speaker'] or '-'}  "
                   + ", ".join(filter(None, state)))
        out += [f"        [{piece['language']}] {piece['text']}" for piece in r["pieces"] if piece["text"]]
    return out
