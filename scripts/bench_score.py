"""Labels and scores for scripts/bench.py. No models and no network, so it runs anywhere.

A run is `{"engine": …, "lines": […]}`; a line is `{start, end, speaker, language, text, received}`, in seconds of
the WAV. `received` is when the finished line arrived, or None when the audio was not fed in real time.
"""

import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LABEL_COLUMNS = ("start", "end", "speaker", "said", "must_have", "language")
STRETCH_GAP_S = 2.0  # labelled rows closer than this are scored as one stretch, so line cuts do not matter
STRETCH_MARGIN_S = 0.5
LONG_S = 2.0  # asr.FLAG_MIN_S: shorter lines are never flagged
FLAG_LIMIT = 0.05  # the held-out check: at most 5 % of the lines of 2 s or more (mixed_language_design_draft.md §8)
UNSURE = "[?"  # `[? maybe this]` in a label matches any words, or none
SHORT_S = 1.0  # replies under one second need a listener's meaning verdict
MIN_TURNS = 100
MIN_SHORT = 30
LANG_ACCURACY = 0.97
SHORT_SUCCESS = 0.95
MANUAL_KEYS = ("manual", "rescued", "manual_rescue", "rescue")
NEW_KEYS = ("clip_sha256", "paced", "mode")
REVIEW_COLUMNS = ("labels_sha256", "run_sha256", "row", "lines", "meaning")
REVIEW_ALIASES = {
    "labels_sha256": ("labels_sha256", "label_sha256", "labels_digest", "label_digest", "labels_sha", "label_sha"),
    "run_sha256": ("run_sha256", "run_digest", "run_sha"),
    "row": ("row", "reference_row", "ref_row", "label_row"),
    "lines": ("lines", "assigned", "assigned_lines", "line_numbers", "output_lines"),
    "meaning": ("meaning", "verdict", "meaning_verdict"),
}

_TOKEN = re.compile(r"\[\?[^\]]*\]|[가-힣]|\d+|[^\W\d_가-힣]+")


@dataclass(frozen=True)
class Label:
    start: float
    end: float
    speaker: str
    said: str
    must_have: tuple[str, ...] = ()
    language: str | None = None
    row: int = 0


@dataclass(frozen=True)
class ReviewEntry:
    labels_sha256: str
    run_sha256: str
    row: int
    lines: tuple[int, ...]
    meaning: bool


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
    labels = [_label(path, number, number - 1, row)
              for number, row in enumerate(rows, 2) if (row["said"] or "").strip()]
    return sorted(labels, key=lambda label: label.start)


def _label(path, number: int, row_number: int, row: dict) -> Label:
    try:
        start, end = seconds(row["start"]), seconds(row["end"])
    except ValueError:
        raise SystemExit(f"{path} line {number}: start and end must be seconds or m:ss, "
                         f"not {row['start']!r} and {row['end']!r}") from None
    language = (row.get("language") or "").strip() or None
    return Label(start, end, (row.get("speaker") or "").strip(), row["said"],
                 tuple(word.strip() for word in (row.get("must_have") or "").split(",") if word.strip()),
                 language, row_number)


def read_records(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _first_partials(records) -> dict[str, float]:
    """First nonempty partial arrival time per segment id."""
    found: dict[str, float] = {}
    for r in records:
        if (r.get("type") == "segment" and r.get("final") is False
                and r.get("id") is not None and r.get("t") is not None
                and (r.get("text") or "").strip()):
            found.setdefault(str(r["id"]), r["t"])
    return found


def lines_from_trace(records) -> list[dict]:
    """The lines nunchi-ears showed, from the `line` entries of a recording (`t` is when the line was sent)."""
    partials = _first_partials(records)
    lines: list[dict] = []
    for r in records:
        if r.get("type") == "line":
            first = partials.get(str(r["id"])) if r.get("id") is not None else None
            extra = {"first_partial": first} if first is not None else {}
            lines += [{"start": r["start"], "end": r["end"], "speaker": r["speaker"], "language": piece["language"],
                       "text": piece["text"], "received": r.get("t"), **extra}
                      for piece in r["pieces"] if piece["dropped"] is None]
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


# --- A1: language, metadata, review and per-turn scoring -------------------

def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_language(value) -> tuple[str, ...] | None:
    if not value or not str(value).strip():
        return None
    parts = [part.strip().lower() for part in re.split(r"[,+/ ]+", str(value).strip()) if part.strip()]
    return tuple(dict.fromkeys(parts)) or None


def mixed_label(label: Label) -> bool:
    codes = parse_language(label.language)
    return bool(codes) and ("mixed" in codes or "multi" in codes or len(codes) > 1)


def single_language(label: Label) -> str | None:
    codes = parse_language(label.language)
    if not codes or mixed_label(label):
        return None
    return codes[0]


def _add_count(entry, cost=0, deletion=0, insertion=0, substitution=0):
    return (entry[0] + cost, entry[1] + deletion, entry[2] + insertion, entry[3] + substitution)


def _next_edit_row(token, words, row):
    if token == UNSURE:
        out, best = [], row[0]
        for entry in row:
            best = min(best, entry)
            out.append(best)
        return out
    out = [_add_count(row[0], 1, 1)]
    for index, word in enumerate(words, 1):
        cost = 0 if word == token else 1
        out.append(min(_add_count(row[index], 1, 1),
                       _add_count(out[index - 1], 1, 0, 1),
                       _add_count(row[index - 1], cost, 0, 0, cost)))
    return out


def edit_counts(said, heard) -> dict:
    """Edit errors split into deletions, insertions and substitutions (an UNSURE span is free)."""
    words = list(heard)
    row = [(index, 0, index, 0) for index in range(len(words) + 1)]
    for token in said:
        row = _next_edit_row(token, words, row)
    errors, deletions, insertions, substitutions = row[-1]
    return {"errors": errors, "deletions": deletions, "insertions": insertions, "substitutions": substitutions}


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _language_tuple(value, name):
    if not isinstance(value, (list, tuple)) or isinstance(value, str) or not value:
        raise SystemExit(f"{name}: incomplete run metadata: languages must be a nonempty list")
    if not all(isinstance(item, str) and item.strip() for item in value):
        raise SystemExit(f"{name}: incomplete run metadata: languages must be strings")
    languages = tuple(item.strip().lower() for item in value)
    if len(set(languages)) != len(languages):
        raise SystemExit(f"{name}: incomplete run metadata: duplicate language")
    return languages


def _terms_tuple(value, name):
    if not isinstance(value, (list, tuple)) or isinstance(value, str) or not all(isinstance(x, str) for x in value):
        raise SystemExit(f"{name}: incomplete run metadata: terms must be a list of strings")
    return tuple(value)


def _check_line(name, line):
    if not isinstance(line, dict) or not (is_number(line.get("start")) and is_number(line.get("end"))):
        raise SystemExit(f"{name}: incomplete run: line without start and end")


def _new_metadata(name, run):
    clip = run.get("clip_sha256")
    if not isinstance(clip, str) or not clip.strip():
        raise SystemExit(f"{name}: incomplete run metadata: clip_sha256 missing")
    start, end = run.get("from"), run.get("to")
    if not (is_number(start) and is_number(end)) or end <= start:
        raise SystemExit(f"{name}: incomplete run metadata: from and to must be numbers with to > from")
    paced = run.get("paced")
    if not isinstance(paced, bool):
        raise SystemExit(f"{name}: incomplete run metadata: paced must be a bool")
    mode = run.get("mode")
    if mode != "streaming":
        raise SystemExit(f"{name}: incomplete run metadata: mode mismatch (must be streaming, not {mode!r})")
    return {"legacy": False, "clip_sha256": clip.strip(), "from": float(start), "to": float(end),
            "languages": _language_tuple(run.get("languages"), name),
            "terms": _terms_tuple(run.get("terms"), name), "paced": paced, "mode": mode}


def _legacy_metadata(run):
    languages = run.get("languages")
    langs = None
    if isinstance(languages, (list, tuple)) and not isinstance(languages, str) and languages:
        langs = tuple(str(item).strip().lower() for item in languages)
    terms = run.get("terms")
    return {"legacy": True, "clip_sha256": None, "from": run.get("from"), "to": run.get("to"),
            "languages": langs, "terms": tuple(terms) if isinstance(terms, (list, tuple)) else None,
            "paced": None, "mode": None}


def validate_run(name, run) -> dict:
    if not isinstance(run, dict) or not isinstance(run.get("lines"), list):
        raise SystemExit(f"{name}: incomplete run: lines must be a list")
    if run.get("problem"):
        raise SystemExit(f"{name}: incomplete run: stopped early ({run['problem']})")
    for line in run["lines"]:
        _check_line(name, line)
    if any(key in run for key in NEW_KEYS):
        return _new_metadata(name, run)
    return _legacy_metadata(run)


def _compare_meta(ref_name, ref, name, meta):
    for field in ("clip_sha256", "from", "to", "languages", "terms", "paced", "mode"):
        if ref[field] != meta[field]:
            raise SystemExit(f"mismatched runs: {name} differs from {ref_name} on {field}")


def _validate_legacy_pair(runs_meta):
    for field in ("from", "to", "languages", "terms"):
        values = {meta[field] for meta in runs_meta.values() if meta[field] is not None}
        if len(values) > 1:
            raise SystemExit(f"mismatched runs: legacy runs differ on {field}")


def validate_runs(runs: dict) -> dict:
    metas = {name: validate_run(name, run) for name, run in runs.items()}
    legacy = [name for name, meta in metas.items() if meta["legacy"]]
    if legacy and len(legacy) != len(runs):
        raise SystemExit(f"mismatched runs: legacy and recorded runs cannot be paired ({', '.join(legacy)})")
    if legacy:
        _validate_legacy_pair(metas)
        return metas
    names = list(runs)
    if names:
        for name in names[1:]:
            _compare_meta(names[0], metas[names[0]], name, metas[name])
    return metas


def validate_label_languages(labels, languages):
    if not languages:
        return
    allowed = set(languages)
    for label in labels:
        for code in parse_language(label.language) or ():
            if code not in ("mixed", "multi") and code not in allowed:
                raise SystemExit(f"mismatched labels: language {code!r} is not in run languages {languages}")


def _review_columns(path, fieldnames):
    names = [name.strip() for name in (fieldnames or [])]
    mapped = {}
    for canonical, aliases in REVIEW_ALIASES.items():
        found = [name for name in names if name.lower() in aliases]
        if not found:
            raise SystemExit(f"{path}: review header missing {canonical}")
        mapped[canonical] = found[0]
    return mapped


def _review_int(path, number, text, what):
    value = (text or "").strip()
    if not value.isdigit() or int(value) < 1:
        raise SystemExit(f"{path} line {number}: invalid {what} {text!r}")
    return int(value)


def _review_lines(path, number, text):
    value = (text or "").strip()
    if not value:
        return ()
    numbers = tuple(_review_int(path, number, part, "assigned output line") for part in value.split(","))
    if len(set(numbers)) != len(numbers):
        raise SystemExit(f"{path} line {number}: duplicate assigned output line")
    return numbers


def _review_meaning(path, number, text):
    value = (text or "").strip().lower()
    if value in ("yes", "y", "true"):
        return True
    if value in ("no", "n", "false"):
        return False
    raise SystemExit(f"{path} line {number}: invalid meaning verdict {text!r} (use yes or no)")


def _review_entry(path, number, columns, row):
    labels_sha = (row.get(columns["labels_sha256"]) or "").strip().lower()
    run_sha = (row.get(columns["run_sha256"]) or "").strip().lower()
    if not labels_sha or not run_sha:
        raise SystemExit(f"{path} line {number}: missing digest")
    return ReviewEntry(labels_sha, run_sha,
                       _review_int(path, number, row.get(columns["row"]), "row"),
                       _review_lines(path, number, row.get(columns["lines"])),
                       _review_meaning(path, number, row.get(columns["meaning"])))


def read_review(path) -> list[ReviewEntry]:
    with open(path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        columns = _review_columns(path, reader.fieldnames)
        entries = []
        for number, row in enumerate(reader, 2):
            if not any((value or "").strip() for value in row.values() if isinstance(value, str)):
                continue
            entries.append(_review_entry(path, number, columns, row))
    return entries


def _label_rows(labels) -> dict:
    rows = {}
    for index, label in enumerate(labels):
        row = label.row if label.row > 0 else index + 1
        if row in rows:
            raise SystemExit(f"duplicate label row {row}")
        rows[row] = label
    return rows


def _overlap(label, line) -> float:
    return min(label.end, float(line["end"])) - max(label.start, float(line["start"]))


def _check_digests(entry, label_digest, by_digest):
    if entry.labels_sha256 != (label_digest or "").lower():
        raise SystemExit(f"stale review: labels digest {entry.labels_sha256} does not match the labels file")
    if entry.run_sha256 not in by_digest:
        raise SystemExit(f"stale review: run digest {entry.run_sha256} does not match a scored run")


def _apply_review_entry(entry, label, name, run, out, owners, seen):
    if (name, entry.row) in seen:
        raise SystemExit(f"duplicate review row {entry.row} for {name}")
    seen.add((name, entry.row))
    lines = {index: line for index, line in enumerate(run["lines"], 1)}
    for number in entry.lines:
        if number not in lines:
            raise SystemExit(f"review line {number} out of range for {name}")
        if _overlap(label, lines[number]) <= 0:
            raise SystemExit(f"review line {number} does not overlap row {entry.row}")
        if number in owners:
            raise SystemExit(f"duplicate line ownership: line {number} assigned to rows {owners[number]} and {entry.row}")
        owners[number] = entry.row
    out[entry.row] = (entry.lines, entry.meaning)


def validate_review(entries, label_digest, run_digests, labels, runs) -> dict:
    if entries is None:
        return {}
    by_digest = defaultdict(list)
    for name, digest in (run_digests or {}).items():
        by_digest[(digest or "").lower()].append(name)
    label_rows = _label_rows(labels)
    result = {name: {} for name in runs}
    owners = {name: {} for name in runs}
    seen = set()
    for entry in entries:
        _check_digests(entry, label_digest, by_digest)
        if entry.row not in label_rows:
            raise SystemExit(f"review row {entry.row} out of range or not a labelled row")
        for name in by_digest[entry.run_sha256]:
            _apply_review_entry(entry, label_rows[entry.row], name, runs[name],
                                result[name], owners[name], seen)
    return result


def _line_language(line) -> str | None:
    value = line.get("language")
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    if not text or text in ("unresolved", "unknown", "none"):
        return None
    return text


def _line_record(index, line) -> dict:
    return {"number": index, "start": float(line["start"]), "end": float(line["end"]),
            "text": line.get("text") or "", "language": _line_language(line),
            "received": line.get("received") if is_number(line.get("received")) else None,
            "first_partial": line.get("first_partial") if is_number(line.get("first_partial")) else None,
            "manual": any(bool(line.get(key)) for key in MANUAL_KEYS)}


def _reference_overlaps(labels):
    marked, pairs = set(), 0
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if min(labels[i].end, labels[j].end) - max(labels[i].start, labels[j].start) > 0:
                pairs += 1
                marked.update((i, j))
    return marked, pairs


def _line_assignments(labels, records):
    auto = defaultdict(list)
    unmatched, ambiguous, ambiguous_rows = [], [], set()
    tie_lines = merge_lines = 0
    for record in records:
        overlaps = [(i, _overlap(label, record)) for i, label in enumerate(labels)]
        overlaps = [(i, shared) for i, shared in overlaps if shared > 0]
        if not overlaps:
            unmatched.append(record["number"])
            continue
        best = max(shared for _, shared in overlaps)
        tied = [i for i, shared in overlaps if shared == best]
        causes = (["tie"] if len(tied) > 1 else []) + (["merge"] if len(overlaps) > 1 else [])
        if not causes:
            auto[overlaps[0][0]].append(record["number"])
            continue
        ambiguous.append(record["number"])
        if "tie" in causes:
            tie_lines += 1
            ambiguous_rows.update(tied)
        if "merge" in causes:
            merge_lines += 1
            ambiguous_rows.update(i for i, _ in overlaps)
    return {"auto": auto, "unmatched": unmatched, "ambiguous": ambiguous, "ambiguous_rows": ambiguous_rows,
            "tie_lines": tie_lines, "merge_lines": merge_lines}


def _label_row_numbers(labels):
    return [label.row if label.row > 0 else index + 1 for index, label in enumerate(labels)]


def _final_assignments(labels, records, info, review_map):
    by_number = {record["number"]: record for record in records}
    rows = _label_row_numbers(labels)
    claimed = {number for lines, _ in review_map.values() for number in lines}
    owned = {}
    for index, row in enumerate(rows):
        if row in review_map:
            lines, meaning = review_map[row]
            pieces = sorted((by_number[number] for number in lines), key=lambda r: (r["start"], r["number"]))
            owned[index] = {"numbers": tuple(p["number"] for p in pieces), "pieces": pieces,
                            "meaning": meaning, "reviewed": True}
            continue
        numbers = [number for number in info["auto"].get(index, []) if number not in claimed]
        pieces = sorted((by_number[number] for number in numbers), key=lambda r: (r["start"], r["number"]))
        owned[index] = {"numbers": tuple(p["number"] for p in pieces), "pieces": pieces,
                        "meaning": None, "reviewed": False}
    return owned


def _ref_side(ref_lang, languages) -> str | None:
    if not languages or ref_lang is None or ref_lang not in languages:
        return None
    return "guest" if ref_lang == languages[0] else "owner"


def _side_outcome(pieces, languages, ref_side) -> str:
    if not pieces:
        return "miss"
    if not languages or ref_side is None:
        return "unavailable"
    sides, unresolved = [], False
    for piece in pieces:
        lang = piece["language"]
        if not lang or lang not in languages:
            unresolved = True
        else:
            sides.append("guest" if lang == languages[0] else "owner")
    if unresolved:
        return "unresolved"
    return "right" if all(side == ref_side for side in sides) else "wrong"


def _language_matches(pieces, ref_lang, manual) -> bool:
    if manual or ref_lang is None or not pieces:
        return False
    return all(piece["language"] == ref_lang for piece in pieces)


def _short_success(short, pieces, meaning, side, manual) -> bool:
    return short and bool(pieces) and meaning is True and side == "right" and not manual


def _clean_single(ref_lang, mixed, overlapping) -> bool:
    return ref_lang is not None and not mixed and not overlapping


def _turn_metrics(label, owned, overlapping, meta, row_number) -> dict:
    pieces = owned["pieces"]
    ref_lang = single_language(label)
    mixed = mixed_label(label)
    ref_side = _ref_side(ref_lang, meta["languages"])
    manual = any(piece["manual"] for piece in pieces)
    side = _side_outcome(pieces, meta["languages"], ref_side)
    short = (label.end - label.start) < SHORT_S
    meaning = owned["meaning"]
    heard = "" if manual else " ".join(piece["text"] for piece in pieces)
    return {"row": row_number, "label": label, "pieces": pieces, "numbers": owned["numbers"],
            "reviewed": owned["reviewed"], "meaning": meaning, "meaning_no": meaning is False,
            "manual": manual, "side": side, "short": short,
            "lang_ok": _language_matches(pieces, ref_lang, manual),
            "short_success": _short_success(short, pieces, meaning, side, manual),
            "miss": not pieces, "mixed": mixed, "overlap": overlapping,
            "ref_lang": ref_lang, "ref_side": ref_side, "heard_text": heard,
            "clean_single": _clean_single(ref_lang, mixed, overlapping)}


def _language_order(labels, meta) -> list[str]:
    order = list(meta["languages"] or ())
    for label in labels:
        lang = single_language(label)
        if lang and lang not in order:
            order.append(lang)
    return order


def _new_bucket(language) -> dict:
    return {"language": language, "kind": "CER" if language == "ko" else "WER",
            "turns": 0, "lang_ok": 0, "right": 0, "wrong": 0, "unresolved": 0, "miss": 0,
            "manual": 0, "side_unavailable": 0, "short_total": 0, "short_success": 0,
            "meaning_no": 0, "errors": 0, "tokens": 0, "deletions": 0}


def _new_side() -> dict:
    return {"turns": 0, "lang_ok": 0, "right": 0, "wrong": 0, "unresolved": 0, "miss": 0,
            "manual": 0, "short_total": 0, "short_success": 0}


def _add_text(bucket, label, turn):
    said = mixed_tokens(label.said)
    heard = mixed_tokens(turn["heard_text"])
    details = edit_counts(said, heard)
    bucket["errors"] += edit_errors(said, heard)
    bucket["tokens"] += sum(token != UNSURE for token in said)
    bucket["deletions"] += details["deletions"]


def _add_bucket(bucket, turn, label):
    bucket["turns"] += 1
    bucket["short_total"] += int(turn["short"])
    bucket["short_success"] += int(turn["short_success"])
    bucket["lang_ok"] += int(turn["lang_ok"])
    bucket["manual"] += int(turn["manual"])
    bucket["meaning_no"] += int(turn["meaning_no"])
    side = turn["side"]
    key = side if side in ("right", "wrong", "unresolved", "miss") else "side_unavailable"
    bucket[key] += 1
    _add_text(bucket, label, turn)


def _add_side(bucket, turn):
    bucket["turns"] += 1
    bucket["lang_ok"] += int(turn["lang_ok"])
    bucket["manual"] += int(turn["manual"])
    bucket["short_total"] += int(turn["short"])
    bucket["short_success"] += int(turn["short_success"])
    side = turn["side"]
    bucket[side if side in ("right", "wrong", "unresolved", "miss") else "unresolved"] += 1


def _finish_bucket(bucket):
    turns = bucket["turns"]
    bucket["lang_acc"] = bucket["lang_ok"] / turns if turns else None
    bucket["error_rate"] = bucket["errors"] / bucket["tokens"] if bucket["tokens"] else None
    if turns and bucket["side_unavailable"] < turns:
        bucket["wrong_share"] = bucket["wrong"] / turns
    else:
        bucket["wrong_share"] = None
    bucket["short_rate"] = bucket["short_success"] / bucket["short_total"] if bucket["short_total"] else None
    bucket["meets_language_accuracy"] = (None if bucket["lang_acc"] is None
                                         else bucket["lang_acc"] > LANG_ACCURACY)
    bucket["meets_short_success"] = (None if bucket["short_rate"] is None
                                     else bucket["short_rate"] > SHORT_SUCCESS)


def _finish_side(bucket):
    turns = bucket["turns"]
    bucket["wrong_share"] = bucket["wrong"] / turns if turns else None
    bucket["short_rate"] = bucket["short_success"] / bucket["short_total"] if bucket["short_total"] else None


def _empty_wait(total) -> dict:
    return {"p50": None, "p95": None, "eligible": None, "miss": None, "manual": None, "total": total}


def _wait_stats(waits, counts) -> dict:
    if not waits:
        return {**counts, "p50": None, "p95": None}
    return {**counts, "p50": float(np.percentile(waits, 50)), "p95": float(np.percentile(waits, 95))}


def _timing_reason(meta):
    if meta["legacy"]:
        return "legacy run (pacing metadata unavailable)"
    if meta["paced"] is False:
        return "unpaced run"
    return "timing metadata incomplete"


def _timing(turns, meta) -> dict:
    available = (not meta["legacy"]) and meta["paced"] is True and meta["mode"] == "streaming"
    if not available:
        return {"available": False, "reason": _timing_reason(meta), "paced": meta["paced"], "mode": meta["mode"],
                "final": _empty_wait(len(turns)), "first": _empty_wait(len(turns))}
    final_waits, first_waits = [], []
    final_counts = {"eligible": 0, "miss": 0, "manual": 0, "total": len(turns)}
    first_counts = {"eligible": 0, "miss": 0, "manual": 0, "total": len(turns)}
    for turn in turns:
        if turn["manual"]:
            final_counts["manual"] += 1
            first_counts["manual"] += 1
            continue
        _add_final_wait(turn, final_waits, final_counts)
        _add_first_wait(turn, first_waits, first_counts)
    return {"available": True, "reason": None, "paced": True, "mode": meta["mode"],
            "final": _wait_stats(final_waits, final_counts), "first": _wait_stats(first_waits, first_counts)}


def _add_final_wait(turn, waits, counts):
    pieces = turn["pieces"]
    received = [piece["received"] for piece in pieces]
    if pieces and all(value is not None for value in received):
        waits.append(max(received) - turn["label"].end)
        counts["eligible"] += 1
    else:
        counts["miss"] += 1


def _add_first_wait(turn, waits, counts):
    pieces = turn["pieces"]
    partials = [piece["first_partial"] for piece in pieces if piece["first_partial"] is not None]
    if pieces and partials:
        waits.append(min(partials) - turn["label"].start)
        counts["eligible"] += 1
    else:
        counts["miss"] += 1


def stretch_details(labels, lines) -> dict:
    errors = length = found = wanted = insertions = deletions = 0
    for stretch in stretches(labels):
        said = [token for label in stretch for token in mixed_tokens(label.said)]
        heard = [token for line in lines_in(stretch, lines) for token in mixed_tokens(line.get("text") or "")]
        details = edit_counts(said, heard)
        errors += details["errors"]
        insertions += details["insertions"]
        deletions += details["deletions"]
        length += sum(token != UNSURE for token in said)
        must = [word for label in stretch for word in label.must_have]
        wanted += len(must)
        found += sum(contains(heard, word) for word in must)
    return {"mer": errors / length if length else None, "found": found, "wanted": wanted,
            "false_insertions": insertions, "deletions": deletions}


def _run_summary(buckets) -> dict:
    total = sum(b["turns"] for b in buckets.values())
    lang_ok = sum(b["lang_ok"] for b in buckets.values())
    short_total = sum(b["short_total"] for b in buckets.values())
    short_success = sum(b["short_success"] for b in buckets.values())
    wrong = sum(b["wrong"] for b in buckets.values())
    tokens = sum(b["tokens"] for b in buckets.values())
    errors = sum(b["errors"] for b in buckets.values())
    known_sides = sum(b["turns"] - b["side_unavailable"] for b in buckets.values())
    return {"turns": total, "lang_ok": lang_ok, "lang_acc": lang_ok / total if total else None,
            "short_total": short_total, "short_success": short_success,
            "short_rate": short_success / short_total if short_total else None,
            "wrong": wrong, "wrong_share": wrong / total if total and known_sides else None,
            "errors": errors, "tokens": tokens, "error_rate": errors / tokens if tokens else None}


def _score_run(name, labels, run, meta, review_map) -> dict:
    records = [_line_record(index, line) for index, line in enumerate(run["lines"], 1)]
    overlap_marks, overlap_pairs = _reference_overlaps(labels)
    info = _line_assignments(labels, records)
    owned = _final_assignments(labels, records, info, review_map)
    row_numbers = _label_row_numbers(labels)
    buckets = {lang: _new_bucket(lang) for lang in _language_order(labels, meta)}
    sides = {"guest": _new_side(), "owner": _new_side()}
    turns = []
    for index, label in enumerate(labels):
        turn = _turn_metrics(label, owned[index], index in overlap_marks, meta, row_numbers[index])
        turns.append(turn)
        if turn["clean_single"]:
            _add_bucket(buckets.setdefault(turn["ref_lang"], _new_bucket(turn["ref_lang"])), turn, label)
            if turn["ref_side"]:
                _add_side(sides[turn["ref_side"]], turn)
    for bucket in buckets.values():
        _finish_bucket(bucket)
    for bucket in sides.values():
        _finish_side(bucket)
    stretch = stretch_details(labels, run["lines"])
    required = sorted({t["row"] for t in turns if t["short"]}
                      | {row_numbers[i] for i in info["ambiguous_rows"]})
    return {
        "name": name, "legacy": meta["legacy"], "meta": meta, "turns": turns,
        "languages": buckets, "sides": sides, "summary": _run_summary(buckets),
        "mixed_turns": sum(t["mixed"] for t in turns),
        "overlapping_turns": len(overlap_marks), "overlapping_pairs": overlap_pairs,
        "unknown_language_rows": sum(1 for t in turns if t["ref_lang"] is None and not t["mixed"]),
        "unmatched_outputs": len(info["unmatched"]), "unmatched_lines": tuple(info["unmatched"]),
        "ambiguous_lines": len(info["ambiguous"]), "tie_lines": info["tie_lines"],
        "merge_lines": info["merge_lines"], "ambiguous_rows": sorted({row_numbers[i] for i in info["ambiguous_rows"]}),
        "split_turns": sum(len(t["pieces"]) > 1 for t in turns),
        "manual_turns": sum(t["manual"] for t in turns),
        "meaning_no": sum(t["meaning_no"] for t in turns),
        "required_review_rows": required, "reviewed_rows": sorted(review_map),
        "missing_review_rows": sorted(set(required) - set(review_map)),
        "stretch": stretch,
        "key_terms": {"found": stretch["found"], "wanted": stretch["wanted"],
                      "recall": stretch["found"] / stretch["wanted"] if stretch["wanted"] else None,
                      "false_insertions": stretch["false_insertions"]},
        "timing": _timing(turns, meta),
    }


def _delta_pp(a, b):
    if a is None or b is None:
        return None
    return (a - b) * 100


def _delta(a, b):
    if a is None or b is None:
        return None
    return a - b


def _compare_to_reference(result, reference, ref_name):
    for lang, bucket in result["languages"].items():
        other = reference["languages"].get(lang)
        bucket["vs_ref_wrong_pp"] = _delta_pp(bucket["wrong_share"], other["wrong_share"] if other else None)
        bucket["above_ref_wrong"] = (bucket["vs_ref_wrong_pp"] is not None and bucket["vs_ref_wrong_pp"] > 0)
        bucket["vs_ref_error_pp"] = _delta_pp(bucket["error_rate"], other["error_rate"] if other else None)
        bucket["vs_ref_lang_pp"] = _delta_pp(bucket["lang_acc"], other["lang_acc"] if other else None)
    final, ref_final = result["timing"]["final"], reference["timing"]["final"]
    first, ref_first = result["timing"]["first"], reference["timing"]["first"]
    result["vs_ref"] = {"name": ref_name,
                        "final_p50": _delta(final["p50"], ref_final["p50"]),
                        "final_p95": _delta(final["p95"], ref_final["p95"]),
                        "first_p50": _delta(first["p50"], ref_first["p50"]),
                        "first_p95": _delta(first["p95"], ref_first["p95"])}


def _missing_label_language_rows(labels):
    return sum(1 for label in labels if parse_language(label.language) is None)


def _provisional_reasons(report, labels, review_given) -> list[str]:
    reasons = []
    if not review_given:
        reasons.append("no review file supplied: scores are provisional")
    missing = _missing_label_language_rows(labels)
    if missing:
        reasons.append(f"labels missing language for {missing} rows: per-language metrics unavailable")
    for name, result in report["runs"].items():
        if result["legacy"]:
            reasons.append(f"{name}: legacy run metadata (clip/pacing/mode unavailable)")
        if result["missing_review_rows"]:
            rows = ", ".join(str(row) for row in result["missing_review_rows"])
            reasons.append(f"{name}: required review missing for rows {rows}")
        for lang, bucket in result["languages"].items():
            if bucket["turns"] < MIN_TURNS or bucket["short_total"] < MIN_SHORT:
                reasons.append(f"insufficient sample: {lang} turns {bucket['turns']}/{MIN_TURNS}, "
                               f"short answers {bucket['short_total']}/{MIN_SHORT}")
    return reasons


def score_report(labels, runs, review_entries=None, *, label_digest="", run_digests=None,
                 review_given=False) -> dict:
    metas = validate_runs(runs)
    for languages in {meta["languages"] for meta in metas.values() if meta["languages"] is not None}:
        validate_label_languages(labels, languages)
    review_by_run = validate_review(review_entries, label_digest, run_digests, labels, runs)
    results = {}
    for name, run in runs.items():
        results[name] = _score_run(name, labels, run, metas[name], review_by_run.get(name, {}))
    given = bool(review_given or review_entries is not None)
    ref_name = next(iter(results), None)
    if ref_name is not None:
        for result in results.values():
            _compare_to_reference(result, results[ref_name], ref_name)
    report = {"labels_digest": label_digest, "reference": ref_name, "runs": results,
              "review_given": given, "thresholds": {"language_accuracy": LANG_ACCURACY,
                                                   "short_success": SHORT_SUCCESS,
                                                   "min_turns": MIN_TURNS, "min_short": MIN_SHORT}}
    report["provisional_reasons"] = _provisional_reasons(report, labels, given)
    report["status"] = "provisional" if report["provisional_reasons"] else "reviewed"
    return report


# --- A1 report rendering ---------------------------------------------------

def _pp(value) -> str:
    return "-" if value is None else f"{value:+.1f} pp"


def _wait_text(stats) -> str:
    if stats["p50"] is None:
        return "unavailable"
    counts = f"{stats['eligible']}/{stats['miss']}/{stats['manual']}"
    return f"{stats['p50']:.2f} s  {stats['p95']:.2f} s  ({counts})"


def _summary_rows(report) -> list[list[str]]:
    rows = [["run", "lang acc", "short ok", "wrong side", "CER/WER", "key terms",
             "false ins", "unmatched", "MER"]]
    for result in report["runs"].values():
        summary = result["summary"]
        terms = result["key_terms"]
        rows.append([result["name"], _share(summary["lang_acc"]), _share(summary["short_rate"]),
                     _share(summary["wrong_share"]), _share(summary["error_rate"]),
                     f"{terms['found']}/{terms['wanted']}", str(terms["false_insertions"]),
                     str(result["unmatched_outputs"]), _share(result["stretch"]["mer"])])
    return rows


def _count_delta(ours, ref) -> str:
    if ours is None or ref is None:
        return "-"
    return f"{ours - ref:+d}"


def _timing_part(ours, ref, contrast, p50_key, p95_key) -> str:
    return (f"p50 {_secs(contrast[p50_key])}, p95 {_secs(contrast[p95_key])}, "
            f"eligible {_count_delta(ours['eligible'], ref['eligible'])}, "
            f"miss {_count_delta(ours['miss'], ref['miss'])}")


def _timing_vs_ref(result, reference) -> str:
    if result["name"] == reference["name"]:
        return "-"
    if not (result["timing"]["available"] and reference["timing"]["available"]):
        return "unavailable"
    contrast = result["vs_ref"]
    ours, ref = result["timing"], reference["timing"]
    return (f"final {_timing_part(ours['final'], ref['final'], contrast, 'final_p50', 'final_p95')}; "
            f"first {_timing_part(ours['first'], ref['first'], contrast, 'first_p50', 'first_p95')}")


def _timing_rows(report) -> list[list[str]]:
    rows = [["run", "final p50 / p95 (ok/miss/manual)", "first partial p50 / p95 (ok/miss/manual)", "vs ref"]]
    reference = report["runs"][report["reference"]]
    for result in report["runs"].values():
        timing = result["timing"]
        if timing["available"]:
            rows.append([result["name"], _wait_text(timing["final"]), _wait_text(timing["first"]),
                         _timing_vs_ref(result, reference)])
        else:
            rows.append([result["name"], f"unavailable ({timing['reason']})", "unavailable", "-"])
    return rows


def _language_rows(report) -> list[list[str]]:
    rows = [["language", "turns", "lang ok", "lang acc", "wrong", "wrong vs ref", "short ok",
             "short %", "CER/WER", "del", "vs ref", "errors/tokens"]]
    for result in report["runs"].values():
        for lang, bucket in result["languages"].items():
            rows.append([f"{result['name']}:{lang}", str(bucket["turns"]), str(bucket["lang_ok"]),
                         _share(bucket["lang_acc"]), str(bucket["wrong"]),
                         _pp(bucket["vs_ref_wrong_pp"]),
                         f"{bucket['short_success']}/{bucket['short_total']}", _share(bucket["short_rate"]),
                         f"{bucket['kind']} {_share(bucket['error_rate'])}", str(bucket["deletions"]),
                         _pp(bucket["vs_ref_error_pp"]), f"{bucket['errors']}/{bucket['tokens']}"])
    return rows


def _side_rows(report) -> list[list[str]]:
    rows = [["run", "side", "turns", "lang ok", "right", "wrong", "unresolved", "miss", "short ok"]]
    for result in report["runs"].values():
        for name in ("guest", "owner"):
            bucket = result["sides"][name]
            rows.append([result["name"], name, str(bucket["turns"]), str(bucket["lang_ok"]),
                         str(bucket["right"]), str(bucket["wrong"]), str(bucket["unresolved"]),
                         str(bucket["miss"]), f"{bucket['short_success']}/{bucket['short_total']}"])
    return rows


def _format_table(rows) -> str:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows)


def _run_notes(report) -> list[str]:
    notes = []
    for result in report["runs"].values():
        notes.append(
            f"{result['name']}: mixed turns {result['mixed_turns']}, overlapping turns "
            f"{result['overlapping_turns']} (pairs {result['overlapping_pairs']}), ambiguous lines "
            f"{result['ambiguous_lines']} (tie {result['tie_lines']}, merge {result['merge_lines']}), "
            f"unmatched outputs {result['unmatched_outputs']}, manual turns {result['manual_turns']}, "
            f"meaning-no {result['meaning_no']}, split turns {result['split_turns']}, "
            f"required reviews {len(result['required_review_rows'])}, "
            f"missing reviews {len(result['missing_review_rows'])}")
        for lang, bucket in result["languages"].items():
            threshold = ("meets" if bucket["meets_language_accuracy"] else "below") if bucket[
                "meets_language_accuracy"] is not None else "unavailable"
            short = ("meets" if bucket["meets_short_success"] else "below") if bucket[
                "meets_short_success"] is not None else "unavailable"
            notes.append(f"{result['name']}:{lang} proposed thresholds: language accuracy {threshold} "
                         f"{int(100 * LANG_ACCURACY)} %, short-answer success {short} "
                         f"{int(100 * SHORT_SUCCESS)} % (unmeasured; no automatic verdict)")
            if bucket["above_ref_wrong"]:
                notes.append(f"{result['name']}:{lang} wrong side is above reference {report['reference']}")
    return notes


def render_report(report) -> str:
    out = [f"status: {report['status']}"]
    if report["status"] == "reviewed":
        out.append("reviewed status only: no automatic verdict")
    else:
        out.append("provisional scores: " + "; ".join(report["provisional_reasons"]))
    out.append(f"reference run: {report['reference']}")
    out.append(_format_table(_summary_rows(report)))
    out.append("\ntiming (paced streaming only):")
    out.append(_format_table(_timing_rows(report)))
    out.append("\nper language (clean single-language turns, misses included in denominators):")
    out.append(_format_table(_language_rows(report)))
    out.append("\nper side (guest is the first language; owner is the rest):")
    out.append(_format_table(_side_rows(report)))
    out.append("\ncounts and proposed thresholds (unmeasured):")
    out.extend(_run_notes(report))
    out.append(f"proposed thresholds: language accuracy > {int(100 * LANG_ACCURACY)} %, "
               f"short-answer success > {int(100 * SHORT_SUCCESS)} %, sample >= {MIN_TURNS} turns and "
               f">= {MIN_SHORT} short answers per language, per-language wrong side <= reference "
               f"({report['reference']})")
    return "\n".join(out)
