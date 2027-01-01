"""scripts/bench_score.py: labels, mixed error rate, speakers, delays and the held-out review."""

import json
from pathlib import Path

import pytest

import bench
import bench_score as score
from bench_score import UNSURE, Label


def line(start, end, text, speaker="1", language="ko", received=None, first_partial=None, **extra):
    out = {"start": start, "end": end, "speaker": speaker, "language": language, "text": text, "received": received}
    if first_partial is not None:
        out["first_partial"] = first_partial
    out.update(extra)
    return out


@pytest.mark.parametrize("text,value", [("754.5", 754.5), ("12:34.5", 754.5), ("1:02:03", 3723.0), (" 7 ", 7.0)])
def test_times_are_seconds_or_clock_times(text, value):
    assert score.seconds(text) == value


@pytest.mark.parametrize("text,tokens", [
    ("I'm FINE, 고마워!", ["im", "fine", "고", "마", "워"]),
    ("Necmi’nin 2 İşi", ["necminin", "2", "işi"]),
    ("ışık IŞIK", ["işik", "işik"]),
    ("너 [? maybe 뭐] yes", ["너", UNSURE, "yes"]),
    ("\u1112\u1161\u11ab", ["한"]),  # decomposed Hangul, as macOS writes it
    ("...", []),
])
def test_mixed_tokens(text, tokens):
    assert score.mixed_tokens(text) == tokens


@pytest.mark.parametrize("said,heard,errors", [
    ("abc", "abc", 0), ("abc", "ac", 1), ("abc", "abxc", 1), ("abc", "axc", 1), ("abc", "", 3), ("", "ab", 2),
    ("abcd", "bcda", 2), ("kitten", "sitting", 3),
])
def test_edit_errors(said, heard, errors):
    assert score.edit_errors(list(said), list(heard)) == errors


@pytest.mark.parametrize("heard,errors", [("ab", 0), ("axyzb", 0), ("axyz", 1), ("b", 1)])
def test_an_unsure_span_takes_any_words(heard, errors):
    assert score.edit_errors(["a", UNSURE, "b"], list(heard)) == errors


def test_must_have_matches_hangul_inside_a_word_and_latin_words_whole():
    heard = score.mixed_tokens("무서울 것 같은데? I dislike it")
    assert score.contains(heard, "무서울것") and score.contains(heard, "dislike it")
    assert not score.contains(heard, "like")


def test_line_cuts_do_not_change_the_error_rate():
    labels = [Label(10, 12, "A", "무서울 것"), Label(12.5, 14, "A", "같은데 yeah", ("yeah",))]
    whole = [line(10, 14, "무서울 것 같은데 yeah")]
    cut = [line(12.4, 14, "것 같은데 yeah"), line(10, 12, "무서울")]  # also out of order
    for lines in (whole, cut):
        assert score.text_score(labels, lines) == {"mer": 0.0, "found": 1, "wanted": 1}


def test_lines_outside_the_labelled_stretches_are_not_scored():
    labels = [Label(10, 12, "A", "네"), Label(40, 41, "A", "응")]
    lines = [line(10, 12, "네"), line(20, 25, "unlabelled talk"), line(40, 41, "음")]
    assert len(score.stretches(labels)) == 2
    assert score.text_score(labels, lines)["mer"] == 0.5


def test_a_long_label_keeps_later_labels_in_its_stretch():
    labels = [Label(0, 10, "A", "a"), Label(1, 2, "B", "b"), Label(11, 12, "A", "c")]
    assert len(score.stretches(labels)) == 1


def test_speakers_by_the_person_each_label_covers_most():
    labels = [Label(0, 4, "Yebin", "a"), Label(4, 8, "Necmi", "b"), Label(8, 10, "Yebin", "c"), Label(10, 12, "Necmi", "d")]
    lines = [line(0, 4, "a", "1"), line(4, 8, "b", "2"), line(8, 10, "c", "3"), line(10, 11, "d", "1"),
             line(11, 12, "d", None)]
    result = score.speaker_score(labels, lines)
    assert (result["right"], result["wrong"], result["none"]) == pytest.approx((10 / 12, 1 / 12, 1 / 12))
    assert result["labels"] == {"Yebin": 2, "Necmi": 1}


def test_labels_without_speakers_give_no_speaker_score():
    assert score.speaker_score([Label(0, 1, "", "a")], [line(0, 1, "a")])["right"] is None


def test_latency_needs_real_time():
    assert score.latency([line(0, 1, "a")]) == {"p50": None, "p95": None}
    waits = [line(0, 1, "a", received=2.0), line(1, 2, "b", received=5.0)]
    assert score.latency(waits)["p50"] == 2.0


def test_read_labels_sorts_skips_empty_rows_and_splits_must_have(tmp_path):
    path = tmp_path / "labels.tsv"
    path.write_text("\ufeffstart\tend\tspeaker\tsaid\tmust_have\textra\n0:12\t13\tB\t둘\t둘, two \tx\n"
                    "15\t16\tB\t \t\t\n1.5\t2\t\thi\t\t\n", encoding="utf-8")
    assert score.read_labels(path) == [
        Label(1.5, 2.0, "", "hi", row=3, language=None),
        Label(12.0, 13.0, "B", "둘", ("둘", "two"), row=1, language=None)]


@pytest.mark.parametrize("text,said", [("start\tend\n1\t2\n", "no said column"),
                                       ("start\tend\tsaid\n1\t\thi\n", "line 2: start and end")])
def test_bad_labels_say_what_is_wrong(tmp_path, text, said):
    path = tmp_path / "labels.tsv"
    path.write_text(text)
    with pytest.raises(SystemExit, match=said):
        score.read_labels(path)


# --- recordings ------------------------------------------------------------

def entry(start, seconds, *texts, flag=None, dropped=None, speaker="1", t=None):
    return {"t": start + seconds + 1 if t is None else t, "type": "line", "id": "1", "start": start,
            "end": start + seconds, "speech_seconds": seconds, "speaker": speaker, "flag": flag,
            "split": len(texts) > 1, "retried": False, "asr_seconds": 0.5, "waited_seconds": 0.0,
            "pieces": [{"language": lang, "text": text, "dropped": dropped} for lang, text in texts]}


def test_a_live_recording_reads_as_a_run(tmp_path):
    path = tmp_path / "dinner.jsonl"
    records = [{"t": 0, "type": "hello"}, {"t": 1, "type": "segment", "text": "partial"},
               entry(1, 3, ("en", "Not bad"), ("ko", "무서워"), flag="capped"), entry(6, 1, ("ko", "구독"), dropped="blocklist")]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
    run = score.read_run(path)
    assert run["engine"] == "live"
    assert [(r["language"], r["text"], r["start"], r["received"]) for r in run["lines"]] == [
        ("en", "Not bad", 1, 5), ("ko", "무서워", 1, 5)]


def test_a_voice_remembered_during_dinner_keeps_one_label():
    records = [entry(0, 1, ("ko", "네"), speaker="2"), entry(2, 1, ("ko", "응"), speaker="1"),
               {"type": "speakers", "merge": {"2": "v3"}}, entry(4, 1, ("ko", "음"), speaker="v3"),
               {"type": "speakers", "merge": {"v3": "4"}}, {"type": "speakers", "merge": {"4": "v3"}}]
    assert [line["speaker"] for line in score.lines_from_trace(records)] == ["v3", "1", "v3"]


def test_a_recording_from_before_line_entries_says_so(tmp_path):
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps({"t": 1, "type": "segment", "text": "안녕"}))
    with pytest.raises(SystemExit, match="recorded before"):
        score.read_run(path)


def test_review_reports_the_flag_share_the_delays_and_every_flagged_and_dropped_line():
    long_lines = [entry(10 * i, 2.0, ("ko", "괜찮아")) for i in range(19)]
    first = [*long_lines, entry(754.5, 2.6, ("en", "It with my voice."), ("ko", "근데"), flag="density")]
    second = [entry(1, 0.6, (None, None), dropped="script", speaker=None), entry(3, 0.5, ("ko", "음"), dropped="short")]
    text = score.review({"a.jsonl": first, "b.jsonl": second})
    assert "lines: 22, dropped 2 (script 1, short 1)" in text
    assert "lines of 2 s or more: 20, flagged 1 = 5.0 % (limit 5.0 %): pass" in text
    assert "p50 1.00 s" in text
    assert "12:34.5  2.6 s  speaker 1  flagged density, split\n        [en] It with my voice.\n        [ko] 근데" in text
    assert "b.jsonl\n    0:01.0  0.6 s  speaker -  dropped script\n    0:03.0" in text


def test_review_fails_over_the_limit_and_handles_an_empty_dinner():
    assert "= 50.0 % (limit 5.0 %): FAIL" in score.review(
        {"a": [entry(0, 2, ("ko", "네")), entry(5, 3, ("ko", "네"), flag="density")]})
    assert score.review({"a": []}) == "no lines"


def test_clock_rounds_up_to_the_next_minute():
    assert score.clock(59.96) == "1:00.0"


def test_the_table_and_the_side_by_side_view():
    labels = [Label(0, 2, "Yebin", "무서워", ("무서워",))]
    runs = {"ears": {"lines": [line(0, 2, "서워", received=3.0)]},
            "soniox": {"lines": [line(0, 1, "무서"), line(1, 2, "워", "2")], "problem": "closed"}}
    table = score.score_table(labels, runs)
    assert "ears    33.3 %      0/1        100.0 %" in table
    assert "soniox  0.0 %       1/1" in table
    assert "soniox: Yebin has 2 labels" in table and "soniox: stopped early (closed)" in table
    assert score.side_by_side(labels, runs) == "0:00.0  said: 무서워\n    ears: 서워\n    soniox: 무서 / 워"


# --- A1: scoring, metadata, timing and review ------------------------------

def new_run(lines, **over):
    run = {"engine": "tinyasr", "wav": "clip.wav", "from": 0.0, "to": 30.0,
           "languages": ["ko", "tr", "en"], "terms": ["Yebin"], "max_speakers": 2,
           "problem": None, "clip_sha256": "a" * 64, "paced": True, "mode": "streaming",
           "lines": lines}
    run.update(over)
    return run


def write_case(tmp_path, tsv, runs, review_rows=None, review_given=None):
    labels_path = tmp_path / "labels.tsv"
    labels_path.write_text(tsv, encoding="utf-8")
    paths = {}
    for name, run in runs.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")
        paths[name] = path
    entries = None
    if review_rows is not None:
        lines = ["labels_sha256\trun_sha256\trow\tlines\tmeaning"]
        for name, row, assigned, meaning in review_rows:
            lines.append("\t".join([score.file_sha256(labels_path), score.file_sha256(paths[name]),
                                    str(row), assigned, meaning]))
        review_path = tmp_path / "review.tsv"
        review_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        entries = score.read_review(review_path)
    labels = score.read_labels(labels_path)
    report = score.score_report(
        labels, {name: score.read_run(path) for name, path in paths.items()}, entries,
        label_digest=score.file_sha256(labels_path),
        run_digests={name: score.file_sha256(path) for name, path in paths.items()},
        review_given=review_given if review_given is not None else review_rows is not None)
    return report, paths, labels_path


def test_predicted_language_column_and_metadata_are_optional(tmp_path):
    lp = tmp_path / "old.tsv"
    lp.write_text("start\tend\tsaid\n2\t3\t안녕\n1\t1.5\thi\n", encoding="utf-8")
    assert score.read_labels(lp) == [
        Label(1.0, 1.5, "", "hi", row=2), Label(2.0, 3.0, "", "안녕", row=1)]
    lp.write_text("start\tend\tsaid\tlanguage\n1\t2\thi\tko, en\n", encoding="utf-8")
    [label] = score.read_labels(lp)
    assert label.language == "ko, en" and score.mixed_label(label)


def test_labels_cli_writes_language_column(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("ears.json").write_text(json.dumps({"lines": [
        {"start": 0.5, "end": 1.0, "speaker": "1", "language": "ko", "text": " 네\t", "received": None}]}))
    bench.main(["labels", "ears.json", "--out", "labels.tsv"])
    assert Path("labels.tsv").read_text() == "start\tend\tspeaker\tsaid\tmust_have\tlanguage\n0.5\t1.0\t1\t네\t\tko\n"


@pytest.mark.parametrize("over,said", [
    ({"clip_sha256": None}, "incomplete"), ({"clip_sha256": ""}, "incomplete"),
    ({"from": None}, "incomplete"), ({"to": 0}, "incomplete"),
    ({"languages": []}, "incomplete"), ({"languages": ["ko", "ko"]}, "incomplete"),
    ({"terms": "notalist"}, "incomplete"), ({"paced": "yes"}, "incomplete"),
    ({"problem": "closed"}, "incomplete"), ({"mode": "second_pass"}, "mode"),
    ({"lines": "no"}, "incomplete"),
])
def test_incomplete_or_bad_new_runs_are_rejected(tmp_path, over, said):
    run = {**new_run([line(0, 1, "네")]), **over}
    with pytest.raises(SystemExit, match=said):
        score.score_report([Label(0, 1, "A", "네", language="ko", row=1)], {"tiny": run},
                           label_digest="L", run_digests={"tiny": "R"})


@pytest.mark.parametrize("field,value", [
    ("clip_sha256", "b" * 64), ("from", 1.0), ("to", 31.0),
    ("languages", ["en", "ko", "tr"]), ("terms", ["Other"]),
    ("paced", False), ("mode", "streaming "),
])
def test_mismatched_run_pairs_are_rejected(tmp_path, field, value):
    labels = [Label(0, 1, "A", "네", language="ko", row=1)]
    runs = {"ears": new_run([line(0, 1, "네")]), "tiny": new_run([line(0, 1, "네")], **{field: value})}
    with pytest.raises(SystemExit, match="mismatch"):
        score.score_report(labels, runs, label_digest="L", run_digests={"ears": "E", "tiny": "T"})


def test_mixed_legacy_and_new_runs_are_rejected_and_labels_must_use_run_languages():
    labels = [Label(0, 1, "A", "네", language="ko", row=1)]
    legacy = {"lines": [line(0, 1, "네")]}
    with pytest.raises(SystemExit, match="mismatch"):
        score.score_report(labels, {"ears": legacy, "tiny": new_run([line(0, 1, "네")])},
                           label_digest="L", run_digests={"ears": "E", "tiny": "T"})
    with pytest.raises(SystemExit, match="language"):
        score.score_report([Label(0, 1, "A", "네", language="ja", row=1)],
                           {"tiny": new_run([line(0, 1, "네")])}, label_digest="L", run_digests={"tiny": "T"})


def test_legacy_runs_remain_readable_provisional_without_timing(tmp_path):
    tsv = "start\tend\tsaid\n0\t1\t네\n"
    run = {"lines": [line(0, 1, "네", received=2.0)]}
    report, _, _ = write_case(tmp_path, tsv, {"ears": run})
    result = report["runs"]["ears"]
    assert result["legacy"] and report["status"] == "provisional"
    assert result["timing"]["available"] is False
    assert result["timing"]["final"]["p50"] is None
    out = score.render_report(report)
    assert "provisional" in out and "unavailable" in out
    assert "pass" not in out.lower()


def test_guest_first_split_misses_and_unresolved_language(tmp_path):
    tsv = ("start\tend\tsaid\tlanguage\n"
           "1\t2\t네\tko\n"
           "3\t4\t네\tko\n"
           "5\t6\tçay\ttr\n")
    lines = [
        line(0.9, 1.2, "네", language="ko", received=2.5, first_partial=1.1),
        line(1.3, 2.1, "요", language="ko", received=2.5, first_partial=1.0),
        line(4.8, 6.0, "çay", language="None", received=6.5, first_partial=5.0),
    ]
    report, _, _ = write_case(tmp_path, tsv, {"tiny": new_run(lines)})
    res = report["runs"]["tiny"]
    ko = res["languages"]["ko"]
    tr = res["languages"]["tr"]
    assert ko["turns"] == 2 and ko["lang_ok"] == 1 and ko["miss"] == 1 and ko["right"] == 1
    assert res["split_turns"] == 1
    assert tr["turns"] == 1 and tr["lang_ok"] == 0 and tr["unresolved"] == 1
    assert res["sides"]["guest"]["turns"] == 2
    assert res["sides"]["owner"]["turns"] == 1


def test_every_split_piece_must_match_reference_language(tmp_path):
    tsv = "start\tend\tsaid\tlanguage\n1\t3\t무서워\tko\n"
    lines = [line(1, 2, "무서", language="ko"), line(2, 3, "워", language="en")]
    report, _, _ = write_case(tmp_path, tsv, {"tiny": new_run(lines)})
    ko = report["runs"]["tiny"]["languages"]["ko"]
    assert ko["lang_ok"] == 0 and ko["wrong"] == 1


def test_manual_rescue_is_excluded_from_automatic_success_language_and_timing(tmp_path):
    tsv = "start\tend\tsaid\tlanguage\n1\t1.5\t네\tko\n"
    lines = [line(1, 1.5, "네", language="ko", received=2.5, first_partial=1.1, manual=True)]
    report, _, _ = write_case(tmp_path, tsv, {"tiny": new_run(lines)},
                              review_rows=[("tiny", 1, "1", "yes")])
    res = report["runs"]["tiny"]
    ko = res["languages"]["ko"]
    assert ko["manual"] == 1 and ko["lang_ok"] == 0 and ko["short_success"] == 0
    assert res["timing"]["final"]["eligible"] == 0 and res["timing"]["final"]["manual"] == 1


def test_short_answer_meaning_reversed_and_wrong_side_fail(tmp_path):
    tsv = ("start\tend\tsaid\tlanguage\n"
           "1\t1.5\t네\tko\n"
           "3\t3.5\t네\tko\n"
           "5\t5.5\t네\tko\n")
    # row 1 right side, reversed meaning; row 2 meaning yes but wrong side; row 3 right and yes
    lines = [line(1, 1.5, "아니요", language="ko"),
             line(3, 3.5, "네", language="en"),
             line(5, 5.5, "네", language="ko")]
    report, _, _ = write_case(tmp_path, tsv, {"tiny": new_run(lines)},
                              review_rows=[("tiny", 1, "1", "no"), ("tiny", 2, "2", "yes"),
                                           ("tiny", 3, "3", "yes")])
    ko = report["runs"]["tiny"]["languages"]["ko"]
    assert ko["short_total"] == 3 and ko["short_success"] == 1
    assert ko["lang_ok"] == 2 and ko["wrong"] == 1 and ko["meaning_no"] == 1
    assert ko["wrong_share"] == pytest.approx(1 / 3)
    assert ko["lang_acc"] == pytest.approx(2 / 3)


def test_without_review_shorts_and_ambiguous_are_provisional_and_never_pass(tmp_path):
    tsv = ("start\tend\tsaid\tlanguage\n"
           "1\t1.5\t네\tko\n"
           "2\t4\thello\tko\n")
    lines = [line(1, 1.5, "네", language="ko"), line(2, 4, "hello", language="ko")]
    report, _, _ = write_case(tmp_path, tsv, {"tiny": new_run(lines)})
    res = report["runs"]["tiny"]
    assert report["status"] == "provisional"
    assert res["missing_review_rows"] == [1]
    out = score.render_report(report)
    assert "provisional" in out and "pass" not in out.lower()


def test_ambiguous_tie_and_merge_require_review_and_cross_side_merge_cannot_credit_both(tmp_path):
    tsv = ("start\tend\tsaid\tlanguage\n"
           "1\t2\t네\tko\n"
           "4\t5\tçay\ttr\n")
    # one guest line and one owner line; merged line spans both sides
    lines = [line(1, 5, "네 çay", language="ko")]
    merged = new_run(lines)
    report, paths, lp = write_case(tmp_path, tsv, {"tiny": merged})
    res = report["runs"]["tiny"]
    assert res["ambiguous_lines"] == 1 and res["merge_lines"] == 1
    assert res["languages"]["ko"]["miss"] == 1 and res["languages"]["tr"]["miss"] == 1
    assert report["status"] == "provisional"
    # one review row may own the merged line; other side stays a miss
    # duplicate ownership on both sides is rejected
    with pytest.raises(SystemExit, match="ownership"):
        write_case(tmp_path, tsv, {"tiny": merged}, review_rows=[
            ("tiny", 1, "1", "yes"), ("tiny", 2, "1", "yes")])
    # fresh case with a valid single-side review
    sub = tmp_path / "single"
    sub.mkdir()
    report2, _, _ = write_case(sub, tsv, {"tiny": merged}, review_rows=[("tiny", 1, "1", "yes")])
    ko, tr = report2["runs"]["tiny"]["languages"]["ko"], report2["runs"]["tiny"]["languages"]["tr"]
    assert ko["lang_ok"] == 1 and tr["miss"] == 1 and report2["runs"]["tiny"]["languages"]["ko"]["miss"] == 0


def test_ambiguous_tie_line_left_uncredited(tmp_path):
    tsv = ("start\tend\tsaid\tlanguage\n"
           "1\t2\t네\tko\n"
           "2\t3\tçay\ttr\n")
    lines = [line(1.5, 2.5, "네", language="ko")]
    report, _, _ = write_case(tmp_path, tsv, {"tiny": new_run(lines)})
    res = report["runs"]["tiny"]
    assert res["tie_lines"] == 1 and res["languages"]["ko"]["miss"] == 1
    assert res["languages"]["tr"]["miss"] == 1


def test_mixed_and_overlapping_turns_are_counted_separately(tmp_path):
    tsv = ("start\tend\tsaid\tlanguage\n"
           "1\t3\tokay 네\tko,en\n"
           "5\t6\t네\tko\n"
           "5.5\t7\tçay\ttr\n")
    lines = [line(1, 3, "okay 네", language="ko"),
             line(5, 6, "네", language="ko"), line(5.5, 7, "çay", language="tr")]
    report, _, _ = write_case(tmp_path, tsv, {"tiny": new_run(lines)})
    res = report["runs"]["tiny"]
    assert res["mixed_turns"] == 1 and res["overlapping_turns"] == 2 and res["overlapping_pairs"] == 1
    assert res["languages"]["ko"]["turns"] == 0 and res["languages"]["tr"]["turns"] == 0


def test_per_language_cer_wer_includes_deletions_and_manual_exclusion(tmp_path):
    tsv = ("start\tend\tsaid\tlanguage\n"
           "1\t2\t네\tko\n"
           "3\t4\t안녕\tko\n"
           "5\t6\tçay iç\ttr\n")
    lines = [line(1, 2, "네", language="ko"), line(5, 6, "çay", language="tr"),
             line(7, 8, "extra", language="tr")]  # row 2 ko missing => 2 deletions
    report, _, _ = write_case(tmp_path, tsv, {"tiny": new_run(lines, languages=["ko", "tr", "en"])})
    res = report["runs"]["tiny"]
    ko, tr = res["languages"]["ko"], res["languages"]["tr"]
    assert ko["language"] == "ko" and ko["kind"] == "CER"
    assert ko["tokens"] == 3 and ko["errors"] == 2 and ko["deletions"] == 2
    assert tr["kind"] == "WER" and tr["tokens"] == 2 and tr["errors"] == 1  # deletion of iç
    assert res["unmatched_outputs"] == 1


def test_key_terms_false_insertions_and_stretch_mer_are_retained(tmp_path):
    tsv = ("start\tend\tsaid\tmust_have\tlanguage\n"
           "1\t2\t네 Yebin\tYebin\tko\n")
    lines = [line(1, 2, "네 Yebin extra", language="ko")]
    report, _, _ = write_case(tmp_path, tsv, {"tiny": new_run(lines)})
    res = report["runs"]["tiny"]
    assert res["stretch"]["mer"] > 0  # extra token is an insertion error
    assert res["key_terms"]["found"] == 1 and res["key_terms"]["wanted"] == 1
    assert res["key_terms"]["false_insertions"] == 1


def test_timing_p50_p95_counts_first_partial_and_missing(tmp_path):
    tsv = ("start\tend\tsaid\tlanguage\n"
           "1\t2\ta\tko\n"
           "3\t4\tb\tko\n"
           "5\t6\tc\tko\n")
    lines = [
        line(1, 2, "a", language="ko", received=2.5, first_partial=1.2),
        line(3, 4, "b", language="ko", received=5.0, first_partial=3.4),
        line(5, 6, "c", language="ko", first_partial=5.5),  # no received -> final miss
    ]
    report, _, _ = write_case(tmp_path, tsv, {"tiny": new_run(lines)})
    timing = report["runs"]["tiny"]["timing"]
    assert timing["available"] is True
    assert timing["final"]["eligible"] == 2 and timing["final"]["miss"] == 1
    assert timing["final"]["p50"] == pytest.approx(0.75)
    assert timing["first"]["eligible"] == 3 and timing["first"]["miss"] == 0
    assert timing["first"]["p50"] == pytest.approx(0.4)


def test_unpaced_timing_is_unavailable_even_with_received_times(tmp_path):
    tsv = "start\tend\tsaid\tlanguage\n1\t2\ta\tko\n"
    lines = [line(1, 2, "a", language="ko", received=3.0, first_partial=1.1)]
    report, _, _ = write_case(tmp_path, tsv, {"tiny": new_run(lines, paced=False)})
    timing = report["runs"]["tiny"]["timing"]
    assert timing["available"] is False and timing["final"]["p50"] is None
    assert "unpaced" in timing["reason"]


def test_review_validation_rejects_stale_duplicate_out_of_range_and_non_overlap(tmp_path):
    tsv = "start\tend\tsaid\tlanguage\n1\t2\ta\tko\n2\t2.5\t \tko\n3\t4\tb\tko\n"
    run = new_run([line(1, 4, "a b", language="ko"), line(5, 6, "x", language="ko"),
                   line(2, 2.5, "z", language="ko")])
    report, paths, lp = write_case(tmp_path, tsv, {"tiny": run})
    labels_digest = score.file_sha256(lp)
    run_digest = score.file_sha256(paths["tiny"])
    header = "labels_sha256\trun_sha256\trow\tlines\tmeaning\n"

    def entries(text):
        p = tmp_path / "r.tsv"
        p.write_text(header + text, encoding="utf-8")
        return score.read_review(p)

    bad_cases = [
        ("stale", f"{'0'*64}\t{run_digest}\t1\t1\tyes\n"),
        ("stale", f"{labels_digest}\t{'0'*64}\t1\t1\tyes\n"),
        ("duplicate", f"{labels_digest}\t{run_digest}\t1\t1\tyes\n{labels_digest}\t{run_digest}\t1\t1\tyes\n"),
        ("row", f"{labels_digest}\t{run_digest}\t2\t1\tyes\n"),
        ("row", f"{labels_digest}\t{run_digest}\t9\t1\tyes\n"),
        ("line", f"{labels_digest}\t{run_digest}\t1\t9\tyes\n"),
        ("duplicate", f"{labels_digest}\t{run_digest}\t1\t1,1\tyes\n"),
        ("meaning", f"{labels_digest}\t{run_digest}\t1\t1\tmaybe\n"),
        ("ownership", f"{labels_digest}\t{run_digest}\t1\t1\tyes\n{labels_digest}\t{run_digest}\t3\t1\tyes\n"),
        ("overlap", f"{labels_digest}\t{run_digest}\t1\t2\tyes\n"),
        ("overlap", f"{labels_digest}\t{run_digest}\t1\t3\tyes\n"),
    ]
    labels = score.read_labels(lp)
    for match, text in bad_cases:
        with pytest.raises(SystemExit, match=match):
            score.score_report(labels, {"tiny": score.read_run(paths["tiny"])}, entries(text),
                               label_digest=labels_digest, run_digests={"tiny": run_digest}, review_given=True)


def test_complete_review_still_provisional_when_sample_insufficient_and_no_pass_word(tmp_path):
    tsv = "start\tend\tsaid\tlanguage\n1\t1.5\t네\tko\n"
    lines = [line(1, 1.5, "네", language="ko")]
    report, _, _ = write_case(tmp_path, tsv, {"tiny": new_run(lines)},
                              review_rows=[("tiny", 1, "1", "yes")])
    assert report["status"] == "provisional"
    assert any("insufficient" in reason for reason in report["provisional_reasons"])
    out = score.render_report(report)
    assert "provisional" in out and "97" in out and "95" in out
    assert "pass" not in out.lower()


def test_lines_from_trace_captures_first_nonempty_partial():
    line_entry = entry(1.0, 2.0, ("ko", "안녕하세요"), t=4.2)
    line_entry["id"] = "7"
    records = [
        {"type": "segment", "id": "7", "final": False, "text": "   ", "t": 1.3},
        {"type": "segment", "id": "7", "final": False, "text": "안녕", "t": 1.6},
        {"type": "segment", "id": "7", "final": False, "text": "안녕하세", "t": 2.1},
        {"type": "segment", "id": "7", "final": True, "text": "안녕하세요", "t": 4.2},
        line_entry,
    ]
    [parsed] = score.lines_from_trace(records)
    assert parsed["first_partial"] == 1.6
    assert parsed["received"] == 4.2


def test_lines_from_trace_omits_first_partial_when_missing_or_unpaced():
    no_partial = entry(0.0, 1.0, ("en", "hi"), t=2.0)
    no_partial["id"] = "1"
    unpaced = entry(2.0, 1.0, ("en", "bye"))
    unpaced["id"] = "2"
    unpaced["t"] = None
    records = [
        {"type": "segment", "id": "2", "final": False, "text": "by", "t": None},
        no_partial,
        unpaced,
    ]
    parsed = score.lines_from_trace(records)
    assert "first_partial" not in parsed[0]
    assert "first_partial" not in parsed[1]
    assert parsed[1]["received"] is None
