"""scripts/bench_score.py: labels, mixed error rate, speakers, delays and the held-out review."""

import json

import pytest

import bench_score as score
from bench_score import UNSURE, Label


def line(start, end, text, speaker="1", language="ko", received=None):
    return {"start": start, "end": end, "speaker": speaker, "language": language, "text": text, "received": received}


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
    assert score.read_labels(path) == [Label(1.5, 2.0, "", "hi"), Label(12.0, 13.0, "B", "둘", ("둘", "two"))]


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
