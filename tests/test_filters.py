"""Hangul checks and the hallucination guard (§8.5, §8.6) with fixtures."""

import pytest

from nunchi_ears.filters import (
    collapse_loops,
    density,
    hallucination,
    hangul_ratio,
    hangul_word_share,
    listed_hangul,
    script_ok,
)


@pytest.mark.parametrize(
    "text, ratio",
    [
        ("안녕하세요", 1.0),
        ("Hello", 0.0),
        ("네, OK", 1 / 3),
        ("...!", 0.0),
        ("오늘 iPhone 샀어요", 5 / 11),
    ],
)
def test_hangul_ratio_counts_letters_only(text, ratio):
    assert hangul_ratio(text) == pytest.approx(ratio)


@pytest.mark.parametrize(
    "text, lang, ok",
    [
        ("오늘 저녁 맛있었어요", "ko", True),
        ("오늘 TV 봤어요", "ko", True),  # 5 of 7 letters
        ("오늘 Netflix 봤어요", "ko", True),  # 2 of 3 words are Korean
        ("Thank you so much", "ko", False),
        ("Thank you so much", "en", True),
        ("Teşekkür ederim", "tr", True),
        ("아버지, thank you", "en", False),
        ("아버지 맛있었어요", "tr", False),
    ],
)
def test_script_checks(text, lang, ok):
    assert script_ok(text, lang) is ok


def test_ko_needs_at_least_60_percent_hangul():
    assert script_ok("가나다abc", "ko") is False  # 50 %
    assert script_ok("가나다ab", "ko") is True  # 60 %


@pytest.mark.parametrize(
    "text, ok",
    [
        ("내일의 GIKING 갈래요", True),  # 2 of 3 words
        ("우리 W, E, K, E, N, D, S, H, O, P, P, I, N, G 가자", True),  # one letter run
        ("I really like 김치 a lot", False),  # 1 of 6 words
        ("Thank you so much", False),
        ("W E K E N D", False),
    ],
)
def test_ko_words_allow_english_loanwords(text, ok):
    assert script_ok(text, "ko") is ok


@pytest.mark.parametrize(
    "text, share",
    [
        ("", 0.0),
        ("우리 W E K 가자", 2 / 3),
        ("김치 is good", 1 / 3),
    ],
)
def test_hangul_word_share_counts_korean_words(text, share):
    assert hangul_word_share(text) == pytest.approx(share)


GOOD = {"avg_logprob": -0.3, "no_speech_prob": 0.05}


def guard(text, seconds, tokens=None, **scores):
    return hallucination(text, tokens or text.split(), seconds, **{**GOOD, **scores})


@pytest.mark.parametrize(
    "text, seconds, scores, reason",
    [
        ("오늘 저녁 정말 맛있었어요", 2.0, {}, None),
        ("Thank you so much for dinner", 2.0, {}, None),
        ("", 2.0, {}, "empty"),
        (" ... ", 2.0, {}, "empty"),
        # no-speech rule needs both conditions
        ("오늘 저녁 정말 맛있었어요", 2.0, {"no_speech_prob": 0.7, "avg_logprob": -1.2}, "silence"),
        ("오늘 저녁 정말 맛있었어요", 2.0, {"no_speech_prob": 0.7, "avg_logprob": -0.5}, None),
        ("오늘 저녁 정말 맛있었어요", 2.0, {"no_speech_prob": 0.3, "avg_logprob": -1.2}, None),
        # blocklist drops only when unsure or short
        ("시청해 주셔서 감사합니다", 2.0, {"avg_logprob": -0.8}, "blocklist"),
        ("시청해 주셔서 감사합니다", 1.2, {}, "blocklist"),
        ("시청해 주셔서 감사합니다", 2.0, {}, None),
        ("구독과 좋아요 부탁드립니다", 1.4, {}, "blocklist"),
        ("MBC 뉴스 김철수입니다", 1.4, {}, "blocklist"),
        ("Thanks for watching!", 1.4, {}, "blocklist"),
        ("Subtitles by the Amara.org community", 3.0, {"avg_logprob": -0.9}, "blocklist"),
        ("자, 이제 영상 통화하자", 2.0, {}, None),
        # too many syllables or words per second of speech
        ("가나다라마바사아자차카타파하", 0.6, {}, "rate"),
        ("가나다라마바사아자차", 1.0, {}, None),
        ("one two three four five six seven", 0.6, {}, "rate"),
        ("one two three four five", 1.0, {}, None),
        # short phrases survive only with low no-speech and either at least 0.4 s or a confident decode
        ("네", 0.5, {"no_speech_prob": 0.1}, None),
        ("감사합니다", 0.8, {"no_speech_prob": 0.3}, None),
        ("네", 0.5, {"no_speech_prob": 0.45}, "short"),
        ("네", 0.3, {"no_speech_prob": 0.1, "avg_logprob": -0.7}, "short"),
        ("네", 0.3, {"no_speech_prob": 0.1}, None),
        ("Yes.", 0.26, {"avg_logprob": -0.46}, None),
        ("네", 0.4, {"no_speech_prob": 0.1, "avg_logprob": -0.7}, None),  # 0.4 s is enough
        ("네", 0.3, {"no_speech_prob": 0.1, "avg_logprob": -0.5}, None),  # -0.5 is confident enough
        ("Rocky Nut", 0.26, {"avg_logprob": -2.03}, "short"),
        ("네", 0.3, {"no_speech_prob": 0.5}, "short"),
        ("시청해 주셔서 감사합니다", 0.3, {}, "blocklist"),
        ("네", 1.0, {"no_speech_prob": 0.45}, None),
        ("네", 0.5, {"no_speech_prob": 0.4}, "short"),
        ("네", 0.4, {"no_speech_prob": 0.1}, None),
        # every threshold is strict
        ("오늘 저녁 정말 맛있었어요", 2.0, {"no_speech_prob": 0.6, "avg_logprob": -1.2}, None),
        ("오늘 저녁 정말 맛있었어요", 2.0, {"no_speech_prob": 0.7, "avg_logprob": -1.0}, None),
        ("시청해 주셔서 감사합니다", 2.0, {"avg_logprob": -0.7}, None),
        ("시청해 주셔서 감사합니다", 1.5, {}, None),
    ],
)
def test_hallucination_guard(text, seconds, scores, reason):
    assert guard(text, seconds, **scores) == reason


@pytest.mark.parametrize(
    "text, seconds, reason",
    [
        ("Hello Yubin, how are you doing?", 1.0, None),
        ("What kind of talking you want?", 1.0, None),
        ("준비하는 중", 0.45, None),
        ("".join(chr(0xAC00 + i * 37) for i in range(10)), 0.5, None),  # exactly at the limit
        ("one two three four five six", 0.5, None),  # exactly at the limit
        ("one two three four five six seven", 0.5, "rate"),
        ("but i can see it's a little bit slow", 1.22, None),
        ("".join(chr(0xAC00 + i * 37) for i in range(40)), 1.0, "rate"),
        ("alpha bravo charlie delta echo foxtrot golf hotel india juliet "
         "kilo lima mike november oscar papa quebec romeo sierra tango", 1.0, "rate"),
    ],
)
def test_rate_limit_allows_soft_onsets(text, seconds, reason):
    assert hallucination(text, [0, 1, 2, 3], seconds, -0.2, 0.05) == reason


def test_repetition_loops_are_dropped_when_collapsing_removes_over_half():
    looped = "아 그래 그래 그래 그래 그래 그래".split()
    assert guard(" ".join(looped), 4.0) == "loop"


def test_short_repeats_and_real_text_are_kept():
    assert guard("정말 정말 맛있었어요 진짜로 오늘 저녁", 3.0) is None  # run of 2 < 3
    assert guard("네 네 네 알겠어요 내일 아침 일찍 갈게요 걱정 마세요", 4.0) is None  # removes 2 of 10


def test_collapse_handles_multi_token_runs():
    assert collapse_loops([1, 2, 1, 2, 1, 2, 3]) == [1, 2, 3]
    assert collapse_loops([5, 6, 7, 8] * 3 + [9]) == [5, 6, 7, 8, 9]
    assert collapse_loops([1, 1, 2, 2]) == [1, 1, 2, 2]
    assert collapse_loops([]) == []


def test_collapsing_exactly_half_is_not_a_loop():
    assert guard("네 네 네 네 알겠어요 진짜", 3.0) is None  # 6 tokens, 3 removed


@pytest.mark.parametrize(
    "word, terms, listed",
    [
        ("예빈", ("예빈",), True),
        ("예빈아", ("예빈",), True),
        ("김치를", ("김치",), True),
        ("김치에서", ("김치",), True),  # exactly 2 syllables past the term
        ("예빈어머니", ("예빈",), False),  # 3 syllables past the term
        ("냄새", ("김치",), False),
        ("예빈", ("Yebin",), False),  # a Latin term does not cover Hangul
    ],
)
def test_listed_hangul_allows_at_most_two_trailing_syllables(word, terms, listed):
    assert listed_hangul(word, terms) is listed


@pytest.mark.parametrize(
    "text, lang, terms, ok",
    [
        ("Yebin, can you pass me the 김치 please?", "en", ("김치",), True),
        ("Yebin, 예빈아, dinner is ready", "en", ("예빈",), True),
        ("Yebin, 김치를 please", "en", ("김치",), True),
        ("Yebin, 김치먹자요", "en", ("김치",), False),  # 3 syllables past the term
        ("Yebin, 냄새", "en", (), False),
        ("Yebin, 냄새", "en", ("김치",), False),
        ("냄새", "en", ("냄새",), False),  # listed Hangul only: no Latin word
        ("NEMSEE coming from the kitchen", "en", ("냄새",), True),  # no Hangul passes as before
        ("예빈아, 밥 먹었어?", "ko", ("예빈",), True),  # Korean is unchanged
    ],
)
def test_script_ok_allows_only_listed_hangul_in_other_languages(text, lang, terms, ok):
    assert script_ok(text, lang, terms) is ok


def test_density_ignores_punctuation_and_apostrophes():
    assert density("I'm the one that", 8.0) == pytest.approx(0.625)  # i, e, o+e, a


def test_density_counts_hangul_syllables():
    value = density("근데..", 2.62)
    assert value == pytest.approx(2 / 2.62)
    assert round(value, 2) == 0.76


def test_repeated_runs_count_once():
    sentence = "If you are the best person"
    assert density((sentence + " ") * 3, 1.0) == density(sentence, 1.0)
    assert density("no no no", 1.0) == density("no", 1.0)
    assert density("Yes. yes, YES!", 1.0) == density("yes", 1.0)


def test_repeated_runs_longer_than_the_limit_count_twice():
    seven = "one two three four five six seven"
    assert density(seven + " " + seven, 1.0) == pytest.approx(2 * density(seven, 1.0))


@pytest.mark.parametrize(
    "text, units",
    [
        ("Teşekkür ederim", 6),
        ("ışık", 2),
        ("Görüşürüz", 4),
        ("ÇOK GÜZEL", 3),
    ],
)
def test_density_counts_turkish_vowel_groups(text, units):
    assert density(text, 1.0) == pytest.approx(units)


@pytest.mark.parametrize(
    "text, units",
    [
        ("3 kids in 2026", 4),
        ("12 34", 2),
        ("오늘 iPhone 샀어요", 8),
    ],
)
def test_density_counts_digits_and_korean_with_english(text, units):
    assert density(text, 1.0) == pytest.approx(units)


@pytest.mark.parametrize("text", ["", "..."])
def test_density_of_empty_text_is_zero(text):
    assert density(text, 2.0) == 0.0


def test_density_divides_by_seconds():
    assert density("근데", 2.0) == pytest.approx(1.0)
    assert density("근데", 4.0) == pytest.approx(0.5)
