"""Final-decode language policy (§8.5) with a scripted fake Whisper."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from nunchi_ears import asr as asr_module
from nunchi_ears.asr import (
    Hypothesis,
    LinePiece,
    Transcript,
    WhisperASR,
    cut_repeat,
    line_flag,
    split_line,
    token_cap,
    transcribe,
    transcribe_line,
    transcribe_partial,
    window_frames,
)

KO = Hypothesis("오늘 저녁 맛있었어요", ("오늘", "저녁", "맛있었어요"), "ko", -0.2, 0.01, 1.2)
EN = Hypothesis("Dinner was great", ("Dinner", "was", "great"), "en", -0.3, 0.01, 1.1)


class FakeTokenizer:
    """Token strings back to text, like the real tokenizer's decode."""

    def decode(self, tokens):
        return " ".join(map(str, tokens))


class FakeASR:
    """encode() records the window size too; decode() answers from a script keyed by (language, temperature)."""

    def __init__(self, probs, script):
        self.probs, self.script = probs, script
        self.encodes, self.decodes, self.windows = [], [], []
        self.tokenizer = FakeTokenizer()

    def encode(self, audio, full=False, min_s=asr_module.MIN_CTX_S):
        self.encodes.append(full)
        self.windows.append(min_s)
        return "features"

    def language_probs(self, features, languages):
        assert features == "features"
        return {lang: self.probs[lang] for lang in languages}

    def decode(self, features, language, temperature, max_tokens=None):
        assert features == "features"
        self.decodes.append((language, temperature, max_tokens))
        return self.script.get((language, temperature)) or self.script[language]


SR = 16000


class LineASR:
    """Answers by audio length: lines maps a sample count (or "full", the 30 s window) to
    (language probabilities, {language: Hypothesis})."""

    def __init__(self, lines):
        self.lines, self.encodes, self.decodes = lines, [], []
        self.tokenizer = FakeTokenizer()

    def encode(self, audio, full=False, min_s=asr_module.MIN_CTX_S):
        self.encodes.append((len(audio), full, min_s))
        return "full" if full else len(audio)

    def language_probs(self, features, languages):
        probs = self.lines[features][0]
        return {lang: probs.get(lang, 0.0) for lang in languages}

    def decode(self, features, language, temperature, max_tokens=None):
        self.decodes.append((features, language, temperature, max_tokens))
        return self.lines[features][1][language]


def hyp(text, language, logprob=-0.3):
    return Hypothesis(text, tuple(text.split()), language, logprob, 0.01, 1.2)


def capped(seconds, language="en"):
    return Hypothesis("", tuple(f"w{i}" for i in range(token_cap(seconds))), language, -0.3, 0.01, 1.2, True)


def line_map(*entries):
    """{int(seconds * SR): (language probabilities, {language: Hypothesis})} from (seconds, probs, script) triples."""
    return {int(seconds * SR): (probs, script) for seconds, probs, script in entries}


def capped_split_lines(first_piece, second_piece):
    """An 8 s capped line whose two split pieces are answered by the given hypotheses."""
    return line_map(
        (8.0, {"en": 0.95, "ko": 0.05}, {"en": capped(7.5)}),
        (3.5, {"en": 1.0}, {"en": first_piece}),
        (4.5, {"ko": 1.0}, {"ko": second_piece}),
    )


def capped_retry_lines(seconds, speech_seconds):
    """A capped line and its full-window answer, keyed by the audio length of `seconds`."""
    return {**line_map((seconds, {"en": 0.95, "ko": 0.05}, {"en": capped(speech_seconds)})),
            "full": ({"en": 0.95, "ko": 0.05}, {"en": hyp("Dinner was great", "en")})}


def run_split(asr, audio, speech_seconds=7.5, **kwargs):
    """A line with the standard 0.5 s pause at 3.5 s."""
    return transcribe_line(asr, audio, speech_seconds, ("ko", "en"),
                           speech_runs=((0.25, 3.25), (3.75, 7.75)), **kwargs)


def capped_split_run(first_piece, second_piece):
    """Run the standard split over a capped line: (pieces, asr)."""
    audio = np.zeros(8 * SR, np.float32)
    asr = LineASR(capped_split_lines(first_piece, second_piece))
    return run_split(asr, audio), asr


def test_confident_long_speech_decodes_once_with_one_encoder_pass():
    asr = FakeASR({"ko": 0.95, "en": 0.05}, {"ko": KO, "en": EN})

    hyp, prob, retried = transcribe(asr, "audio", 2.0, ("ko", "en"))

    assert hyp == KO and prob == pytest.approx(0.95) and not retried
    assert asr.encodes == [False] and asr.decodes == [("ko", 0.0, 40)]


def test_uncertain_language_decodes_both_and_keeps_the_clearly_better_decode():
    asr = FakeASR({"ko": 0.6, "en": 0.4}, {"ko": KO._replace(avg_logprob=-0.8), "en": EN})

    hyp, prob, _ = transcribe(asr, "audio", 2.0, ("ko", "en"))

    assert hyp.language == "en" and prob == pytest.approx(0.4)
    assert asr.encodes == [False] and sorted(asr.decodes) == [("en", 0.0, 40), ("ko", 0.0, 40)]


def test_speech_under_1_s_always_decodes_both():
    asr = FakeASR({"ko": 0.99, "en": 0.01}, {"ko": KO, "en": EN._replace(avg_logprob=-0.9)})

    hyp, _, _ = transcribe(asr, "audio", 0.8, ("ko", "en"))

    assert hyp == KO and len(asr.decodes) == 2


ANIYO = Hypothesis("아니, 괜찮아.", ("아니,", "괜찮아."), "ko", -0.6, 0.02, 1.0)
ANNIE = Hypothesis("Annie, Quentana.", ("Annie,", "Quentana."), "en", -0.45, 0.02, 1.0)


def test_a_short_korean_phrase_is_not_swapped_for_an_english_transliteration():
    asr = FakeASR({"ko": 0.9, "en": 0.1}, {"ko": ANIYO, "en": ANNIE})

    hyp, _, _ = transcribe(asr, "audio", 0.8, ("ko", "en"))

    assert hyp == ANIYO


def test_the_speakers_language_history_tips_a_close_call():
    close = FakeASR({"ko": 0.5, "en": 0.5}, {"ko": ANIYO._replace(avg_logprob=-0.5), "en": ANNIE})

    assert transcribe(close, "audio", 0.8, ("ko", "en")).hypothesis.language == "en"
    assert transcribe(close, "audio", 0.8, ("ko", "en"), prior={"ko": 1.0, "en": 0.0}).hypothesis.language == "ko"


def test_clearly_english_speech_still_wins_over_a_korean_history():
    asr = FakeASR({"ko": 0.3, "en": 0.7}, {"ko": KO._replace(avg_logprob=-1.2), "en": EN._replace(avg_logprob=-0.2)})

    hyp, _, _ = transcribe(asr, "audio", 0.8, ("ko", "en"), prior={"ko": 1.0, "en": 0.0})

    assert hyp.language == "en"


def test_dual_decode_skips_a_candidate_with_the_wrong_script():
    hangul_as_en = EN._replace(text=KO.text, tokens=KO.tokens, avg_logprob=-0.05)
    asr = FakeASR({"ko": 0.55, "en": 0.45}, {"ko": KO, "en": hangul_as_en})

    hyp, _, _ = transcribe(asr, "audio", 2.0, ("ko", "en"))

    assert hyp == KO


def test_confident_decode_with_the_wrong_script_falls_back_to_the_second_language():
    asr = FakeASR({"ko": 0.9, "en": 0.1}, {"ko": KO._replace(text="Thank you", tokens=("Thank", "you")), "en": EN})

    hyp, prob, _ = transcribe(asr, "audio", 2.0, ("ko", "en"))

    assert hyp == EN and prob == pytest.approx(0.1)


def test_no_candidate_with_the_right_script_gives_nothing():
    asr = FakeASR({"ko": 0.9, "en": 0.1},
                  {"ko": KO._replace(text="Thank you", tokens=("Thank", "you")),
                   "en": EN._replace(text="네", tokens=("네",))})

    hyp, prob, retried = transcribe(asr, "audio", 2.0, ("ko", "en"))

    assert (hyp, prob) == (None, 0.0) and not retried


def test_speaker_prior_weighs_in_at_0_15():
    asr = FakeASR({"ko": 0.85, "en": 0.15}, {"ko": KO, "en": EN})

    _, prob, _ = transcribe(asr, "audio", 2.0, ("ko", "en"), prior={"ko": 0.0, "en": 1.0})

    # 0.85 * 0.85 + 0.15 * 0 = 0.7225 < 0.8: uncertain now, so both are decoded
    assert prob == pytest.approx(0.7225)
    assert len(asr.decodes) == 2


def test_poor_decode_retries_at_temperature_0_4():
    looping = KO._replace(compression_ratio=2.6)
    unsure = KO._replace(avg_logprob=-1.2)
    retry = KO._replace(text="다시 해 봤어요", tokens=("다시", "해", "봤어요"))
    for first in (looping, unsure):
        asr = FakeASR({"ko": 0.95, "en": 0.05}, {("ko", 0.0): first, ("ko", 0.4): retry})

        hyp, _, _ = transcribe(asr, "audio", 2.0, ("ko", "en"))

        assert hyp == retry._replace(unsure=True) and asr.decodes == [("ko", 0.0, 40), ("ko", 0.4, 40)]


def test_no_retry_when_the_audio_is_silence():
    silent = KO._replace(avg_logprob=-1.2, no_speech_prob=0.7)
    asr = FakeASR({"ko": 0.95, "en": 0.05}, {"ko": silent})

    transcribe(asr, "audio", 2.0, ("ko", "en"))

    assert asr.decodes == [("ko", 0.0, 40)]


def test_single_language_never_dual_decodes():
    asr = FakeASR({"ko": 1.0}, {"ko": KO})

    hyp, _, _ = transcribe(asr, "audio", 0.5, ("ko",))

    assert hyp == KO and asr.decodes == [("ko", 0.0, 17)]


def test_partial_detects_then_reuses_the_locked_language():
    asr = FakeASR({"ko": 0.3, "en": 0.7}, {"ko": KO, "en": EN})

    first = transcribe_partial(asr, "audio", ("ko", "en"), locked=None)
    second = transcribe_partial(asr, "audio", ("ko", "en"), locked="ko")

    assert (first.language, second.language) == ("en", "ko")
    assert asr.decodes == [("en", 0.0, 10), ("ko", 0.0, 10)]


def test_partial_with_the_wrong_script_keeps_the_language_but_no_text():
    asr = FakeASR({"ko": 0.9, "en": 0.1}, {"ko": KO._replace(text="Thank you", tokens=("Thank", "you"))})

    hyp = transcribe_partial(asr, "audio", ("ko", "en"), locked=None)

    assert hyp.language == "ko" and hyp.text == ""


def test_partial_is_abandoned_after_the_encoder_when_a_final_waits():
    asr = FakeASR({"ko": 0.9, "en": 0.1}, {"ko": KO})

    assert transcribe_partial(asr, "audio", ("ko", "en"), locked="ko", abandon=lambda: True) is None
    assert asr.encodes == [False] and asr.decodes == []


def test_prior_mixes_into_every_language():
    asr = FakeASR({"ko": 0.9, "en": 0.1}, {"ko": KO, "en": EN})

    _, prob, _ = transcribe(asr, "audio", 2.0, ("ko", "en"), prior={"ko": 0.5, "en": 0.5})

    assert prob == pytest.approx(0.85 * 0.9 + 0.15 * 0.5)


def test_exactly_0_8_and_exactly_1_s_count_as_sure_and_long():
    asr = FakeASR({"ko": 0.8, "en": 0.2}, {"ko": KO, "en": EN})

    transcribe(asr, "audio", 1.0, ("ko", "en"))

    assert asr.decodes == [("ko", 0.0, 25)]


@pytest.mark.parametrize(
    "first, retries",
    [
        (KO._replace(compression_ratio=2.4), False),
        (KO._replace(avg_logprob=-1.0), False),
        (KO._replace(avg_logprob=-1.2, no_speech_prob=0.6), True),
    ],
)
def test_retry_thresholds_are_strict(first, retries):
    asr = FakeASR({"ko": 0.95, "en": 0.05}, {("ko", 0.0): first, ("ko", 0.4): KO})

    transcribe(asr, "audio", 2.0, ("ko", "en"))

    assert len(asr.decodes) == (2 if retries else 1)


@pytest.mark.parametrize(
    "tokens, cut",
    [
        ((1, 2, 3, 1, 2, 3, 1, 2), (1, 2, 3)),
        ((5, 5, 5), (5,)),
        ((1, 2, 3, 4), (1, 2, 3, 4)),
        ((), ()),
    ],
)
def test_cut_repeat_keeps_one_copy_of_a_repeated_sentence(tokens, cut):
    assert cut_repeat(tokens) == cut


def test_token_cap_is_15_tokens_per_second_plus_10():
    assert token_cap(2.0) == 40


def test_transcribe_caps_the_first_decode_on_the_trimmed_window():
    asr = FakeASR({"ko": 0.95, "en": 0.05}, {"ko": KO})

    hyp, prob, retried = transcribe(asr, "audio", 2.0, ("ko", "en"))

    assert hyp == KO and prob == pytest.approx(0.95) and not retried
    assert asr.encodes == [False] and asr.decodes == [("ko", 0.0, 40)]


def test_a_capped_decode_with_1_s_of_speech_is_redone_with_the_full_window():
    long = KO._replace(tokens=tuple(f"말{i}" for i in range(token_cap(2.0))))  # distinct words: no repeat
    asr = FakeASR({"ko": 0.95, "en": 0.05}, {"ko": long})

    _, _, retried = transcribe(asr, "audio", 2.0, ("ko", "en"))

    assert retried and asr.encodes == [False, True]
    assert asr.decodes == [("ko", 0.0, 40), ("ko", 0.0, None)]


def test_a_repeat_up_to_the_cap_that_cuts_cleanly_is_not_redone():
    repeated = KO._replace(tokens=KO.tokens * 14)  # 42 tokens: the sentence 14 times, at the cap

    hyp, _, retried = transcribe(FakeASR({"ko": 0.95, "en": 0.05}, {"ko": repeated}), "audio", 2.0, ("ko", "en"))

    assert hyp.tokens == KO.tokens and not hyp.capped and not retried


def test_a_capped_decode_under_1_s_of_speech_is_not_redone():
    long = KO._replace(tokens=tuple(f"말{i}" for i in range(token_cap(0.8))))
    asr = FakeASR({"ko": 1.0}, {"ko": long})

    hyp, _, retried = transcribe(asr, "audio", 0.8, ("ko",))

    assert hyp.capped and not retried and asr.encodes == [False]


def test_the_retry_log_names_the_reason_and_a_collapsed_loop_is_not_redone(caplog):
    caplog.set_level(logging.INFO, logger="nunchi_ears.asr")
    capped = KO._replace(tokens=tuple(f"말{i}" for i in range(token_cap(2.0))))
    transcribe(FakeASR({"ko": 0.95, "en": 0.05}, {"ko": capped}), "audio", 2.0, ("ko", "en"))

    assert any("hit the token cap" in record.getMessage() for record in caplog.records)

    caplog.clear()
    looping = KO._replace(tokens=("말0",) + ("가", "나") * 8)
    _, _, retried = transcribe(FakeASR({"ko": 0.95, "en": 0.05}, {"ko": looping}), "audio", 2.0, ("ko", "en"))

    assert not retried and not caplog.records


def test_a_clean_decode_is_not_redone():
    asr = FakeASR({"ko": 0.95, "en": 0.05}, {"ko": KO})

    hyp, _, retried = transcribe(asr, "audio", 2.0, ("ko", "en"))

    assert not hyp.capped and not retried and asr.encodes == [False]


def test_partial_caps_its_decode_and_cuts_a_repeated_sentence():
    repeated = KO._replace(tokens=KO.tokens * 2, text=KO.text * 2)
    asr = FakeASR({"ko": 1.0}, {"ko": repeated})

    hyp = transcribe_partial(asr, "audio", ("ko",), locked="ko")

    assert asr.decodes == [("ko", 0.0, 10)]
    assert hyp.tokens == KO.tokens and hyp.text == KO.text


def test_features_as_given_skips_the_encoder_only_for_matching_features(monkeypatch):
    calls = []
    monkeypatch.setattr(asr_module, "_original_features", lambda self, mel: calls.append(mel) or "re-encoded")
    fake = SimpleNamespace(model=SimpleNamespace(dims=SimpleNamespace(n_audio_state=4)))
    given = SimpleNamespace(shape=(75, 4))
    other = SimpleNamespace(shape=(75, 80))

    assert asr_module._features_as_given(fake, given) is given
    assert asr_module._features_as_given(fake, other) == "re-encoded"
    assert calls == [other]


def test_the_decoder_patch_is_installed_on_import():
    import mlx_whisper.decoding as decoding

    assert decoding.DecodingTask._get_audio_features is asr_module._features_as_given


@pytest.mark.parametrize("seconds, frames", [(0.5, 800), (7.0, 800), (7.5, 850), (10.0, 1100), (40.0, 3000)])
def test_window_frames_is_the_audio_plus_1_s_at_least_8_s_at_most_30_s(seconds, frames):
    assert window_frames(int(seconds * 16000)) == frames


def test_window_frames_are_even_for_the_stride_2_encoder():
    assert window_frames(int(7.505 * 16000)) == 850


def test_exactly_1_s_of_speech_is_long_enough_to_redo():
    long = KO._replace(tokens=tuple(f"말{i}" for i in range(token_cap(1.0))))
    asr = FakeASR({"ko": 0.95, "en": 0.05}, {"ko": long})

    _, _, retried = transcribe(asr, "audio", 1.0, ("ko",))

    assert retried


def test_unloop_cuts_a_repeat_of_the_whole_sentence_and_a_loop_at_the_end():
    from nunchi_ears.asr import unloop

    sentence = ("오늘", "저녁", "맛있었어요")
    assert unloop(sentence * 3) == sentence
    tail_loop = ("I", "really", "love", "it.", "I", "will", "bring...") + ("I", "will", "bring...") * 10
    assert unloop(tail_loop) == ("I", "really", "love", "it.", "I", "will", "bring...")


def test_a_decode_that_loops_at_a_mid_word_cut_is_not_redone():
    looped = KO._replace(tokens=("말0", "말1") + ("가", "나", "다") * 20)

    hyp, _, retried = transcribe(FakeASR({"ko": 0.95, "en": 0.05}, {"ko": looped}), "audio", 4.0, ("ko", "en"))

    assert hyp.tokens == ("말0", "말1", "가", "나", "다") and not hyp.capped and not retried


def test_decode_sends_no_prompt_and_keeps_whisper_no_speech(monkeypatch):
    options = []

    def fake_decode(model, features, decoding_options):
        options.append(decoding_options)
        return SimpleNamespace(text="Yebin", tokens=(1,), avg_logprob=-0.2, no_speech_prob=0.1,
                               compression_ratio=1.0)

    monkeypatch.setattr(asr_module, "decode", fake_decode)
    asr = WhisperASR.__new__(WhisperASR)
    asr.model = None

    hyp = asr.decode("features", "en", 0.0)

    assert options[0].prompt is None
    assert hyp.no_speech_prob == 0.1


def test_a_partial_with_a_listed_hangul_word_is_kept():
    text = "Dinner was 김치"
    asr = FakeASR({"en": 0.95, "ko": 0.05},
                  {"en": Hypothesis(text, tuple(text.split()), "en", -0.2, 0.01, 1.0)})

    hyp = transcribe_partial(asr, "audio", ("en",), locked="en", terms=("김치",))

    assert hyp.text == text


def test_a_final_with_1_2_s_of_speech_is_encoded_on_the_16_s_window():
    asr = FakeASR({"ko": 0.95, "en": 0.05}, {"ko": KO})

    transcribe(asr, "audio", 1.2, ("ko", "en"))

    assert asr.windows == [16.0]


@pytest.mark.parametrize("speech_seconds", [1.5, 4.0])
def test_a_final_with_1_5_s_or_more_of_speech_keeps_the_8_s_window(speech_seconds):
    asr = FakeASR({"ko": 0.95, "en": 0.05}, {"ko": KO})

    transcribe(asr, "audio", speech_seconds, ("ko", "en"))

    assert asr.windows == [8.0]


def test_a_capped_short_final_still_gets_the_full_window_retry():
    asr = FakeASR({"ko": 0.95, "en": 0.05},
                  {"ko": KO._replace(tokens=tuple(f"말{i}" for i in range(token_cap(1.2))))})

    _, _, retried = transcribe(asr, "audio", 1.2, ("ko", "en"))

    assert asr.windows[0] == 16.0
    assert retried and asr.encodes == [False, True]


def test_partials_keep_the_8_s_window():
    asr = FakeASR({"ko": 0.95, "en": 0.05}, {"ko": KO})

    transcribe_partial(asr, "audio", ("ko", "en"), locked=None)

    assert asr.windows == [8.0]


@pytest.mark.parametrize("seconds, frames", [(1.0, 1600), (20.0, 2100), (40.0, 3000)])
def test_window_frames_with_a_16_s_minimum(seconds, frames):
    assert window_frames(int(seconds * 16000), min_s=16.0) == frames


def test_line_flag_names_each_reason():
    assert line_flag(None, 8.0) == "no_text"
    assert line_flag(capped(8.0), 8.0) == "capped"
    assert line_flag(hyp("네", "ko")._replace(unsure=True), 8.0) == "unsure"
    assert line_flag(hyp("the one that", "en"), 8.0) == "density"


def test_line_flag_keeps_a_dense_line_and_never_flags_under_2_s():
    assert line_flag(hyp("오늘 저녁 정말 맛있었어요", "ko"), 2.0) is None
    assert line_flag(None, 1.5) is None
    assert line_flag(hyp("the", "en"), 2.0) == "density"


def test_capped_outranks_a_sparse_line():
    assert line_flag(capped(8.0)._replace(text="the"), 8.0) == "capped"


def test_unsure_when_the_temperature_0_decode_looks_poor():
    for bad in (hyp("네", "ko", logprob=-1.2), hyp("네", "ko")._replace(compression_ratio=2.6)):
        asr = LineASR({"f": ({"ko": 1.0}, {"ko": bad})})

        assert asr_module.decode_with_fallback(asr, "f", "ko").unsure


def test_unsure_is_kept_when_silence_skips_the_retry():
    asr = LineASR({"f": ({"ko": 1.0}, {"ko": hyp("네", "ko", logprob=-1.2)._replace(no_speech_prob=0.7)})})

    result = asr_module.decode_with_fallback(asr, "f", "ko")

    assert result.unsure and len(asr.decodes) == 1


def test_a_sure_decode_is_not_unsure():
    asr = LineASR({"f": ({"ko": 1.0}, {"ko": hyp("네", "ko")})})

    assert not asr_module.decode_with_fallback(asr, "f", "ko").unsure


def test_split_line_cuts_the_two_longest_pauses_only():
    runs = [(0.0, 1.0), (1.5, 2.5), (4.0, 5.0), (5.25, 6.25)]

    assert split_line(runs, 10.0) == [(0.0, 1.25, 1.0), (1.25, 3.25, 1.0), (3.25, 10.0, 2.25)]


def test_split_line_ranks_pauses_by_their_length_not_by_the_run_before_them():
    runs = [(0.0, 3.0), (3.25, 4.25), (4.75, 5.75), (6.125, 8.0)]  # a 0.25 s pause after the long first run

    assert split_line(runs, 8.5) == [(0.0, 4.5, 4.25), (4.5, 5.9375, 1.0), (5.9375, 8.5, 1.875)]


def test_split_line_ignores_pauses_under_0_15_s():
    assert split_line([(0.0, 3.0), (3.1, 6.0)], 6.0) == []


def test_split_line_does_not_leave_a_short_first_piece():
    assert split_line([(0.0, 0.5), (1.0, 3.0)], 3.0) == []


def test_split_line_does_not_leave_a_short_last_piece():
    assert split_line([(0.0, 2.0), (2.5, 3.0)], 3.0) == []


def test_split_line_keeps_a_short_middle_run_with_a_neighbour():
    runs = [(0.0, 2.0), (2.6, 2.8), (3.0, 5.0)]

    assert split_line(runs, 5.0) == [(0.0, 2.3, 2.0), (2.3, 5.0, 2.4)]


def test_split_line_without_pauses_gives_no_pieces():
    assert split_line([(0.0, 5.0)], 5.0) == []
    assert split_line([], 5.0) == []


def test_split_line_makes_at_most_three_pieces():
    runs = [(0.0, 0.5), (1.5, 2.0), (3.0, 3.5), (4.5, 5.0), (6.0, 6.5)]

    assert len(split_line(runs, 8.0)) == 3


def test_flag_is_measured_before_the_guard_and_the_pieces_are_decoded_apart():
    audio = np.zeros(8 * SR, np.float32)
    lines = line_map(
        (8.0, {"ko": 0.9, "en": 0.1},
         {"ko": hyp("Thank you so much", "ko"), "en": hyp("고마워요 정말 고마워요", "en")}),
        (3.5, {"en": 1.0}, {"en": hyp("Thank you so much", "en")}),
        (4.5, {"ko": 1.0}, {"ko": hyp("고마워요 정말 고마워요", "ko")}),
    )
    asr = LineASR(lines)

    pieces = run_split(asr, audio)

    assert [(p.transcript.hypothesis.language, p.offset, p.speech_seconds, p.flag, p.split) for p in pieces] == [
        ("en", 0.0, 3.0, "no_text", True),
        ("ko", 3.5, 4.0, "no_text", True),
    ]


def test_a_capped_line_keeps_the_surviving_piece_and_skips_the_full_window():
    pieces, asr = capped_split_run(hyp("...", "en"), hyp("고마워요 정말", "ko"))

    assert len(pieces) == 1 and pieces[0].offset == 3.5 and pieces[0].split
    assert not any(full for _, full, _ in asr.encodes)


def test_an_unsure_line_is_split_and_its_pieces_accepted():
    audio = np.zeros(8 * SR, np.float32)
    lines = line_map(
        (8.0, {"ko": 0.95, "en": 0.05}, {"ko": hyp("오늘 저녁", "ko", logprob=-1.2)}),
        (3.5, {"ko": 1.0}, {"ko": hyp("오늘 저녁", "ko")}),
        (4.5, {"ko": 1.0}, {"ko": hyp("맛있었어요", "ko")}),
    )
    asr = LineASR(lines)

    pieces = run_split(asr, audio)

    assert len(pieces) == 2 and all(p.flag == "unsure" and p.split for p in pieces)


def test_a_density_flag_without_a_language_change_keeps_the_whole_line():
    audio = np.zeros(8 * SR, np.float32)
    first = hyp("the one that", "en")
    lines = line_map(
        (8.0, {"en": 0.95, "ko": 0.05}, {"en": first}),
        (3.5, {"en": 1.0}, {"en": hyp("yes sir", "en")}),
        (4.5, {"en": 1.0}, {"en": hyp("okay then", "en")}),
    )
    asr = LineASR(lines)

    pieces = run_split(asr, audio)

    assert pieces == [LinePiece(Transcript(first, 0.95, False), 7.5, 0.0, "density", False)]


def test_a_density_flag_with_a_language_change_is_split():
    audio = np.zeros(8 * SR, np.float32)
    lines = line_map(
        (8.0, {"en": 0.95, "ko": 0.05}, {"en": hyp("the one that", "en")}),
        (3.5, {"en": 1.0}, {"en": hyp("yes sir", "en")}),
        (4.5, {"ko": 1.0}, {"ko": hyp("고마워요", "ko")}),
    )
    asr = LineASR(lines)

    pieces = run_split(asr, audio)

    assert [p.transcript.hypothesis.language for p in pieces] == ["en", "ko"]
    assert all(p.flag == "density" and p.split for p in pieces)


def test_a_capped_split_line_is_not_redone_on_the_full_window():
    pieces, asr = capped_split_run(hyp("Dinner was great", "en"), hyp("맛있었어요", "ko"))

    assert len(pieces) == 2 and not any(full for _, full, _ in asr.encodes)


def test_a_capped_line_under_2_s_is_not_flagged_and_is_retried():
    audio = np.zeros(2 * SR, np.float32)
    asr = LineASR(capped_retry_lines(2.0, 1.5))

    pieces = transcribe_line(asr, audio, 1.5, ("ko", "en"), speech_runs=((0.25, 1.75),))

    assert len(pieces) == 1 and pieces[0].flag is None and not pieces[0].split
    assert pieces[0].transcript.retried
    assert asr.encodes[-1] == (len(audio), True, asr_module.MIN_CTX_S)


def test_a_capped_line_without_a_pause_is_flagged_and_retried():
    audio = np.zeros(8 * SR, np.float32)
    asr = LineASR(capped_retry_lines(8.0, 7.5))

    pieces = transcribe_line(asr, audio, 7.5, ("ko", "en"), speech_runs=((0.25, 7.75),))

    assert len(pieces) == 1 and pieces[0].flag == "capped" and not pieces[0].split
    assert pieces[0].transcript.retried and asr.encodes[-1][1]


def test_a_missing_first_transcript_with_every_piece_dropped_gives_one_empty_piece():
    audio = np.zeros(8 * SR, np.float32)
    lines = line_map(
        (8.0, {"ko": 0.9, "en": 0.1}, {"ko": hyp("Thank you", "ko"), "en": hyp("고마워", "en")}),
        (3.5, {"en": 1.0}, {"en": hyp("...", "en")}),
        (4.5, {"en": 1.0}, {"en": hyp("...", "en")}),
    )
    asr = LineASR(lines)

    pieces = run_split(asr, audio)

    assert pieces == [LinePiece(Transcript(None, 0.0, False), 7.5, 0.0, "no_text", False)]


def test_abandon_stops_after_the_first_piece_and_never_retries_the_line():
    audio = np.zeros(8 * SR, np.float32)
    asr = LineASR(capped_split_lines(hyp("Dinner was great", "en"), hyp("맛있었어요", "ko")))

    pieces = run_split(asr, audio, abandon=lambda: len(asr.encodes) >= 2)

    assert len(asr.encodes) == 2 and len(pieces) == 1
    assert pieces[0].transcript.hypothesis.capped and not pieces[0].transcript.retried
    assert not pieces[0].split and not any(full for _, full, _ in asr.encodes)


def test_lines_without_runs_take_the_transcribe_path():
    audio = np.zeros(8 * SR, np.float32)
    script = {**line_map((8.0, {"en": 0.95, "ko": 0.05}, {"en": capped(7.5)})),
              "full": ({"en": 0.95, "ko": 0.05}, {"en": hyp("Dinner was great", "en")})}
    first, second = LineASR(script), LineASR(script)

    pieces = transcribe_line(first, audio, 7.5, ("ko", "en"), speech_runs=())
    transcript = transcribe(second, audio, 7.5, ("ko", "en"))

    assert pieces == [LinePiece(transcript, 7.5, 0.0)]
    assert first.encodes == second.encodes and first.decodes == second.decodes


def test_a_piece_uses_the_8_s_window_and_its_own_cap_prior_and_terms():
    audio = np.zeros(8 * SR, np.float32)
    kimchi = hyp("Dinner was 김치", "en")
    lines = line_map(
        (8.0, {"en": 0.95, "ko": 0.05}, {"en": capped(2.0)}),
        (2.125, {"ko": 0.5, "en": 0.5}, {"en": kimchi, "ko": hyp("저녁 김치", "ko")}),
        (5.875, {"en": 1.0}, {"en": hyp("Okay then", "en")}),
    )
    asr = LineASR(lines)

    pieces = transcribe_line(asr, audio, 2.0, ("ko", "en"), prior={"en": 1.0}, terms=("김치",),
                             speech_runs=((0.25, 1.25), (3.0, 4.0)))

    assert pieces[0].speech_seconds == 1.0
    assert (int(2.125 * SR), False, asr_module.MIN_CTX_S) in asr.encodes
    assert (int(2.125 * SR), "en", 0.0, token_cap(1.0)) in asr.decodes
    assert pieces[0].transcript.hypothesis.text == "Dinner was 김치"


def test_piece_text_is_stripped():
    audio = np.zeros(8 * SR, np.float32)
    padded = Hypothesis(" Hello there friend", (" Hello there friend",), "en", -0.3, 0.01, 1.2)
    lines = line_map(
        (8.0, {"en": 0.95, "ko": 0.05}, {"en": capped(7.5)}),
        (3.5, {"en": 1.0}, {"en": padded}),
        (4.5, {"en": 1.0}, {"en": hyp("Okay then", "en")}),
    )
    asr = LineASR(lines)

    pieces = run_split(asr, audio)

    assert pieces[0].transcript.hypothesis.text == "Hello there friend"


def test_an_accepted_split_logs_one_info_line(caplog):
    caplog.set_level(logging.INFO, logger="nunchi_ears.asr")
    audio = np.zeros(8 * SR, np.float32)
    lines = line_map(
        (8.0, {"ko": 0.9, "en": 0.1},
         {"ko": hyp("Thank you so much", "ko"), "en": hyp("고마워요 정말 고마워요", "en")}),
        (3.5, {"en": 1.0}, {"en": hyp("Thank you so much", "en")}),
        (4.5, {"ko": 1.0}, {"ko": hyp("고마워요 정말 고마워요", "ko")}),
    )
    asr = LineASR(lines)

    run_split(asr, audio)

    assert [record.getMessage() for record in caplog.records] == ["split x2 (en, ko), flagged no_text"]


def test_density_exactly_at_the_threshold_is_not_flagged():
    assert line_flag(hyp("the one that", "en"), 2.0) is None
    assert line_flag(hyp("the one that", "en"), 2.5) == "density"


def test_a_pause_exactly_at_the_split_threshold_is_cut(monkeypatch):
    # Real VAD pauses are multiples of 32 ms, so 0.15 itself cannot be hit exactly in floating point.
    monkeypatch.setattr(asr_module, "SPLIT_PAUSE_S", 0.25)

    assert len(split_line([(0.0, 2.0), (2.25, 4.0)], 4.0)) == 2


def test_a_piece_of_exactly_1_s_of_audio_is_kept():
    assert split_line([(0.0, 0.75), (1.25, 3.0)], 3.0) == [(0.0, 1.0, 0.75), (1.0, 3.0, 1.75)]


def test_a_piece_with_the_wrong_script_in_every_language_is_dropped(caplog):
    caplog.set_level(logging.DEBUG, logger="nunchi_ears.asr")
    audio = np.zeros(8 * SR, np.float32)
    lines = line_map(
        (8.0, {"en": 0.95, "ko": 0.05}, {"en": capped(7.5)}),
        (3.5, {"ko": 0.9, "en": 0.1},
         {"ko": hyp("Thank you so much", "ko"), "en": hyp("고마워요", "en")}),
        (4.5, {"ko": 1.0}, {"ko": hyp("고마워요 정말 고마워요", "ko")}),
    )
    asr = LineASR(lines)

    pieces = run_split(asr, audio)

    assert len(pieces) == 1 and pieces[0].offset == 3.5
    assert "split piece dropped (script): None" in [record.getMessage() for record in caplog.records]


def test_a_piece_dropped_for_empty_text_is_logged(caplog):
    caplog.set_level(logging.DEBUG, logger="nunchi_ears.asr")

    capped_split_run(hyp("...", "en"), hyp("고마워요", "ko"))

    assert "split piece dropped (empty): '...'" in [record.getMessage() for record in caplog.records]


def test_pieces_are_never_marked_retried():
    pieces, _ = capped_split_run(hyp("Dinner was great", "en"), hyp("맛있었어요", "ko"))

    assert len(pieces) == 2 and all(not piece.transcript.retried for piece in pieces)


def test_a_capped_line_with_every_piece_dropped_falls_back_to_the_full_window():
    audio = np.zeros(8 * SR, np.float32)
    lines = {**line_map(
        (8.0, {"en": 0.95, "ko": 0.05}, {"en": capped(7.5)}),
        (3.5, {"en": 1.0}, {"en": hyp("...", "en")}),
        (4.5, {"en": 1.0}, {"en": hyp("...", "en")}),
    ), "full": ({"en": 0.95, "ko": 0.05}, {"en": hyp("Dinner was great", "en")})}
    asr = LineASR(lines)

    pieces = run_split(asr, audio)

    assert len(pieces) == 1 and pieces[0].transcript.retried
    assert pieces[0].flag == "capped" and not pieces[0].split and pieces[0].offset == 0.0
    assert asr.encodes[-1][1]


def test_the_split_duration_comes_from_the_audio_length():
    audio = np.zeros(8 * SR, np.float32)
    asr = LineASR(capped_retry_lines(8.0, 7.5))

    pieces = transcribe_line(asr, audio, 7.5, ("ko", "en"), speech_runs=((0.25, 7.0), (7.25, 7.75)))

    assert len(pieces) == 1 and pieces[0].transcript.retried
    assert asr.encodes == [(len(audio), False, asr_module.MIN_CTX_S),
                           (len(audio), True, asr_module.MIN_CTX_S)]
