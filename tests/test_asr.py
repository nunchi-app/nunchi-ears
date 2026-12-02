"""Final-decode language policy (§8.5) with a scripted fake Whisper."""

import logging
from types import SimpleNamespace

import pytest

from nunchi_ears import asr as asr_module
from nunchi_ears.asr import (
    Hypothesis,
    WhisperASR,
    cut_repeat,
    decode_with_fallback,
    token_cap,
    transcribe,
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
    """encode() records the window used; decode() answers from a script keyed by (language, temperature)."""

    def __init__(self, probs, script):
        self.probs, self.script = probs, script
        self.encodes, self.decodes, self.prompts = [], [], []
        self.tokenizer = FakeTokenizer()

    def prompt(self, terms):
        return ", ".join(terms) or None

    def encode(self, audio, full=False):
        self.encodes.append(full)
        return "features"

    def language_probs(self, features, languages):
        assert features == "features"
        return {lang: self.probs[lang] for lang in languages}

    def decode(self, features, language, temperature, max_tokens=None, prompt=None):
        assert features == "features"
        self.decodes.append((language, temperature, max_tokens))
        self.prompts.append(prompt)
        return self.script.get((language, temperature)) or self.script[language]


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

        assert hyp == retry and asr.decodes == [("ko", 0.0, 40), ("ko", 0.4, 40)]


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


class CharTokenizer:
    """One token per character, so the prompt budget is easy to follow."""

    def encode(self, text):
        return list(range(len(text)))


def test_prompt_joins_whole_pieces_under_the_budget_and_drops_the_rest():
    asr = WhisperASR.__new__(WhisperASR)
    asr.tokenizer = CharTokenizer()
    first, second, third = "a" * 40, "b" * 40, "c" * 40  # 40 + 2 + 40 + 2 + 40 > 100

    assert asr.prompt((first, second, third)) == f"{first}, {second}"
    assert asr.prompt(()) is None
    assert asr.prompt(("d" * 100,)) is None


def test_decode_passes_the_prompt_and_replaces_no_speech(monkeypatch):
    options = []

    def fake_decode(model, features, decoding_options):
        options.append(decoding_options)
        return SimpleNamespace(text="Yebin", tokens=(1,), avg_logprob=-0.2, no_speech_prob=0.1,
                               compression_ratio=1.0)

    monkeypatch.setattr(asr_module, "decode", fake_decode)
    asr = WhisperASR.__new__(WhisperASR)
    asr.model = None
    asr.no_speech = lambda features: 0.7

    prompted = asr.decode("features", "en", 0.0, prompt="Yebin")
    plain = asr.decode("features", "en", 0.0)

    assert [option.prompt for option in options] == ["Yebin", None]
    assert (prompted.no_speech_prob, plain.no_speech_prob) == (0.7, 0.1)


def test_a_leak_is_not_retried():
    leak = Hypothesis("Yebin", ("Yebin",), "en", -1.4, 0.1, 2.6)
    asr = FakeASR({"en": 0.95}, {"en": leak})

    hyp = decode_with_fallback(asr, "features", "en", terms=("Yebin",), prompt="Yebin")

    assert hyp == leak and asr.decodes == [("en", 0.0, None)] and asr.prompts == ["Yebin"]


def test_transcribe_passes_the_prompt_and_terms_to_every_decode():
    asr = FakeASR({"ko": 0.95, "en": 0.05}, {"ko": KO})

    hyp, _, _ = transcribe(asr, "audio", 2.0, ("ko", "en"), terms=("Yebin", "냄새"))

    assert hyp == KO and set(asr.prompts) == {"Yebin, 냄새"}


def test_a_partial_with_a_listed_hangul_word_is_kept():
    text = "Dinner was 김치"
    asr = FakeASR({"en": 0.95, "ko": 0.05},
                  {"en": Hypothesis(text, tuple(text.split()), "en", -0.2, 0.01, 1.0)})

    hyp = transcribe_partial(asr, "audio", ("en",), locked="en", terms=("김치",))

    assert hyp.text == text and asr.prompts == ["김치"]
