"""Final-decode language policy (§8.5) with a scripted fake Whisper."""

import pytest

from nunchi_ears.asr import Hypothesis, transcribe, transcribe_partial

KO = Hypothesis("오늘 저녁 맛있었어요", (1, 2, 3), "ko", -0.2, 0.01, 1.2)
EN = Hypothesis("Dinner was great", (4, 5, 6), "en", -0.3, 0.01, 1.1)


class FakeASR:
    """encode() is counted; decode() answers from a script keyed by (language, temperature)."""

    def __init__(self, probs, script):
        self.probs, self.script = probs, script
        self.encodes, self.decodes = 0, []

    def encode(self, audio):
        self.encodes += 1
        return "features"

    def language_probs(self, features, languages):
        assert features == "features"
        return {lang: self.probs[lang] for lang in languages}

    def decode(self, features, language, temperature):
        assert features == "features"
        self.decodes.append((language, temperature))
        return self.script.get((language, temperature)) or self.script[language]


def test_confident_long_speech_decodes_once_with_one_encoder_pass():
    asr = FakeASR({"ko": 0.95, "en": 0.05}, {"ko": KO, "en": EN})

    hyp, prob = transcribe(asr, "audio", 2.0, ("ko", "en"))

    assert hyp == KO and prob == pytest.approx(0.95)
    assert asr.encodes == 1 and asr.decodes == [("ko", 0.0)]


def test_uncertain_language_decodes_both_and_keeps_the_clearly_better_decode():
    asr = FakeASR({"ko": 0.6, "en": 0.4}, {"ko": KO._replace(avg_logprob=-0.8), "en": EN})

    hyp, prob = transcribe(asr, "audio", 2.0, ("ko", "en"))

    assert hyp.language == "en" and prob == pytest.approx(0.4)
    assert asr.encodes == 1 and sorted(asr.decodes) == [("en", 0.0), ("ko", 0.0)]


def test_speech_under_1_s_always_decodes_both():
    asr = FakeASR({"ko": 0.99, "en": 0.01}, {"ko": KO, "en": EN._replace(avg_logprob=-0.9)})

    hyp, _ = transcribe(asr, "audio", 0.8, ("ko", "en"))

    assert hyp == KO and len(asr.decodes) == 2


ANIYO = Hypothesis("아니, 괜찮아.", (7, 8), "ko", -0.6, 0.02, 1.0)
ANNIE = Hypothesis("Annie, Quentana.", (9, 10), "en", -0.45, 0.02, 1.0)


def test_a_short_korean_phrase_is_not_swapped_for_an_english_transliteration():
    asr = FakeASR({"ko": 0.9, "en": 0.1}, {"ko": ANIYO, "en": ANNIE})

    hyp, _ = transcribe(asr, "audio", 0.8, ("ko", "en"))

    assert hyp == ANIYO


def test_the_speakers_language_history_tips_a_close_call():
    close = FakeASR({"ko": 0.5, "en": 0.5}, {"ko": ANIYO._replace(avg_logprob=-0.5), "en": ANNIE})

    assert transcribe(close, "audio", 0.8, ("ko", "en"))[0].language == "en"
    assert transcribe(close, "audio", 0.8, ("ko", "en"), prior={"ko": 1.0, "en": 0.0})[0].language == "ko"


def test_clearly_english_speech_still_wins_over_a_korean_history():
    asr = FakeASR({"ko": 0.3, "en": 0.7}, {"ko": KO._replace(avg_logprob=-1.2), "en": EN._replace(avg_logprob=-0.2)})

    hyp, _ = transcribe(asr, "audio", 0.8, ("ko", "en"), prior={"ko": 1.0, "en": 0.0})

    assert hyp.language == "en"


def test_dual_decode_skips_a_candidate_with_the_wrong_script():
    hangul_as_en = EN._replace(text="오늘 저녁 맛있었어요", avg_logprob=-0.05)
    asr = FakeASR({"ko": 0.55, "en": 0.45}, {"ko": KO, "en": hangul_as_en})

    hyp, _ = transcribe(asr, "audio", 2.0, ("ko", "en"))

    assert hyp == KO


def test_confident_decode_with_the_wrong_script_falls_back_to_the_second_language():
    asr = FakeASR({"ko": 0.9, "en": 0.1}, {"ko": KO._replace(text="Thank you"), "en": EN})

    hyp, prob = transcribe(asr, "audio", 2.0, ("ko", "en"))

    assert hyp == EN and prob == pytest.approx(0.1)


def test_no_candidate_with_the_right_script_gives_nothing():
    asr = FakeASR({"ko": 0.9, "en": 0.1}, {"ko": KO._replace(text="Thank you"), "en": EN._replace(text="네")})

    assert transcribe(asr, "audio", 2.0, ("ko", "en")) == (None, 0.0)


def test_speaker_prior_weighs_in_at_0_15():
    asr = FakeASR({"ko": 0.85, "en": 0.15}, {"ko": KO, "en": EN})

    _, prob = transcribe(asr, "audio", 2.0, ("ko", "en"), prior={"ko": 0.0, "en": 1.0})

    # 0.85 * 0.85 + 0.15 * 0 = 0.7225 < 0.8: uncertain now, so both are decoded
    assert prob == pytest.approx(0.7225)
    assert len(asr.decodes) == 2


def test_poor_decode_retries_at_temperature_0_4():
    looping = KO._replace(compression_ratio=2.6)
    unsure = KO._replace(avg_logprob=-1.2)
    retry = KO._replace(text="다시 해 봤어요")
    for first in (looping, unsure):
        asr = FakeASR({"ko": 0.95, "en": 0.05}, {("ko", 0.0): first, ("ko", 0.4): retry})

        hyp, _ = transcribe(asr, "audio", 2.0, ("ko", "en"))

        assert hyp == retry and asr.decodes == [("ko", 0.0), ("ko", 0.4)]


def test_no_retry_when_the_audio_is_silence():
    silent = KO._replace(avg_logprob=-1.2, no_speech_prob=0.7)
    asr = FakeASR({"ko": 0.95, "en": 0.05}, {"ko": silent})

    transcribe(asr, "audio", 2.0, ("ko", "en"))

    assert asr.decodes == [("ko", 0.0)]


def test_single_language_never_dual_decodes():
    asr = FakeASR({"ko": 1.0}, {"ko": KO})

    hyp, _ = transcribe(asr, "audio", 0.5, ("ko",))

    assert hyp == KO and asr.decodes == [("ko", 0.0)]


def test_partial_detects_then_reuses_the_locked_language():
    asr = FakeASR({"ko": 0.3, "en": 0.7}, {"ko": KO, "en": EN})

    first = transcribe_partial(asr, "audio", ("ko", "en"), locked=None)
    second = transcribe_partial(asr, "audio", ("ko", "en"), locked="ko")

    assert (first.language, second.language) == ("en", "ko")
    assert asr.decodes == [("en", 0.0), ("ko", 0.0)]


def test_partial_with_the_wrong_script_keeps_the_language_but_no_text():
    asr = FakeASR({"ko": 0.9, "en": 0.1}, {"ko": KO._replace(text="Thank you")})

    hyp = transcribe_partial(asr, "audio", ("ko", "en"), locked=None)

    assert hyp.language == "ko" and hyp.text == ""


def test_partial_is_abandoned_after_the_encoder_when_a_final_waits():
    asr = FakeASR({"ko": 0.9, "en": 0.1}, {"ko": KO})

    assert transcribe_partial(asr, "audio", ("ko", "en"), locked="ko", abandon=lambda: True) is None
    assert asr.encodes == 1 and asr.decodes == []


def test_prior_mixes_into_every_language():
    asr = FakeASR({"ko": 0.9, "en": 0.1}, {"ko": KO, "en": EN})

    _, prob = transcribe(asr, "audio", 2.0, ("ko", "en"), prior={"ko": 0.5, "en": 0.5})

    assert prob == pytest.approx(0.85 * 0.9 + 0.15 * 0.5)


def test_exactly_0_8_and_exactly_1_s_count_as_sure_and_long():
    asr = FakeASR({"ko": 0.8, "en": 0.2}, {"ko": KO, "en": EN})

    transcribe(asr, "audio", 1.0, ("ko", "en"))

    assert asr.decodes == [("ko", 0.0)]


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
