import pytest

from nunchi_ears.protocol import Hello, ProtocolError, parse_hello


def test_family_language_is_the_first_entry():
    assert Hello(48000, ("ko", "en", "tr")).guest_language == "ko"
    assert Hello(48000, ("ja", "en")).guest_language == "ja"
    assert Hello(48000, ("ko", "en", "tr")).owner_languages == ("en", "tr")
    assert Hello(48000, ("ja", "en", "tr")).owner_languages == ("en", "tr")


@pytest.mark.parametrize("rate, speakers", [(8000, 1), (192000, 10)])
def test_range_limits_are_inclusive(rate, speakers):
    hello = parse_hello({"sampleRate": rate, "languages": ["ko", "ko", "en"], "maxSpeakers": speakers})

    assert (hello.sample_rate, hello.max_speakers, hello.languages) == (rate, speakers, ("ko", "en"))


@pytest.mark.parametrize("rate", [7999, 192001])
def test_out_of_range_rate_is_a_bad_request(rate):
    with pytest.raises(ProtocolError) as problem:
        parse_hello({"sampleRate": rate, "languages": ["ko"]})

    assert problem.value.code == "bad_request"


def hello_with_terms(terms):
    return parse_hello({"sampleRate": 48000, "languages": ["en"], "terms": terms})


def test_terms_are_trimmed_and_kept(caplog):
    assert hello_with_terms([" Yebin ", "예빈", "x" * 60, "김"]).terms == ("Yebin", "예빈", "x" * 60, "김")
    assert "dropped" not in caplog.text


def test_missing_terms_default_to_none():
    assert parse_hello({"sampleRate": 48000, "languages": ["en"]}).terms == ()


def test_a_non_list_terms_field_is_ignored(caplog):
    assert hello_with_terms("Yebin").terms == ()
    assert "not a list" in caplog.text


def test_invalid_terms_are_dropped_and_counted(caplog):
    hello = hello_with_terms(["ok", 7, "", "   ", "x" * 61, "bad\x00term", "fine"])

    assert hello.terms == ("ok", "fine")
    assert "dropped 5 terms" in caplog.text


def test_at_most_50_terms_are_kept():
    terms = [f"term{i}" for i in range(60)]

    assert hello_with_terms(terms).terms == tuple(terms[:50])
