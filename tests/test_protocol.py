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
