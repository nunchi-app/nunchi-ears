"""Script checks (§8.5) and the hallucination guard (§8.6)."""

import re
from collections.abc import Sequence

_HANGUL = re.compile(r"[ᄀ-ᇿ㄰-㆏가-힣]")
_HANGUL_WORD = re.compile(r"[ᄀ-ᇿ㄰-㆏가-힣]+")
_SYLLABLE = re.compile(r"[가-힣]")
_LATIN_WORD = re.compile(r"[A-Za-zÀ-ɏ']+")
_BLOCKLIST = ("시청", "구독", "좋아요", "자막", "영상", "thanksforwatching", "subtitlesby")
_NEWS = re.compile("뉴스.*입니다")
_VOWEL_GROUP = re.compile("[aeiouyıöüâîû]+")
_DIGITS = re.compile(r"\d+")

MIN_KO_HANGUL = 0.6
MIN_KO_WORDS = 0.5  # share of words that are Korean, for Korean with English loanwords
MAX_SYLLABLES_PER_S = 10
MAX_WORDS_PER_S = 6  # measured: "but I can see it's a little bit slow" is 9 words in 1.22 s of VAD speech
RATE_SLACK_S = 0.5  # VAD spans clip soft onsets and endings; short phrases get this much extra time
SHORT_SPEECH_S = 1.0  # below this, a phrase must look like real speech
SHORT_MIN_S = 0.4
SHORT_MAX_NO_SPEECH = 0.4
SHORT_SURE_LOGPROB = -0.5  # a short line decoded this confidently is speech (Yes., 바보네 바보), not noise
MAX_REPEAT_WORDS = 6  # density counts a run of up to this many words said again right after it once


def hangul_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(bool(_HANGUL.match(c)) for c in letters) / len(letters) if letters else 0.0


def _korean_word(word: str) -> bool:
    """A word is Korean when it has more Hangul letters than other letters."""
    letters = [c for c in word if c.isalpha()]
    return 2 * sum(bool(_HANGUL.match(c)) for c in letters) > len(letters)


def hangul_word_share(text: str) -> float:
    """Share of words that are Korean; a run of single Latin letters (W E K) counts as one."""
    words: list[str] = []
    single = False
    for word in re.findall(r"[^\W\d_]+", text):
        letter = len(word) == 1 and bool(_LATIN_WORD.fullmatch(word))
        if letter and single:
            words[-1] += word
        else:
            words.append(word)
        single = letter
    return sum(_korean_word(word) for word in words) / len(words) if words else 0.0


def listed_hangul(word: str, terms: Sequence[str]) -> bool:
    """A Hangul word is listed when it is a listed Hangul term plus at most 2 syllables (particles)."""
    return any(word == term or (word.startswith(term) and len(word) - len(term) <= 2)
               for term in terms if _HANGUL_WORD.fullmatch(term))


def script_ok(text: str, language: str, terms: Sequence[str] = ()) -> bool:
    """`ko` needs 60 % Hangul letters or half its words Korean; others allow only listed Hangul."""
    if language == "ko":
        return hangul_ratio(text) >= MIN_KO_HANGUL or hangul_word_share(text) >= MIN_KO_WORDS
    hangul = _HANGUL_WORD.findall(text)
    if not hangul:
        return True
    return bool(_LATIN_WORD.search(text)) and all(listed_hangul(word, terms) for word in hangul)


def collapse_loops(tokens: Sequence, max_run: int = 4, min_repeats: int = 3) -> list:
    """Replace every 1–4 token run repeated 3+ times in a row by one copy."""
    out = list(tokens)
    for n in range(1, max_run + 1):
        result, i = [], 0
        while i < len(out):
            pattern, reps = out[i:i + n], 1
            while out[i + reps * n:i + (reps + 1) * n] == pattern:
                reps += 1
            if len(pattern) == n and reps >= min_repeats:
                result += pattern
                i += reps * n
            else:
                result.append(out[i])
                i += 1
        out = result
    return out


def _spoken_words(text: str) -> list[str]:
    """Lowercased words without punctuation, a run of 1-6 words said again right after it kept once."""
    words = ["".join(c for c in word.lower() if c.isalnum()) for word in text.split()]
    return collapse_loops([word for word in words if word], max_run=MAX_REPEAT_WORDS, min_repeats=2)


def density(text: str, seconds: float) -> float:
    """Spoken units per second: Hangul syllables, Latin vowel groups and digit groups, each counting one."""
    spoken = " ".join(_spoken_words(text))
    units = len(_SYLLABLE.findall(spoken)) + len(_VOWEL_GROUP.findall(spoken)) + len(_DIGITS.findall(spoken))
    return units / seconds


def _blocklisted(text: str) -> bool:
    flat = "".join(c for c in text.lower() if c.isalnum())
    return any(word in flat for word in _BLOCKLIST) or bool(_NEWS.search(flat))


def _too_fast(text: str, seconds: float) -> bool:
    return (len(_SYLLABLE.findall(text)) > MAX_SYLLABLES_PER_S * (seconds + RATE_SLACK_S)
            or len(_LATIN_WORD.findall(text)) > MAX_WORDS_PER_S * (seconds + RATE_SLACK_S))


def _silent(avg_logprob: float, no_speech_prob: float) -> bool:
    return no_speech_prob > 0.6 and avg_logprob < -1.0


def _short_and_unsure(seconds: float, no_speech_prob: float, avg_logprob: float) -> bool:
    """Short phrases (네, 감사합니다) survive only with low no-speech and either 0.4 s or more or a confident decode."""
    return seconds < SHORT_SPEECH_S and not (
        no_speech_prob < SHORT_MAX_NO_SPEECH and (seconds >= SHORT_MIN_S or avg_logprob >= SHORT_SURE_LOGPROB))


def _unsure_blocklisted(text: str, avg_logprob: float, seconds: float) -> bool:
    return _blocklisted(text) and (avg_logprob < -0.7 or seconds < 1.5)


def _looping(tokens: Sequence) -> bool:
    return len(tokens) - len(collapse_loops(tokens)) > len(tokens) / 2


def hallucination(text: str, tokens: Sequence, speech_seconds: float,
                  avg_logprob: float, no_speech_prob: float) -> str | None:
    """Why a decode looks hallucinated, or None to keep it."""
    if not any(c.isalnum() for c in text):
        return "empty"
    if _silent(avg_logprob, no_speech_prob):
        return "silence"
    if _short_and_unsure(speech_seconds, no_speech_prob, avg_logprob):
        return "short"
    if _unsure_blocklisted(text, avg_logprob, speech_seconds):
        return "blocklist"
    if _too_fast(text, speech_seconds):
        return "rate"
    if _looping(tokens):
        return "loop"
    return None
