"""Script checks (§8.5) and the hallucination guard (§8.6)."""

import re
from collections.abc import Sequence

_HANGUL = re.compile(r"[ᄀ-ᇿ㄰-㆏가-힣]")
_SYLLABLE = re.compile(r"[가-힣]")
_LATIN_WORD = re.compile(r"[A-Za-zÀ-ɏ']+")
_BLOCKLIST = ("시청", "구독", "좋아요", "자막", "영상", "thanksforwatching", "subtitlesby")
_NEWS = re.compile("뉴스.*입니다")

MIN_KO_HANGUL = 0.6
MAX_SYLLABLES_PER_S = 10
MAX_WORDS_PER_S = 5
SHORT_SPEECH_S = 1.0  # below this, a phrase must look like real speech
SHORT_MIN_S = 0.4
SHORT_MAX_NO_SPEECH = 0.4


def hangul_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(bool(_HANGUL.match(c)) for c in letters) / len(letters) if letters else 0.0


def script_ok(text: str, language: str) -> bool:
    """`ko` needs 60 % Hangul letters; any other language must contain none."""
    if language == "ko":
        return hangul_ratio(text) >= MIN_KO_HANGUL
    return not _HANGUL.search(text)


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


def _blocklisted(text: str) -> bool:
    flat = "".join(c for c in text.lower() if c.isalnum())
    return any(word in flat for word in _BLOCKLIST) or bool(_NEWS.search(flat))


def _too_fast(text: str, seconds: float) -> bool:
    return (len(_SYLLABLE.findall(text)) > MAX_SYLLABLES_PER_S * seconds
            or len(_LATIN_WORD.findall(text)) > MAX_WORDS_PER_S * seconds)


def hallucination(text: str, tokens: Sequence, speech_seconds: float,
                  avg_logprob: float, no_speech_prob: float) -> str | None:
    """Why a decode looks hallucinated, or None to keep it."""
    if not any(c.isalnum() for c in text):
        return "empty"
    if no_speech_prob > 0.6 and avg_logprob < -1.0:
        return "silence"
    if speech_seconds < SHORT_SPEECH_S and not (
            no_speech_prob < SHORT_MAX_NO_SPEECH and speech_seconds >= SHORT_MIN_S):
        return "short"
    if _blocklisted(text) and (avg_logprob < -0.7 or speech_seconds < 1.5):
        return "blocklist"
    if _too_fast(text, speech_seconds):
        return "rate"
    if len(tokens) - len(collapse_loops(tokens)) > len(tokens) / 2:
        return "loop"
    return None
