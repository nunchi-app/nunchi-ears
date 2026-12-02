"""nunchi-ears protocol v1 messages (design §7)."""

import json
import logging
import re
from dataclasses import dataclass

from mlx_whisper.tokenizer import LANGUAGES

log = logging.getLogger(__name__)

MAX_FRAME_BYTES = 64 * 1024
DEFAULT_MAX_SPEAKERS = 5
MAX_SPEAKERS_LIMIT = 10
MIN_RATE, MAX_RATE = 8000, 192000
MAX_TERMS = 50
MAX_TERM_CHARS = 60

_CONTROL = re.compile(r"[\u0000-\u001f\u007f-\u009f]")


class ProtocolError(Exception):
    """Ends a connection with `{"type":"error","code":code,...}`."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code

    def to_message(self) -> dict:
        return {"type": "error", "code": self.code, "message": str(self)}


def bad_request(message: str) -> ProtocolError:
    return ProtocolError("bad_request", message)


@dataclass(frozen=True)
class Hello:
    sample_rate: int
    languages: tuple[str, ...]
    max_speakers: int = DEFAULT_MAX_SPEAKERS
    terms: tuple[str, ...] = ()

    @property
    def guest_language(self) -> str:
        """The family's language is listed first; the rest are the owner's (the PWA sends them in that order)."""
        return self.languages[0]

    @property
    def owner_languages(self) -> tuple[str, ...]:
        return tuple(lang for lang in self.languages if lang != self.guest_language)


def parse_json(raw: str) -> dict | None:
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _int_in(value, low: int, high: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise bad_request(f"{name} must be an integer in [{low}, {high}]")
    return value


def _term(value) -> str | None:
    """A trimmed 1–60 character term without control characters, else None."""
    if not isinstance(value, str):
        return None
    term = value.strip()
    if not 1 <= len(term) <= MAX_TERM_CHARS or _CONTROL.search(term):
        return None
    return term


def _terms(data: dict) -> tuple[str, ...]:
    """Keep valid terms up to the cap; invalid entries are dropped (old PWAs send none)."""
    values = data.get("terms", [])
    if not isinstance(values, list):
        log.warning("terms is not a list; ignored")
        return ()
    kept = tuple(term for term in map(_term, values) if term is not None)[:MAX_TERMS]
    if len(kept) < len(values):
        log.warning("dropped %d terms", len(values) - len(kept))
    return kept


def parse_hello(data: dict) -> Hello:
    """Validate the fields of an authenticated hello (the token is checked first)."""
    rate = _int_in(data.get("sampleRate"), MIN_RATE, MAX_RATE, "sampleRate")
    languages = data.get("languages")
    if not isinstance(languages, list) or not languages:
        raise bad_request("languages must be a non-empty list")
    if not all(isinstance(lang, str) and lang in LANGUAGES for lang in languages):
        raise bad_request("languages must be Whisper language codes")
    speakers = _int_in(data.get("maxSpeakers", DEFAULT_MAX_SPEAKERS), 1, MAX_SPEAKERS_LIMIT, "maxSpeakers")
    return Hello(rate, tuple(dict.fromkeys(languages)), speakers, _terms(data))
