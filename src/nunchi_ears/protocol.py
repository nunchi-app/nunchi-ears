"""nunchi-ears protocol v1 messages (design §7)."""

import json
from dataclasses import dataclass

from mlx_whisper.tokenizer import LANGUAGES

MAX_FRAME_BYTES = 64 * 1024
DEFAULT_MAX_SPEAKERS = 5
MAX_SPEAKERS_LIMIT = 10
MIN_RATE, MAX_RATE = 8000, 192000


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

    @property
    def guest_language(self) -> str:
        """The family's language: `ko` when present, otherwise the first listed."""
        return "ko" if "ko" in self.languages else self.languages[0]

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


def parse_hello(data: dict) -> Hello:
    """Validate the fields of an authenticated hello (the token is checked first)."""
    rate = _int_in(data.get("sampleRate"), MIN_RATE, MAX_RATE, "sampleRate")
    languages = data.get("languages")
    if not isinstance(languages, list) or not languages:
        raise bad_request("languages must be a non-empty list")
    if not all(isinstance(lang, str) and lang in LANGUAGES for lang in languages):
        raise bad_request("languages must be Whisper language codes")
    speakers = _int_in(data.get("maxSpeakers", DEFAULT_MAX_SPEAKERS), 1, MAX_SPEAKERS_LIMIT, "maxSpeakers")
    return Hello(rate, tuple(dict.fromkeys(languages)), speakers)
