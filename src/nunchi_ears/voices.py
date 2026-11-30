"""Persistent voice memory: remembered speakers shared across server runs (design §8.7)."""

import base64
import binascii
import fcntl
import json
import logging
import os
import secrets
import unicodedata
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np

VOICES_PATH = Path("~/.config/nunchi-ears/voices.json").expanduser()
LOCK_PATH = VOICES_PATH.with_name("voices.lock")
MAX_VOICES = 20
FORMAT_VERSION = 1

log = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)
class Voice:
    """One remembered speaker; eq is off because numpy arrays break equality."""

    id: str
    name: str
    exemplars: tuple[np.ndarray, ...]
    votes: dict[str, int]
    created: str
    updated: str


class VoiceStore:
    """The voices file, guarded by an exclusive lock for the life of one server."""

    @classmethod
    def open(cls, path: Path = VOICES_PATH, lock_path: Path = LOCK_PATH) -> "VoiceStore | None":
        """Open the store, or None when another process already holds the lock."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            log.warning("voice memory is in use by another process, so the server runs without memory")
            return None
        store = cls(path, lock_path, fd)
        try:
            store._load()
        except BaseException:
            store.close()
            raise
        return store

    def __init__(self, path: Path, lock_path: Path, fd: int):
        self._path = path
        self._lock_path = lock_path
        self._fd: int | None = fd
        self._voices: tuple[Voice, ...] = ()
        self._next_id = 1
        self._dim: int | None = None

    @property
    def voices(self) -> tuple[Voice, ...]:
        return self._voices

    @property
    def count(self) -> int:
        return len(self._voices)

    def listing(self) -> list[dict]:
        return [{"id": voice.id, "name": voice.name} for voice in self._voices]

    def name_of(self, id: str) -> str | None:
        for voice in self._voices:
            if voice.id == id:
                return voice.name
        return None

    def add(self, name: str, exemplars, votes) -> Voice:
        if self.count >= MAX_VOICES:
            raise ValueError("full")
        exemplars, dim = self._checked(exemplars, self._dim)
        now = _now()
        voice = Voice(f"v{self._next_id}", name, exemplars, dict(votes), now, now)
        self._commit(self._voices + (voice,), self._next_id + 1, dim)
        return voice

    def rename(self, id: str, name: str) -> Voice:
        for index, voice in enumerate(self._voices):
            if voice.id == id:
                renamed = replace(voice, name=name, updated=_now())
                voices = self._voices[:index] + (renamed,) + self._voices[index + 1:]
                self._commit(voices, self._next_id, self._dim)
                return renamed
        raise KeyError(id)

    def remove(self, id: str) -> bool:
        voices = tuple(voice for voice in self._voices if voice.id != id)
        if len(voices) == len(self._voices):
            return False
        self._commit(voices, self._next_id, self._dim)
        return True

    def replace_exemplars(self, id: str, exemplars, votes) -> Voice:
        for index, voice in enumerate(self._voices):
            if voice.id == id:
                exemplars, dim = self._checked(exemplars, self._dim)
                replaced = Voice(voice.id, voice.name, exemplars, dict(votes), voice.created, _now())
                voices = self._voices[:index] + (replaced,) + self._voices[index + 1:]
                self._commit(voices, self._next_id, dim)
                return replaced
        raise KeyError(id)

    def close(self):
        """Release the lock; calling it twice is harmless."""
        if self._fd is not None:
            fd, self._fd = self._fd, None
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _checked(self, exemplars, dim: int | None) -> tuple[tuple[np.ndarray, ...], int]:
        exemplars = tuple(np.asarray(exemplar, np.float32) for exemplar in exemplars)
        if not exemplars:
            raise ValueError("empty")
        dim = dim if dim is not None else len(exemplars[0])
        if any(len(exemplar) != dim for exemplar in exemplars):
            raise ValueError("dimension")
        return exemplars, dim

    def _commit(self, voices: tuple[Voice, ...], next_id: int, dim: int | None):
        """Write the new state first; only a successful write reaches memory."""
        self._write(_serialise(voices, next_id, dim))
        self._voices = voices
        self._next_id = next_id
        self._dim = dim

    def _write(self, text: str):
        tmp = self._path.with_name(f"{self._path.name}.{secrets.token_hex(8)}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self._path)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise

    def _load(self):
        data = self._read()
        if data is None:
            return
        if not self._valid_header(data):
            self._quarantine()
            return
        self._voices, largest = self._entries(data["voices"], data["dim"])
        self._dim = data["dim"]
        self._next_id = max(data["next_id"], largest + 1)

    def _read(self) -> dict | None:
        """The parsed file, or None after quarantining anything unreadable."""
        if not self._path.exists():
            return None
        try:
            data = json.loads(self._path.read_bytes())
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._quarantine()
            return None
        if not isinstance(data, dict):
            self._quarantine()
            return None
        return data

    @staticmethod
    def _valid_header(data: dict) -> bool:
        voices = data.get("voices")
        return (data.get("version") == FORMAT_VERSION and isinstance(voices, list)
                and _valid_next_id(data.get("next_id")) and _valid_dim(data.get("dim"), voices))

    @staticmethod
    def _entries(voices: list, dim: int | None) -> tuple[tuple[Voice, ...], int]:
        """The voices that load, plus the largest id seen even on skipped entries."""
        loaded = []
        largest = 0
        for entry in voices:
            if isinstance(entry, dict):
                largest = max(largest, _numeric_id(entry.get("id")))
            voice = _load_voice(entry, dim)
            if voice is None:
                log.warning("skipping an invalid voice entry")
                continue
            loaded.append(voice)
        return tuple(loaded), largest

    def _quarantine(self):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        target = self._path.with_name(f"{self._path.name}.bad-{stamp}")
        suffix = 2
        while target.exists():
            target = self._path.with_name(f"{self._path.name}.bad-{stamp}-{suffix}")
            suffix += 1
        self._path.rename(target)
        log.warning("voice memory was unreadable and is quarantined as %s", target.name)


def clean_name(raw) -> str | None:
    """A display name: control characters removed, whitespace collapsed, 1–24 characters."""
    if not isinstance(raw, str):
        return None
    chars = []
    for char in raw:
        if unicodedata.category(char) == "Cc":
            chars.append(" " if char.isspace() else "")
        else:
            chars.append(char)
    text = " ".join("".join(chars).split()).strip()
    return text if 1 <= len(text) <= 24 else None


def forget_all(path: Path = VOICES_PATH, lock_path: Path = LOCK_PATH) -> bool:
    """Delete the voices file unless a server holds the lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return False
    try:
        if path.exists():
            path.unlink()
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
    return True


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _serialise(voices: tuple[Voice, ...], next_id: int, dim: int | None) -> str:
    return json.dumps({
        "version": FORMAT_VERSION,
        "next_id": next_id,
        "dim": dim,
        "voices": [
            {
                "id": voice.id,
                "name": voice.name,
                "exemplars": [base64.b64encode(np.asarray(e, np.float32).tobytes()).decode("ascii")
                              for e in voice.exemplars],
                "votes": dict(voice.votes),
                "created": voice.created,
                "updated": voice.updated,
            }
            for voice in voices
        ],
    }, ensure_ascii=False)


def _valid_next_id(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _valid_dim(dim, voices: list) -> bool:
    if dim is None:
        return not voices
    return isinstance(dim, int) and not isinstance(dim, bool) and dim >= 1


def _numeric_id(voice_id) -> int:
    if isinstance(voice_id, str) and voice_id.startswith("v") and voice_id[1:].isdigit():
        return int(voice_id[1:])
    return 0


_ENTRY_STRINGS = {"id": str, "name": str, "created": str, "updated": str}
_ENTRY_REQUIRED = (*_ENTRY_STRINGS, "exemplars", "votes")


def _valid_entry(entry) -> bool:
    if not isinstance(entry, dict) or any(key not in entry for key in _ENTRY_REQUIRED):
        return False
    if not all(isinstance(entry[key], kind) for key, kind in _ENTRY_STRINGS.items()):
        return False
    if not isinstance(entry["exemplars"], list) or not isinstance(entry["votes"], dict):
        return False
    return all(isinstance(key, str) and isinstance(value, int) and not isinstance(value, bool)
               for key, value in entry["votes"].items())


def _decode_exemplar(encoded, dim: int | None) -> np.ndarray | None:
    if not isinstance(encoded, str):
        return None
    try:
        array = np.frombuffer(base64.b64decode(encoded), dtype=np.float32)
    except (ValueError, TypeError, binascii.Error):
        return None
    if len(array) != dim or not np.all(np.isfinite(array)):
        return None
    return array


def _load_voice(entry, dim: int | None) -> Voice | None:
    if not _valid_entry(entry):
        return None
    exemplars = []
    for encoded in entry["exemplars"]:
        array = _decode_exemplar(encoded, dim)
        if array is None:
            return None
        exemplars.append(array)
    if not exemplars:
        return None
    return Voice(entry["id"], entry["name"], tuple(exemplars), dict(entry["votes"]),
                 entry["created"], entry["updated"])
