"""Optional local binding to the pinned TinyASR C API (phase A2).

The library and model files live only in a fixed private cache outside the repository. Build them with
``scripts/build_tinyasr.sh``; this module never accesses the network. All native calls run on the thread that
created the :class:`TinyASR` instance (TinyASR handles are not thread-safe).
"""

import ctypes
import hashlib
import json
import math
import os
import stat
import subprocess
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

_MANIFEST_PATH = Path(__file__).with_name("tinyasr_pins.json")
PINS = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
UPSTREAM_REVISION = PINS["upstream"]["revision"]
MODELS_REVISION = PINS["models"]["revision"]
API_VERSION = int(PINS["upstream"]["api_version"])
SAMPLE_RATE = 16000
CACHE = Path.home() / ".cache" / "nunchi-ears" / "tinyasr"
LIBRARY_RELATIVE = Path("lib") / "libtinyasr.dylib"
REVISION_RELATIVE = Path("lib") / "libtinyasr.revision.json"
MODELS_DIR = "models"
BUILD_HINT = "run scripts/build_tinyasr.sh to prepare the pinned TinyASR library and models"
_CDLL = ctypes.CDLL
_ERR_BYTES = 512
_MAX_LANGS = 256

_C_FLOAT_P = ctypes.POINTER(ctypes.c_float)
_C_UINT8_P = ctypes.POINTER(ctypes.c_uint8)


class TinyASRError(RuntimeError):
    """A native TinyASR call failed or was used after teardown."""


class TinyASRUnavailable(TinyASRError):
    """The pinned library or model cache is missing, incomplete or untrusted."""


class TinyASRProtocolError(TinyASRError):
    """Native output or a manifest did not satisfy the strict contract."""


@dataclass(frozen=True)
class Detection:
    language: str
    probability: float


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float
    join: bool = False


@dataclass(frozen=True)
class Commit:
    words: tuple[Word, ...]


@dataclass(frozen=True)
class Replace:
    words: tuple[Word, ...]


@dataclass(frozen=True)
class Partial:
    open: tuple[Word, ...]
    tail: tuple[Word, ...]


@dataclass(frozen=True)
class Eou:
    at: float
    p: float


def render_words(words: Iterable[Word]) -> str:
    """Join words with spaces unless a word is marked join (no space before it)."""
    parts = []
    for index, word in enumerate(words):
        if index and not word.join:
            parts.append(" ")
        parts.append(word.text)
    return "".join(parts)


def default_threads() -> int:
    """Performance cores on Apple Silicon, else a conservative fallback."""
    try:
        result = subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, check=True,
                                timeout=2)
        threads = int(result.stdout.decode("ascii").strip())
        if threads >= 1:
            return threads
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return max(1, min(os.cpu_count() or 1, 4))


def _error_text(buffer) -> str:
    return buffer.value.decode("utf-8", "replace") if buffer is not None else ""


def _normalize_language(value: str, what: str = "language") -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string")
    code = value.strip().lower()
    if not code or any(ch in code for ch in (",", "\x00")) or any(ch.isspace() for ch in code):
        raise ValueError(f"invalid {what} {value!r}")
    return code


def _pin_role(item) -> str:
    if not isinstance(item, dict):
        raise TinyASRUnavailable(f"malformed TinyASR pin manifest; {BUILD_HINT}")
    role, name = item.get("role"), item.get("name")
    if role not in {"vad", "lid", "pack"} or not isinstance(name, str) or Path(name).name != name or not name:
        raise TinyASRUnavailable(f"malformed TinyASR pin manifest; {BUILD_HINT}")
    return role


def _pack_languages(item) -> list[str]:
    languages = item.get("languages")
    if not isinstance(languages, list) or not languages:
        raise TinyASRUnavailable(f"malformed TinyASR pack {item['name']}; {BUILD_HINT}")
    normalized = [_normalize_language(code, f"pack language in {item['name']}") for code in languages]
    if len(set(normalized)) != len(normalized):
        raise TinyASRUnavailable(f"duplicate language in TinyASR pack {item['name']}")
    return normalized


def _manifest_packs():
    files_data = PINS.get("models", {}).get("files")
    if not isinstance(files_data, list):
        raise TinyASRUnavailable(f"malformed TinyASR pin manifest; {BUILD_HINT}")
    vads, lids, packs, by_language = [], [], [], {}
    for item in files_data:
        role = _pin_role(item)
        if role == "vad":
            vads.append(item)
        elif role == "lid":
            lids.append(item)
        else:
            for code in _pack_languages(item):
                if code in by_language:
                    raise TinyASRUnavailable(f"language {code!r} appears in two TinyASR packs")
                by_language[code] = item
            packs.append(item)
    if len(vads) != 1 or len(lids) != 1:
        raise TinyASRUnavailable(f"TinyASR pin manifest needs one VAD and one TinyLID model; {BUILD_HINT}")
    return vads[0], lids[0], packs, by_language


def _trusted_file(cache: Path, path: Path, what: str) -> Path:
    if cache.is_symlink():
        raise TinyASRUnavailable(f"TinyASR cache {cache} is a symlink, which is not trusted; {BUILD_HINT}")
    try:
        root = cache.resolve(strict=True)
    except OSError as exc:
        raise TinyASRUnavailable(f"TinyASR cache {cache} is missing; {BUILD_HINT}") from exc
    if not root.is_dir():
        raise TinyASRUnavailable(f"TinyASR cache {cache} is not a directory; {BUILD_HINT}")
    try:
        info = path.lstat()
    except OSError as exc:
        raise TinyASRUnavailable(f"{what} {path} is missing; {BUILD_HINT}") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise TinyASRUnavailable(f"{what} {path} is not a regular trusted file; {BUILD_HINT}")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise TinyASRUnavailable(f"{what} {path} cannot be resolved; {BUILD_HINT}") from exc
    if not resolved.is_relative_to(root):
        raise TinyASRUnavailable(f"{what} {path} is outside the TinyASR cache; {BUILD_HINT}")
    return path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_model(cache: Path, pin: dict) -> Path:
    name = pin["name"]
    path = _trusted_file(cache, cache / MODELS_DIR / name, f"TinyASR model {name}")
    try:
        size = int(pin["size"])
        expected = pin["sha256"]
    except (KeyError, TypeError, ValueError) as exc:
        raise TinyASRUnavailable(f"malformed pin for TinyASR model {name}; {BUILD_HINT}") from exc
    if path.stat().st_size != size:
        raise TinyASRUnavailable(f"TinyASR model {name} has the wrong size; {BUILD_HINT}")
    if _sha256_file(path) != expected:
        raise TinyASRUnavailable(f"TinyASR model {name} failed verification; {BUILD_HINT}")
    return path


def _verify_library(cache: Path) -> tuple[Path, str]:
    library = _trusted_file(cache, cache / LIBRARY_RELATIVE, "TinyASR library")
    sidecar = _trusted_file(cache, cache / REVISION_RELATIVE, "TinyASR revision record")
    try:
        record = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TinyASRUnavailable(f"TinyASR revision record is unreadable; {BUILD_HINT}") from exc
    if (not isinstance(record, dict) or record.get("revision") != UPSTREAM_REVISION
            or record.get("api_version") != API_VERSION):
        raise TinyASRUnavailable(f"TinyASR library is not the pinned revision; {BUILD_HINT}")
    return library, _sha256_file(library)


def _audio(audio) -> np.ndarray:
    if not isinstance(audio, np.ndarray):
        raise TypeError("audio must be a 1-D floating-point numpy array")
    if audio.ndim != 1:
        raise ValueError("audio must be mono (1-D)")
    if audio.dtype.kind != "f":
        raise TypeError("audio must have a floating-point dtype")
    arr = np.ascontiguousarray(audio, dtype=np.float32)
    if arr.size and not np.isfinite(arr).all():
        raise ValueError("audio contains non-finite samples")
    return arr


def _event_number(value, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TinyASRProtocolError(f"{field} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise TinyASRProtocolError(f"{field} must be finite")
    return number


def _word_text(value) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise TinyASRProtocolError("word text must be a nonempty string without NUL")
    return value


def _parse_word(item) -> Word:
    if not isinstance(item, dict):
        raise TinyASRProtocolError("word must be an object")
    if not {"text", "start", "end"} <= set(item) <= {"text", "start", "end", "join"}:
        raise TinyASRProtocolError("word has missing or unexpected keys")
    text = _word_text(item["text"])
    start = _event_number(item["start"], "word start")
    end = _event_number(item["end"], "word end")
    if start < 0 or end < start:
        raise TinyASRProtocolError("word bounds are out of order")
    join = item.get("join", False)
    if not isinstance(join, bool):
        raise TinyASRProtocolError("word join must be a boolean")
    return Word(text, start, end, join)


def _parse_words(value, field: str) -> tuple[Word, ...]:
    if not isinstance(value, list):
        raise TinyASRProtocolError(f"{field} must be an array")
    return tuple(_parse_word(item) for item in value)


def _require_event_keys(item, keys, kind: str):
    if set(item) != keys:
        raise TinyASRProtocolError(f"{kind} event has missing or unexpected keys")


def _parse_commit_event(kind: str, item):
    _require_event_keys(item, {"type", "words"}, kind)
    words = _parse_words(item["words"], "words")
    return Commit(words) if kind == "commit" else Replace(words)


def _parse_partial_event(item):
    _require_event_keys(item, {"type", "open", "tail"}, "partial")
    return Partial(_parse_words(item["open"], "open"), _parse_words(item["tail"], "tail"))


def _parse_eou_event(item):
    _require_event_keys(item, {"type", "at", "p"}, "eou")
    at = _event_number(item["at"], "eou at")
    probability = _event_number(item["p"], "eou p")
    if at < 0 or not 0.0 <= probability <= 1.0:
        raise TinyASRProtocolError("eou bounds are invalid")
    return Eou(at, probability)


def _parse_event(item):
    if not isinstance(item, dict):
        raise TinyASRProtocolError("event must be an object")
    kind = item.get("type")
    if not isinstance(kind, str):
        raise TinyASRProtocolError("event type must be a string")
    if kind in ("commit", "replace"):
        return _parse_commit_event(kind, item)
    if kind == "partial":
        return _parse_partial_event(item)
    if kind == "eou":
        return _parse_eou_event(item)
    raise TinyASRProtocolError(f"unknown event type {kind!r}")


def _parse_events(raw: bytes) -> list:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TinyASRProtocolError("native event JSON is not UTF-8") from exc

    def no_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    def no_constants(token):
        raise ValueError(f"invalid JSON constant {token}")

    try:
        data = json.loads(text, parse_constant=no_constants, object_pairs_hook=no_duplicates)
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise TinyASRProtocolError(f"invalid event JSON: {exc}") from exc
    if not isinstance(data, list):
        raise TinyASRProtocolError("native events must be a JSON array")
    return [_parse_event(item) for item in data]


class _Library:
    """Checked ctypes signatures for the pinned C API."""

    def __init__(self, cdll):
        self.version = self._bind(cdll, "tinyasr_version", [], ctypes.c_uint32)
        self.load_file = self._bind(cdll, "tinyasr_load_file",
                                    [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t],
                                    ctypes.c_void_p)
        self.free = self._bind(cdll, "tinyasr_free", [ctypes.c_void_p], None)
        self.set_threads = self._bind(cdll, "tinyasr_set_threads", [ctypes.c_void_p, ctypes.c_uint32], None)
        self.chunk_ms = self._bind(cdll, "tinyasr_chunk_ms", [ctypes.c_void_p], ctypes.c_uint32)
        self.lang_count = self._bind(cdll, "tinyasr_lang_count", [ctypes.c_void_p], ctypes.c_uint32)
        self.lang = self._bind(cdll, "tinyasr_lang", [ctypes.c_void_p, ctypes.c_uint32], ctypes.c_char_p)
        self.session_new = self._bind(
            cdll, "tinyasr_session_new",
            [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
             ctypes.c_char_p, ctypes.c_size_t], ctypes.c_void_p)
        self.session_push = self._bind(
            cdll, "tinyasr_session_push", [ctypes.c_void_p, _C_FLOAT_P, ctypes.c_size_t], ctypes.c_void_p)
        self.session_finish = self._bind(cdll, "tinyasr_session_finish", [ctypes.c_void_p], ctypes.c_void_p)
        self.session_lang = self._bind(cdll, "tinyasr_session_lang", [ctypes.c_void_p], ctypes.c_char_p)
        self.session_set_context = self._bind(
            cdll, "tinyasr_session_set_context",
            [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_float], None)
        self.session_free = self._bind(cdll, "tinyasr_session_free", [ctypes.c_void_p], None)
        self.lid_load = self._bind(cdll, "tinylid_load", [_C_UINT8_P, ctypes.c_size_t], ctypes.c_void_p)
        self.lid_free = self._bind(cdll, "tinylid_free", [ctypes.c_void_p], None)
        self.lid_set_threads = self._bind(cdll, "tinylid_set_threads", [ctypes.c_void_p, ctypes.c_uint32], None)
        self.lid_set_vad = self._bind(cdll, "tinylid_set_vad", [ctypes.c_void_p, _C_UINT8_P, ctypes.c_size_t],
                                      ctypes.c_int32)
        self.lid_detect = self._bind(
            cdll, "tinylid_detect",
            [ctypes.c_void_p, _C_FLOAT_P, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t,
             _C_FLOAT_P], ctypes.c_int32)
        self.lid_speech = self._bind(
            cdll, "tinylid_speech", [ctypes.c_void_p, _C_FLOAT_P, ctypes.c_size_t, _C_FLOAT_P], ctypes.c_int64)

    @staticmethod
    def _bind(cdll, name, argtypes, restype):
        function = getattr(cdll, name)
        function.argtypes = argtypes
        function.restype = restype
        return function


def _model_entry(path: Path, pin: dict) -> dict:
    return {
        "path": str(path),
        "size": int(pin["size"]),
        "sha256": pin["sha256"],
        "packed_size": int(pin["packed_size"]),
        "packed_sha256": pin["packed_sha256"],
        "version": int(pin["version"]),
        "languages": list(pin.get("languages", ())),
    }


def _requested_languages(languages, by_language) -> tuple[str, ...]:
    if isinstance(languages, (str, bytes)):
        raise TypeError("languages must be an iterable of language codes, not a string")
    try:
        requested = list(languages)
    except TypeError as exc:
        raise TypeError("languages must be an iterable of language codes") from exc
    if not requested:
        raise ValueError("at least one language is required")
    ordered = []
    for value in requested:
        code = _normalize_language(value)
        if code not in by_language:
            raise ValueError(f"unsupported TinyASR language {value!r}; pinned packs cover "
                             f"{', '.join(sorted(by_language))}")
        if code not in ordered:
            ordered.append(code)
    return tuple(ordered)


def _validated_threads(threads) -> int:
    value = default_threads() if threads is None else threads
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= _MAX_LANGS:
        raise ValueError("threads must be an integer between 1 and 256")
    return value


def _needed_packs(languages, by_language) -> list[dict]:
    needed, names = [], set()
    for code in languages:
        pin = by_language[code]
        if pin["name"] not in names:
            names.add(pin["name"])
            needed.append(pin)
    return needed


def _verified_inputs(vad_pin, lid_pin, needed):
    library_path, library_sha = _verify_library(CACHE)
    vad_path = _verify_model(CACHE, vad_pin)
    lid_path = _verify_model(CACHE, lid_pin)
    pack_paths = {pin["name"]: _verify_model(CACHE, pin) for pin in needed}
    return library_path, library_sha, vad_path, lid_path, pack_paths


class TinyASR:
    """A loaded set of TinyASR packs, TinyLID and Silero VAD, owned by one thread."""

    def __init__(self, languages: Iterable[str], *, threads: int | None = None):
        self._owner = threading.get_ident()
        self._closed = False
        self._library = None
        self._models = []
        self._model_by_language = {}
        self._lid = None
        self._sessions = weakref.WeakSet()
        self._languages = ()
        self._threads = 0
        self._vad_path = None
        self._provenance = {}
        try:
            self._init(languages, threads)
        except BaseException:
            self._close_native()
            raise

    def _init(self, languages, threads):
        vad_pin, lid_pin, _packs, by_language = _manifest_packs()
        self._languages = _requested_languages(languages, by_language)
        self._threads = _validated_threads(threads)
        needed = _needed_packs(self._languages, by_language)
        library_path, library_sha, vad_path, lid_path, pack_paths = _verified_inputs(
            vad_pin, lid_pin, needed)
        library = self._open_library(library_path)
        self._load_lid(library, lid_path, vad_path)
        for pin in needed:
            self._load_model(library, pin, pack_paths[pin["name"]], vad_path)
        self._vad_path = vad_path
        self._provenance = self._build_provenance(
            vad_pin, lid_pin, needed, vad_path, lid_path, pack_paths, library_path, library_sha)

    def _open_library(self, library_path):
        cdll = _CDLL(str(library_path))
        library = _Library(cdll)
        self._library = library
        version = int(library.version())
        if version != API_VERSION:
            raise TinyASRUnavailable(f"TinyASR library API version {version} does not match pinned {API_VERSION}; "
                                     f"{BUILD_HINT}")
        return library

    def _load_lid(self, library, lid_path, vad_path):
        lid_bytes = lid_path.read_bytes()
        lid_buffer = (ctypes.c_uint8 * len(lid_bytes)).from_buffer_copy(lid_bytes)
        lid = library.lid_load(ctypes.cast(lid_buffer, _C_UINT8_P), len(lid_bytes))
        if not lid:
            raise TinyASRError("tinylid_load failed for the pinned TinyLID model")
        self._lid = lid
        vad_bytes = vad_path.read_bytes()
        vad_buffer = (ctypes.c_uint8 * len(vad_bytes)).from_buffer_copy(vad_bytes)
        if int(library.lid_set_vad(lid, ctypes.cast(vad_buffer, _C_UINT8_P), len(vad_bytes))) != 0:
            raise TinyASRError("tinylid_set_vad rejected the pinned Silero VAD model")
        library.lid_set_threads(lid, self._threads)

    def _load_model(self, library, pin, path, vad_path):
        err = ctypes.create_string_buffer(_ERR_BYTES)
        handle = library.load_file(str(path).encode("utf-8"), str(vad_path).encode("utf-8"), err, _ERR_BYTES)
        if not handle:
            raise TinyASRError(f"tinyasr_load_file failed for {pin['name']}: {_error_text(err)}")
        model = {"handle": handle, "pin": pin, "path": path}
        self._models.append(model)
        library.set_threads(handle, self._threads)
        codes = self._model_languages(library, pin, handle)
        if int(library.chunk_ms(handle)) <= 0:
            raise TinyASRProtocolError(f"model {pin['name']} reported an invalid chunk size")
        for code in pin["languages"]:
            lang = _normalize_language(code)
            if lang not in codes:
                raise TinyASRError(f"model {pin['name']} lacks its pinned language {code!r}")
            self._model_by_language[lang] = (model, codes[lang])

    @staticmethod
    def _model_languages(library, pin, handle) -> dict[str, str]:
        count = int(library.lang_count(handle))
        if not 0 < count <= _MAX_LANGS:
            raise TinyASRProtocolError(f"model {pin['name']} reported {count} languages")
        codes = {}
        for index in range(count):
            raw = library.lang(handle, index)
            if not isinstance(raw, bytes) or not raw:
                raise TinyASRProtocolError(f"model {pin['name']} returned an empty language code")
            try:
                code = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise TinyASRProtocolError(f"model {pin['name']} returned a non-UTF-8 language code") from exc
            normalized = _normalize_language(code, f"model language in {pin['name']}")
            if normalized in codes:
                raise TinyASRProtocolError(f"model {pin['name']} repeated language {code!r}")
            codes[normalized] = code
        return codes

    def _build_provenance(self, vad_pin, lid_pin, needed, vad_path, lid_path, pack_paths,
                          library_path, library_sha) -> dict:
        entries = {
            vad_pin["name"]: _model_entry(vad_path, vad_pin),
            lid_pin["name"]: _model_entry(lid_path, lid_pin),
        }
        for pin in needed:
            entries[pin["name"]] = _model_entry(pack_paths[pin["name"]], pin)
        return {
            "revision": UPSTREAM_REVISION,
            "models_revision": MODELS_REVISION,
            "api_version": API_VERSION,
            "threads": self._threads,
            "library_path": str(library_path),
            "library_sha256": library_sha,
            "languages": list(self._languages),
            "models": entries,
        }

    @property
    def languages(self) -> tuple[str, ...]:
        return self._languages

    @property
    def threads(self) -> int:
        return self._threads

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def vad_path(self) -> Path:
        return self._vad_path

    @property
    def provenance(self) -> dict:
        record = dict(self._provenance)
        record["languages"] = list(record["languages"])
        record["models"] = {
            name: {**entry, "languages": list(entry["languages"])}
            for name, entry in record["models"].items()
        }
        return record

    def _check_thread(self):
        if threading.get_ident() != self._owner:
            raise TinyASRError("TinyASR is owned by another thread")

    def _check_ready(self):
        if self._closed:
            raise TinyASRError("TinyASR is closed")
        self._check_thread()

    def session(self, language: str):
        self._check_ready()
        if not isinstance(language, str):
            raise TypeError("language must be a single string code")
        code = _normalize_language(language)
        if code not in self._languages:
            raise ValueError(f"language {language!r} is not loaded by this TinyASR")
        model, canonical = self._model_by_language[code]
        err = ctypes.create_string_buffer(_ERR_BYTES)
        handle = self._library.session_new(model["handle"], canonical.encode("utf-8"), None, 0, 0, err,
                                           _ERR_BYTES)
        if not handle:
            raise TinyASRError(f"tinyasr_session_new failed for {code}: {_error_text(err)}")
        session = Session(self, handle, code, self._library)
        self._sessions.add(session)
        try:
            raw = self._library.session_lang(handle)
            if not isinstance(raw, bytes) or not raw:
                raise TinyASRProtocolError("tinyasr_session_lang returned no language")
            try:
                returned = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise TinyASRProtocolError("tinyasr_session_lang returned invalid UTF-8") from exc
            if returned.lower() != canonical.lower():
                raise TinyASRProtocolError(f"session language {returned!r} does not match requested {canonical!r}")
        except BaseException:
            session._free_native()
            raise
        return session

    def _candidates(self, candidates) -> list[str]:
        if isinstance(candidates, (str, bytes)):
            raise TypeError("candidates must be an iterable of language codes, not a string")
        try:
            items = list(candidates)
        except TypeError as exc:
            raise TypeError("candidates must be an iterable of language codes") from exc
        if not items:
            raise ValueError("candidates must not be empty")
        ordered = []
        for item in items:
            if not isinstance(item, str):
                raise TypeError("candidates must contain language code strings")
            code = _normalize_language(item)
            if code not in self._languages:
                raise ValueError(f"candidate {item!r} is not loaded by this TinyASR")
            if code not in ordered:
                ordered.append(code)
        return ordered

    def detect(self, audio, candidates) -> Detection | None:
        self._check_ready()
        ordered = self._candidates(candidates)
        arr = _audio(audio)
        if arr.size == 0:
            return None
        lang_buffer = ctypes.create_string_buffer(32)
        probability = ctypes.c_float()
        result = int(self._library.lid_detect(
            self._lid, arr.ctypes.data_as(_C_FLOAT_P), arr.size, ",".join(ordered).encode("utf-8"),
            lang_buffer, 32, ctypes.pointer(probability)))
        if result == 0:
            return None
        if result != 1:
            raise TinyASRError(f"tinylid_detect failed (status {result})")
        return self._parse_detection(lang_buffer, probability, ordered)

    @staticmethod
    def _parse_detection(lang_buffer, probability, ordered) -> Detection:
        raw = lang_buffer.value
        if not raw:
            raise TinyASRProtocolError("tinylid_detect returned no language")
        try:
            returned = raw.decode("utf-8").lower()
        except UnicodeDecodeError as exc:
            raise TinyASRProtocolError("tinylid_detect returned invalid UTF-8") from exc
        if returned not in ordered:
            raise TinyASRProtocolError(f"tinylid_detect returned {returned!r}, outside the requested candidates")
        value = float(probability.value)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise TinyASRProtocolError(f"tinylid_detect returned invalid probability {value!r}")
        return Detection(returned, value)

    def speech(self, audio) -> np.ndarray:
        self._check_ready()
        arr = _audio(audio)
        if arr.size == 0:
            return np.zeros(0, np.float32)
        output = np.empty(arr.size, np.float32)
        written = int(self._library.lid_speech(
            self._lid, arr.ctypes.data_as(_C_FLOAT_P), arr.size, output.ctypes.data_as(_C_FLOAT_P)))
        if written < 0:
            raise TinyASRError("tinylid_speech failed")
        if written > arr.size:
            raise TinyASRProtocolError(f"tinylid_speech wrote {written} samples for {arr.size} input samples")
        return output[:written].copy()

    def close(self):
        if self._closed:
            return
        self._check_thread()
        self._close_native()

    def _close_native(self):
        if getattr(self, "_library", None) is not None:
            for session in list(getattr(self, "_sessions", ())):
                session._free_native()
            for model in self._models:
                handle = model.get("handle")
                if handle is not None:
                    model["handle"] = None
                    self._library.free(handle)
            self._models.clear()
            self._model_by_language.clear()
            if self._lid is not None:
                lid, self._lid = self._lid, None
                self._library.lid_free(lid)
        self._closed = True

    def __enter__(self):
        self._check_ready()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            if not getattr(self, "_closed", True):
                self._close_native()
        except BaseException:
            pass


def _context_argument(value):
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("context values must be strings or None")
    if "\x00" in value:
        raise ValueError("context values must not contain NUL")
    return value.encode("utf-8") if value else None


def _context_score(score) -> float:
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise TypeError("context score must be a number")
    value = float(score)
    if not math.isfinite(value):
        raise ValueError("context score must be finite")
    return value


class Session:
    """One streaming recognition session (single language, single thread)."""

    def __init__(self, engine: TinyASR, handle, language: str, library: _Library):
        self._engine = engine
        self._engine_ref = weakref.ref(engine)
        self._handle = handle
        self._library = library
        self._owner = engine._owner
        self._finished = False
        self._broken = False
        self._fed = False
        self.language = language

    @property
    def closed(self) -> bool:
        return self._handle is None

    def _check_thread(self):
        if threading.get_ident() != self._owner:
            raise TinyASRError("TinyASR session is owned by another thread")

    def _check_ready(self):
        if self._handle is None:
            raise TinyASRError("TinyASR session is closed")
        self._check_thread()
        if self._broken:
            raise TinyASRError("TinyASR session is unusable after an error")
        if self._finished:
            raise TinyASRError("TinyASR session is already finished")

    def push(self, audio) -> list:
        self._check_ready()
        arr = _audio(audio)
        if arr.size == 0:
            return []
        self._fed = True
        pointer = self._library.session_push(self._handle, arr.ctypes.data_as(_C_FLOAT_P), arr.size)
        if not pointer:
            self._broken = True
            raise TinyASRError("tinyasr_session_push returned no events")
        try:
            return _parse_events(ctypes.string_at(pointer))
        except TinyASRProtocolError:
            self._broken = True
            raise

    def finish(self) -> list:
        self._check_ready()
        pointer = self._library.session_finish(self._handle)
        if not pointer:
            self._broken = True
            raise TinyASRError("tinyasr_session_finish returned no events")
        self._finished = True
        try:
            return _parse_events(ctypes.string_at(pointer))
        except TinyASRProtocolError:
            self._broken = True
            raise

    def set_context(self, title=None, description=None, caption=None, score=0.0):
        self._check_ready()
        if self._fed:
            raise TinyASRError("context must be set before audio is pushed")
        arguments = [_context_argument(value) for value in (title, description, caption)]
        self._library.session_set_context(self._handle, arguments[0], arguments[1], arguments[2],
                                          _context_score(score))

    def _free_native(self):
        handle, self._handle = self._handle, None
        if handle is not None:
            try:
                self._library.session_free(handle)
            except BaseException:
                pass
            engine = self._engine_ref()
            if engine is not None:
                try:
                    engine._sessions.discard(self)
                except Exception:
                    pass

    def close(self):
        if self._handle is None:
            return
        self._check_thread()
        self._free_native()

    def __enter__(self):
        if self._handle is None:
            raise TinyASRError("TinyASR session is closed")
        self._check_thread()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            self._free_native()
        except BaseException:
            pass
