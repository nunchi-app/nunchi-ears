"""TinyASR binding: a fake library for the offline contract, and a slow real-model smoke.

Run the fast checks with `uv run pytest -q tests/test_tinyasr.py`; the real models need
`scripts/build_tinyasr.sh` and macOS `say`/`ffmpeg`: `uv run pytest -q -m slow tests/test_tinyasr.py`.
"""

import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from nunchi_ears import tinyasr

EXPECTED_BINDINGS = {
    "tinyasr_version", "tinyasr_load_file", "tinyasr_free", "tinyasr_set_threads",
    "tinyasr_chunk_ms", "tinyasr_lang_count", "tinyasr_lang",
    "tinyasr_session_new", "tinyasr_session_push", "tinyasr_session_finish",
    "tinyasr_session_lang", "tinyasr_session_set_context", "tinyasr_session_free",
    "tinylid_load", "tinylid_free", "tinylid_set_threads", "tinylid_set_vad",
    "tinylid_detect", "tinylid_speech",
}


_UNSET = object()


class FakeFunction:
    def __init__(self, library, name):
        self.library = library
        self.name = name
        self.argtypes = _UNSET
        self.restype = _UNSET

    def __call__(self, *args):
        assert self.argtypes is not _UNSET and self.restype is not _UNSET, f"{self.name}: signature not declared"
        return self.library.call(self.name, args)


class FakeLibrary:
    """A tiny Python stand-in for libtinyasr.dylib, with a reused JSON output buffer."""

    def __init__(self, langs_by_file=None):
        self.langs_by_file = langs_by_file or {
            "ko.tzf": ["ko"],
            "tr-az.tzf": ["tr", "az"],
            "en-ru-uk.tzf": ["en", "ru", "uk"],
        }
        self.functions = {}
        self.signatures = set()
        self.calls = []
        self.trace = []
        self.touched_file_api = []
        self.version = 10
        self.models = {}
        self.sessions = {}
        self.lid_handle = None
        self.next_handle = 0x1000
        self.live_handles = set()
        self.freed_handles = []
        self.join_order = []
        self.vad_bytes = None
        self.lid_bytes = None
        self.vad_set = False
        self.detect_calls = []
        self.speech_calls = []
        self.context_calls = []
        self.push_audio = []
        self.finish_calls = 0
        self.session_lang_calls = []

        self.fail_lid = False
        self.fail_vad = False
        self.vad_rc = 0
        self.fail_load_file_for = None
        self.load_error = "load failed"
        self.fail_session = False
        self.session_error = "session failed"
        self.session_lang_override = None
        self.push_null = False
        self.finish_null = False
        self.push_script = []
        self.finish_script = []
        self.detect_result = None
        self.detect_rc_override = None
        self.speech_error = False
        self.speech_return = None
        self.json_buf = ctypes.create_string_buffer(65536)

    def __getattr__(self, name):
        if name.startswith("tinyasr_file"):
            self.touched_file_api.append(name)
            raise AttributeError(f"forbidden recorded-file API {name}")
        if not name.startswith(("tinyasr_", "tinylid_")):
            raise AttributeError(name)
        if name not in self.functions:
            self.functions[name] = FakeFunction(self, name)
        return self.functions[name]

    def _set_err(self, err, msg):
        if err is not None:
            err.value = msg.encode("utf-8")[:511]

    def _allocate(self, kind, **info):
        handle = self.next_handle
        self.next_handle += 0x10
        self.live_handles.add(handle)
        info.update(kind=kind)
        if kind == "model":
            self.models[handle] = info
        elif kind == "session":
            self.sessions[handle] = info
        elif kind == "lid":
            self.lid_handle = handle
            self.lid_info = info
        return handle

    def _free(self, handle, kind):
        assert handle in self.live_handles, f"double or unknown free of {handle:x}"
        self.live_handles.remove(handle)
        self.freed_handles.append((kind, handle))
        self.join_order.append(f"{kind}_free")
        self.trace.append(("free", kind))
        if kind == "model":
            self.models.pop(handle, None)
        elif kind == "session":
            self.sessions.pop(handle, None)
        elif kind == "lid":
            self.lid_handle = None

    def _json(self, payload):
        if isinstance(payload, bytes):
            raw = payload
        elif isinstance(payload, str):
            raw = payload.encode("utf-8")
        else:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if len(raw) + 1 > len(self.json_buf):
            raise AssertionError("test payload too big for fake buffer")
        ctypes.memset(self.json_buf, 0, len(self.json_buf))
        ctypes.memmove(ctypes.addressof(self.json_buf), raw, len(raw))
        return ctypes.addressof(self.json_buf)

    def call(self, name, args):
        self.calls.append((name, args))
        self.trace.append((name, args))
        if name == "tinyasr_version":
            return self.version
        if name == "tinyasr_load_file":
            asr, vad, err, err_len = args
            asr = asr.decode() if isinstance(asr, bytes) else str(asr)
            vad = vad.decode() if isinstance(vad, bytes) else str(vad)
            base = os.path.basename(asr)
            if base == self.fail_load_file_for:
                self._set_err(err, self.load_error)
                return None
            if not os.path.basename(vad) == "silero_vad.onnx":
                self._set_err(err, "bad vad path")
                return None
            langs = list(self.langs_by_file.get(base, [base.rsplit(".", 1)[0]]))
            handle = self._allocate("model", file=base, path=asr, langs=langs)
            return handle
        if name == "tinyasr_free":
            (handle,) = args
            self._free(handle, "model")
            return None
        if name == "tinyasr_set_threads":
            return None
        if name == "tinyasr_chunk_ms":
            return 320
        if name == "tinyasr_lang_count":
            (handle,) = args
            return len(self.models[handle]["langs"])
        if name == "tinyasr_lang":
            handle, index = args
            return self.models[handle]["langs"][index].encode()
        if name == "tinyasr_session_new":
            model, lang, clock, beam, low_cpu, err, err_len = args
            if self.fail_session:
                self._set_err(err, self.session_error)
                return None
            assert model in self.models
            assert clock is None and beam == 0 and low_cpu == 0
            requested = lang.decode("utf-8")
            langs = self.models[model]["langs"]
            match = next((code for code in langs if code.lower() == requested.lower()), None)
            if match is None:
                self._set_err(err, f"language {requested} not in model")
                return None
            return self._allocate("session", model=model, language=match, finished=False)
        if name == "tinyasr_session_lang":
            (handle,) = args
            self.session_lang_calls.append(handle)
            if self.session_lang_override is not None:
                value = self.session_lang_override
                return value.encode() if isinstance(value, str) else value
            return self.sessions[handle]["language"].encode()
        if name == "tinyasr_session_push":
            handle, ptr, n = args
            assert handle in self.sessions
            assert not self.sessions[handle]["finished"]
            if n:
                raw = ctypes.string_at(ptr, n * 4)
                self.push_audio.append(np.frombuffer(raw, np.float32).copy())
            if self.push_null:
                return None
            if self.push_script:
                payload = self.push_script.pop(0)
            else:
                payload = []
            return self._json(payload)
        if name == "tinyasr_session_finish":
            (handle,) = args
            assert handle in self.sessions
            self.finish_calls += 1
            self.sessions[handle]["finished"] = True
            if self.finish_null:
                return None
            payload = self.finish_script.pop(0) if self.finish_script else []
            return self._json(payload)
        if name == "tinyasr_session_set_context":
            handle, title, description, caption, score = args
            assert handle in self.sessions
            self.context_calls.append((handle, title, description, caption, score))
            return None
        if name == "tinyasr_session_free":
            (handle,) = args
            self._free(handle, "session")
            return None
        if name == "tinylid_load":
            ptr, n = args
            self.lid_bytes = ctypes.string_at(ptr, n)
            if self.fail_lid:
                return None
            return self._allocate("lid")
        if name == "tinylid_free":
            (handle,) = args
            self._free(handle, "lid")
            return None
        if name == "tinylid_set_vad":
            handle, ptr, n = args
            assert handle == self.lid_handle
            self.vad_bytes = ctypes.string_at(ptr, n)
            if self.vad_rc != 0 or self.fail_vad:
                return -1
            self.vad_set = True
            return 0
        if name == "tinylid_set_threads":
            return None
        if name == "tinylid_detect":
            handle, ptr, n, candidates, lang_buf, lang_len, p_ptr = args
            assert handle == self.lid_handle
            assert self.vad_set, "VAD must be set before detect"
            audio = np.frombuffer(ctypes.string_at(ptr, n * 4), np.float32).copy() if n else np.zeros(0, np.float32)
            self.detect_calls.append((audio, candidates.decode("utf-8") if candidates is not None else None, lang_len))
            if self.detect_rc_override is not None:
                return self.detect_rc_override
            if self.detect_result is None:
                return 0
            lang, probability = self.detect_result
            lang_bytes = lang.encode("utf-8")
            assert len(lang_bytes) < lang_len
            lang_buf.value = lang_bytes
            p_ptr.contents.value = probability
            return 1
        if name == "tinylid_speech":
            handle, ptr, n, out_ptr = args
            assert handle == self.lid_handle
            assert self.vad_set, "VAD must be set before speech"
            self.speech_calls.append(n)
            if self.speech_error:
                return -1
            if self.speech_return is not None:
                return self.speech_return
            for i in range(n):
                out_ptr[i] = ptr[i]
            return n
        raise AssertionError(f"unexpected call {name}")

    def signature_names(self):
        return {name for name, fn in self.functions.items()
                if fn.argtypes is not _UNSET and fn.restype is not _UNSET}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pins(files):
    entries = []
    for name, role, langs, data in files:
        entries.append({
            "name": name, "role": role, "languages": list(langs), "version": 10,
            "url": f"https://huggingface.co/TelegramMessenger/TinyASR/resolve/{tinyasr.MODELS_REVISION}/models/{name}.gz",
            "packed": f"{name}.gz", "packed_size": len(data), "packed_sha256": _sha(data),
            "size": len(data), "sha256": _sha(data),
        })
    return {
        "upstream": {"repository": "https://github.com/dkaraush/tinyasr",
                     "revision": tinyasr.UPSTREAM_REVISION, "api_version": tinyasr.API_VERSION},
        "models": {"repository": "TelegramMessenger/TinyASR", "revision": tinyasr.MODELS_REVISION,
                   "files": entries},
    }


DEFAULT_FILES = [
    ("silero_vad.onnx", "vad", (), b"vad-bytes"),
    ("tinylid.bin", "lid", (), b"lid-bytes"),
    ("ko.tzf", "pack", ("ko",), b"ko-pack"),
    ("tr-az.tzf", "pack", ("tr", "az"), b"tr-az-pack"),
    ("en-ru-uk.tzf", "pack", ("en", "ru", "uk"), b"en-pack"),
]


@dataclass
class Env:
    cache: Path
    pins: dict
    fake: FakeLibrary
    lib: Path


def make_env(tmp_path, monkeypatch, files=None, revision=None, api_version=None, fake=None):
    files = files or DEFAULT_FILES
    cache = tmp_path / "cache"
    lib_dir = cache / "lib"
    models = cache / "models"
    lib_dir.mkdir(parents=True)
    models.mkdir(parents=True)
    for name, _role, _langs, data in files:
        (models / name).write_bytes(data)
    lib = lib_dir / "libtinyasr.dylib"
    lib.write_bytes(b"fake-library")
    sidecar = lib_dir / "libtinyasr.revision.json"
    sidecar.write_text(json.dumps({"revision": revision or tinyasr.UPSTREAM_REVISION,
                                   "api_version": api_version if api_version is not None else tinyasr.API_VERSION}))
    pins = _pins(files)
    packs = {name: list(langs) for name, role, langs, _ in files if role == "pack"}
    fake = fake or FakeLibrary(packs)
    monkeypatch.setattr(tinyasr, "CACHE", cache)
    monkeypatch.setattr(tinyasr, "PINS", pins)
    monkeypatch.setattr(tinyasr, "_CDLL", lambda path: fake)
    return Env(cache, pins, fake, lib)


def native_calls(fake, name):
    return [args for called, args in fake.calls if called == name]


# --- manifest and provenance -------------------------------------------------

def test_real_manifest_pins_are_complete_and_pinned_https():
    assert tinyasr.UPSTREAM_REVISION == "caecfc07cc1ebc5cc13337642ae7641c56455a6d"
    assert tinyasr.MODELS_REVISION == "e536ec4abc61625b162a37275b9bdb6b23c1cc5d"
    assert tinyasr.API_VERSION == 10
    entries = {item["role"]: [] for item in tinyasr.PINS["models"]["files"]}
    for item in tinyasr.PINS["models"]["files"]:
        entries.setdefault(item["role"], []).append(item)
        assert len(item["sha256"]) == 64 and len(item["packed_sha256"]) == 64
        assert item["size"] > 0 and item["packed_size"] > 0 and item["version"] == 10
        assert item["url"].startswith(
            f"https://huggingface.co/TelegramMessenger/TinyASR/resolve/{tinyasr.MODELS_REVISION}/models/")
    assert len(entries["vad"]) == 1 and len(entries["lid"]) == 1
    languages = {lang for item in entries["pack"] for lang in item["languages"]}
    assert {"ko", "tr", "en"} <= languages


def test_loads_requested_packs_keeps_them_resident_and_records_provenance(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    with tinyasr.TinyASR(["ko", "tr", "en"], threads=3) as tiny:
        assert tiny.languages == ("ko", "tr", "en")
        assert tiny.threads == 3
        assert tiny.vad_path == env.cache / "models" / "silero_vad.onnx"
        assert tinyasr.UPSTREAM_REVISION == env.pins["upstream"]["revision"]
        assert env.fake.signature_names() == EXPECTED_BINDINGS
        assert env.fake.touched_file_api == []
        loaded = sorted(os.path.basename(args[0].decode()) for args in native_calls(env.fake, "tinyasr_load_file"))
        assert loaded == ["en-ru-uk.tzf", "ko.tzf", "tr-az.tzf"]
        assert [args[1] for args in native_calls(env.fake, "tinyasr_set_threads")] == [3, 3, 3]
        assert env.fake.vad_bytes == b"vad-bytes" and env.fake.lid_bytes == b"lid-bytes"
        assert [args[1] for args in native_calls(env.fake, "tinylid_set_threads")] == [3]
        prov = tiny.provenance
        assert prov["revision"] == tinyasr.UPSTREAM_REVISION
        assert prov["models_revision"] == tinyasr.MODELS_REVISION
        assert prov["api_version"] == 10
        assert prov["threads"] == 3
        assert prov["library_path"] == str(env.lib)
        assert prov["library_sha256"] == _sha(b"fake-library")
        assert prov["languages"] == ["ko", "tr", "en"]
        assert set(prov["models"]) == {"silero_vad.onnx", "tinylid.bin", "ko.tzf", "tr-az.tzf", "en-ru-uk.tzf"}
        assert prov["models"]["ko.tzf"]["sha256"] == _sha(b"ko-pack")
        assert prov["models"]["ko.tzf"]["size"] == len(b"ko-pack")
        assert prov["models"]["silero_vad.onnx"]["path"] == str(env.cache / "models" / "silero_vad.onnx")
        prov["models"]["ko.tzf"]["size"] = 0
        assert tiny.provenance["models"]["ko.tzf"]["size"] == len(b"ko-pack")
    assert env.fake.live_handles == set()


def test_only_needed_packs_load_and_shared_pack_loads_once(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    with tinyasr.TinyASR(["en", "ru", "en"]) as tiny:
        assert tiny.languages == ("en", "ru")
        loaded = [os.path.basename(args[0].decode()) for args in native_calls(env.fake, "tinyasr_load_file")]
        assert loaded == ["en-ru-uk.tzf"]
        assert set(tiny.provenance["models"]) == {"silero_vad.onnx", "tinylid.bin", "en-ru-uk.tzf"}
        with tiny.session("ru") as session:
            assert session.language == "ru"
    with pytest.raises(ValueError):
        tinyasr.TinyASR(["fr"])
    with pytest.raises(TypeError):
        tinyasr.TinyASR("ko")
    with pytest.raises(ValueError):
        tinyasr.TinyASR([])
    with pytest.raises(ValueError):
        tinyasr.TinyASR(["ko"], threads=0)
    with pytest.raises(ValueError):
        tinyasr.TinyASR(["ko"], threads=True)


# --- unavailable artifacts and cleanup on failure ----------------------------

@pytest.mark.parametrize("damage", ["missing_model", "wrong_model_digest"])
def test_missing_or_bad_model_is_unavailable_before_loading(tmp_path, monkeypatch, damage):
    env = make_env(tmp_path, monkeypatch)
    path = env.cache / "models" / "ko.tzf"
    if damage == "missing_model":
        path.unlink()
    else:
        path.write_bytes(b"ko-PACK")  # same size, other bytes
    called = []
    monkeypatch.setattr(tinyasr, "_CDLL", lambda path: called.append(path))
    with pytest.raises(tinyasr.TinyASRUnavailable, match="build_tinyasr.sh"):
        tinyasr.TinyASR(["ko"])
    assert called == []


@pytest.mark.parametrize("change", ["missing_lib", "missing_sidecar", "wrong_revision", "wrong_sidecar_api",
                                    "symlink_model", "symlink_lib"])
def test_untrusted_or_unpinned_files_are_unavailable(tmp_path, monkeypatch, change):
    if change == "wrong_revision":
        env = make_env(tmp_path, monkeypatch, revision="0" * 40)
    elif change == "wrong_sidecar_api":
        env = make_env(tmp_path, monkeypatch, api_version=9)
    else:
        env = make_env(tmp_path, monkeypatch)
    called = []
    monkeypatch.setattr(tinyasr, "_CDLL", lambda path: called.append(path))
    if change == "missing_lib":
        env.lib.unlink()
    elif change == "missing_sidecar":
        (env.lib.parent / "libtinyasr.revision.json").unlink()
    elif change == "symlink_model":
        target = tmp_path / "outside-model"
        target.write_bytes((env.cache / "models" / "ko.tzf").read_bytes())
        (env.cache / "models" / "ko.tzf").unlink()
        (env.cache / "models" / "ko.tzf").symlink_to(target)
    elif change == "symlink_lib":
        target = tmp_path / "outside-lib"
        target.write_bytes(env.lib.read_bytes())
        env.lib.unlink()
        env.lib.symlink_to(target)
    with pytest.raises(tinyasr.TinyASRUnavailable):
        tinyasr.TinyASR(["ko"])
    assert called == []


def test_native_api_version_mismatch_is_unavailable_and_leaks_nothing(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    env.fake.version = 11
    with pytest.raises(tinyasr.TinyASRUnavailable, match="version"):
        tinyasr.TinyASR(["ko"])
    assert env.fake.live_handles == set()
    assert [name for name, _ in env.fake.calls] == ["tinyasr_version"]


def test_every_init_failure_frees_already_acquired_handles(tmp_path, monkeypatch):
    cases = [
        ("fail_lid", lambda fake: setattr(fake, "fail_lid", True), tinyasr.TinyASRError),
        ("fail_vad", lambda fake: setattr(fake, "vad_rc", -1), tinyasr.TinyASRError),
        ("fail_pack", lambda fake: setattr(fake, "fail_load_file_for", "tr-az.tzf"), tinyasr.TinyASRError),
    ]
    for label, configure, expected in cases:
        env = make_env(tmp_path / label, monkeypatch)
        configure(env.fake)
        with pytest.raises(expected):
            tinyasr.TinyASR(["ko", "tr"])
        assert env.fake.live_handles == set(), label
        assert env.fake.touched_file_api == [], label


def test_native_load_error_text_is_reported(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    env.fake.fail_load_file_for = "ko.tzf"
    env.fake.load_error = "corrupted model"
    with pytest.raises(tinyasr.TinyASRError, match="corrupted model"):
        tinyasr.TinyASR(["ko"])
    assert env.fake.live_handles == set()


# --- sessions, context, lifecycle -------------------------------------------

def test_session_lifecycle_cleanup_and_owner_thread(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    tiny = tinyasr.TinyASR(["ko", "tr"])
    with tiny:
        with tiny.session("ko") as session:
            assert session.language == "ko" and not session.closed
            new_args = native_calls(env.fake, "tinyasr_session_new")[0]
            assert new_args[1] == b"ko" and new_args[2] is None and new_args[3] == 0 and new_args[4] == 0
            session.push(np.zeros(10, np.float32))
            session.finish()
            assert session.closed is False
            with pytest.raises(tinyasr.TinyASRError):
                session.push(np.zeros(2, np.float32))
            with pytest.raises(tinyasr.TinyASRError):
                session.finish()
        assert session.closed
        frees_before = len(env.fake.freed_handles)
        session.close()
        assert len(env.fake.freed_handles) == frees_before
        with pytest.raises(ValueError):
            tiny.session("az")  # in tr-az.tzf, but not among requested languages
        with pytest.raises(ValueError):
            tiny.session("ko,tr")
        with pytest.raises(TypeError):
            tiny.session(None)
    assert env.fake.live_handles == set()
    with pytest.raises(tinyasr.TinyASRError):
        tiny.session("ko")
    with pytest.raises(tinyasr.TinyASRError):
        tiny.detect(np.zeros(4, np.float32), ["ko"])
    # provenance and fixed paths remain readable (no native call)
    assert tiny.languages == ("ko", "tr")
    assert tiny.vad_path.name == "silero_vad.onnx"
    tiny.close()


def test_session_failure_and_bad_session_language_cleanup(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    with tinyasr.TinyASR(["ko"]) as tiny:
        env.fake.fail_session = True
        env.fake.session_error = "cannot start"
        with pytest.raises(tinyasr.TinyASRError, match="cannot start"):
            tiny.session("ko")
        assert env.fake.sessions == {}
        env.fake.fail_session = False
        env.fake.session_lang_override = "tr"
        with pytest.raises(tinyasr.TinyASRProtocolError):
            tiny.session("ko")
        assert env.fake.sessions == {}
    assert env.fake.live_handles == set()


def test_closing_engine_frees_sessions_models_then_lid(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    tiny = tinyasr.TinyASR(["ko", "tr"])
    first = tiny.session("ko")
    second = tiny.session("tr")
    tiny.close()
    assert first.closed and second.closed
    assert env.fake.live_handles == set()
    assert env.fake.join_order[:2] == ["session_free", "session_free"]
    assert env.fake.join_order[2:4] == ["model_free", "model_free"]
    assert env.fake.join_order[-1] == "lid_free"
    tiny.close()
    with pytest.raises(tinyasr.TinyASRError):
        first.push(np.zeros(2, np.float32))


def test_session_context_must_come_before_speech(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    with tinyasr.TinyASR(["ko"]) as tiny, tiny.session("ko") as session:
        session.set_context("Nunchi", "desc", None, 1.5)
        assert env.fake.context_calls[-1][1:] == (b"Nunchi", b"desc", None, 1.5)
        session.set_context()
        assert env.fake.context_calls[-1][1:] == (None, None, None, 0.0)
        with pytest.raises(TypeError):
            session.set_context(123)
        with pytest.raises(ValueError):
            session.set_context("bad\x00name")
        with pytest.raises((TypeError, ValueError)):
            session.set_context("ok", score=True)
        with pytest.raises(ValueError):
            session.set_context("ok", score=float("nan"))
        session.push(np.zeros(0, np.float32))
        session.set_context("still before speech")
        session.push(np.ones(4, np.float32))
        with pytest.raises(tinyasr.TinyASRError):
            session.set_context("too late")
        session.finish()
        with pytest.raises(tinyasr.TinyASRError):
            session.set_context("after finish")


# --- events -----------------------------------------------------------------

def test_events_are_strict_dataclasses_with_owned_copies_and_joins(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    first = [
        {"type": "partial", "open": [{"text": "안", "start": 0.0, "end": 0.04},
                                     {"text": "녕", "start": 0.04, "end": 0.08, "join": True}], "tail": []},
        {"type": "commit", "words": [{"text": "A", "start": 0, "end": 1},
                                     {"text": "B", "start": 1, "end": 2, "join": True}]},
    ]
    second = [
        {"type": "replace", "words": [{"text": "new", "start": 0.5, "end": 1.5}]},
        {"type": "eou", "at": 2.0, "p": 0.93},
    ]
    env.fake.push_script = [first, second, [], []]
    env.fake.finish_script = [[{"type": "commit", "words": [{"text": "끝", "start": 2.0, "end": 2.5}]}]]
    with tinyasr.TinyASR(["ko"]) as tiny, tiny.session("ko") as session:
        events1 = session.push(np.arange(6, dtype=np.float32).reshape(3, 2)[:, 0])
        assert isinstance(events1, list) and len(events1) == 2
        assert isinstance(events1[0], tinyasr.Partial)
        assert [w.text for w in events1[0].open] == ["안", "녕"]
        assert events1[0].open[1].join is True and events1[0].open[0].join is False
        assert events1[0].tail == ()
        assert isinstance(events1[1], tinyasr.Commit)
        assert [w.text for w in events1[1].words] == ["A", "B"]
        events2 = session.push(np.zeros(4, np.float32))
        # The fake overwrote its single JSON buffer; the old objects still own their values.
        assert [w.text for w in events1[1].words] == ["A", "B"]
        assert isinstance(events2[0], tinyasr.Replace) and events2[0].words[0].text == "new"
        assert isinstance(events2[1], tinyasr.Eou) and events2[1].at == 2.0 and events2[1].p == 0.93
        finished = session.finish()
        assert isinstance(finished[0], tinyasr.Commit)
        assert tinyasr.render_words(events1[1].words) == "AB"
        assert tinyasr.render_words(events1[0].open) == "안녕"
        assert tinyasr.render_words([tinyasr.Word("A", 0, 1), tinyasr.Word("B", 1, 2),
                                     tinyasr.Word("C", 2, 3, True)]) == "A BC"
        assert tinyasr.render_words([]) == ""


@pytest.mark.parametrize("payload", [
    "not json",
    "{}",
    "[1]",
    '[{"type":"nope"}]',
    '[{"type":"commit"}]',
    '[{"type":"commit","words":[],"extra":1}]',
    '[{"type":"commit","words":"x"}]',
    '[{"type":"commit","words":[{"text":"a","start":0}]}]',
    '[{"type":"commit","words":[{"text":"a","start":0,"end":1,"extra":1}]}]',
    '[{"type":"commit","words":[{"text":"","start":0,"end":1}]}]',
    '[{"type":"commit","words":[{"text":"a\\u0000","start":0,"end":1}]}]',
    '[{"type":"commit","words":[{"text":"a","start":0,"end":1,"join":"yes"}]}]',
    '[{"type":"commit","words":[{"text":"a","start":true,"end":1}]}]',
    '[{"type":"commit","words":[{"text":"a","start":-0.1,"end":1}]}]',
    '[{"type":"commit","words":[{"text":"a","start":2,"end":1}]}]',
    '[{"type":"partial","open":[]}]',
    '[{"type":"partial","open":"x","tail":[]}]',
    '[{"type":"eou","at":1,"p":NaN}]',
    '[{"type":"eou","at":1,"p":Infinity}]',
    '[{"type":"eou","at":-1,"p":0.5}]',
    '[{"type":"eou","at":1,"p":1.1}]',
    '[{"type":"eou","at":1,"p":0.5,"p":0.4}]',
    '[{"type":"eou","at":1}]',
    '[{"type":"column"}]',
])
def test_invalid_events_fail_closed_and_still_free(tmp_path, monkeypatch, payload):
    env = make_env(tmp_path, monkeypatch)
    env.fake.push_script = [payload]
    tiny = tinyasr.TinyASR(["ko"])
    session = tiny.session("ko")
    with pytest.raises(tinyasr.TinyASRProtocolError):
        session.push(np.zeros(2, np.float32))
    with pytest.raises(tinyasr.TinyASRError):
        session.push(np.zeros(2, np.float32))
    session.close()
    tiny.close()
    assert env.fake.live_handles == set()


def test_null_json_push_or_finish_is_an_error(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    env.fake.push_null = True
    with tinyasr.TinyASR(["ko"]) as tiny, tiny.session("ko") as session:
        with pytest.raises(tinyasr.TinyASRError):
            session.push(np.zeros(2, np.float32))
        env.fake.push_null = False
    with tinyasr.TinyASR(["ko"]) as tiny, tiny.session("ko") as session:
        env.fake.finish_null = True
        with pytest.raises(tinyasr.TinyASRError):
            session.finish()
    assert env.fake.live_handles == set()


# --- audio validation -------------------------------------------------------

def test_audio_is_copied_to_contiguous_float32_and_bad_input_rejected(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    base = np.array([0.1, 9.0, -0.2, 8.0, 0.3, 7.0], np.float32)
    view = base[::2]  # non-contiguous: [0.1, -0.2, 0.3]
    assert not view.flags["C_CONTIGUOUS"]
    with tinyasr.TinyASR(["ko"]) as tiny, tiny.session("ko") as session:
        session.push(view)
        np.testing.assert_allclose(env.fake.push_audio[-1], [0.1, -0.2, 0.3], rtol=0, atol=1e-6)
        assert env.fake.push_audio[-1].flags["C_CONTIGUOUS"]
        session.push(np.array([0.25, -0.5], np.float64))
        np.testing.assert_allclose(env.fake.push_audio[-1], [0.25, -0.5], rtol=0, atol=1e-6)
        count = len(env.fake.push_audio)
        session.push(np.zeros(0, np.float32))
        assert len(env.fake.push_audio) == count
        with pytest.raises(TypeError):
            session.push(np.array([1, 2], np.int16))
        with pytest.raises(TypeError):
            session.push([0.1, 0.2])
        with pytest.raises(ValueError):
            session.push(np.zeros((2, 2), np.float32))
        with pytest.raises(ValueError):
            session.push(np.array([0.0, np.nan], np.float32))
        with pytest.raises(ValueError):
            session.push(np.array([0.0, np.inf], np.float32))


# --- detection and speech ---------------------------------------------------

def test_detect_uses_restricted_guest_first_candidates_and_vad(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    audio = np.array([0.1, -0.2, 0.3], np.float32)
    with tinyasr.TinyASR(["ko", "tr", "en"]) as tiny:
        env.fake.detect_result = ("tr", 0.8)
        detection = tiny.detect(audio, ["ko", "tr", "ko", "en"])
        assert detection.language == "tr" and detection.probability == pytest.approx(0.8)
        seen_audio, candidates, lang_len = env.fake.detect_calls[-1]
        np.testing.assert_allclose(seen_audio, audio)
        assert candidates == "ko,tr,en" and lang_len == 32
        assert env.fake.vad_set and env.fake.vad_bytes == b"vad-bytes"
        env.fake.detect_result = None
        assert tiny.detect(audio, ["ko"]) is None
        count = len(env.fake.detect_calls)
        assert tiny.detect(np.zeros(0, np.float32), ["ko"]) is None
        assert len(env.fake.detect_calls) == count
        for bad in (["ru"], [], "ko,tr", [""], ["ko", 1]):
            with pytest.raises((ValueError, TypeError)):
                tiny.detect(audio, bad)
        env.fake.detect_rc_override = -1
        with pytest.raises(tinyasr.TinyASRError):
            tiny.detect(audio, ["ko"])
        env.fake.detect_rc_override = None
        env.fake.detect_result = ("en", 1.0)
        assert tiny.detect(audio, ["en"]) == tinyasr.Detection("en", 1.0)
        env.fake.detect_result = ("fr", 0.9)
        with pytest.raises(tinyasr.TinyASRProtocolError):
            tiny.detect(audio, ["ko"])
        for bad_p in (float("nan"), 1.5, -0.01):
            env.fake.detect_result = ("ko", bad_p)
            with pytest.raises(tinyasr.TinyASRProtocolError):
                tiny.detect(audio, ["ko"])
    with pytest.raises(tinyasr.TinyASRError):
        tiny.detect(audio, ["ko"])


def test_speech_returns_owned_vad_filtered_samples(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    audio = np.array([0.1, -0.2, 0.3, -0.4], np.float32)
    with tinyasr.TinyASR(["ko"]) as tiny:
        result = tiny.speech(audio)
        assert result.dtype == np.float32 and result.flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(result, audio)
        env.fake.speech_return = 2
        result = tiny.speech(audio)
        np.testing.assert_allclose(result, audio[:2])
        assert result.base is None  # a copy, not a view into a dead buffer
        env.fake.speech_return = 9
        with pytest.raises(tinyasr.TinyASRProtocolError):
            tiny.speech(audio)
        env.fake.speech_error = True
        with pytest.raises(tinyasr.TinyASRError):
            tiny.speech(audio)
        env.fake.speech_error = False
        env.fake.speech_return = None
        count = len(env.fake.speech_calls)
        assert tiny.speech(np.zeros(0, np.float32)).size == 0
        assert len(env.fake.speech_calls) == count
        with pytest.raises(ValueError):
            tiny.speech(np.array([np.nan], np.float32))


# --- thread ownership -------------------------------------------------------

def test_engine_and_sessions_are_owned_by_one_thread(tmp_path, monkeypatch):
    env = make_env(tmp_path, monkeypatch)
    with tinyasr.TinyASR(["ko"]) as tiny, tiny.session("ko") as session:
        errors = []
        calls_before = len(env.fake.calls)
        for target in (lambda: tiny.session("ko"), lambda: tiny.detect(np.zeros(2, np.float32), ["ko"]),
                       lambda: tiny.speech(np.zeros(2, np.float32)), lambda: tiny.close(),
                       lambda: session.push(np.zeros(2, np.float32)), lambda: session.finish(),
                       lambda: session.set_context("x"), lambda: session.close()):
            thread = threading.Thread(target=lambda f=target: _catch(f, errors))
            thread.start()
            thread.join()
        assert len(errors) == 8
        assert all(isinstance(error, tinyasr.TinyASRError) for error in errors)
        assert any("thread" in str(error) for error in errors)
        assert len(env.fake.calls) == calls_before
        # still usable on the owner thread
        session.push(np.zeros(2, np.float32))


def _catch(fn, errors):
    try:
        fn()
    except BaseException as error:
        errors.append(error)


def test_default_threads_reads_performance_cores_from_sysctl(monkeypatch):
    real_run = subprocess.run

    def fake_run(args, **kwargs):
        if args[:2] == ["sysctl", "-n"]:
            return subprocess.CompletedProcess(args, 0, stdout=b"4\n", stderr=b"")
        return real_run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert tinyasr.default_threads() == 4

    def broken(*args, **kwargs):
        raise OSError("no sysctl")

    monkeypatch.setattr(subprocess, "run", broken)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    assert tinyasr.default_threads() == 4
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert tinyasr.default_threads() == 1


# --- real model smoke (slow) ------------------------------------------------

CACHE_READY = (
    (tinyasr.CACHE / "lib" / "libtinyasr.dylib").is_file()
    and (tinyasr.CACHE / "lib" / "libtinyasr.revision.json").is_file()
    and all((tinyasr.CACHE / "models" / item["name"]).is_file()
            for item in tinyasr.PINS["models"]["files"])
)


@pytest.mark.slow
@pytest.mark.skipif(not CACHE_READY, reason="run scripts/build_tinyasr.sh first")
@pytest.mark.skipif(not (shutil.which("say") and shutil.which("ffmpeg")), reason="needs macOS say and ffmpeg")
def test_real_models_synthesized_smoke(tmp_path):
    from nunchi_ears.vad import WINDOW, SileroGate

    voices = [
        ("en", "Samantha", "Hello, how was your day?"),
        ("tr", "Yelda", "Merhaba, bugün nasılsın?"),
        ("ko", "Yuna", "안녕하세요. 오늘 하루는 어땠어요?"),
    ]
    audio = {}
    for code, voice, text in voices:
        aiff = tmp_path / f"{code}.aiff"
        raw = tmp_path / f"{code}.raw"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(aiff), "-ar", "16000", "-ac", "1",
                        "-f", "s16le", str(raw)], check=True)
        audio[code] = np.fromfile(raw, np.int16).astype(np.float32) / 32768.0

    with tinyasr.TinyASR(("ko", "tr", "en")) as tiny:
        prov = tiny.provenance
        assert prov["revision"] == "caecfc07cc1ebc5cc13337642ae7641c56455a6d"
        assert prov["models_revision"] == "e536ec4abc61625b162a37275b9bdb6b23c1cc5d"
        assert prov["api_version"] == 10
        assert 1 <= prov["threads"] <= 64
        assert prov["library_sha256"] == _sha(tinyasr.CACHE.joinpath("lib", "libtinyasr.dylib").read_bytes())
        assert set(prov["models"]) == {"silero_vad.onnx", "tinylid.bin", "ko.tzf", "tr-az.tzf", "en-ru-uk.tzf"}
        for name, digest in {
            "silero_vad.onnx": "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
            "tinylid.bin": "fd4535843d26625a3267b5ca269e145007c62188da718672930bb409653e64bc",
            "ko.tzf": "e35c44fd5da9f41daed7a7a2f18ef5cf3c00946a828de698258a28dce367dc4b",
            "tr-az.tzf": "7026d94521e77c9a85daa14a24a5b255cb27fce9455de2bb4d1c92a3ff2cd3e6",
            "en-ru-uk.tzf": "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69",
        }.items():
            assert prov["models"][name]["sha256"] == digest
        assert tiny.vad_path.is_file() and tiny.vad_path.name == "silero_vad.onnx"

        # The same pinned Silero file must work with the existing sherpa-onnx gate.
        gate = SileroGate(tiny.vad_path)
        speech = audio["en"]
        windows = [speech[i:i + WINDOW] for i in range(0, len(speech) - WINDOW, WINDOW)]
        assert any(gate(window) for window in windows)
        noise_gate = SileroGate(tiny.vad_path)
        assert not any(noise_gate(np.zeros(WINDOW, np.float32)) for _ in range(30))

        # Restricted TinyLID with the speech-only VAD helper.
        for code in ("en", "tr", "ko"):
            detected = tiny.detect(audio[code], ["ko", "tr", "en"])
            assert detected is not None and detected.language == code and 0.0 <= detected.probability <= 1.0
        assert tiny.detect(np.zeros(16000, np.float32), ["ko", "tr", "en"]) is None
        filtered = tiny.speech(np.concatenate([audio["en"], np.zeros(16000, np.float32)]))
        assert filtered.dtype == np.float32 and 0 < filtered.size <= audio["en"].size + 16000

        expected = {"en": ("hello", "day"), "tr": ("merhaba", "nasıl"), "ko": ("안녕", "오늘")}
        for code in ("ko", "tr", "en"):
            with tiny.session(code) as session:
                session.set_context(title="Nunchi")
                feed = np.concatenate([audio[code], np.zeros(16000 * 2, np.float32)]) if code == "en" else audio[code]
                events = []
                for start in range(0, len(feed), 3200):
                    events.extend(session.push(feed[start:start + 3200]))
                events.extend(session.finish())
                commits = [event for event in events if isinstance(event, (tinyasr.Commit, tinyasr.Replace))]
                words = [word for event in commits for word in event.words]
                text = tinyasr.render_words(words).lower()
                assert text.strip(), f"no words for {code}: {events!r}"
                assert any(word in text for word in expected[code]), f"{code}: {text!r}"
                if code == "ko":
                    assert any(word.join for word in words), "Korean syllables should join"
                if code == "en":
                    assert any(isinstance(event, tinyasr.Eou) for event in events)
                with pytest.raises(tinyasr.TinyASRError):
                    session.push(np.zeros(2, np.float32))

        # Closing an early session and opening another on the same engine replays a language switch.
        cancelled = tiny.session("ko")
        cancelled.push(audio["ko"][:3200])
        cancelled.close()
        with tiny.session("tr") as replayed:
            events = replayed.push(audio["tr"]) + replayed.finish()
            words = [word for event in events if isinstance(event, tinyasr.Commit) for word in event.words]
            assert "merhaba" in tinyasr.render_words(words).lower()
    with pytest.raises(tinyasr.TinyASRError):
        tiny.session("en")
