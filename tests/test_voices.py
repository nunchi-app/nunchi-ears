"""Persistent voice memory (§8.7): the voices file, its lock and its quarantine."""

import base64
import json
import stat
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

import nunchi_ears.voices as voices_module
from nunchi_ears.voices import (
    FORMAT_VERSION,
    MAX_VOICES,
    VoiceStore,
    _decode_exemplar,
    _load_voice,
    _numeric_id,
    _valid_dim,
    _valid_entry,
    _valid_next_id,
    clean_name,
    forget_all,
)

EX = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
EX2 = np.array([0.0, 1.0, 0.0, 0.0], np.float32)


def paths(tmp_path):
    directory = tmp_path / "nunchi-ears"
    return directory / "voices.json", directory / "voices.lock"


def entry(voice_id, exemplars):
    return {
        "id": voice_id,
        "name": voice_id,
        "exemplars": [base64.b64encode(np.asarray(e, np.float32).tobytes()).decode("ascii")
                      for e in exemplars],
        "votes": {},
        "created": "2026-01-01T00:00:00",
        "updated": "2026-01-01T00:00:00",
    }


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_add_rename_remove_round_trips_through_a_reopen(tmp_path):
    path, lock = paths(tmp_path)
    store = VoiceStore.open(path, lock)
    first = store.add("Yebin", [EX], {"en": 2})
    store.rename(first.id, "Yebin K")
    second = store.add("Guest", [EX2], {"ko": 1})
    assert store.remove(second.id) is True
    store.close()

    reopened = VoiceStore.open(path, lock)
    assert reopened.count == 1
    voice = reopened.voices[0]
    assert (voice.id, voice.name, voice.votes) == ("v1", "Yebin K", {"en": 2})
    assert np.array_equal(voice.exemplars[0], EX)
    reopened.close()


def test_ids_are_never_reused_and_next_id_persists(tmp_path):
    path, lock = paths(tmp_path)
    store = VoiceStore.open(path, lock)
    first = store.add("First", [EX], {})
    assert first.id == "v1"
    store.remove(first.id)
    assert store.add("Second", [EX], {}).id == "v2"
    store.close()

    reopened = VoiceStore.open(path, lock)
    assert reopened.add("Third", [EX], {}).id == "v3"
    reopened.close()


def test_the_file_is_0600_the_directory_0700_and_no_temp_files_remain(tmp_path):
    path, lock = paths(tmp_path)
    store = VoiceStore.open(path, lock)
    voice = store.add("Yebin", [EX], {})
    store.rename(voice.id, "Yebin K")

    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert not [p for p in path.parent.iterdir() if p.name.endswith(".tmp")]
    store.close()


@pytest.mark.parametrize("content", [
    b"{not json",
    json.dumps({"version": 2, "next_id": 1, "dim": 4, "voices": []}).encode(),
])
def test_a_bad_file_is_quarantined_with_its_bytes_intact(tmp_path, content):
    path, lock = paths(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)

    store = VoiceStore.open(path, lock)

    assert store.count == 0
    quarantined = list(path.parent.glob("voices.json.bad-*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_bytes() == content
    assert not path.exists()
    store.close()


def test_a_voice_with_a_bad_exemplar_is_skipped_while_the_others_load(tmp_path):
    path, lock = paths(tmp_path)
    write_json(path, {
        "version": FORMAT_VERSION,
        "next_id": 1,
        "dim": 4,
        "voices": [
            entry("v1", [EX]),
            entry("v2", [np.ones(3, np.float32)]),
            entry("v3", [np.array([np.nan, 0.0, 0.0, 0.0], np.float32)]),
        ],
    })

    store = VoiceStore.open(path, lock)

    assert [voice.id for voice in store.voices] == ["v1"]
    assert store.count == 1
    store.close()


def test_the_store_holds_at_most_20_voices(tmp_path):
    path, lock = paths(tmp_path)
    store = VoiceStore.open(path, lock)
    for index in range(MAX_VOICES):
        store.add(f"Voice {index}", [EX], {})

    with pytest.raises(ValueError, match="full"):
        store.add("One too many", [EX], {})

    assert store.count == MAX_VOICES
    store.close()


def test_a_second_open_of_the_same_lock_returns_none(tmp_path):
    path, lock = paths(tmp_path)
    first = VoiceStore.open(path, lock)

    assert VoiceStore.open(path, lock) is None

    first.close()
    second = VoiceStore.open(path, lock)
    assert second is not None
    second.close()


def test_forget_all_refuses_while_the_store_is_open_then_deletes(tmp_path):
    path, lock = paths(tmp_path)
    store = VoiceStore.open(path, lock)
    store.add("Yebin", [EX], {})

    assert forget_all(path, lock) is False
    assert path.exists()

    store.close()
    assert forget_all(path, lock) is True
    assert not path.exists()


@pytest.mark.parametrize("raw, expected", [
    ("  Yebin ", "Yebin"),
    ("", None),
    ("a" * 25, None),
    ("a" * 24, "a" * 24),
    ("Ye\x00bin", "Yebin"),
    ("Ye\tbin", "Ye bin"),
    (42, None),
    (None, None),
])
def test_clean_name(raw, expected):
    assert clean_name(raw) == expected


def encoded(*values):
    return base64.b64encode(np.asarray(values, np.float32).tobytes()).decode("ascii")


def test_replace_exemplars_round_trips_and_rejects_an_unknown_id(tmp_path, monkeypatch):
    path, lock = paths(tmp_path)
    store = VoiceStore.open(path, lock)
    voice = store.add("Yebin", [EX], {"en": 2})
    monkeypatch.setattr("nunchi_ears.voices._now", lambda: "2030-01-01T00:00:00")

    replaced = store.replace_exemplars(voice.id, [EX2, EX], {"ko": 3})

    assert (replaced.id, replaced.name, replaced.created) == (voice.id, "Yebin", voice.created)
    assert replaced.votes == {"ko": 3}
    assert [e.tolist() for e in replaced.exemplars] == [EX2.tolist(), EX.tolist()]
    assert replaced.updated == "2030-01-01T00:00:00" != voice.updated
    with pytest.raises(KeyError) as exc:
        store.replace_exemplars("v99", [EX], {})
    assert exc.value.args == ("v99",)
    store.close()

    reopened = VoiceStore.open(path, lock)
    loaded = reopened.voices[0]
    assert (loaded.id, loaded.name, loaded.votes) == (voice.id, "Yebin", {"ko": 3})
    assert [e.tolist() for e in loaded.exemplars] == [EX2.tolist(), EX.tolist()]
    assert (loaded.created, loaded.updated) == (voice.created, "2030-01-01T00:00:00")
    reopened.close()


def broken(change):
    bad = entry("v1", [EX])
    change(bad)
    return bad


@pytest.mark.parametrize("change", [
    lambda e: e.pop("name"),
    lambda e: e.update(name=7),
    lambda e: e.update(exemplars="v1"),
    lambda e: e.update(votes=[]),
    lambda e: e.update(votes={"en": True}),
    lambda e: e.update(votes={1: 2}),
], ids=["missing-key", "non-string-field", "non-list-exemplars", "non-dict-votes",
        "bool-vote", "non-string-vote-key"])
def test_valid_entry_rejects_a_broken_entry(change):
    assert _valid_entry(broken(change)) is False


def test_valid_entry_accepts_a_good_entry():
    assert _valid_entry(entry("v1", [EX])) is True


@pytest.mark.parametrize("value, dim", [
    (123, 4),
    (None, 4),
    ("abc", 4),
    (encoded(1.0, 2.0, 3.0), 4),
    (encoded(np.nan, 0.0, 0.0, 0.0), 4),
], ids=["non-string", "none", "bad-base64", "wrong-length", "nan"])
def test_decode_exemplar_rejects_a_bad_exemplar(value, dim):
    assert _decode_exemplar(value, dim) is None


def test_decode_exemplar_returns_a_float32_array():
    array = _decode_exemplar(encoded(1.0, 2.0, 3.0, 4.0), 4)
    assert array is not None and array.dtype == np.float32
    assert array.tolist() == [1.0, 2.0, 3.0, 4.0]


def test_an_entry_with_no_exemplars_is_not_a_voice():
    empty = entry("v1", [])
    assert _valid_entry(empty) is True
    assert _load_voice(empty, 4) is None


def test_open_accepts_an_existing_parent_directory(tmp_path):
    path = tmp_path / "voices.json"
    lock = tmp_path / "voices.lock"

    store = VoiceStore.open(path, lock)

    assert store is not None
    store.close()


def test_remove_an_unknown_id_returns_false(tmp_path):
    path, lock = paths(tmp_path)
    store = VoiceStore.open(path, lock)

    assert store.remove("v99") is False
    assert store.count == 0
    store.close()


def test_replace_exemplars_keeps_the_other_voices_in_order(tmp_path):
    path, lock = paths(tmp_path)
    store = VoiceStore.open(path, lock)
    store.add("One", [EX], {})
    store.add("Two", [EX2], {})

    store.replace_exemplars("v2", [EX], {})

    assert [voice.id for voice in store.voices] == ["v1", "v2"]
    assert store.voices[1].exemplars[0].tolist() == EX.tolist()
    store.close()


def test_open_creates_missing_parent_directories(tmp_path):
    path = tmp_path / "missing" / "nested" / "voices.json"
    lock = tmp_path / "missing" / "nested" / "voices.lock"

    store = VoiceStore.open(path, lock)

    assert store is not None
    store.close()


def test_forget_all_creates_missing_parent_directories(tmp_path):
    path = tmp_path / "missing" / "nested" / "voices.json"
    lock = tmp_path / "missing" / "nested" / "voices.lock"

    assert forget_all(path, lock) is True

    assert not path.exists()


def test_the_next_id_is_one_past_the_largest_loaded_id(tmp_path):
    path, lock = paths(tmp_path)
    write_json(path, {
        "version": FORMAT_VERSION,
        "next_id": 1,
        "dim": 4,
        "voices": [entry("v9", [EX])],
    })

    store = VoiceStore.open(path, lock)

    assert store.add("New", [EX], {}).id == "v10"
    store.close()


def test_a_new_empty_file_starts_with_v1(tmp_path):
    path, lock = paths(tmp_path)
    write_json(path, {"version": FORMAT_VERSION, "next_id": 1, "dim": None, "voices": []})

    store = VoiceStore.open(path, lock)

    assert store.add("First", [EX], {}).id == "v1"
    store.close()


def test_quarantine_advances_past_a_taken_suffix(tmp_path, monkeypatch):
    path, lock = paths(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"{not json")
    (path.parent / "voices.json.bad-20260101-000000").write_bytes(b"first")
    (path.parent / "voices.json.bad-20260101-000000-2").write_bytes(b"second")

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 1)
    monkeypatch.setattr(voices_module, "datetime", FrozenDateTime)

    real_exists = Path.exists
    checks = []

    def counted_exists(self):
        if self.name.startswith("voices.json.bad-"):
            checks.append(self.name)
            assert len(checks) <= 3, "quarantine suffix did not advance"
        return real_exists(self)
    monkeypatch.setattr(Path, "exists", counted_exists)

    store = VoiceStore.open(path, lock)

    assert store is not None
    assert real_exists(path.parent / "voices.json.bad-20260101-000000-3")
    store.close()


def test_clean_name_accepts_one_character():
    assert clean_name("a") == "a"


def test_a_name_is_written_as_utf8_not_escaped(tmp_path):
    path, lock = paths(tmp_path)
    store = VoiceStore.open(path, lock)

    store.add("예빈", [EX], {})

    assert "예빈" in path.read_text(encoding="utf-8")
    store.close()


def test_valid_next_id_rejects_bools_floats_and_zero():
    assert _valid_next_id(1) is True
    assert _valid_next_id(0) is False
    assert _valid_next_id(True) is False
    assert _valid_next_id(1.5) is False


def test_valid_dim_needs_a_positive_non_bool_int_when_voices_exist():
    assert _valid_dim(None, []) is True
    assert _valid_dim(None, [entry("v1", [EX])]) is False
    assert _valid_dim(1, []) is True
    assert _valid_dim(0, []) is False
    assert _valid_dim(True, []) is False
    assert _valid_dim(1.0, []) is False


def test_numeric_id_parses_only_v_prefixed_digits():
    assert _numeric_id("v12") == 12
    assert _numeric_id("x1") == 0
    assert _numeric_id("vabc") == 0
    assert _numeric_id("nope") == 0


def test_name_of_finds_a_remembered_voice_and_ignores_unknown_ids(tmp_path):
    path, lock = paths(tmp_path)
    store = VoiceStore.open(path, lock)
    store.add("Yebin", [EX], {})

    assert store.name_of("v1") == "Yebin"
    assert store.name_of("v2") is None
    store.close()
