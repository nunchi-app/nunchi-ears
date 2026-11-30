"""The opt-in recorder: one WAV of the raw frames and one JSONL of the server's messages."""

import json
import stat
import wave
from datetime import datetime

from nunchi_ears import recording
from nunchi_ears.recording import Recorder

SR = 16000


class FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 11, 30, 12, 34, 56)


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        return wav.getframerate(), wav.getnchannels(), wav.getnframes(), wav.readframes(wav.getnframes())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_wav_holds_the_right_rate_one_channel_and_every_sample(tmp_path):
    recorder = Recorder.open(tmp_path, "abcd1234", SR)
    recorder.audio(b"\x01\x00" * 800)
    recorder.close()

    rate, channels, frames, data = read_wav(next(tmp_path.glob("*.wav")))
    assert (rate, channels, frames) == (SR, 1, 800)
    assert data == b"\x01\x00" * 800


def test_jsonl_t_comes_from_the_samples_received(tmp_path):
    recorder = Recorder.open(tmp_path, "abcd1234", SR)
    recorder.audio(b"\x00\x00" * SR)
    recorder.message({"type": "segment", "id": "1", "text": "안녕"})
    recorder.audio(b"\x00\x00" * (SR // 2))
    recorder.message({"type": "drop", "id": "1"})
    recorder.close()

    lines = read_jsonl(next(tmp_path.glob("*.jsonl")))
    assert [line["t"] for line in lines] == [1.0, 1.5]
    assert [line["type"] for line in lines] == ["segment", "drop"]
    assert lines[0]["text"] == "안녕"


def test_files_are_0600_and_a_new_directory_is_0700(tmp_path):
    directory = tmp_path / "recordings"
    Recorder.open(directory, "abcd1234", SR).close()

    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    files = sorted(directory.iterdir())
    assert [path.suffix for path in files] == [".jsonl", ".wav"]
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in files)


def test_a_second_recorder_in_the_same_second_gets_a_dash_2_name(tmp_path, monkeypatch):
    monkeypatch.setattr(recording, "datetime", FrozenDatetime)

    Recorder.open(tmp_path, "abcd1234", SR).close()
    Recorder.open(tmp_path, "abcd1234", SR).close()

    base = "2026-11-30_123456-abcd1234"
    assert {path.name for path in tmp_path.iterdir()} == {
        f"{base}.wav", f"{base}.jsonl", f"{base}-2.wav", f"{base}-2.jsonl",
    }


def test_a_message_before_any_audio_is_at_t_0(tmp_path):
    recorder = Recorder.open(tmp_path, "abcd1234", 10)  # 10 Hz: one stray sample would show as 0.1 s
    recorder.message({"type": "segment"})
    recorder.close()

    assert read_jsonl(next(tmp_path.glob("*.jsonl")))[0]["t"] == 0.0


def test_nested_directories_are_created_and_an_existing_one_keeps_its_mode(tmp_path):
    Recorder.open(tmp_path / "a" / "b", "abcd1234", SR).close()
    existing = tmp_path / "mine"
    existing.mkdir(mode=0o755)
    existing.chmod(0o755)
    Recorder.open(existing, "abcd1234", SR).close()

    assert len(list((tmp_path / "a" / "b").iterdir())) == 2
    assert stat.S_IMODE(existing.stat().st_mode) == 0o755


def test_a_leftover_jsonl_alone_also_moves_to_the_next_name(tmp_path, monkeypatch):
    monkeypatch.setattr(recording, "datetime", FrozenDatetime)
    (tmp_path / "2026-11-30_123456-abcd1234.jsonl").write_text("")

    Recorder.open(tmp_path, "abcd1234", SR).close()

    assert (tmp_path / "2026-11-30_123456-abcd1234-2.wav").exists()


def test_nothing_is_written_after_close(tmp_path):
    recorder = Recorder.open(tmp_path, "abcd1234", SR)
    recorder.close()

    recorder.audio(b"\x00\x00")
    recorder.message({"type": "segment"})

    assert read_wav(next(tmp_path.glob("*.wav")))[2] == 0
    assert read_jsonl(next(tmp_path.glob("*.jsonl"))) == []


def test_close_is_idempotent(tmp_path):
    recorder = Recorder.open(tmp_path, "abcd1234", SR)
    recorder.audio(b"\x00\x00" * 10)

    recorder.close()
    recorder.close()

    assert read_wav(next(tmp_path.glob("*.wav")))[2] == 10
