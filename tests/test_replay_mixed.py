"""Tests for scripts/replay_mixed.py, with fake VAD, model and Whisper."""

import importlib.util
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from nunchi_ears import asr as asr_module
from nunchi_ears.asr import Hypothesis, Transcript
from nunchi_ears.vad import SR, Ended, Utterance, WINDOW

_spec = importlib.util.spec_from_file_location(
    "replay_mixed", Path(__file__).parent.parent / "scripts" / "replay_mixed.py")
module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(module)


class FakeGate:
    def __init__(self, model_path):
        self.model_path = model_path

    def __call__(self, window):
        return bool(np.max(np.abs(window)) > 0.1)


def write_wav(path, data, rate=SR, channels=1):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(data.tobytes())


def install_replay_fakes(monkeypatch, captured, text="hi"):
    monkeypatch.setattr(module, "WhisperASR", lambda: object())
    monkeypatch.setattr(module, "SileroGate", FakeGate)
    monkeypatch.setattr(module, "ensure_model", lambda name: "vad.onnx")

    def fake_transcribe(whisper, audio, speech_seconds, languages, prior=None, terms=()):
        captured.append(asr_module.SHORT_MIN_CTX_S)
        return Transcript(Hypothesis(text, (), "en", -0.1, 0.0, 1.0), 1.0, False)

    monkeypatch.setattr(module, "transcribe", fake_transcribe)


def test_parse_args_replay():
    args = module.parse_args(["talk.wav", "--languages", "ko,en", "--terms", "a,b",
                              "--out", "new.json", "--baseline"])
    assert args.languages == ("ko", "en")
    assert args.terms == ("a", "b")
    assert args.baseline is True
    assert args.out == "new.json"
    assert args.wav == "talk.wav"


def test_parse_args_terms_default_empty():
    args = module.parse_args(["talk.wav", "--languages", "ko,en", "--out", "new.json"])
    assert args.terms == ()
    assert args.baseline is False


def test_parse_args_replay_needs_out():
    with pytest.raises(SystemExit):
        module.parse_args(["talk.wav", "--languages", "ko,en"])


def test_parse_args_compare_and_time_encoder_alone():
    args = module.parse_args(["--compare", "a.json", "b.json"])
    assert args.compare == ["a.json", "b.json"]
    assert module.parse_args(["--time-encoder"]).time_encoder is True


def test_help_shows_usage_examples(capsys):
    with pytest.raises(SystemExit):
        module.parse_args(["--help"])
    assert "--compare old.json new.json" in capsys.readouterr().out


def test_read_wav(tmp_path):
    path = tmp_path / "clip.wav"
    write_wav(path, np.array([0, 16384, -32768], "<i2"))
    samples = module.read_wav(path)
    assert samples.dtype == np.float32
    np.testing.assert_allclose(samples, np.array([0.0, 0.5, -1.0], np.float32))


@pytest.mark.parametrize("rate,channels", [(8000, 1), (SR, 2)])
def test_read_wav_rejects_wrong_format(tmp_path, rate, channels):
    path = tmp_path / f"{rate}_{channels}.wav"
    write_wav(path, np.zeros(rate * channels, "<i2"), rate=rate, channels=channels)
    with pytest.raises(SystemExit):
        module.read_wav(path)


def test_utterances_one_ended(monkeypatch):
    asked = []
    monkeypatch.setattr(module, "SileroGate", FakeGate)
    monkeypatch.setattr(module, "ensure_model", lambda name: asked.append(name) or "vad.onnx")
    audio = np.concatenate([np.zeros(SR, np.float32), np.full(SR, 0.5, np.float32), np.zeros(SR, np.float32)])
    ended = module.utterances(audio)
    assert asked == ["vad"]
    assert len(ended) == 1
    assert ended[0].utterance.speech_seconds == pytest.approx(1.0, abs=0.1)
    assert ended[0].forced is False


def test_utterances_flush_ends_open_speech(monkeypatch):
    monkeypatch.setattr(module, "SileroGate", FakeGate)
    monkeypatch.setattr(module, "ensure_model", lambda name: "vad.onnx")
    audio = np.concatenate([np.zeros(SR, np.float32), np.full(SR, 0.5, np.float32)])
    ended = module.utterances(audio)
    assert len(ended) == 1


def test_replay_records(monkeypatch):
    seeds, calls = [], []

    def fake_transcribe(whisper, audio, speech_seconds, languages, prior=None, terms=()):
        calls.append((audio, speech_seconds, languages, terms))
        return Transcript(Hypothesis("hello", (1, 2), "en", -0.5, 0.1, 1.2), 0.9, False)

    monkeypatch.setattr(module, "transcribe", fake_transcribe)
    monkeypatch.setattr(module.mx.random, "seed", seeds.append)
    ticks = iter([10.0, 10.25, 20.0, 20.5])
    monkeypatch.setattr(module.time, "perf_counter", lambda: next(ticks))
    audio = np.array([0.5, -0.5], np.float32)
    ended = [Ended(1, Utterance(audio, 1.0, 0.0, 1.0)), Ended(2, Utterance(audio, 0.8, 1.0, 2.0))]

    records = module.replay(object(), ended, ("ko", "en"), ("term",))

    assert seeds == [0, 1]
    assert np.max(np.abs(calls[0][0])) == pytest.approx(10 ** (-3 / 20), abs=1e-6)
    assert calls[0][1:] == (1.0, ("ko", "en"), ("term",))
    record = records[0]
    assert list(record) == ["n", "start", "end", "speech_seconds", "forced", "language", "text",
                            "avg_logprob", "retried", "decode_seconds"]
    assert record["n"] == 0
    assert record["start"] == 0.0
    assert record["end"] == 1.0
    assert record["speech_seconds"] == 1.0
    assert record["forced"] is False
    assert record["language"] == "en"
    assert record["text"] == "hello"
    assert record["avg_logprob"] == -0.5
    assert record["retried"] is False
    assert record["decode_seconds"] == 0.25
    assert records[1]["decode_seconds"] == 0.5


def test_replay_none_hypothesis(monkeypatch):
    monkeypatch.setattr(module, "transcribe", lambda *args, **kwargs: Transcript(None, 0.0, True))
    audio = np.array([0.5, -0.5], np.float32)
    records = module.replay(object(), [Ended(1, Utterance(audio, 1.0, 0.0, 1.0))], ("ko",), ())
    assert records[0]["language"] is None
    assert records[0]["text"] is None
    assert records[0]["avg_logprob"] is None
    assert records[0]["retried"] is True


def make_records(texts, speech, decodes):
    return [{"n": n, "speech_seconds": s, "decode_seconds": d, "text": t}
            for n, (t, s, d) in enumerate(zip(texts, speech, decodes))]


def test_compare(tmp_path, capsys):
    a = tmp_path / "old.json"
    b = tmp_path / "new.json"
    a.write_text(json.dumps(make_records(["wrong", "identical", "exact", "gamma"],
                                         [1.0, 0.5, 1.5, 2.0], [0.10, 0.20, 0.99, 0.30])),
                 encoding="utf-8")
    b.write_text(json.dumps(make_records(["right", "identical", "exact", "gamma"],
                                         [1.0, 0.5, 1.5, 2.0], [0.12, 0.22, 0.99, 0.32])),
                 encoding="utf-8")

    module.compare(a, b)

    out = capsys.readouterr().out
    assert "wrong" in out and "right" in out
    assert "identical" not in out
    assert "#0" in out
    assert "median decode 0.150 s over 2 short finals" in out


def test_compare_no_short_lines(tmp_path, capsys):
    path = tmp_path / "long.json"
    path.write_text(json.dumps(make_records(["only"], [2.0], [0.50])), encoding="utf-8")
    module.compare(path, path)
    out = capsys.readouterr().out
    assert "no finals shorter than" in out


def test_time_encoder(monkeypatch, capsys):
    calls = []

    class FakeWhisper:
        def encode(self, clip, min_s=8.0):
            calls.append((len(clip), min_s))

    values = []
    clock = 0.0
    for step in [0.5] * 10 + [1.0] * 10:
        values += [clock, clock + step]
        clock += step
    ticks = iter(values)
    monkeypatch.setattr(module.time, "perf_counter", lambda: next(ticks))

    module.time_encoder(FakeWhisper())

    assert calls == [(SR, 8.0)] * 10 + [(SR, 16.0)] * 10
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == ["8 s window: 0.500 s", "16 s window: 1.000 s"]


def test_main_compare_does_not_load_model(monkeypatch, tmp_path):
    class BoomWhisper:
        def __init__(self):
            raise AssertionError("WhisperASR must not be constructed for --compare")

    monkeypatch.setattr(module, "WhisperASR", BoomWhisper)
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text("[]", encoding="utf-8")
    b.write_text("[]", encoding="utf-8")
    module.main(["--compare", str(a), str(b)])


def write_speech_wav(path):
    data = np.concatenate([np.zeros(SR, "<i2"), np.full(SR, 16384, "<i2"), np.zeros(SR, "<i2")])
    write_wav(path, data)


def test_main_baseline_uses_old_window(monkeypatch, tmp_path):
    monkeypatch.setattr(asr_module, "SHORT_MIN_CTX_S", asr_module.SHORT_MIN_CTX_S)
    captured = []
    install_replay_fakes(monkeypatch, captured, text="무서울")
    wav = tmp_path / "talk.wav"
    out = tmp_path / "new.json"
    write_speech_wav(wav)

    module.main([str(wav), "--languages", "ko,en", "--out", str(out), "--baseline"])

    assert captured == [8.0]
    raw = out.read_text(encoding="utf-8")
    assert "무서울" in raw
    assert raw.startswith("[\n {\n  ")
    records = json.loads(raw)
    assert len(records) == 1


def test_main_keeps_short_window_by_default(monkeypatch, tmp_path):
    monkeypatch.setattr(asr_module, "SHORT_MIN_CTX_S", asr_module.SHORT_MIN_CTX_S)
    captured = []
    install_replay_fakes(monkeypatch, captured)
    wav = tmp_path / "talk.wav"
    out = tmp_path / "new.json"
    write_speech_wav(wav)

    module.main([str(wav), "--languages", "ko,en", "--out", str(out)])

    assert captured == [16.0]


def test_main_time_encoder(monkeypatch):
    whisper = object()
    seen = []
    monkeypatch.setattr(module, "WhisperASR", lambda: whisper)
    monkeypatch.setattr(module, "time_encoder", seen.append)

    module.main(["--time-encoder"])

    assert seen == [whisper]
