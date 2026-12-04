"""VAD segmentation (§8.2) on synthetic audio."""

import shutil
import subprocess

import numpy as np
import pytest

from nunchi_ears.models import model_path
from nunchi_ears.vad import END_AFTER, MAX_SPEECH, MIN_SPEECH, PAD, SPECULATE_AFTER, SR, WINDOW, Segmenter, SileroGate, Utterance

W = WINDOW / SR  # 32 ms


def tone(seconds, freq=220.0, amp=0.5):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(seconds * SR), np.float32)


def energy_gate(window):
    return float(np.sqrt(np.mean(window**2))) > 0.05


def segment(audio, gate=energy_gate, flush=False):
    """Feed audio window by window; return (events, window index of each event)."""
    seg = Segmenter()
    events = []
    for i in range(len(audio) // WINDOW):
        window = audio[i * WINDOW:(i + 1) * WINDOW]
        events += [(i, e) for e in seg.push(window, gate(window))]
    if flush:
        events += [(None, e) for e in seg.flush()]
    return events, seg


def kinds(events):
    return [type(e).__name__ for _, e in events]


def test_one_utterance_starts_speculates_and_ends_with_padding():
    audio = np.concatenate([silence(1.0), tone(2.0), silence(1.0)])

    events, _ = segment(audio)

    assert kinds(events) == ["Started", "Speculated", "Ended"]
    (i_start, start), (i_spec, spec), (i_end, end) = events
    assert start.uid == spec.uid == end.uid == 1
    # starts after 0.25 s of speech, speculates at 0.3 s of silence, ends at 0.6 s
    assert (i_start + 1) * W - 1.0 == pytest.approx(0.25, abs=W)
    assert (i_spec + 1) * W - 3.0 == pytest.approx(0.3, abs=W)
    assert (i_end + 1) * W - 3.0 == pytest.approx(0.6, abs=W)
    # 0.3 s pads before and after the speech; the speculative audio is the final audio
    assert len(end.utterance.audio) / SR == pytest.approx(2.0 + 0.6, abs=2 * W)
    assert np.array_equal(spec.utterance.audio, end.utterance.audio)
    assert end.utterance.speech_seconds == pytest.approx(2.0, abs=W)
    assert end.utterance.end_time == pytest.approx(3.0, abs=W)
    assert end.utterance.start_time == pytest.approx(1.0 - 0.3, abs=2 * W)
    assert not end.forced


def test_speech_shorter_than_min_speech_is_ignored():
    audio = np.concatenate([silence(0.5), tone(0.2), silence(1.0)])

    assert segment(audio)[0] == []


def test_pause_under_the_end_silence_keeps_one_utterance_and_resumes():
    audio = np.concatenate([silence(0.5), tone(1.0), silence(0.4), tone(1.0), silence(1.0)])

    events, _ = segment(audio)

    assert kinds(events) == ["Started", "Speculated", "Resumed", "Speculated", "Ended"]
    assert events[-1][1].utterance.speech_seconds == pytest.approx(2.4, abs=2 * W)


def test_pause_over_the_end_silence_makes_two_utterances():
    audio = np.concatenate([silence(0.5), tone(1.0), silence(0.8), tone(1.0), silence(1.0)])

    events, _ = segment(audio)

    assert kinds(events) == ["Started", "Speculated", "Ended"] * 2
    assert [e.uid for _, e in events] == [1, 1, 1, 2, 2, 2]


def test_long_speech_is_cut_at_8_s_and_continues_as_a_new_utterance():
    audio = np.concatenate([silence(0.5), tone(10.0), silence(1.0)])

    events, _ = segment(audio)

    assert kinds(events) == ["Started", "Ended", "Started", "Speculated", "Ended"]
    cut = events[1][1]
    assert cut.forced
    assert cut.utterance.speech_seconds == pytest.approx(8.0, abs=W)
    assert events[-1][1].utterance.speech_seconds == pytest.approx(2.0, abs=2 * W)


def test_flush_ends_an_open_utterance():
    audio = np.concatenate([silence(0.5), tone(1.0)])

    events, seg = segment(audio, flush=True)

    assert kinds(events) == ["Started", "Ended"]
    assert not seg.active
    assert segment(silence(1.0), flush=True)[0] == []


def test_live_properties_for_partial_scheduling():
    _, seg = segment(np.concatenate([tone(2.0), silence(0.2)]))

    assert seg.active and seg.uid == 1
    assert seg.speech_seconds == pytest.approx(2.0, abs=W)
    assert seg.silence_seconds == pytest.approx(0.2, abs=2 * W)
    assert len(seg.audio()) / SR == pytest.approx(2.2, abs=W)


@pytest.mark.skipif(shutil.which("say") is None or not model_path("vad").exists(),
                    reason="needs macOS say and the Silero model")
def test_silero_finds_one_utterance_in_synthesized_speech(tmp_path):
    raw = tmp_path / "speech.raw"
    subprocess.run(["say", "-v", "Samantha", "-o", str(tmp_path / "s.aiff"), "Hello, how was your day?"], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(tmp_path / "s.aiff"), "-ar", "16000", "-ac", "1",
                    "-f", "s16le", str(raw)], check=True)
    speech = np.fromfile(raw, np.int16).astype(np.float32) / 32768
    rng = np.random.default_rng(0)
    noise = lambda s: (rng.standard_normal(int(s * SR)) * 0.001).astype(np.float32)  # noqa: E731
    audio = np.concatenate([noise(1.0), speech, noise(1.5)])

    events, _ = segment(audio, gate=SileroGate(model_path("vad")))

    assert kinds(events) == ["Started", "Speculated", "Ended"]


def from_windows(pattern):
    """Window-aligned audio: '#' is a speech window, '.' a silent one."""
    loud = tone(W)[:WINDOW]
    return np.concatenate([loud if c == "#" else np.zeros(WINDOW, np.float32) for c in pattern])


def test_start_end_and_speculation_land_on_exact_windows():
    pattern = "." * 20 + "#" * 40 + "." * 30
    events, _ = segment(from_windows(pattern))

    assert [(i, type(e).__name__) for i, e in events] == [
        (20 + MIN_SPEECH - 1, "Started"), (60 + SPECULATE_AFTER - 1, "Speculated"), (60 + END_AFTER - 1, "Ended")]
    utterance = events[-1][1].utterance
    assert utterance.speech_seconds == pytest.approx(40 * W, abs=1e-9)
    assert len(utterance.audio) == (PAD + 40 + PAD) * WINDOW
    assert utterance.start_time == pytest.approx((20 - PAD) * W, abs=1e-9)
    assert utterance.end_time == pytest.approx(60 * W, abs=1e-9)


def test_speech_right_after_an_end_needs_the_full_min_speech_again():
    first_end = 10 + 30 + END_AFTER
    pattern = "." * 10 + "#" * 30 + "." * END_AFTER + "#" * 20 + "." * 30
    events, _ = segment(from_windows(pattern))

    starts = [i for i, e in events if type(e).__name__ == "Started"]
    assert starts == [10 + MIN_SPEECH - 1, first_end + MIN_SPEECH - 1]
    second = [e for _, e in events if type(e).__name__ == "Ended"][1].utterance
    assert len(second.audio) == (PAD + 20 + PAD) * WINDOW  # pre-roll is the old utterance's tail


def test_forced_cut_loses_no_speech_window():
    pattern = "." * 5 + "#" * (MAX_SPEECH + 40) + "." * 30
    events, _ = segment(from_windows(pattern))

    ended = [e for _, e in events if type(e).__name__ == "Ended"]
    assert ended[0].forced
    total = ended[0].utterance.speech_seconds + ended[1].utterance.speech_seconds
    assert total == pytest.approx((MAX_SPEECH + 40) * W, abs=1e-9)


def test_speech_runs_capture_each_run_with_offsets_from_audio_zero():
    pattern = "." * 20 + "#" * 30 + "." * 6 + "#" * 20 + "." * 30
    events, _ = segment(from_windows(pattern))

    ended = [e for _, e in events if type(e).__name__ == "Ended"]
    assert len(ended) == 1
    runs = ended[0].utterance.speech_runs
    # audio[0] is the first pre-roll window, so offsets include the pad.
    expected = ((PAD * W, (PAD + 30) * W), ((PAD + 36) * W, (PAD + 56) * W))
    assert len(runs) == len(expected)
    for run, want in zip(runs, expected):
        assert run[0] == pytest.approx(want[0], abs=1e-9)
        assert run[1] == pytest.approx(want[1], abs=1e-9)


def test_continuous_speech_is_a_single_run_spanning_the_speech():
    events, _ = segment(from_windows("." * 10 + "#" * 40 + "." * 30))

    utterance = [e for _, e in events if type(e).__name__ == "Ended"][0].utterance
    assert len(utterance.speech_runs) == 1
    start, end = utterance.speech_runs[0]
    assert end - start == pytest.approx(utterance.speech_seconds, abs=1e-9)


def test_forced_cut_resets_the_runs_for_the_next_utterance():
    pattern = "." * 5 + "#" * 40 + "." * 6 + "#" * MAX_SPEECH + "." * 30
    events, _ = segment(from_windows(pattern))

    ended = [e for _, e in events if type(e).__name__ == "Ended"]
    assert ended[0].forced
    assert len(ended[0].utterance.speech_runs) == 2
    second = ended[1].utterance
    assert len(second.speech_runs) == 1
    start, end = second.speech_runs[0]
    assert start == 0.0
    assert end <= len(second.audio) / SR  # nothing from before the cut leaked in


def test_speculated_carries_a_snapshot_of_the_runs_seen_so_far():
    pattern = "." * 5 + "#" * 30 + "." * SPECULATE_AFTER + "#" * 20 + "." * 30

    events, _ = segment(from_windows(pattern))

    assert kinds(events) == ["Started", "Speculated", "Resumed", "Speculated", "Ended"]
    first_spec = events[1][1].utterance
    ended = events[-1][1].utterance
    assert len(first_spec.speech_runs) == 1
    assert len(ended.speech_runs) == 2
    assert len(first_spec.speech_runs) == 1  # a snapshot tuple, not a live list


def test_utterance_built_without_speech_runs_has_no_runs():
    utterance = Utterance(np.zeros(WINDOW, np.float32), 0.0, 0.0, 0.0)

    assert utterance.speech_runs == ()


def test_a_fresh_segmenter_is_idle_and_empty():
    seg = Segmenter()

    assert (seg.active, seg.uid, seg.time, seg.speech_seconds, seg.silence_seconds) == (False, 0, 0.0, 0.0, 0.0)
    assert len(seg.audio()) == 0


def test_speech_one_window_after_the_speculation_resumes_the_utterance():
    pattern = "." * 5 + "#" * 30 + "." * SPECULATE_AFTER + "#" * 20 + "." * 30

    events, _ = segment(from_windows(pattern))

    assert kinds(events) == ["Started", "Speculated", "Resumed", "Speculated", "Ended"]
