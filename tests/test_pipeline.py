"""The stream pipeline with fake models: tones stand in for voices."""

import asyncio
import logging
import re
from collections import deque

import numpy as np
import pytest

from nunchi_ears import pipeline as pipeline_module
from nunchi_ears.asr import Hypothesis
from nunchi_ears.diarize import Turn
from nunchi_ears.pipeline import Engine, FinalJob, _Piece, _is_voice_id, peak_normalise
from nunchi_ears.speakers import _Cluster, _unit
from nunchi_ears.vad import Utterance
from nunchi_ears.voices import Voice, VoiceStore
from nunchi_ears.protocol import Hello

RATE = 48000
SR = 16000
AXES = np.eye(4, dtype=np.float32)
VOICES = {  # tone Hz -> (embedding, language probabilities, text)
    200: (AXES[0], {"ko": 0.95, "en": 0.05}, "오늘 저녁 정말 맛있었어요"),
    440: (AXES[1], {"ko": 0.05, "en": 0.95}, "Dinner was wonderful"),
    600: (AXES[2], {"ko": 0.95, "en": 0.05}, "내일 할머니 댁에 가자"),
    300: ((AXES[0] + AXES[1]) / np.sqrt(2), {"ko": 0.95, "en": 0.05}, "과일 좀 더 먹을래"),
    800: (AXES[3], {"ko": 0.95, "en": 0.05}, "네"),
}


def voice_of(audio):
    """The tone (voice) that dominates an audio clip."""
    spectrum = np.abs(np.fft.rfft(audio))
    freq = np.argmax(spectrum) * SR / len(audio)
    return min(VOICES, key=lambda f: abs(f - freq))


class FakeTokenizer:
    """Token strings back to text, like the real tokenizer's decode."""

    def decode(self, tokens):
        return " ".join(map(str, tokens))


class FakeASR:
    def __init__(self):
        self.bad = False
        self.calls = []
        self.tokenizer = FakeTokenizer()

    def encode(self, audio, full=False, min_s=8.0):
        return voice_of(audio)

    def language_probs(self, voice, languages):
        return {lang: VOICES[voice][1].get(lang, 0.0) for lang in languages}

    def decode(self, voice, language, temperature, max_tokens=None):
        self.calls.append((voice, language))
        if self.bad:
            text = "시청해 주셔서 감사합니다"
            return Hypothesis(text, tuple(text.split()), language, -0.8, 0.1, 1.0)
        text = VOICES[voice][2]
        return Hypothesis(text, tuple(text.split()), language, -0.2, 0.01, 1.1)


class FakeDiarizer:
    """Turns from the dominant tone of each 100 ms frame."""

    def __call__(self, audio):
        turns = []
        for i in range(len(audio) // 1600):
            frame = audio[i * 1600:(i + 1) * 1600]
            if np.sqrt(np.mean(frame**2)) < 0.05:
                continue
            voice, start = voice_of(frame), i * 0.1
            if turns and turns[-1].speaker == voice and start - turns[-1].end < 0.3:
                turns[-1] = turns[-1]._replace(end=start + 0.1)
            else:
                turns.append(Turn(start, start + 0.1, voice))
        return turns


class SplitASR(FakeASR):
    """Audio over 3.5 s on the trimmed window decodes to a capped run of tokens (a broken mixed line); shorter
    audio and the full window decode by their tone, as FakeASR."""

    def __init__(self):
        super().__init__()
        self.encoded = []
        self.on_encode = lambda: None

    def encode(self, audio, full=False, min_s=8.0):
        self.encoded.append((len(audio), full))
        self.on_encode()
        return "line" if not full and len(audio) > 3.5 * SR else voice_of(audio)

    def language_probs(self, features, languages):
        if features == "line":
            return {lang: p for lang, p in {"ko": 0.5, "en": 0.5}.items() if lang in languages}
        return super().language_probs(features, languages)

    def decode(self, features, language, temperature, max_tokens=None):
        if features == "line":
            tokens = tuple(f"w{i}" for i in range(max_tokens))
            return Hypothesis(" ".join(tokens), tokens, language, -0.2, 0.01, 1.1)
        return super().decode(features, language, temperature, max_tokens=max_tokens)


class StepWorker:
    """Runs queued jobs when told to, finals first, like the GPU worker."""

    def __init__(self):
        self.finals, self.partial, self.partials_submitted = deque(), None, 0

    def submit_final(self, job):
        self.finals.append(job)

    def submit_partial(self, job):
        self.partial = job
        self.partials_submitted += 1

    def has_finals(self):
        return bool(self.finals)

    def run_all(self):
        while self.finals or self.partial:
            if self.finals:
                self.finals.popleft()()
            else:
                job, self.partial = self.partial, None
                job()


def energy_gate():
    return lambda window: float(np.sqrt(np.mean(window**2))) > 0.05


def tone(seconds, freq):
    t = np.arange(int(seconds * RATE)) / RATE
    return 0.5 * np.sin(2 * np.pi * freq * t)


def silence(seconds):
    return np.zeros(int(seconds * RATE))


def make(diarizer=None, languages=("ko", "en"), max_speakers=5, voices=None, terms=(), trace=False):
    worker = StepWorker()
    engine = Engine(FakeASR(), energy_gate, lambda audio: VOICES[voice_of(audio)][0], diarizer, worker,
                    voices=voices)
    messages = []
    stream = engine.open(Hello(RATE, languages, max_speakers, terms), messages.append, trace=trace)
    return engine, stream, messages


def feed(stream, engine, audio, chunk=0.1, run=True):
    """Feed 48 kHz audio in 100 ms Int16 frames, letting the worker keep up (or not)."""
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    step = int(chunk * RATE)
    for i in range(0, len(pcm), step):
        stream.feed(pcm[i:i + step].tobytes())
        if run:
            engine.worker.run_all()


def finals(messages):
    return [m for m in messages if m["type"] == "segment" and m["final"]]


def test_one_utterance_gives_partials_then_one_final_with_the_same_id():
    engine, stream, messages = make()

    feed(stream, engine, np.concatenate([silence(0.5), tone(3.0, 200), silence(1.0)]))

    partials = [m for m in messages if m["type"] == "segment" and not m["final"]]
    assert len(partials) == 4  # at 1.0 s and every 0.6 s after
    assert messages[-1] == {"type": "segment", "id": "1", "speaker": "1", "role": "other",
                            "language": "ko", "text": "오늘 저녁 정말 맛있었어요", "final": True}
    assert {m["id"] for m in partials} == {"1"}
    assert [m["speaker"] for m in partials] == [None] * 4  # nobody known before the first final
    assert partials[0]["text"] == "오늘 저녁 정말 맛있었어요"


def test_a_listed_hangul_word_survives_the_pipeline_script_check():
    engine, stream, messages = make(terms=("김치",))

    def decode(voice, language, temperature, max_tokens=None):
        text = "Dinner was 김치"
        return Hypothesis(text, tuple(text.split()), language, -0.2, 0.01, 1.1)

    engine.asr.decode = decode
    feed(stream, engine, np.concatenate([tone(2.5, 440), silence(1.0)]))

    assert finals(messages)[-1]["text"] == "Dinner was 김치"


def test_partials_of_a_known_speaker_carry_the_label_and_role():
    engine, stream, messages = make()
    feed(stream, engine, np.concatenate([tone(2.5, 200), silence(1.0)]))
    messages.clear()

    feed(stream, engine, np.concatenate([tone(2.0, 200), silence(1.0)]))

    assert (messages[0]["final"], messages[0]["speaker"], messages[0]["role"]) == (False, "1", "other")


def test_partials_wait_twice_their_cost(monkeypatch):
    ticks = iter(np.arange(0, 100, 0.75))
    monkeypatch.setattr(pipeline_module, "_now", lambda: next(ticks))  # every partial costs 0.75 s
    engine, stream, messages = make()

    feed(stream, engine, np.concatenate([silence(0.5), tone(4.0, 200), silence(1.0)]))

    assert engine.worker.partials_submitted == 3  # at 1.0 s, 2.5 s and 4.0 s instead of every second


def test_no_partials_under_1_s_of_speech():
    engine, stream, messages = make()

    feed(stream, engine, np.concatenate([silence(0.5), tone(0.9, 200), silence(1.0)]))

    assert [m["final"] for m in messages] == [True]


def test_a_speaker_and_the_owner_get_their_own_labels_and_roles():
    engine, stream, messages = make()

    feed(stream, engine, np.concatenate([tone(2.5, 200), silence(1.0), tone(2.5, 440), silence(1.0)]))

    got = [(m["id"], m["speaker"], m["role"], m["language"]) for m in finals(messages)]
    assert got == [("1", "1", "other", "ko"), ("2", "2", "owner", "en")]


def test_pause_shorter_than_the_cut_cancels_the_speculative_final():
    engine, stream, messages = make()

    feed(stream, engine, np.concatenate([tone(1.2, 200), silence(0.45), tone(1.2, 200), silence(1.0)]))

    assert [m["id"] for m in finals(messages)] == ["1"]
    assert len(finals(messages)) == 1


def test_hallucinated_final_withdraws_its_live_partial():
    engine, stream, messages = make()
    feed(stream, engine, tone(2.0, 200))
    engine.asr.bad = True

    feed(stream, engine, silence(1.0))

    assert messages[-1] == {"type": "drop", "id": "1"}
    assert finals(messages) == []


def test_hallucination_without_a_partial_sends_nothing():
    engine, stream, messages = make()
    engine.asr.bad = True

    feed(stream, engine, np.concatenate([tone(1.2, 200), silence(1.0)]))

    assert messages == []


def test_short_utterance_has_no_speaker():
    engine, stream, messages = make()

    feed(stream, engine, np.concatenate([tone(2.5, 200), silence(1.0), tone(0.8, 800), silence(1.0)]))

    assert [m["speaker"] for m in finals(messages)] == ["1", None]


def test_back_to_back_turns_are_split_into_two_segments():
    engine, stream, messages = make(diarizer=FakeDiarizer())
    feed(stream, engine, np.concatenate([tone(2.5, 200), silence(1.0), tone(2.5, 440), silence(1.0)]))
    messages.clear()

    feed(stream, engine, np.concatenate([tone(2.5, 440), silence(0.15), tone(2.5, 200), silence(1.0)]))

    got = [(m["speaker"], m["language"]) for m in finals(messages)]
    assert got == [("2", "en"), ("1", "ko")]
    assert len({m["id"] for m in finals(messages)}) == 2


def test_without_a_diarizer_back_to_back_turns_stay_one_segment():
    engine, stream, messages = make()

    feed(stream, engine, np.concatenate([tone(2.5, 440), silence(0.15), tone(2.5, 200), silence(1.0)]))

    assert len(finals(messages)) == 1


def test_a_segment_matching_two_speakers_keeps_them_apart():
    engine, stream, messages = make()
    feed(stream, engine, np.concatenate([tone(2.5, 200), silence(1.0), tone(2.5, 600), silence(1.0)]))
    engine.embedder = lambda audio: (AXES[0] + AXES[2]) / np.sqrt(2)
    messages.clear()

    feed(stream, engine, np.concatenate([tone(2.5, 300), silence(1.0)]))

    assert [m["type"] for m in messages if m["type"] != "segment" or m["final"]] == ["segment"]
    assert messages[-1]["speaker"] == "1"
    assert engine.registry.count == 2


def test_utterance_over_8_s_is_cut_into_two_finals():
    engine, stream, messages = make()

    feed(stream, engine, np.concatenate([tone(9.0, 800), silence(1.0)]))

    assert [m["id"] for m in finals(messages)] == ["1", "2"]


def test_finish_flushes_the_open_utterance():
    engine, stream, messages = make()
    feed(stream, engine, tone(1.5, 200))

    async def finish():
        task = asyncio.ensure_future(stream.finish())
        await asyncio.sleep(0)
        engine.worker.run_all()
        await task

    asyncio.run(finish())

    assert len(finals(messages)) == 1


def test_closed_stream_ignores_audio_and_queued_jobs():
    engine, stream, messages = make()
    stream.feed((tone(2.0, 200) * 32767).astype("<i2").tobytes())
    stream.feed((silence(0.4) * 32767).astype("<i2").tobytes())  # speculative final queued

    stream.close()
    engine.worker.run_all()
    stream.feed((silence(1.0)).astype("<i2").tobytes())

    assert messages == []


def test_turkish_owner_with_korean_family():
    engine, stream, messages = make(languages=("ko", "tr", "en"))

    feed(stream, engine, np.concatenate([tone(2.5, 200), silence(1.0)]))

    assert finals(messages)[0]["role"] == "other"


@pytest.mark.parametrize("peak", [0.1, 0.9])
def test_peak_normalise_to_minus_3_dbfs(peak):
    audio = np.array([0.0, peak, -peak / 2], np.float32)

    assert np.max(np.abs(peak_normalise(audio))) == pytest.approx(10 ** (-3 / 20))


def test_peak_normalise_leaves_silence_alone():
    silent = np.zeros(10, np.float32)

    assert np.array_equal(peak_normalise(silent), silent)
    assert len(peak_normalise(np.zeros(0, np.float32))) == 0


class Pieces:
    """A FinalJob compute function that records how many pieces were decoded."""

    def __init__(self, job_ref=None, cancel_after=None):
        self.decoded = 0
        self.job_ref, self.cancel_after = job_ref, cancel_after

    def __call__(self):
        for i in range(3):
            self.decoded += 1
            if self.cancel_after == i:
                self.job_ref[0].cancel()
            yield [{"piece": i}]


def test_final_job_holds_messages_until_commit():
    sent, pieces = [], Pieces()
    job = FinalJob(pieces, sent.append)

    job()
    assert sent == [] and pieces.decoded == 3
    job.commit()

    assert sent == [{"piece": 0}, {"piece": 1}, {"piece": 2}]


def test_committed_final_job_emits_each_piece_as_it_is_decoded():
    sent = []
    job = FinalJob(lambda: ([{"piece": i}] for i in range(2) if not sent.append(("decoding", i))), sent.append)
    job.commit()

    job()

    assert sent == [("decoding", 0), {"piece": 0}, ("decoding", 1), {"piece": 1}]


def test_cancelled_final_job_never_decodes_or_emits():
    sent, pieces = [], Pieces()
    job = FinalJob(pieces, sent.append)

    job.cancel()
    job()
    job.commit()

    assert (sent, pieces.decoded) == ([], 0)


def test_final_job_cancelled_mid_way_stops_decoding():
    sent, ref = [], []
    pieces = Pieces(ref, cancel_after=0)
    ref.append(FinalJob(pieces, sent.append))

    ref[0]()
    ref[0].commit()

    assert (sent, pieces.decoded) == ([], 1)


def test_quiet_audio_is_not_speech():
    engine, stream, messages = make()

    feed(stream, engine, np.concatenate([tone(2.0, 200) * 0.04, silence(1.0)]))

    assert messages == []


def test_hallucinated_partials_are_not_shown():
    engine, stream, messages = make()
    engine.asr.bad = True

    feed(stream, engine, np.concatenate([tone(2.0, 200), silence(1.0)]))

    assert messages == []


def test_no_partial_while_a_final_is_queued():
    engine, stream, messages = make()

    for audio in (tone(0.9, 200), silence(0.4), tone(1.5, 200)):  # speech under 1 s queues a final, then resumes
        feed(stream, engine, audio, run=False)

    assert engine.worker.has_finals()
    assert engine.worker.partials_submitted == 0


def test_short_continuation_after_an_8_s_cut_keeps_the_speaker():
    engine, stream, messages = make()

    feed(stream, engine, np.concatenate([tone(8.7, 800), silence(1.0)]))

    assert [m["speaker"] for m in finals(messages)] == ["1", "1"]


def test_a_continuation_too_short_to_match_inherits_the_speaker_after_an_8_s_cut():
    engine, stream, messages = make()

    feed(stream, engine, np.concatenate([tone(8.3, 800), silence(1.0)]))  # 0.3 s after the cut: never embedded

    assert [m["speaker"] for m in finals(messages)] == ["1", "1"]


def test_short_piece_after_a_turn_change_has_no_speaker():
    engine, stream, messages = make(diarizer=FakeDiarizer())

    feed(stream, engine, np.concatenate([tone(2.5, 200), silence(0.15), tone(0.7, 800), silence(1.0)]))

    assert [(m["speaker"], m["text"]) for m in finals(messages)] == [("1", "오늘 저녁 정말 맛있었어요"), (None, "네")]


def tone16(seconds, freq):
    return (0.5 * np.sin(2 * np.pi * freq * np.arange(int(seconds * SR)) / SR)).astype(np.float32)


def test_split_pieces_carry_their_own_audio_and_stream_times():
    engine, stream, _ = make(diarizer=FakeDiarizer())
    audio = np.concatenate([tone16(2.5, 200), np.zeros(int(0.15 * SR), np.float32), tone16(2.5, 440)])

    first, second = stream._pieces(Utterance(audio, 5.0, start_time=10.0, end_time=15.15))

    cut = first.end - 10.0
    assert 2.4 < cut < 2.8
    assert (first.start, second.start, second.end) == (10.0, first.end, pytest.approx(10.0 + len(audio) / SR))
    assert len(first.audio) == int(cut * SR)
    assert len(first.audio) + len(second.audio) == len(audio)


def test_a_whole_utterance_starts_where_its_speech_starts():
    engine, stream, _ = make()

    (whole,) = stream._pieces(Utterance(tone16(2.0, 200), 1.4, start_time=9.0, end_time=10.7))

    assert (whole.start, whole.end, whole.speech_seconds) == (pytest.approx(9.3), 10.7, 1.4)


def test_exactly_1_s_of_speech_is_embedded_rather_than_inherited():
    engine, stream, _ = make()
    engine.registry.assign(AXES[0], seconds=3.0, max_speakers=5)
    engine.registry.assign(AXES[1], seconds=3.0, max_speakers=5)
    stream._last_speaker, stream._last_end = "1", 20.0

    speaker = stream._speaker(_Piece(tone16(1.3, 440), 1.0, start=20.1, end=21.1), after_turn=False)

    assert speaker == "2"


def test_a_0_7_s_piece_matches_a_known_speaker_across_a_long_gap():
    engine, stream, _ = make()
    engine.registry.assign(AXES[0], seconds=3.0, max_speakers=5)
    engine.registry.assign(AXES[1], seconds=3.0, max_speakers=5)
    stream._last_speaker, stream._last_end = "1", 0.0  # long gap: inheritance alone would give None

    speaker = stream._speaker(_Piece(tone16(0.7, 440), 0.7, start=20.0, end=20.7), after_turn=False)

    assert speaker == "2"


def test_a_0_7_s_piece_that_matches_nobody_inherits_the_previous_speaker():
    engine, stream, _ = make()
    engine.registry.assign(AXES[0], seconds=3.0, max_speakers=5)
    stream._last_speaker, stream._last_end = "1", 20.0

    speaker = stream._speaker(_Piece(tone16(0.7, 600), 0.7, start=20.1, end=20.8), after_turn=False)

    assert speaker == "1"


def test_a_0_3_s_piece_is_never_embedded():
    engine, stream, _ = make()
    embedded = []
    engine.embedder = lambda audio: embedded.append(audio) or AXES[0]
    stream._last_speaker, stream._last_end = "1", 20.0

    speaker = stream._speaker(_Piece(tone16(0.3, 600), 0.3, start=20.1, end=20.4), after_turn=False)

    assert speaker == "1" and embedded == []


def test_exactly_0_5_s_is_matched_and_just_under_is_not():
    engine, stream, _ = make()
    engine.registry.assign(AXES[0], seconds=3.0, max_speakers=5)
    engine.registry.assign(AXES[1], seconds=3.0, max_speakers=5)
    stream._last_speaker, stream._last_end = "1", 0.0

    at = stream._speaker(_Piece(tone16(0.5, 440), 0.5, start=20.0, end=20.5), after_turn=False)
    under = stream._speaker(_Piece(tone16(0.49, 440), 0.49, start=30.0, end=30.49), after_turn=False)

    assert at == "2" and under is None


def test_a_1_s_piece_goes_to_assign_not_the_strict_match():
    engine, stream, _ = make()
    engine.registry.assign(AXES[0], seconds=3.0, max_speakers=5)
    matched = []
    real_match = engine.registry.match
    engine.registry.match = lambda embedding, threshold=0.55: matched.append(threshold) or real_match(embedding, threshold)

    stream._speaker(_Piece(tone16(1.0, 440), 1.0, start=20.0, end=21.0), after_turn=False)

    assert matched == []


def test_peak_normalise_threshold_is_strict():
    tiny = np.array([1e-4, 0.0])

    assert np.array_equal(peak_normalise(tiny), tiny)


def test_partial_speaker_matching_runs_once_per_utterance(monkeypatch):
    engine, stream, messages = make()
    matches = []
    original = engine.registry.match
    monkeypatch.setattr(engine.registry, "match",
                        lambda embedding: matches.append(embedding) or original(embedding))

    feed(stream, engine, np.concatenate([tone(3.0, 200), silence(1.0)]))

    partials = [m for m in messages if m["type"] == "segment" and not m["final"]]
    assert len(partials) >= 2
    assert len(matches) == 1


def test_a_kept_final_logs_one_timing_line(caplog):
    engine, stream, messages = make()
    caplog.set_level(logging.INFO, logger="nunchi_ears.pipeline")

    feed(stream, engine, np.concatenate([tone(2.5, 200), silence(1.0)]))

    [line] = [r.getMessage() for r in caplog.records if r.getMessage().startswith("final ")]
    assert re.fullmatch(r"final 1: 2\.\d\d s speech, speaker 1, role other, ko, "
                        r"asr \d+\.\d\d s, waited \d+\.\d\d s", line)


def open_store(tmp_path):
    return VoiceStore.open(tmp_path / "voices.json", tmp_path / "voices.lock")


class FakeStore:
    """The parts of VoiceStore the engine uses, with an injectable failure."""

    def __init__(self, error=None):
        self._voices = []
        self.error = error

    @property
    def voices(self):
        return tuple(self._voices)

    def listing(self):
        return [{"id": voice.id, "name": voice.name} for voice in self._voices]

    def name_of(self, id):
        return next((voice.name for voice in self._voices if voice.id == id), None)

    def add(self, name, exemplars, votes):
        if self.error is not None:
            raise self.error
        voice = Voice(f"v{len(self._voices) + 1}", name, tuple(exemplars), dict(votes), "t", "t")
        self._voices.append(voice)
        return voice

    def rename(self, id, name):
        if self.error is not None:
            raise self.error
        raise KeyError(id)

    def remove(self, id):
        if self.error is not None:
            raise self.error
        return False


def remembered(engine, embedding=AXES[0], seconds=12.0):
    """A session cluster with enough speech for `remember`."""
    return engine.registry.assign(embedding, seconds=seconds, max_speakers=5)


def test_voice_listing_is_none_without_memory_and_a_list_with_it(tmp_path):
    engine, _, _ = make()
    assert engine.voice_listing() is None

    store = open_store(tmp_path)
    store.add("Yebin", [AXES[0]], {})
    engine, _, _ = make(voices=store)

    assert engine.voice_listing() == [{"id": "v1", "name": "Yebin"}]
    store.close()


def test_remember_promotes_and_emits_the_merge_and_the_voices_list(tmp_path):
    store = open_store(tmp_path)
    engine, _, messages = make(voices=store)
    label = remembered(engine)

    engine.control("remember", label, "Yebin", messages.append)
    engine.worker.run_all()

    assert messages == [{"type": "speakers", "merge": {label: "v1"}},
                        {"type": "voices", "voices": [{"id": "v1", "name": "Yebin"}]}]
    assert engine.registry.can_remember("v1") is False
    store.close()


def test_remember_before_enough_speech_says_too_short(tmp_path):
    store = open_store(tmp_path)
    engine, _, messages = make(voices=store)
    label = remembered(engine, seconds=2.0)

    engine.control("remember", label, "Yebin", messages.append)
    engine.worker.run_all()

    assert messages == [{"type": "voices", "error": "too_short"}]
    assert store.count == 0
    store.close()


def test_remember_of_a_duplicate_folds_into_the_existing_voice_and_keeps_its_name(tmp_path):
    store = open_store(tmp_path)
    store.add("Yebin", [AXES[0]], {"en": 2})
    engine, _, messages = make(voices=store)
    near = 0.6 * AXES[0] + 0.8 * AXES[1]
    engine.registry._clusters["1"] = _Cluster("1", _unit(near), votes={"ko": 1}, speech_seconds=12.0)

    engine.control("remember", "1", "Someone else", messages.append)
    engine.worker.run_all()

    assert messages == [{"type": "speakers", "merge": {"1": "v1"}},
                        {"type": "voices", "voices": [{"id": "v1", "name": "Yebin"}]}]
    assert (store.count, store.name_of("v1")) == (1, "Yebin")
    assert engine.registry.exemplars_of("1") == ()
    store.close()


def test_remember_with_memory_off_says_off():
    engine, _, messages = make()
    label = remembered(engine)

    engine.control("remember", label, "Yebin", messages.append)
    engine.worker.run_all()

    assert messages == [{"type": "voices", "error": "off"}]


def test_remember_when_the_store_is_full_says_full():
    engine, _, messages = make(voices=FakeStore(ValueError("full")))
    label = remembered(engine)

    engine.control("remember", label, "Yebin", messages.append)
    engine.worker.run_all()

    assert messages == [{"type": "voices", "error": "full"}]
    assert engine.registry.can_remember(label) is True


def test_a_failed_save_says_save_and_does_not_promote():
    engine, _, messages = make(voices=FakeStore(OSError("disk full")))
    label = remembered(engine)

    engine.control("remember", label, "Yebin", messages.append)
    engine.worker.run_all()

    assert messages == [{"type": "voices", "error": "save"}]
    assert engine.registry.can_remember(label) is True
    assert engine.resolve_alias(label) == label


def test_remembering_an_existing_id_renames_it(tmp_path):
    store = open_store(tmp_path)
    engine, _, messages = make(voices=store)
    remembered(engine)
    engine.control("remember", "1", "Yebin", messages.append)
    engine.worker.run_all()
    messages.clear()

    engine.control("remember", "v1", "Yebin K", messages.append)
    engine.worker.run_all()

    assert messages == [{"type": "voices", "voices": [{"id": "v1", "name": "Yebin K"}]}]
    store.close()


def test_rename_and_forget_a_remembered_voice(tmp_path):
    store = open_store(tmp_path)
    engine, _, messages = make(voices=store)
    remembered(engine)
    engine.control("remember", "1", "Yebin", messages.append)
    engine.worker.run_all()
    messages.clear()

    engine.control("rename", "v1", "Yebin K", messages.append)
    engine.worker.run_all()
    assert messages == [{"type": "voices", "voices": [{"id": "v1", "name": "Yebin K"}]}]

    messages.clear()
    engine.control("forget", "v1", None, messages.append)
    engine.worker.run_all()
    new_label = engine.aliases["v1"]
    assert messages == [{"type": "speakers", "merge": {"v1": new_label}},
                        {"type": "voices", "voices": []}]
    assert (store.count, engine.registry.exemplars_of(new_label) != ()) == (0, True)
    store.close()


def test_a_segment_after_remember_carries_the_new_id_and_name(tmp_path):
    store = open_store(tmp_path)
    engine, stream, messages = make(voices=store)
    remembered(engine)
    engine.control("remember", "1", "Yebin", messages.append)
    engine.worker.run_all()
    messages.clear()

    feed(stream, engine, np.concatenate([tone(2.5, 200), silence(1.0)]))

    final = finals(messages)[-1]
    assert (final["speaker"], final["name"]) == ("v1", "Yebin")
    store.close()


def test_alias_chains_resolve_to_the_current_label():
    engine, _, _ = make()
    engine.aliases.update({"2": "3", "3": "v1"})

    assert engine.resolve_alias("2") == "v1"
    assert engine.resolve_alias("4") == "4"
    assert engine.resolve_alias(None) is None


def test_control_jobs_go_through_the_gpu_worker(tmp_path):
    store = open_store(tmp_path)
    engine, _, messages = make(voices=store)
    label = remembered(engine)

    engine.control("remember", label, "Yebin", messages.append)

    assert messages == [] and engine.worker.has_finals()
    engine.worker.run_all()
    assert messages
    store.close()


def test_rename_of_an_unknown_voice_is_ignored():
    engine, _, messages = make(voices=FakeStore())

    engine.control("rename", "v9", "Nobody", messages.append)
    engine.worker.run_all()

    assert messages == []


def test_forget_of_an_unknown_voice_is_ignored():
    engine, _, messages = make(voices=FakeStore())

    engine.control("forget", "v9", None, messages.append)
    engine.worker.run_all()

    assert messages == []


@pytest.mark.parametrize("kind, name", [("rename", "Yebin"), ("forget", None)])
def test_a_failed_rename_or_forget_save_says_save(kind, name):
    engine, _, messages = make(voices=FakeStore(OSError("disk full")))

    engine.control(kind, "v1", name, messages.append)
    engine.worker.run_all()

    assert messages == [{"type": "voices", "error": "save"}]


def test_an_unknown_control_kind_does_nothing(tmp_path):
    store = open_store(tmp_path)
    engine, _, messages = make(voices=store)

    engine.control("sing", "1", None, messages.append)
    engine.worker.run_all()

    assert messages == []
    store.close()


def test_speaker_name_is_none_without_memory_even_for_a_voice_id():
    engine, _, _ = make()

    assert engine.speaker_name("v1") is None


def test_a_failed_fold_save_says_save_and_emits_no_merge_or_list(tmp_path, monkeypatch):
    store = open_store(tmp_path)
    store.add("Yebin", [AXES[0]], {"en": 2})
    engine, _, messages = make(voices=store)
    near = 0.6 * AXES[0] + 0.8 * AXES[1]
    engine.registry._clusters["1"] = _Cluster("1", _unit(near), votes={"ko": 1}, speech_seconds=12.0)

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(store, "replace_exemplars", fail)

    engine.control("remember", "1", "Someone else", messages.append)
    engine.worker.run_all()

    assert messages == [{"type": "voices", "error": "save"}]
    assert engine.resolve_alias("1") == "1"
    assert len(engine.registry.exemplars_of("1")) == 1  # nothing merged in memory when the Mac could not save
    assert len(engine.registry.exemplars_of("v1")) == 1
    store.close()


def test_a_fold_saves_the_merged_exemplars_and_votes(tmp_path):
    store = open_store(tmp_path)
    store.add("Yebin", [AXES[0]], {"en": 2})
    engine, _, messages = make(voices=store)
    near = 0.6 * AXES[0] + 0.8 * AXES[1]
    engine.registry._clusters["1"] = _Cluster("1", _unit(near), votes={"ko": 1}, speech_seconds=12.0)

    engine.control("remember", "1", "Someone else", messages.append)
    engine.worker.run_all()

    saved = store.voices[0]
    assert (saved.name, len(saved.exemplars), saved.votes) == ("Yebin", 2, {"en": 2, "ko": 1})
    store.close()


@pytest.mark.parametrize("problem, error", [("full", "full"), ("empty", "save"), ("dimension", "save")])
def test_a_refused_voice_reports_full_only_when_the_store_is_full(problem, error):
    engine, _, messages = make(voices=FakeStore(ValueError(problem)))
    engine.registry._clusters["1"] = _Cluster("1", _unit(AXES[0]), speech_seconds=12.0)

    engine.control("remember", "1", "Yebin", messages.append)
    engine.worker.run_all()

    assert messages == [{"type": "voices", "error": error}]


def test_rename_of_a_session_label_is_ignored_without_a_voices_list():
    engine, _, messages = make(voices=FakeStore())

    engine.control("rename", "1", "Yebin", messages.append)
    engine.worker.run_all()

    assert messages == []


def test_forget_of_a_session_label_is_ignored_without_a_voices_list():
    engine, _, messages = make(voices=FakeStore())

    engine.control("forget", "1", None, messages.append)
    engine.worker.run_all()

    assert messages == []


def test_only_v_followed_by_digits_is_a_voice_id():
    assert _is_voice_id("v12") is True
    assert [_is_voice_id(label) for label in ("v", "x12", "v1a", "12", None)] == [False] * 5


def mixed_line():
    return np.concatenate([tone(2.5, 440), silence(0.4), tone(2.5, 200), silence(1.0)])


def test_a_split_line_emits_one_final_segment_per_language_piece(caplog):
    engine, stream, messages = make()
    engine.asr = SplitASR()
    caplog.set_level(logging.INFO, logger="nunchi_ears.pipeline")
    caplog.set_level(logging.INFO, logger="nunchi_ears.asr")

    feed(stream, engine, mixed_line(), run=False)
    engine.worker.run_all()

    got = finals(messages)
    assert [(m["id"], m["language"], m["text"]) for m in got] == [
        ("1", "en", VOICES[440][2]), ("2", "ko", VOICES[200][2])]
    assert got[0]["speaker"] == got[1]["speaker"]
    assert got[0]["role"] == got[1]["role"]
    assert not [m for m in messages if m["type"] == "drop"]
    assert engine.registry.votes_of(got[0]["speaker"]) == {"en": 1, "ko": 1}
    final_lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("final ")]
    assert [line.split(":")[0] for line in final_lines] == ["final 1", "final 2"]
    split_lines = [r.getMessage() for r in caplog.records
                   if r.name == "nunchi_ears.asr" and r.getMessage().startswith("split ")]
    assert split_lines == ["split x2 (en, ko), flagged capped"]


def test_turn_pieces_never_split_and_keep_the_utterance_runs(monkeypatch, caplog):
    calls = []
    real = pipeline_module.transcribe_line

    def spy(asr, audio, speech_seconds, languages, prior=None, terms=(), speech_runs=(),
            abandon=lambda: False):
        calls.append(speech_runs)
        return real(asr, audio, speech_seconds, languages, prior, terms, speech_runs, abandon)

    monkeypatch.setattr(pipeline_module, "transcribe_line", spy)
    caplog.set_level(logging.INFO, logger="nunchi_ears.asr")

    engine, stream, messages = make(diarizer=FakeDiarizer())
    asr = SplitASR()
    engine.asr = asr
    feed(stream, engine, np.concatenate([tone(3.8, 440), silence(0.15), tone(3.8, 200), silence(1.0)]))

    assert calls and all(runs == () for runs in calls)
    assert [(m["language"], m["text"]) for m in finals(messages)] == [
        ("en", VOICES[440][2]), ("ko", VOICES[200][2])]
    assert any(full for _, full in asr.encoded)
    assert not [r.getMessage() for r in caplog.records if r.getMessage().startswith("split ")]

    calls.clear()
    engine, stream, messages = make()
    engine.asr = SplitASR()
    feed(stream, engine, mixed_line())

    assert any(runs for runs in calls)


def test_cancelling_the_job_stops_the_split():
    engine, stream, messages = make()
    asr = SplitASR()
    engine.asr = asr
    audio = np.concatenate([tone16(2.5, 440), np.zeros(int(0.4 * SR), np.float32), tone16(2.5, 200)])
    utterance = Utterance(audio, 5.4, 0.0, 5.4, speech_runs=((0.0, 2.5), (2.9, 5.4)))
    state = pipeline_module._Utterance("1")
    job = stream._submit_final(state, utterance)

    def cancel_on_the_first_piece():
        if len(asr.encoded) == 2:
            job.cancel()

    asr.on_encode = cancel_on_the_first_piece
    engine.worker.run_all()
    job.commit()

    assert len(asr.encoded) == 2
    assert messages == []


def test_the_abandon_callback_follows_the_job_cancellation(monkeypatch):
    abandon_seen = []
    real = pipeline_module.transcribe_line

    def spy(asr, audio, speech_seconds, languages, prior=None, terms=(), speech_runs=(),
            abandon=lambda: False):
        abandon_seen.append(abandon)
        return real(asr, audio, speech_seconds, languages, prior, terms, speech_runs, abandon)

    monkeypatch.setattr(pipeline_module, "transcribe_line", spy)
    engine, stream, messages = make()
    audio = np.concatenate([tone16(2.5, 440), np.zeros(int(0.4 * SR), np.float32), tone16(2.5, 200)])
    utterance = Utterance(audio, 5.4, 0.0, 5.4, speech_runs=((0.0, 2.5), (2.9, 5.4)))
    state = pipeline_module._Utterance("1")
    job = stream._submit_final(state, utterance)
    engine.worker.run_all()

    [abandon] = abandon_seen
    assert abandon() is False
    job.cancel()

    assert abandon() is True


def lines(messages):
    return [m for m in messages if m["type"] == "line"]


def test_without_trace_no_line_message_is_sent():
    engine, stream, messages = make()
    feed(stream, engine, np.concatenate([tone(2, 200), silence(1)]))
    assert finals(messages) and not lines(messages)


def test_trace_follows_a_final_with_times_that_point_into_the_audio():
    engine, stream, messages = make(trace=True)
    feed(stream, engine, np.concatenate([silence(1), tone(2, 200), silence(1)]))

    [final], [line] = finals(messages), lines(messages)
    assert messages.index(line) == messages.index(final) + 1
    assert line["id"] == final["id"] and line["speaker"] == final["speaker"]
    assert line["start"] == pytest.approx(1.0, abs=0.1)
    assert line["end"] == pytest.approx(3.0, abs=0.1)
    assert line["speech_seconds"] == pytest.approx(2.0, abs=0.1)
    assert (line["flag"], line["split"], line["retried"]) == (None, False, False)
    assert line["asr_seconds"] >= 0 and line["waited_seconds"] >= 0
    [piece] = line["pieces"]
    assert (piece["language"], piece["text"], piece["dropped"]) == ("ko", VOICES[200][2], None)
    assert (piece["avg_logprob"], piece["no_speech_prob"], piece["probability"]) == (-0.2, 0.01, 0.95)


def test_trace_says_why_a_line_was_dropped():
    engine, stream, messages = make(trace=True)
    engine.asr.bad = True
    feed(stream, engine, np.concatenate([tone(2, 200), silence(1)]))

    assert not finals(messages)
    [line] = lines(messages)
    assert line["pieces"][0]["dropped"] == "blocklist"
    assert line["pieces"][0]["text"] == "시청해 주셔서 감사합니다"


def test_trace_of_a_line_with_no_valid_text_says_script():
    engine, stream, messages = make(trace=True, languages=("en",))  # the tone decodes to Hangul: never valid English
    feed(stream, engine, np.concatenate([tone(1.5, 200), silence(1)]))

    [line] = lines(messages)
    [piece] = line["pieces"]
    assert (piece["dropped"], piece["text"], piece["language"], piece["avg_logprob"]) == ("script", None, None, None)


def test_trace_of_a_split_line_lists_every_piece_and_the_flag():
    engine, stream, messages = make(trace=True)
    engine.asr = SplitASR()
    feed(stream, engine, mixed_line(), run=False)
    engine.worker.run_all()

    [line] = lines(messages)
    assert (line["flag"], line["split"]) == ("capped", True)
    assert [piece["language"] for piece in line["pieces"]] == ["en", "ko"]


def test_a_cancelled_speculative_final_leaves_no_trace():
    engine, stream, messages = make(trace=True)
    feed(stream, engine, np.concatenate([tone(1.5, 200), silence(0.45), tone(1.5, 200), silence(1)]))
    assert len(finals(messages)) == len(lines(messages)) == 1
