"""Voice activity: a Silero v5 speech gate and the utterance segmenter (design §8.2)."""

import math
from collections import deque
from dataclasses import dataclass
from itertools import groupby

import numpy as np
import sherpa_onnx

SR = 16000
WINDOW = 512  # Silero v5 window: 32 ms


def _windows(seconds: float) -> int:
    return math.ceil(seconds * SR / WINDOW)


MIN_SPEECH = _windows(0.25)
SPECULATE_AFTER = _windows(0.3)  # silence before a speculative final starts
END_AFTER = _windows(0.6)  # silence that ends an utterance
MAX_SPEECH = _windows(8.0)
PAD = _windows(0.3)  # kept before and after the speech


class SileroGate:
    """Per-window speech flag: starts above 0.5, stops below 0.35.

    sherpa-onnx's VadModel applies the hysteresis (its exit threshold is
    threshold - 0.15); durations are left to the Segmenter.
    """

    def __init__(self, model_path, threshold: float = 0.5):
        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(model_path)
        config.silero_vad.threshold = threshold
        config.silero_vad.min_speech_duration = 0.0
        config.silero_vad.min_silence_duration = 0.0
        config.silero_vad.window_size = WINDOW
        config.sample_rate = SR
        self._model = sherpa_onnx.VadModel.create(config)
        self._context = np.zeros(self._model.window_size() - WINDOW, np.float32)  # v5 wants 64 samples of context

    def __call__(self, window: np.ndarray) -> bool:
        samples = np.concatenate([self._context, window])
        self._context = window[-len(self._context):]
        return self._model.is_speech(samples)


@dataclass(frozen=True)
class Utterance:
    audio: np.ndarray  # 16 kHz float32, pads included
    speech_seconds: float
    start_time: float  # stream time of audio[0], seconds
    end_time: float  # stream time of the end of speech
    speech_runs: tuple[tuple[float, float], ...] = ()  # (start, end) in seconds from audio[0], pads included


@dataclass(frozen=True)
class Started:
    uid: int


@dataclass(frozen=True)
class Speculated:
    uid: int
    utterance: Utterance


@dataclass(frozen=True)
class Resumed:
    uid: int


@dataclass(frozen=True)
class Ended:
    uid: int
    utterance: Utterance
    forced: bool = False  # cut at the maximum length while speech goes on


class Segmenter:
    """Turns per-window speech flags into utterance events."""

    def __init__(self):
        self._history: deque = deque(maxlen=PAD + MIN_SPEECH)  # idle windows: pre-roll + onset
        self._onset = 0
        self._clock = 0  # windows seen
        self.uid = 0
        self.active = False
        self._windows: list[np.ndarray] = []
        self._flags: list[bool] = []
        self._speech_start = self._speech_end = self._silence = 0

    @property
    def speech_seconds(self) -> float:
        return (self._speech_end - self._speech_start) * WINDOW / SR

    @property
    def time(self) -> float:
        """Stream time: seconds of audio seen."""
        return self._clock * WINDOW / SR

    @property
    def silence_seconds(self) -> float:
        return self._silence * WINDOW / SR

    def audio(self) -> np.ndarray:
        return np.concatenate(self._windows) if self._windows else np.zeros(0, np.float32)

    def push(self, window: np.ndarray, is_speech: bool) -> list:
        self._clock += 1
        if not self.active:
            return self._push_idle(window, is_speech)
        self._windows.append(window)
        self._flags.append(is_speech)
        return self._on_speech() if is_speech else self._on_silence()

    def flush(self) -> list:
        return self._end() if self.active else []

    def _push_idle(self, window, is_speech) -> list:
        self._history.append(window)
        self._onset = self._onset + 1 if is_speech else 0
        if self._onset < MIN_SPEECH:
            return []
        self._start(list(self._history), len(self._history) - self._onset)
        return [Started(self.uid)]

    def _start(self, windows: list, speech_start: int):
        self.uid += 1
        self.active = True
        self._windows = windows
        self._flags = [i >= speech_start for i in range(len(windows))]
        self._speech_start = speech_start
        self._speech_end = len(windows)
        self._silence = self._onset = 0

    def _on_speech(self) -> list:
        events = [Resumed(self.uid)] if self._silence >= SPECULATE_AFTER else []
        self._silence = 0
        self._speech_end = len(self._windows)
        if self._speech_end - self._speech_start >= MAX_SPEECH:
            events.append(Ended(self.uid, self._utterance(), forced=True))
            self._start([], 0)
            events.append(Started(self.uid))
        return events

    def _on_silence(self) -> list:
        self._silence += 1
        if self._silence == SPECULATE_AFTER:
            return [Speculated(self.uid, self._utterance())]
        if self._silence >= END_AFTER:
            return self._end()
        return []

    def _end(self) -> list:
        event = Ended(self.uid, self._utterance())
        self.active = False
        self._history.clear()
        self._history.extend(self._windows)  # the deque keeps only the pre-roll's worth
        return [event]

    def _runs(self) -> tuple:
        runs = []
        for is_speech, group in groupby(enumerate(self._flags[self._speech_start:self._speech_end],
                                                 self._speech_start), key=lambda pair: pair[1]):
            if is_speech:
                indexes = [index for index, _ in group]
                runs.append((indexes[0] * WINDOW / SR, (indexes[-1] + 1) * WINDOW / SR))
        return tuple(runs)

    def _utterance(self) -> Utterance:
        stop = min(self._speech_end + PAD, len(self._windows))
        first = self._clock - len(self._windows)
        return Utterance(np.concatenate(self._windows[:stop]), self.speech_seconds,
                         first * WINDOW / SR, (first + self._speech_end) * WINDOW / SR, speech_runs=self._runs())
