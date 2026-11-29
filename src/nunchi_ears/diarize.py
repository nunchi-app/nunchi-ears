"""Turn split (§8.3): cut a long utterance where the speaker changes."""

from typing import NamedTuple

import numpy as np
import sherpa_onnx

MIN_PIECE_S = 0.5


class Turn(NamedTuple):
    start: float
    end: float
    speaker: int


class Diarizer:
    """sherpa-onnx offline diarization: pyannote segmentation 3.0 + CAM++."""

    def __init__(self, segmentation_path, embedding_path, threshold: float = 0.5):
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(segmentation_path))),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(embedding_path)),
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=threshold),
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
        self._sd = sherpa_onnx.OfflineSpeakerDiarization(config)

    def __call__(self, audio: np.ndarray) -> list[Turn]:
        return [Turn(s.start, s.end, s.speaker) for s in self._sd.process(audio).sort_by_start_time()]


def split_turns(turns: list[Turn], duration: float) -> list[tuple[float, float, float]]:
    """(start, end, speech seconds) pieces, cut halfway between turns of different speakers."""
    turns = sorted(turns)
    cuts = [(a.end + b.start) / 2 for a, b in zip(turns, turns[1:]) if a.speaker != b.speaker]
    edges = [0.0]
    for cut in cuts:
        if cut - edges[-1] >= MIN_PIECE_S and duration - cut >= MIN_PIECE_S:
            edges.append(cut)
    edges.append(duration)
    return [(s, e, _speech_in(turns, s, e)) for s, e in zip(edges, edges[1:])]


def _speech_in(turns: list[Turn], start: float, end: float) -> float:
    return sum(max(0.0, min(t.end, end) - max(t.start, start)) for t in turns)
