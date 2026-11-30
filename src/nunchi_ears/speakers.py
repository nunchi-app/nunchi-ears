"""Speaker clusters for the life of the server process (design §6, §8.7)."""

from collections import Counter

import numpy as np
import sherpa_onnx

from .vad import SR

JOIN = 0.55  # best score that joins a speaker
# Under this best score a segment is someone new. CAM++ on the live-test voices: same voice 0.85-0.92,
# different voices 0.0-0.39, so 0.35 kept a 0.36-0.39 voice inside another; retune on a real dinner.
NEW = 0.45
MIN_EMBED_S = 1.0  # shorter segments never start or teach a speaker; from SHORT_EMBED_S they only match
SHORT_EMBED_S = 0.5  # shortest line that is matched
SHORT_JOIN = 0.65  # stricter than JOIN because short embeddings are noisy
NEW_MIN_S = 2.0
LEARN_MIN_S = 1.5
LEARN_MARGIN = 0.1
MAX_EXEMPLARS = 30
TOP_K = 5
CONFIDENT_P, CONFIDENT_S = 0.9, 2.0  # a language vote needs both
PRIOR_AFTER = 3
INHERIT_GAP_S = 0.5


class CamppEmbedder:
    """3D-Speaker CAM++ speaker embeddings via sherpa-onnx."""

    def __init__(self, model_path, threads: int = 2):
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model_path), num_threads=threads)
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        stream = self._extractor.create_stream()
        stream.accept_waveform(SR, audio)
        stream.input_finished()
        return np.array(self._extractor.compute(stream), np.float32)


def inherited_speaker(gap_seconds: float, previous: str | None) -> str | None:
    """A segment too short to embed keeps the previous speaker across a short gap."""
    return previous if gap_seconds < INHERIT_GAP_S else None


class _Cluster:
    def __init__(self, label: str, embedding: np.ndarray):
        self.label = label
        self.exemplars = [embedding]
        self.votes: Counter = Counter()

    def score(self, embedding: np.ndarray) -> float:
        sims = np.stack(self.exemplars) @ embedding
        return float(np.mean(np.sort(sims)[-TOP_K:]))

    def learn(self, embedding: np.ndarray):
        self.exemplars = (self.exemplars + [embedding])[-MAX_EXEMPLARS:]


class SpeakerRegistry:
    """Greedy clustering with two thresholds, duration gates and exemplars.

    Clusters never merge on their own: one mixed or ambiguous segment would otherwise join two people
    for the rest of the dinner (seen in a live run: everyone collapsed into one label). A person who
    gets two labels costs one extra rename; two people under one label cost wrong captions.
    """

    def __init__(self):
        self._clusters: dict[str, _Cluster] = {}
        self._next = 1

    @property
    def count(self) -> int:
        return len(self._clusters)

    def exemplars(self, label: str) -> int:
        return len(self._clusters[label].exemplars)

    def score(self, label: str, embedding) -> float:
        return self._clusters[label].score(_unit(embedding))

    def match(self, embedding, threshold=JOIN) -> str | None:
        """Join-only lookup for partials: never creates or learns."""
        ranked = self._ranked(_unit(embedding))
        return ranked[0][1].label if ranked and ranked[0][0] >= threshold else None

    def assign(self, embedding, seconds: float, max_speakers: int) -> str | None:
        """The speaker label for one segment's embedding (None when unknown and too short to start one)."""
        embedding = _unit(embedding)
        (best_score, best), (second_score, _second) = (self._ranked(embedding) + [(-1.0, None)] * 2)[:2]
        if best_score >= JOIN:
            if seconds >= LEARN_MIN_S and best_score - second_score >= LEARN_MARGIN:
                best.learn(embedding)  # learn only from clear wins
            return best.label
        if best_score < NEW and seconds >= NEW_MIN_S and self.count < max_speakers:
            return self._create(embedding)
        # Close enough to someone: theirs, without learning. Unlike everyone and unable to be someone
        # new (too short, or the table is full): unknown, never the least unlike person.
        return best.label if best is not None and best_score >= NEW else None

    def record_language(self, label: str | None, language: str, probability: float, seconds: float):
        cluster = self._clusters.get(label)
        if cluster and probability >= CONFIDENT_P and seconds >= CONFIDENT_S:
            cluster.votes[language] += 1

    def prior(self, label: str | None, languages) -> dict[str, float] | None:
        """Language history as a distribution, once the speaker has 3 confident utterances."""
        cluster = self._clusters.get(label)
        votes = cluster.votes if cluster else Counter()
        total = sum(votes[lang] for lang in languages)
        if total < PRIOR_AFTER:
            return None
        return {lang: votes[lang] / total for lang in languages}

    def role(self, label: str | None, owner_languages) -> str | None:
        cluster = self._clusters.get(label)
        if cluster is None:
            return None
        owner = self._owner(owner_languages)
        if owner is not None:
            return "owner" if owner is cluster else "other"
        owner_votes, total = _split_votes(cluster, owner_languages)
        return "other" if total > 2 * owner_votes else None

    def _owner(self, owner_languages) -> _Cluster | None:
        candidates = [(_split_votes(c, owner_languages), c) for c in self._clusters.values()]
        candidates = [(owner, c) for (owner, total), c in candidates if 2 * owner > total]
        return max(candidates, key=lambda pair: pair[0])[1] if candidates else None

    def _ranked(self, embedding) -> list:
        return sorted(((c.score(embedding), c) for c in self._clusters.values()),
                      key=lambda pair: pair[0], reverse=True)

    def _create(self, embedding) -> str:
        label = str(self._next)
        self._next += 1
        self._clusters[label] = _Cluster(label, embedding)
        return label



def _split_votes(cluster: _Cluster, owner_languages) -> tuple[int, int]:
    return sum(cluster.votes[lang] for lang in owner_languages), sum(cluster.votes.values())


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    norm = np.linalg.norm(v)
    return v / norm if norm else v
