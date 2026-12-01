"""Speaker clusters for the life of the server process (design §6, §8.7)."""

from collections import Counter
from collections.abc import Iterable

import numpy as np
import sherpa_onnx

from .vad import SR
from .voices import Voice

JOIN = 0.55  # best score that joins a speaker
# Under this best score a segment is someone new. CAM++ on the live-test voices: same voice 0.85-0.92,
# different voices 0.0-0.39, so 0.35 kept a 0.36-0.39 voice inside another; retune on a real dinner.
NEW = 0.45
MIN_EMBED_S = 1.0  # shorter segments never start or teach a speaker; from SHORT_EMBED_S they only match
SHORT_EMBED_S = 0.5  # shortest line that is matched
SHORT_JOIN = 0.65  # stricter than JOIN because short embeddings are noisy
NEW_MIN_S = 2.0
# Two people: short turns are the norm and the second voice is the only new one possible. On the owner's
# recorded conversation his lines carried 0.3-1.2 s of speech, so 2 s left him without a speaker.
NEW_MIN_S_PAIR = 1.0
LEARN_MIN_S = 1.5
LEARN_MARGIN = 0.1
MAX_EXEMPLARS = 30
TOP_K = 5
CONFIDENT_P, CONFIDENT_S = 0.9, 2.0  # a language vote needs both
PRIOR_AFTER = 3
INHERIT_GAP_S = 0.5
REMEMBERED_JOIN = 0.65  # a remembered voice must not take a new guest
REMEMBER_MIN_S = 10.0
REMEMBER_MIN_EXEMPLARS = 5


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


def new_min_seconds(max_speakers: int) -> float:
    """Least speech that may start a new speaker: shorter on a two-person table."""
    return NEW_MIN_S_PAIR if max_speakers <= 2 else NEW_MIN_S


def inherited_speaker(gap_seconds: float, previous: str | None) -> str | None:
    """A segment too short to embed keeps the previous speaker across a short gap."""
    return previous if gap_seconds < INHERIT_GAP_S else None


class _Cluster:
    def __init__(self, label: str, embedding: np.ndarray, exemplars=None, votes=None,
                 remembered: bool = False, persist: bool = True, speech_seconds: float = 0.0):
        self.label = label
        self.exemplars = [embedding] if exemplars is None else list(exemplars)
        self.votes: Counter = Counter(votes or {})
        self.remembered = remembered
        self.persist = persist
        self.speech_seconds = speech_seconds

    def score(self, embedding: np.ndarray) -> float:
        sims = np.stack(self.exemplars) @ embedding
        return float(np.mean(np.sort(sims)[-TOP_K:]))

    def learn(self, embedding: np.ndarray):
        self.exemplars = (self.exemplars + [embedding])[-MAX_EXEMPLARS:]


def _join_threshold(cluster: _Cluster) -> float:
    return REMEMBERED_JOIN if cluster.remembered else JOIN


class SpeakerRegistry:
    """Greedy clustering with two thresholds, duration gates and exemplars.

    Clusters never merge on their own: one mixed or ambiguous segment would otherwise join two people
    for the rest of the dinner (seen in a live run: everyone collapsed into one label). A person who
    gets two labels costs one extra rename; two people under one label cost wrong captions.
    """

    def __init__(self, voices: Iterable[Voice] = ()):
        self._clusters: dict[str, _Cluster] = {}
        self._next = 1
        for voice in voices:
            self._clusters[voice.id] = _Cluster(
                voice.id,
                _unit(voice.exemplars[0]),
                exemplars=[_unit(exemplar) for exemplar in voice.exemplars],
                votes=Counter(voice.votes),
                remembered=True,
                persist=True,
            )

    @property
    def count(self) -> int:
        return len(self._clusters)

    def exemplars(self, label: str) -> int:
        return len(self._clusters[label].exemplars)

    def score(self, label: str, embedding) -> float:
        return self._clusters[label].score(_unit(embedding))

    def match(self, embedding, threshold=JOIN) -> str | None:
        """Join-only lookup for partials: never creates or learns."""
        embedding = _unit(embedding)
        for score, cluster in self._ranked(embedding):
            limit = max(threshold, REMEMBERED_JOIN) if cluster.remembered else threshold
            if score >= limit:
                return cluster.label
        return None

    def assign(self, embedding, seconds: float, max_speakers: int) -> str | None:
        """The speaker label for one segment's embedding (None when unknown and too short to start one)."""
        embedding = _unit(embedding)
        ranked = self._ranked(embedding)
        joined = self._join(ranked, embedding, seconds)
        return joined if joined is not None else self._new_or_close(ranked, embedding, seconds, max_speakers)

    def _join(self, ranked, embedding, seconds: float) -> str | None:
        """The first voice over its own threshold takes the segment; only a clear session best learns."""
        second_score = ranked[1][0] if len(ranked) > 1 else -1.0
        for rank, (score, cluster) in enumerate(ranked):
            if score < _join_threshold(cluster):
                continue
            cluster.speech_seconds += seconds
            clear_win = rank == 0 and score - second_score >= LEARN_MARGIN
            if clear_win and not cluster.remembered and seconds >= LEARN_MIN_S:
                cluster.learn(embedding)  # learn only from clear wins
            return cluster.label
        return None

    def _new_or_close(self, ranked, embedding, seconds: float, max_speakers: int) -> str | None:
        # A remembered voice under its own threshold is not this person: it neither blocks a new
        # speaker nor takes the segment as "close enough", so only session voices count here.
        score, session = next(((s, c) for s, c in ranked if not c.remembered), (-1.0, None))
        if score < NEW and seconds >= new_min_seconds(max_speakers) and self._active() < max_speakers:
            return self._create(embedding, seconds)
        # Close enough to someone: theirs, without learning. Unlike everyone and unable to be someone
        # new (too short, or the table is full): unknown, never the least unlike person.
        if session is None or score < NEW:
            return None
        session.speech_seconds += seconds
        return session.label

    def _active(self) -> int:
        """Speakers at this table: session voices and remembered voices heard this session."""
        return sum(1 for c in self._clusters.values() if not c.remembered or c.speech_seconds > 0)

    def can_remember(self, label) -> bool:
        cluster = self._clusters.get(label)
        return (cluster is not None and not cluster.remembered
                and (cluster.speech_seconds >= REMEMBER_MIN_S
                     or len(cluster.exemplars) >= REMEMBER_MIN_EXEMPLARS))

    def duplicate_of(self, label) -> str | None:
        """The remembered voice this session cluster is likely a copy of, if any."""
        cluster = self._clusters.get(label)
        if cluster is None:
            return None
        mean = _unit(np.mean(np.stack(cluster.exemplars), axis=0))
        best_label, best_score = None, -1.0
        for other in self._clusters.values():
            if other is cluster or not other.remembered:
                continue
            score = other.score(mean)
            if score > best_score:
                best_label, best_score = other.label, score
        return best_label if best_score >= JOIN else None

    def promote(self, label, new_id: str):
        """The session voice becomes remembered voice `new_id`; its exemplars are frozen from now on."""
        self._relabel(label, new_id, remembered=True)

    def fold(self, label, into_id: str):
        session = self._clusters.get(label)
        target = self._clusters.get(into_id)
        if session is None or target is None or session is target:
            return
        target.exemplars = (target.exemplars + session.exemplars)[-MAX_EXEMPLARS:]
        target.votes = target.votes + session.votes
        self._clusters.pop(label, None)

    def demote(self, voice_id: str) -> str | None:
        """A forgotten voice stays for this session under a new session label and is never saved again."""
        if voice_id not in self._clusters:
            return None
        label = str(self._next)
        self._next += 1
        self._relabel(voice_id, label, remembered=False)
        return label

    def _relabel(self, old: str, new: str, remembered: bool):
        cluster = self._clusters.pop(old, None)
        if cluster is None:
            return
        cluster.label, cluster.remembered, cluster.persist = new, remembered, remembered
        self._clusters[new] = cluster

    def exemplars_of(self, label) -> tuple[np.ndarray, ...]:
        cluster = self._clusters.get(label)
        return tuple(cluster.exemplars) if cluster else ()

    def votes_of(self, label) -> dict[str, int]:
        cluster = self._clusters.get(label)
        return dict(cluster.votes) if cluster else {}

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

    def _create(self, embedding, seconds: float = 0.0) -> str:
        label = str(self._next)
        self._next += 1
        self._clusters[label] = _Cluster(label, embedding, speech_seconds=seconds)
        return label



def _split_votes(cluster: _Cluster, owner_languages) -> tuple[int, int]:
    return sum(cluster.votes[lang] for lang in owner_languages), sum(cluster.votes.values())


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    norm = np.linalg.norm(v)
    return v / norm if norm else v
