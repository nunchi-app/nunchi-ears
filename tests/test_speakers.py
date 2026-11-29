"""Speaker clustering (§8.7) with synthetic embeddings of known cosine similarity."""

import numpy as np
import pytest

from nunchi_ears.speakers import SpeakerRegistry, inherited_speaker

DIM = 64
BASIS = np.eye(DIM, dtype=np.float32)
A, B, C = BASIS[0], BASIS[1], BASIS[2]
_noise_axis = iter(range(10, DIM))


def near(center, sim):
    """A unit vector with cosine `sim` to `center` (and ~0 to other speakers)."""
    return sim * center + np.sqrt(1 - sim**2) * BASIS[next(_noise_axis)]


def test_first_long_segment_creates_a_speaker_and_the_same_voice_joins_it():
    reg = SpeakerRegistry()

    first, _ = reg.assign(near(A, 0.9), seconds=2.5, max_speakers=5)
    again, _ = reg.assign(near(A, 0.9), seconds=1.2, max_speakers=5)
    other, _ = reg.assign(near(B, 0.9), seconds=2.0, max_speakers=5)

    assert (first, again, other) == ("1", "1", "2")


def test_no_speaker_is_created_from_under_2_s_of_speech():
    reg = SpeakerRegistry()

    assert reg.assign(A, seconds=1.9, max_speakers=5) == (None, {})
    reg.assign(A, seconds=2.0, max_speakers=5)
    assert reg.assign(B, seconds=1.9, max_speakers=5)[0] == "1"  # best match, not a new speaker
    assert reg.count == 1


def test_between_the_thresholds_the_best_match_is_assigned_without_learning():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=5)

    label, _ = reg.assign(near(A, 0.45), seconds=3.0, max_speakers=5)

    assert label == "1"
    assert reg.exemplars("1") == 1


def test_speaker_cap_assigns_the_best_existing_speaker():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=2)
    reg.assign(B, seconds=3.0, max_speakers=2)

    towards_c = (0.3 * B + 0.95 * C) / np.hypot(0.3, 0.95)  # 0.30 to B: would be a new speaker

    label, _ = reg.assign(towards_c, seconds=3.0, max_speakers=2)

    assert label == "2"
    assert reg.count == 2


@pytest.mark.parametrize("seconds, learns", [(1.5, True), (1.4, False)])
def test_learning_needs_1_5_s(seconds, learns):
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=5)

    reg.assign(near(A, 0.8), seconds=seconds, max_speakers=5)

    assert reg.exemplars("1") == (2 if learns else 1)


def test_learning_needs_a_margin_of_0_1_over_the_runner_up():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=5)
    reg.assign(B, seconds=3.0, max_speakers=5)
    close_call = 0.6 * A + 0.52 * B + np.sqrt(1 - 0.6**2 - 0.52**2) * C  # joins A by a margin of 0.08

    assert reg.assign(close_call, seconds=3.0, max_speakers=5)[0] == "1"
    assert reg.exemplars("1") == 1


def test_exemplars_are_capped_at_30():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=5)
    for _ in range(40):
        reg.assign(A, seconds=3.0, max_speakers=5)

    assert reg.exemplars("1") == 30


def test_score_is_the_mean_of_the_top_5_exemplars():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=5)
    for _ in range(6):
        reg.assign(A, seconds=3.0, max_speakers=5)

    assert reg.score("1", A) == pytest.approx(1.0)
    assert reg.score("1", near(A, 0.5)) == pytest.approx(0.5)


def test_a_segment_matching_two_speakers_merges_them_into_the_older_label():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=5)
    reg.assign(B, seconds=3.0, max_speakers=5)
    both = (A + B) / np.sqrt(2)  # 0.71 to each

    label, merged = reg.assign(both, seconds=3.0, max_speakers=5)

    assert merged == {"2": "1"}
    assert label == "1"
    assert reg.count == 1
    assert reg.resolve("2") == "1"
    assert reg.assign(B, seconds=1.2, max_speakers=5)[0] == "1"


def test_match_for_partials_never_creates_or_learns():
    reg = SpeakerRegistry()
    assert reg.match(A) is None
    reg.assign(A, seconds=3.0, max_speakers=5)

    assert reg.match(near(A, 0.8)) == "1"
    assert reg.match(near(A, 0.5)) is None
    assert (reg.count, reg.exemplars("1")) == (1, 1)


def test_owner_is_the_cluster_with_confident_owner_language_utterances():
    reg = SpeakerRegistry()
    owner, _ = reg.assign(A, seconds=3.0, max_speakers=5)
    mom, _ = reg.assign(B, seconds=3.0, max_speakers=5)
    quiet, _ = reg.assign(C, seconds=3.0, max_speakers=5)
    assert reg.role(owner, ("en",)) is None  # nothing confident yet

    reg.record_language(mom, "ko", probability=0.99, seconds=3.0)
    assert reg.role(mom, ("en",)) == "other"
    assert reg.role(owner, ("en",)) is None

    reg.record_language(owner, "en", probability=0.95, seconds=2.5)
    assert reg.role(owner, ("en", "tr")) == "owner"
    assert reg.role(quiet, ("en", "tr")) == "other"
    assert reg.role(None, ("en",)) is None


def test_unconfident_utterances_do_not_count():
    reg = SpeakerRegistry()
    label, _ = reg.assign(A, seconds=3.0, max_speakers=5)

    reg.record_language(label, "en", probability=0.89, seconds=3.0)
    reg.record_language(label, "en", probability=0.95, seconds=1.9)
    reg.record_language("missing", "en", probability=0.95, seconds=3.0)

    assert reg.role(label, ("en",)) is None


def test_language_prior_starts_after_three_confident_utterances():
    reg = SpeakerRegistry()
    label, _ = reg.assign(A, seconds=3.0, max_speakers=5)
    reg.record_language(label, "ko", 0.95, 3.0)
    reg.record_language(label, "ko", 0.95, 3.0)
    assert reg.prior(label, ("ko", "en")) is None

    reg.record_language(label, "en", 0.95, 3.0)

    assert reg.prior(label, ("ko", "en")) == pytest.approx({"ko": 2 / 3, "en": 1 / 3})
    assert reg.prior(None, ("ko", "en")) is None


def test_merge_keeps_language_history():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=5)
    reg.assign(B, seconds=3.0, max_speakers=5)
    reg.record_language("2", "en", 0.95, 3.0)

    reg.assign((A + B) / np.sqrt(2), seconds=3.0, max_speakers=5)

    assert reg.role("1", ("en",)) == "owner"


@pytest.mark.parametrize("gap, previous, expected", [(0.3, "2", "2"), (0.5, "2", None), (0.1, None, None)])
def test_short_segments_inherit_the_previous_speaker_across_a_short_gap(gap, previous, expected):
    assert inherited_speaker(gap, previous) == expected


def exactly(sim, center=A, axis=BASIS[3]):
    """Cosine exactly `sim` to `center` in float64."""
    return sim * center.astype(np.float64) + np.sqrt(1 - sim * sim) * axis.astype(np.float64)


def test_a_score_of_exactly_0_55_joins_and_matches():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=5)

    assert reg.match(exactly(0.55)) == "1"
    assert reg.assign(exactly(0.55), seconds=3.0, max_speakers=5)[0] == "1"
    assert reg.exemplars("1") == 2  # joined and learned, not merely the best match


def test_a_score_of_exactly_0_35_is_not_a_new_speaker():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=5)

    assert reg.assign(exactly(0.35), seconds=3.0, max_speakers=5)[0] == "1"
    assert reg.count == 1


def test_matching_two_speakers_at_exactly_0_55_merges():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=5)
    reg.assign(B, seconds=3.0, max_speakers=5)
    both = np.zeros(DIM)
    both[:3] = 0.6, 0.55, np.sqrt(1 - 0.6**2 - 0.55**2)  # float64: scores exactly 0.6 and 0.55

    assert reg.assign(both, seconds=3.0, max_speakers=5)[1] == {"2": "1"}


def test_embeddings_are_normalised_before_scoring():
    reg = SpeakerRegistry()
    reg.assign(3 * A, seconds=3.0, max_speakers=5)

    assert reg.score("1", 2 * A) == pytest.approx(1.0)
    assert reg.match(np.zeros(DIM)) is None


def test_confident_means_at_least_0_9_and_2_s():
    reg = SpeakerRegistry()
    label, _ = reg.assign(A, seconds=3.0, max_speakers=5)

    reg.record_language(label, "en", probability=0.9, seconds=2.0)

    assert reg.role(label, ("en",)) == "owner"


def test_the_owner_is_the_cluster_with_the_most_owner_language_votes():
    reg = SpeakerRegistry()
    a, _ = reg.assign(A, seconds=3.0, max_speakers=5)
    b, _ = reg.assign(B, seconds=3.0, max_speakers=5)
    reg.record_language(a, "en", 0.95, 3.0)
    reg.record_language(b, "en", 0.95, 3.0)
    reg.record_language(b, "en", 0.95, 3.0)

    assert (reg.role(a, ("en",)), reg.role(b, ("en",))) == ("other", "owner")
