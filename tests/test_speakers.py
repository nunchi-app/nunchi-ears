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

    first = reg.assign(near(A, 0.9), seconds=2.5, max_speakers=5)
    again = reg.assign(near(A, 0.9), seconds=1.2, max_speakers=5)
    other = reg.assign(near(B, 0.9), seconds=2.0, max_speakers=5)

    assert (first, again, other) == ("1", "1", "2")


def test_no_speaker_is_created_from_under_2_s_of_speech():
    reg = SpeakerRegistry()

    assert reg.assign(A, seconds=1.9, max_speakers=5) is None
    reg.assign(A, seconds=2.0, max_speakers=5)
    assert reg.assign(B, seconds=1.9, max_speakers=5) is None  # unknown: too short to be someone new
    assert reg.count == 1


def test_a_short_segment_close_to_a_speaker_gets_that_speaker_without_learning():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=5)

    assert reg.assign(exactly(0.5), seconds=1.2, max_speakers=5) == "1"
    assert reg.exemplars("1") == 1


def test_a_different_voice_at_the_table_limit_is_unknown_rather_than_someone_else():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=1)

    assert reg.assign(B, seconds=3.0, max_speakers=1) is None


def test_between_the_thresholds_the_best_match_is_assigned_without_learning():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=5)

    label = reg.assign(near(A, 0.5), seconds=3.0, max_speakers=5)

    assert label == "1"
    assert reg.exemplars("1") == 1


def test_at_the_speaker_cap_a_voice_close_to_someone_is_theirs():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=2)
    reg.assign(B, seconds=3.0, max_speakers=2)

    towards_b = (0.5 * B + np.sqrt(0.75) * C)  # 0.50 to B: close, but not a join

    label = reg.assign(towards_b, seconds=3.0, max_speakers=2)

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

    assert reg.assign(close_call, seconds=3.0, max_speakers=5) == "1"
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


def test_a_segment_that_matches_two_speakers_never_merges_them():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=5)
    reg.assign(B, seconds=3.0, max_speakers=5)
    both = (A + B) / np.sqrt(2)  # 0.71 to each: a mixed or ambiguous segment

    assert reg.assign(both, seconds=3.0, max_speakers=5) == "1"
    assert reg.count == 2
    assert (reg.exemplars("1"), reg.exemplars("2")) == (1, 1)  # no clear win, nothing learned
    assert reg.assign(B, seconds=1.2, max_speakers=5) == "2"


def test_match_for_partials_never_creates_or_learns():
    reg = SpeakerRegistry()
    assert reg.match(A) is None
    reg.assign(A, seconds=3.0, max_speakers=5)

    assert reg.match(near(A, 0.8)) == "1"
    assert reg.match(near(A, 0.5)) is None
    assert (reg.count, reg.exemplars("1")) == (1, 1)


def test_match_with_a_custom_threshold_stays_join_only():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=5)

    assert reg.match(exactly(0.6), threshold=0.65) is None
    assert reg.match(exactly(0.7), threshold=0.65) == "1"
    assert (reg.count, reg.exemplars("1")) == (1, 1)


def test_owner_is_the_cluster_with_confident_owner_language_utterances():
    reg = SpeakerRegistry()
    owner = reg.assign(A, seconds=3.0, max_speakers=5)
    mom = reg.assign(B, seconds=3.0, max_speakers=5)
    quiet = reg.assign(C, seconds=3.0, max_speakers=5)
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
    label = reg.assign(A, seconds=3.0, max_speakers=5)

    reg.record_language(label, "en", probability=0.89, seconds=3.0)
    reg.record_language(label, "en", probability=0.95, seconds=1.9)
    reg.record_language("missing", "en", probability=0.95, seconds=3.0)

    assert reg.role(label, ("en",)) is None


def test_language_prior_starts_after_three_confident_utterances():
    reg = SpeakerRegistry()
    label = reg.assign(A, seconds=3.0, max_speakers=5)
    reg.record_language(label, "ko", 0.95, 3.0)
    reg.record_language(label, "ko", 0.95, 3.0)
    assert reg.prior(label, ("ko", "en")) is None

    reg.record_language(label, "en", 0.95, 3.0)

    assert reg.prior(label, ("ko", "en")) == pytest.approx({"ko": 2 / 3, "en": 1 / 3})
    assert reg.prior(None, ("ko", "en")) is None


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
    assert reg.assign(exactly(0.55), seconds=3.0, max_speakers=5) == "1"
    assert reg.exemplars("1") == 2  # joined and learned, not merely the best match


def test_a_score_of_exactly_0_45_is_not_a_new_speaker_but_just_under_is():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=3.0, max_speakers=5)

    assert reg.assign(exactly(0.45), seconds=3.0, max_speakers=5) == "1"
    assert reg.count == 1
    assert reg.assign(exactly(0.44), seconds=3.0, max_speakers=5) == "2"


def test_embeddings_are_normalised_before_scoring():
    reg = SpeakerRegistry()
    reg.assign(3 * A, seconds=3.0, max_speakers=5)

    assert reg.score("1", 2 * A) == pytest.approx(1.0)
    assert reg.match(np.zeros(DIM)) is None


def test_confident_means_at_least_0_9_and_2_s():
    reg = SpeakerRegistry()
    label = reg.assign(A, seconds=3.0, max_speakers=5)

    reg.record_language(label, "en", probability=0.9, seconds=2.0)

    assert reg.role(label, ("en",)) == "owner"


def test_the_owner_is_the_cluster_with_the_most_owner_language_votes():
    reg = SpeakerRegistry()
    a = reg.assign(A, seconds=3.0, max_speakers=5)
    b = reg.assign(B, seconds=3.0, max_speakers=5)
    reg.record_language(a, "en", 0.95, 3.0)
    reg.record_language(b, "en", 0.95, 3.0)
    reg.record_language(b, "en", 0.95, 3.0)

    assert (reg.role(a, ("en",)), reg.role(b, ("en",))) == ("other", "owner")
