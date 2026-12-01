"""Speaker clustering (§8.7) with synthetic embeddings of known cosine similarity."""

import numpy as np
import pytest

from nunchi_ears.speakers import (
    MAX_EXEMPLARS,
    SpeakerRegistry,
    _Cluster,
    _unit,
    inherited_speaker,
    new_min_seconds,
)
from nunchi_ears.voices import Voice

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


@pytest.mark.parametrize("max_speakers, seconds", [(1, 1.0), (2, 1.0), (3, 2.0), (5, 2.0)])
def test_a_two_person_table_starts_a_speaker_from_1_s_and_larger_tables_from_2_s(max_speakers, seconds):
    assert new_min_seconds(max_speakers) == seconds


def test_on_a_two_person_table_one_second_lines_start_both_people_and_no_third():
    reg = SpeakerRegistry()

    assert reg.assign(A, seconds=0.99, max_speakers=2) is None
    first = reg.assign(A, seconds=1.0, max_speakers=2)
    second = reg.assign(B, seconds=1.0, max_speakers=2)

    assert (first, second) == ("1", "2")
    assert reg.assign(C, seconds=3.0, max_speakers=2) is None  # the table is full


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


def remembered_registry() -> SpeakerRegistry:
    """A registry preloaded with the voice `v1`, whose only exemplar is A."""
    voice = Voice(
        id="v1",
        name="Yebin",
        exemplars=(np.asarray(A, np.float32),),
        votes={"en": 1},
        created="2026-01-01T00:00:00",
        updated="2026-01-01T00:00:00",
    )
    return SpeakerRegistry([voice])


@pytest.mark.parametrize("sim", [0.55, 0.6, 0.64])
def test_a_guest_below_0_65_does_not_take_a_remembered_voice_and_becomes_someone_new(sim):
    reg = remembered_registry()

    assert reg.match(exactly(sim)) is None
    assert reg.assign(exactly(sim), seconds=3.0, max_speakers=5) == "1"
    assert reg.exemplars("v1") == 1


@pytest.mark.parametrize("sim", [0.55, 0.64])
def test_a_short_guest_below_0_65_stays_unknown_rather_than_remembered(sim):
    reg = remembered_registry()

    assert reg.assign(exactly(sim), seconds=1.5, max_speakers=5) is None


def test_close_enough_skips_a_remembered_voice_and_falls_back_to_a_session_voice():
    reg = remembered_registry()
    reg.assign(near(B, 0.95), seconds=3.0, max_speakers=5)  # session voice "1" on B
    # 0.6 to the remembered A (under 0.65) and about 0.5 to B (under JOIN, over NEW): B is "close enough".
    mixed = 0.6 * A + 0.5 * B + np.sqrt(1 - 0.6**2 - 0.5**2) * BASIS[60]

    assert reg.assign(mixed, seconds=1.2, max_speakers=5) == "1"


def test_remembered_voices_not_heard_yet_do_not_fill_the_table():
    voices = [Voice(id=f"v{i}", name=f"P{i}", exemplars=(np.asarray(BASIS[30 + i], np.float32),), votes={},
                    created="2026-01-01T00:00:00", updated="2026-01-01T00:00:00") for i in range(6)]
    reg = SpeakerRegistry(voices)

    assert reg.assign(near(A, 0.95), seconds=3.0, max_speakers=5) == "1"


def test_a_guest_at_0_66_takes_a_remembered_voice_without_learning():
    reg = remembered_registry()

    assert reg.assign(exactly(0.66), seconds=3.0, max_speakers=5) == "v1"
    assert reg.match(exactly(0.66)) == "v1"
    assert reg.exemplars("v1") == 1


def test_a_remembered_voice_never_learns():
    reg = remembered_registry()

    for _ in range(20):
        assert reg.assign(A, seconds=3.0, max_speakers=5) == "v1"

    assert reg.exemplars("v1") == 1


def test_can_remember_needs_10_s_of_speech_or_5_exemplars():
    reg = SpeakerRegistry()
    label = reg.assign(A, seconds=2.0, max_speakers=5)
    assert reg.can_remember(label) is False

    for _ in range(8):
        assert reg.assign(near(A, 0.9), seconds=1.0, max_speakers=5) == label

    assert reg._clusters[label].speech_seconds == pytest.approx(10.0)
    assert reg.exemplars(label) == 1
    assert reg.can_remember(label) is True


def test_can_remember_at_5_exemplars_below_10_s():
    reg = SpeakerRegistry()
    label = reg.assign(A, seconds=2.0, max_speakers=5)

    for _ in range(4):
        assert reg.assign(A, seconds=1.5, max_speakers=5) == label

    assert reg.exemplars(label) == 5
    assert reg._clusters[label].speech_seconds == pytest.approx(8.0)
    assert reg.can_remember(label) is True


def test_can_remember_is_false_for_unknown_and_remembered_labels():
    reg = remembered_registry()

    assert reg.can_remember("missing") is False
    assert reg.can_remember(None) is False
    assert reg.can_remember("v1") is False


def test_duplicate_of_finds_a_close_remembered_voice_but_not_an_unrelated_one():
    reg = remembered_registry()
    # No public call builds a session cluster at 0.6 to a remembered voice: assign returns None
    # there, so insert the two session clusters directly.
    reg._clusters["1"] = _Cluster("1", _unit(exactly(0.6)))
    reg._clusters["2"] = _Cluster("2", _unit(C))

    assert reg.duplicate_of("1") == "v1"
    assert reg.duplicate_of("2") is None
    assert reg.duplicate_of("missing") is None


def test_promote_rekeys_makes_remembered_and_stops_learning():
    reg = SpeakerRegistry()
    label = reg.assign(A, seconds=3.0, max_speakers=5)

    reg.promote(label, "v7")

    assert reg.exemplars_of(label) == ()
    assert len(reg.exemplars_of("v7")) == 1
    assert reg._clusters["v7"].remembered is True
    assert reg._clusters["v7"].persist is True
    assert reg.can_remember("v7") is False
    for _ in range(5):
        assert reg.assign(A, seconds=3.0, max_speakers=5) == "v7"
    assert len(reg.exemplars_of("v7")) == 1


def test_fold_moves_exemplars_and_votes_and_removes_the_session():
    reg = remembered_registry()
    label = reg.assign(C, seconds=3.0, max_speakers=5)
    for _ in range(35):
        reg.assign(C, seconds=3.0, max_speakers=5)
    assert reg.exemplars(label) == MAX_EXEMPLARS
    reg.record_language(label, "ko", 0.95, 3.0)
    reg.record_language(label, "ko", 0.95, 3.0)

    reg.fold(label, "v1")

    assert reg.exemplars_of(label) == ()
    assert reg.count == 1
    assert len(reg.exemplars_of("v1")) == MAX_EXEMPLARS
    assert reg.votes_of("v1") == {"en": 1, "ko": 2}


def test_demote_returns_a_remembered_voice_to_a_learning_session():
    reg = remembered_registry()

    assert reg.demote("v1") == "1"

    assert reg.exemplars_of("v1") == ()
    assert reg._clusters["1"].remembered is False
    assert reg._clusters["1"].persist is False
    before = len(reg.exemplars_of("1"))
    assert reg.assign(A, seconds=3.0, max_speakers=5) == "1"
    assert len(reg.exemplars_of("1")) == before + 1


def test_demote_takes_a_fresh_session_label_that_later_speakers_never_reuse():
    reg = remembered_registry()
    assert reg.assign(B, seconds=3.0, max_speakers=5) == "1"

    assert reg.demote("v1") == "2"
    assert reg.assign(C, seconds=3.0, max_speakers=5) == "3"
    assert reg.demote("v9") is None


def test_unknown_labels_and_none_are_tolerated():
    reg = remembered_registry()

    reg.record_language(None, "en", 0.95, 3.0)
    reg.record_language("missing", "en", 0.95, 3.0)

    assert reg.prior(None, ("en",)) is None
    assert reg.prior("missing", ("en",)) is None
    assert reg.role(None, ("en",)) is None
    assert reg.role("missing", ("en",)) is None
    assert reg.exemplars_of(None) == ()
    assert reg.exemplars_of("missing") == ()
    assert reg.votes_of(None) == {}
    assert reg.votes_of("missing") == {}


def test_a_new_session_speaker_matches_at_the_join_threshold():
    reg = SpeakerRegistry()
    reg.assign(A, seconds=2.0, max_speakers=5)

    assert reg.match(exactly(0.6)) == "1"


def test_a_remembered_voice_heard_this_session_fills_a_table_seat():
    reg = remembered_registry()
    assert reg.assign(exactly(0.66), seconds=0.8, max_speakers=1) == "v1"

    assert reg.assign(exactly(0.2), seconds=3.0, max_speakers=1) is None


def test_duplicate_of_a_remembered_voice_never_matches_itself():
    reg = remembered_registry()

    assert reg.duplicate_of("v1") is None


def test_duplicate_of_keeps_the_first_of_two_equal_remembered_voices():
    voices = [
        Voice(id="v1", name="One", exemplars=(np.asarray(A, np.float32),), votes={},
              created="2026-01-01T00:00:00", updated="2026-01-01T00:00:00"),
        Voice(id="v2", name="Two", exemplars=(np.asarray(B, np.float32),), votes={},
              created="2026-01-01T00:00:00", updated="2026-01-01T00:00:00"),
    ]
    reg = SpeakerRegistry(voices)
    reg._clusters["1"] = _Cluster("1", _unit((A + B) / np.sqrt(2)))

    assert reg.duplicate_of("1") == "v1"


def test_duplicate_of_accepts_a_best_score_of_exactly_0_55():
    reg = remembered_registry()
    reg._clusters["1"] = _Cluster("1", _unit(exactly(0.55)))

    assert reg.duplicate_of("1") == "v1"


def test_fold_ignores_a_missing_session_or_target():
    reg = remembered_registry()
    session = reg.assign(C, seconds=3.0, max_speakers=5)

    assert reg.fold("missing", "v1") is None
    assert reg.fold(session, "missing") is None
