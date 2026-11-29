import pytest

from nunchi_ears.diarize import Turn, split_turns


def test_one_speaker_stays_one_piece():
    pieces = split_turns([Turn(0.3, 1.5, 0), Turn(1.9, 3.0, 0)], duration=3.3)

    assert pieces == [(0.0, 3.3, pytest.approx(2.3))]


def test_cut_halfway_between_turns_of_different_speakers():
    pieces = split_turns([Turn(0.2, 3.6, 1), Turn(3.7, 6.8, 0)], duration=7.0)

    assert [(round(s, 2), round(e, 2)) for s, e, _ in pieces] == [(0.0, 3.65), (3.65, 7.0)]
    assert [round(speech, 2) for *_, speech in pieces] == [3.4, 3.1]


def test_three_turns_make_three_pieces_in_time_order():
    turns = [Turn(4.0, 6.0, 0), Turn(0.0, 2.0, 0), Turn(2.2, 3.8, 1)]

    pieces = split_turns(turns, duration=6.0)

    assert [(s, e) for s, e, _ in pieces] == [(0.0, 2.1), (2.1, 3.9), (3.9, 6.0)]


def test_cuts_never_leave_a_piece_under_half_a_second():
    turns = [Turn(0.0, 0.3, 0), Turn(0.4, 3.0, 1), Turn(3.1, 3.3, 0)]

    assert [(s, e) for s, e, _ in split_turns(turns, duration=3.4)] == [(0.0, 3.4)]


def test_no_turns_is_one_piece_without_speech():
    assert split_turns([], duration=2.0) == [(0.0, 2.0, 0.0)]


def test_a_second_cut_too_close_to_the_first_is_skipped():
    turns = [Turn(0.0, 2.0, 0), Turn(2.2, 2.4, 1), Turn(2.5, 5.0, 0)]

    assert [(s, e) for s, e, _ in split_turns(turns, duration=5.0)] == [(0.0, 2.1), (2.1, 5.0)]


def test_pieces_of_exactly_half_a_second_are_kept():
    head = split_turns([Turn(0.0, 0.4, 0), Turn(0.6, 3.0, 1)], duration=3.0)
    tail = split_turns([Turn(0.0, 2.4, 0), Turn(2.6, 3.0, 1)], duration=3.0)

    assert [(s, e) for s, e, _ in head] == [(0.0, 0.5), (0.5, 3.0)]
    assert [(s, e) for s, e, _ in tail] == [(0.0, 2.5), (2.5, 3.0)]
