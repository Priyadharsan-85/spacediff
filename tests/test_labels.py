"""labels.py: the names an object can get."""
import numpy as np
import pytest

from labels import (NAMES, ONLY_NAMES, SAME, SHOWN_AS, STRUCTURE_LABELS, THINGS, VOCABULARY, is_thing, may_be_speck,
                    may_be_thing, name_of)


def test_every_name_is_listed_once():
    assert len(set(VOCABULARY)) == len(VOCABULARY)
    assert len(NAMES) == len(VOCABULARY)


def test_the_room_itself_can_be_recognised_and_only_it_is_structure():
    assert STRUCTURE_LABELS <= set(NAMES)
    assert set(SAME.values()) <= STRUCTURE_LABELS
    assert set(SAME) <= set(VOCABULARY) and not set(SAME) & set(NAMES)


def test_a_thing_is_never_named_after_the_room():
    assert not {SAME.get(w, w) for w in THINGS} & STRUCTURE_LABELS
    assert len(set(THINGS)) == len(THINGS) and not set(ONLY_NAMES) & set(VOCABULARY)
    assert set(SHOWN_AS) <= set(ONLY_NAMES) and set(SHOWN_AS.values()) <= set(VOCABULARY)


def test_the_photo_has_a_say_in_the_name():
    words = np.eye(len(THINGS))
    case, mat, carpet = (words[THINGS.index(w)] for w in ("pencil case", "doormat", "carpet"))
    assert name_of(case, case, words) == "pencil case"
    assert name_of(case + 0.8 * mat, 3 * mat, words) == "doormat"  # how long the vectors are does not matter
    assert name_of(carpet, carpet, words) == "rug"  # another word for the same


def test_names_that_bare_walls_look_like_stay_out():
    assert not {"paper", "photo", "poster", "folder", "whiteboard", "bed sheet"} & set(VOCABULARY)


@pytest.mark.parametrize("what, splats, views, in_sight, ahead, kept", [
    ("a cube", 455, 19, 20, 0.117, True),
    ("a ball from a short, shaky video", 131, 16, 20, 0.103, True),
    ("a floor tile that looks a little like a cube", 135, 20, 20, 0.042, False),
    ("a big piece of floor, left for the diff to judge", 600, 13, 20, 0.0, True),
    ("a ball that most photos show but few cut out", 131, 3, 20, 0.103, False),
    ("a mug on a shelf that only three photos show", 49, 3, 3, 0.105, True),
    ("something cut out twice", 110, 2, 3, 0.103, False),
    ("a speck", 12, 20, 20, 0.2, False),
])
def test_small_things_count_if_they_are_seen_often_and_are_clearly_not_the_room(what, splats, views, in_sight, ahead, kept):
    assert is_thing(splats, views, in_sight, ahead, enough=150) is kept


@pytest.mark.parametrize("what, splats, views, ahead, kept", [
    ("a vase in two photos", 110, 2, 0.045, True),
    ("a book", 99, 4, 0.022, True),
    ("a piece of floor", 84, 4, -0.007, False),
    ("one photo is not enough", 110, 1, 0.1, False),
    ("a speck", 12, 4, 0.1, False),
])
def test_what_is_worth_a_second_look(what, splats, views, ahead, kept):
    assert may_be_thing(splats, views, ahead) == kept, what


@pytest.mark.parametrize("what, splats, reach, ahead, kept", [
    ("a mug in one photo", 24, 0.012, 0.095, True),
    ("a rug", 1354, 0.114, 0.055, False),
    ("a piece of carton", 129, 0.044, 0.059, False),
    ("a small piece of rug", 57, 0.010, 0.000, False),
    ("a small piece of ceiling", 25, 0.015, -0.008, False),
    ("hardly there", 8, 0.010, 0.120, False),
])
def test_what_one_photo_is_enough_for(what, splats, reach, ahead, kept):
    assert may_be_speck(splats, reach, ahead) == kept, what
