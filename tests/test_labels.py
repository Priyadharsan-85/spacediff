"""labels.py: the names an object can get."""
from labels import NAMES, SAME, STRUCTURE_LABELS, VOCABULARY


def test_every_name_is_listed_once():
    assert len(set(VOCABULARY)) == len(VOCABULARY)
    assert len(NAMES) == len(VOCABULARY)


def test_the_room_itself_can_be_recognised_and_only_it_is_structure():
    assert STRUCTURE_LABELS <= set(NAMES)
    assert set(SAME.values()) <= STRUCTURE_LABELS
    assert set(SAME) <= set(VOCABULARY) and not set(SAME) & set(NAMES)


def test_names_that_bare_walls_look_like_stay_out():
    assert not {"paper", "photo", "poster", "folder", "whiteboard", "bed sheet"} & set(VOCABULARY)
