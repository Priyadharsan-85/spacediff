"""search.py last_seen(): which snapshots are worth pointing at when looking for something."""
import json

import numpy as np

from colmap_io import Camera, Image, write_model
from search import is_room, last_seen, seen_from

SCANS = [{"name": "kitchen_1", "room": "kitchen", "created": "2026-12-01"},
         {"name": "kitchen_2", "room": "kitchen", "created": "2026-12-05"},
         {"name": "kitchen_3", "room": "kitchen", "created": "2026-12-09"},
         {"name": "study", "room": "study", "created": "2026-12-03"},
         {"name": "hall", "room": "hall", "created": "2026-12-08"}]


def finder(**chance):
    return lambda name: {"label": "keys", "probability": chance.get(name, 0.02)}


def names(found):
    return [f["scan"] for f in found]


def test_not_here_any_more_says_when_this_room_last_had_it():
    found = last_seen(SCANS, finder(kitchen_1=0.8, kitchen_2=0.7, study=0.6), "kitchen_3")
    assert names(found) == ["kitchen_2", "study"]
    assert [f["same_room"] for f in found] == [True, False]


def test_here_already_lists_only_other_rooms():
    assert names(last_seen(SCANS, finder(kitchen_3=0.9, kitchen_1=0.8, hall=0.5), "kitchen_3")) == ["hall"]


def test_weak_hits_are_not_sightings():
    assert last_seen(SCANS, finder(study=0.05), "kitchen_3") == []
    assert last_seen(SCANS, lambda name: None, "kitchen_3") == []


def test_unsure_things_can_be_found_but_not_the_floor():
    assert not is_room({"label": "keys", "structure": True, "unsure": True})
    assert not is_room({"label": "mug", "structure": False})
    assert is_room({"label": "floor", "structure": True, "unsure": True})
    assert is_room({"label": "bed", "structure": True})  # sure, and as big as the room


def test_a_thing_is_shown_from_where_it_was_filmed_best(tmp_path):
    objects = [{"id": 4, "masks": [0, 1]}, {"id": 5, "masks": [2]}, {"id": 6}]
    assert seen_from(tmp_path, objects) == {}  # an imported splat has no photos
    still = np.array([1.0, 0, 0, 0])
    write_model(tmp_path / "colmap" / "sparse" / "0", {1: Camera(1, "PINHOLE", 100, 100, np.array([90.0, 90, 50, 50]))},
                {1: Image(1, still, np.array([-1.0, 0, 0]), 1, "a.jpg"), 2: Image(2, still, np.array([0, 0, 3.0]), 1, "b.jpg")})
    (tmp_path / "semantic").mkdir()
    (tmp_path / "semantic" / "masks.json").write_text(json.dumps([
        {"image": "a.jpg", "area": 0.01}, {"image": "b.jpg", "area": 0.02}, {"image": "not placed.jpg", "area": 0.5}]))
    assert seen_from(tmp_path, objects) == {4: [0, 0, -3]}
