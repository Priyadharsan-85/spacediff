"""locate.py: the object shortlist score, and which snapshot of a room a new scan is compared with."""

import json

import numpy as np

import align as al
import locate
from locate import Candidate, object_similarity, previous, remember


def unit(*rows):
    a = np.array(rows, float)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def test_object_similarity_is_symmetric_and_rewards_the_same_objects():
    room = unit([1, 0, 0], [0, 1, 0], [0, 0, 1])
    same_plus_one = unit([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0])
    other = unit([1, -1, 0], [0, 1, -1])
    assert object_similarity(room, same_plus_one) == object_similarity(same_plus_one, room)
    assert object_similarity(room, room) == 1.0
    assert object_similarity(room, same_plus_one) > object_similarity(room, other)
    assert object_similarity(room, np.zeros((0, 3))) == 0.0


def library(tmp_path, monkeypatch, scans):
    monkeypatch.setattr(al, "SCANS_DIR", tmp_path)
    for name, created, room in scans:
        d = tmp_path / name
        (d / "semantic").mkdir(parents=True)
        (d / "scene.ply").write_text("")
        (d / "semantic" / "objects.json").write_text('{"objects": []}')
        (d / "meta.json").write_text(json.dumps({"created": created, **({"room": room} if room else {})}))


def test_a_new_scan_is_compared_with_the_rooms_latest_earlier_snapshot(tmp_path, monkeypatch):
    library(tmp_path, monkeypatch, [
        ("mon", "2026-01-05T09:00", "study"), ("wed", "2026-01-07T09:00", "study"),
        ("kitchen", "2026-01-08T09:00", "kitchen"), ("later", "2026-01-20T09:00", "study"),
        ("fri", "2026-01-09T09:00", None)])
    # the best fit was Monday's scan, but Wednesday's is the latest before Friday
    assert previous("fri", Candidate("mon", 0.97, fit=0.95, room="study")) == "wed"
    # an untagged match stands for its own room
    assert previous("fri", Candidate("kitchen", 0.95, fit=0.9)) == "kitchen"


def test_remember_tags_the_room(tmp_path, monkeypatch):
    library(tmp_path, monkeypatch, [("fri", "2026-01-09T09:00", None)])
    remember("fri", "study")
    assert locate.meta("fri")["room"] == "study"
