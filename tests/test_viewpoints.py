"""viewpoints.py: where to stand to see a thing."""
import json

import numpy as np
import pytest

import viewpoints
from colmap_io import Camera, Image, write_model
from sim3 import Sim3, axis_angle

STILL = np.array([1.0, 0, 0, 0])


def film(folder, cameras, masks):
    """A snapshot with a camera at each place, all looking straight ahead."""
    write_model(folder / "colmap" / "sparse" / "0", {1: Camera(1, "PINHOLE", 100, 100, np.array([90.0, 90, 50, 50]))},
                {i: Image(i, STILL, -np.array(at, float), 1, name) for i, (name, at) in enumerate(cameras.items(), 1)})
    (folder / "semantic").mkdir()
    (folder / "semantic" / "masks.json").write_text(json.dumps([{"image": n, "area": a} for n, a in masks]))


def test_a_thing_is_shown_from_where_it_was_filmed_best(tmp_path):
    objects = [{"id": 4, "masks": [0, 1]}, {"id": 5, "masks": [2]}, {"id": 6}]
    assert viewpoints.seen_from(tmp_path, objects) == {}  # an imported splat has no photos
    film(tmp_path, {"a.jpg": [1, 0, 0], "b.jpg": [0, 0, -3]}, [("a.jpg", 0.01), ("b.jpg", 0.02), ("not placed.jpg", 0.5)])
    assert viewpoints.seen_from(tmp_path, objects) == {4: [0, 0, -3]}


@pytest.fixture
def two(tmp_path, monkeypatch):
    """A cup in two snapshots. The second one has its own size and direction."""
    monkeypatch.setattr(viewpoints, "SCANS_DIR", tmp_path)
    for scan, oid, at in (("mon", 0, [1, 2, 3]), ("tue", 7, [2, 0, 0])):
        (tmp_path / scan).mkdir()
        film(tmp_path / scan, {"a.jpg": at}, [("a.jpg", 0.1)])
        (tmp_path / scan / "semantic" / "objects.json").write_text(json.dumps({"objects": [{"id": oid, "masks": [0]}]}))
    return Sim3(0.5, axis_angle("z", 90), np.array([10.0, 0, 0]))  # tue -> mon: [2, 0, 0] becomes [10, 1, 0]


def test_both_places_of_a_change_are_in_the_first_snapshots_coordinates(two):
    changes = [{"type": "moved", "id_before": 0, "id_after": 7}, {"type": "removed", "id_before": 0}, {"type": "added", "id_after": 99}]
    d = viewpoints.on_diff({"before": "mon", "after": "tue", "align": {"after_to_before": two.to_json()}, "changes": changes})
    moved, removed, unknown = d["changes"]
    assert moved["seen_from_before"] == removed["seen_from_before"] == [1, 2, 3]
    assert moved["seen_from_after"] == pytest.approx([10, 1, 0])
    assert "seen_from_after" not in removed and "seen_from_after" not in unknown


def test_an_answer_about_something_gone_looks_from_where_it_was_last_filmed(two):
    h = {"scans": [{"name": "mon", "to_ref": Sim3().to_json()}, {"name": "tue", "to_ref": two.to_json()}],
         "tracks": [{"scans": [{"id": 0}, {"id": 7}]}, {"scans": [{"id": 0}, None]}, {"scans": [None, {"id": 7}]}]}
    assert viewpoints.of_answer(h, 0, "tue") == pytest.approx([10, 1, 0])
    assert viewpoints.of_answer(h, 1, "tue") == [1, 2, 3]
    assert viewpoints.of_answer(h, 2, "mon") is None and viewpoints.of_answer(h, None, "mon") is None
