"""recognise.py: a thing that is still there is known again from another side; one that is gone is not."""
import json
from dataclasses import replace

import numpy as np
import pytest

from photo_check import Photos
from recognise import agreeing, cut_outs, doubt, looks_alike, recognised, seen_from_there, sightings, whole
from test_photo_check import HERE, TV, film

ROOM = 6.0
ASIDE = [(-1.5, 0, 0.6), (1.4, 0.1, 0.6)]  # 32 and 30 degrees round from the middle: too far to compare pixels


def scan(folder, places, tv: bool, looks=(1.0, 0.0), relight=None) -> Photos:
    snap = film(folder, places, tv)
    n = len(json.loads((folder / "semantic" / "masks.json").read_text()))
    np.save(folder / "semantic" / "mask_embeddings.npy", np.tile(np.float32(looks), (n, 1)))
    snap.objects, snap.emb, snap.unsure = [], [], []
    return Photos(folder, snap, relight)


@pytest.fixture
def no_details(monkeypatch):
    monkeypatch.setattr("recognise.same_details", lambda *_: 0)  # needs OpenCV, and a plain TV has none


def test_a_plain_thing_is_known_again_from_the_side(tmp_path, no_details):
    own, other = scan(tmp_path / "a", HERE, True), scan(tmp_path / "b", ASIDE, True)
    assert recognised(own, other, 5, TV, ROOM) == "cut-out"


def test_something_of_another_colour_or_kind_is_not_it(tmp_path, no_details):
    own = scan(tmp_path / "a", HERE, True)
    assert recognised(own, scan(tmp_path / "b", ASIDE, tv=False), 5, TV, ROOM) is None  # the wall's colour
    assert recognised(own, scan(tmp_path / "c", ASIDE, True, looks=(0.5, 0.87)), 5, TV, ROOM) is None


def test_the_same_thing_elsewhere_is_not_still_there(tmp_path, no_details):
    own, other = scan(tmp_path / "a", HERE, True), scan(tmp_path / "b", ASIDE, True)
    c = cut_outs(own, 5)[1]
    seen = sightings(own, other, c, TV)
    assert looks_alike(own, other, c, seen, ROOM, TV)
    for s in seen:
        s.u += 40  # it should be a TV's width further
    assert not looks_alike(own, other, c, seen, ROOM, TV)


def test_a_second_one_next_to_it_is_no_proof(tmp_path, no_details):
    """Two pillows on a bed: this one is gone, and what the other scan shows is the second one."""
    own, other = scan(tmp_path / "a", HERE, True), scan(tmp_path / "b", ASIDE, True)
    this, second = np.array([1.0, 0]), np.array([0.9, 0.43])
    gone = TV - [0.25, 0, 0]  # it stood a quarter of a metre to the left of what the photos show
    own.snap.objects, own.snap.emb = [{"id": 5, "center": gone}, {"id": 6, "center": TV}], np.array([this, second])
    assert recognised(own, other, 5, gone, ROOM) is None
    own.snap.emb[1] = [0.0, 1.0]  # something else stood there: no reason to doubt
    assert recognised(own, other, 5, gone, ROOM) == "cut-out"


def test_who_looked_from_the_same_side(tmp_path):
    own = scan(tmp_path / "a", [(0, 0, 0)], True)
    assert seen_from_there(own, scan(tmp_path / "b", HERE, True), 5, TV) == 3
    assert seen_from_there(own, scan(tmp_path / "c", [(3, 0, 1.5), (-3, 0, 1.5)], True), 5, TV) == 0


GONE = [1.0, 0.9, 1.1]  # photo_check scores of a thing that is really gone


def test_a_change_both_videos_show_well_is_sure(tmp_path, no_details):
    own, other = scan(tmp_path / "a", HERE, True), scan(tmp_path / "b", HERE, tv=False)
    assert doubt(own, other, 5, TV, ROOM, GONE) is None


@pytest.mark.parametrize("scores, why", [([1.0], "hardly shows"), ([0.3, 0.4, 0.35], "much the same")])
def test_too_few_or_too_similar_photos_make_it_a_maybe(tmp_path, no_details, scores, why):
    own, other = scan(tmp_path / "a", HERE, True), scan(tmp_path / "b", HERE, tv=False)
    assert why in doubt(own, other, 5, TV, ROOM, scores)


def test_seen_once_or_only_in_part_is_a_maybe(tmp_path, monkeypatch, no_details):
    own, other = scan(tmp_path / "a", HERE, True), scan(tmp_path / "b", HERE, tv=False)
    assert "only one photo" in doubt(scan(tmp_path / "c", HERE[:1], True), other, 5, TV, ROOM, GONE)
    c = cut_outs(own, 5)[0]
    assert whole(c) and not whole(replace(c, mask=np.roll(c.mask, -np.nonzero(c.mask)[1].min(), axis=1)))
    monkeypatch.setattr("recognise.whole", lambda _: False)
    assert "edge" in doubt(own, other, 5, TV, ROOM, GONE)


def test_a_trace_of_it_is_a_maybe(tmp_path, monkeypatch):
    own, other = scan(tmp_path / "a", HERE, True), scan(tmp_path / "b", HERE, tv=False)
    monkeypatch.setattr("recognise.same_details", lambda *_: 3)
    assert "still shows" in doubt(own, other, 5, TV, ROOM, GONE)


def matched(turn=0.0, zoom=1.2, shift=(30.0, 10.0), wrong=0, n=8):
    """n matched points of a thing around (50, 50) and `wrong` more that match by chance."""
    rng = np.random.default_rng(3)
    a = rng.uniform(20, 80, (n + wrong, 2))
    t = np.radians(turn)
    R = zoom * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    b = (a - 50) @ R.T + 50 + shift
    b[n:] = rng.uniform(0, 150, (wrong, 2))
    return a, b


def test_points_that_lie_the_same_way_agree():
    a, b = matched(turn=10, wrong=12)
    assert 8 <= agreeing(a, b, (50, 50), (80, 60), 1.2, tolerance=10, slack=3) <= 10


@pytest.mark.parametrize("how, place", [
    (dict(turn=80), (80, 60)),            # nobody holds the phone like that
    (dict(zoom=4.0), (80, 60)),           # far too big for its distance
    (dict(shift=(90.0, 10.0)), (80, 60)),  # the same thing, but somewhere else
])
def test_points_that_agree_on_something_impossible_do_not_count(how, place):
    assert agreeing(*matched(**how), (50, 50), place, 1.2, tolerance=10, slack=3) < 4


def test_one_point_matched_many_times_is_one_point():
    a, b = matched(n=2)
    a, b = np.repeat(a, 5, axis=0), np.repeat(b, 5, axis=0)
    assert agreeing(a, b, (50, 50), (80, 60), 1.2, tolerance=10, slack=3) == 2
    assert agreeing(a[:1], b[:1], (50, 50), (80, 60), 1.2, 10, 3) == 0
