"""diff_scans.py: things that indexing was unsure of count when they clearly went or came."""
import numpy as np
from scipy.spatial import cKDTree

from diff_scans import Snapshot, build_parser, explained, presence, second_look, sort_out, twins, uncovered

ARGS = build_parser().parse_args(["--before", "a", "--after", "b"])
ROOM = 6.0
FLOOR = np.stack(np.meshgrid(np.arange(0, 4, 0.1), [0.0], np.arange(0, 4, 0.1)), -1).reshape(-1, 3)
MUG = np.eye(4)[0]


def scan(*things):
    """A grey floor with things on it: (id, centre, colour, embedding, sure)."""
    rng = np.random.default_rng(0)
    xyz, rgb, ids = [FLOOR], [np.full(FLOOR.shape, 0.6)], [np.full(len(FLOOR), -1)]
    objects, emb, unsure = [], [], []
    for oid, centre, colour, e, sure in things:
        p = np.array(centre) + rng.uniform(-0.1, 0.1, (60, 3))
        xyz.append(p), rgb.append(np.tile(colour, (60, 1)).astype(float)), ids.append(np.full(60, oid))
        o = {"id": oid, "label": f"thing {oid}", "num_splats": 60, "center": list(centre),
             "bbox_min": p.min(0).tolist(), "bbox_max": p.max(0).tolist()}
        if sure:
            objects.append(o), emb.append(e)
        else:
            unsure.append((o, e))
    return Snapshot("x", objects, np.array(emb), np.vstack(xyz), np.vstack(rgb), np.concatenate(ids), None, None, unsure)


def look(A, B, changes=()):
    treeA, treeB = cKDTree(A.splat_xyz), cKDTree(B.splat_xyz)
    gone = lambda o: 1 - presence(*A.object_splats(o["id"]), treeB, B.splat_rgb, 0.015 * ROOM)
    new = lambda o: 1 - presence(*B.object_splats(o["id"]), treeA, A.splat_rgb, 0.015 * ROOM)
    found = second_look(A, B, list(changes), treeA, treeB, gone, new, lambda *_: -1, ARGS, ROOM)
    return [(c["type"], c.get("id_before"), c.get("id_after")) for c in found]


def change(kind, S, k):
    o, side = S.objects[k], "before" if kind == "removed" else "after"
    return {"type": kind, "label": o["label"], f"id_{side}": o["id"], f"bbox_{side}": [o["bbox_min"], o["bbox_max"]],
            "center": o["center"], "confidence": 0.95}


RED, BLUE = (0.8, 0.1, 0.1), (0.1, 0.1, 0.8)


def test_every_thing_is_looked_at_once():
    def o(label, views, structure=False, **more):
        return {"label": label, "num_views": views, "structure": structure, **more}

    objs = [o("mug", 3), o("pillow", 2), o("sock", 1, True, unsure=True), o("floor", 9, True), o("wall", 2),
            o("bag", 4, unsure=True)]
    assert sort_out(objs, 3) == ([0, 5], [1, 2])


def test_the_circles_of_a_bed_sheet_have_twins():
    circle = np.array([0.1, 0.995, 0, 0]) / np.linalg.norm([0.1, 0.995, 0, 0])
    S = scan(*[(k, [k, 0.5, 1], BLUE, circle, k % 2 == 0) for k in range(5)], (9, [1, 0.5, 3], RED, MUG, True))
    assert twins(S, 0) == twins(S, 1) == 4
    assert twins(S, 9) == 0
    assert twins(S, 77) == 0


def test_what_a_pillow_had_covered():
    pillow = {"type": "removed", "center": [1, 0, 1], "bbox_before": [[0, 0, 0], [2, 1, 2]]}
    patch = {"type": "added", "center": [0.5, 0.1, 1.5], "bbox_after": [[0.4, 0, 1.4], [0.6, 0.2, 1.6]]}
    beside = {**patch, "center": [2.5, 0.1, 1.5]}
    assert uncovered(patch, [pillow, patch])
    assert not uncovered(beside, [pillow, beside])
    assert not uncovered(pillow, [pillow, beside])
    put = {"type": "added", "center": [1, 0, 1], "bbox_after": [[0, 0, 0], [2, 1, 2]]}
    hidden = {"type": "removed", "center": [0.5, 0.1, 1.5], "bbox_before": [[0.4, 0, 1.4], [0.6, 0.2, 1.6]]}
    assert uncovered(hidden, [put, hidden])
    assert not uncovered({**pillow, "type": "moved"}, [put])


def test_gone_without_a_trace_is_removed_and_new_is_added():
    A, B = scan((1, [1, 0.5, 1], RED, MUG, False)), scan()
    assert look(A, B) == [("removed", 1, None)]
    assert look(B, A) == [("added", None, 1)]


def test_what_is_still_there_is_no_change():
    A = scan((1, [1, 0.5, 1], RED, MUG, False))
    assert look(A, scan((7, [1, 0.5, 1], RED, MUG, False))) == []


def test_gone_here_and_new_there_has_moved():
    A = scan((1, [1, 0.5, 1], RED, MUG, False))
    sure = scan((4, [3, 0.5, 3], RED, MUG, True))
    assert look(A, sure, [change("added", sure, 0)]) == [("moved", 1, 4)]
    assert look(A, scan((4, [3, 0.5, 3], RED, MUG, False))) == [("moved", 1, 4)]


def test_a_different_thing_did_not_move():
    A, B = scan((1, [1, 0.5, 1], RED, MUG, False)), scan((4, [3, 0.5, 3], BLUE, MUG, True))
    assert sorted(look(A, B, [change("added", B, 0)]), key=str) == [("added", None, 4), ("removed", 1, None)]


def test_changes_that_were_certain_stay_as_they_are():
    A, B = scan((1, [1, 0.5, 1], RED, MUG, True)), scan((4, [3, 0.5, 3], RED, MUG, True))
    found = [change("removed", A, 0), change("added", B, 0)]
    assert look(A, B, found) == [("removed", 1, None), ("added", None, 4)]


def move(A, B, i, j):
    a, b = change("removed", A, i), change("added", B, j)
    return {**a, **b, "type": "moved", "from": a["center"], "to": b["center"], "distance": 1.0, "similarity": 0.92}


def test_a_better_fit_among_the_unsure_things_undoes_a_pair():
    # a cup was paired with a new bottle: the cup itself, across the room, was one of the unsure things
    bottle = np.array([0.92, 0.39, 0, 0]) / np.linalg.norm([0.92, 0.39, 0, 0])
    A = scan((1, [1, 0.5, 1], RED, MUG, True))
    B = scan((4, [1.5, 0.5, 1.5], (0.7, 0.2, 0.1), bottle, True), (5, [3, 0.5, 3], RED, MUG, False))
    assert sorted(look(A, B, [move(A, B, 0, 0)]), key=str) == [("added", None, 4), ("moved", 1, 5)]


def test_a_pair_stays_when_nothing_fits_better():
    A = scan((1, [1, 0.5, 1], RED, MUG, True))
    B = scan((4, [3, 0.5, 3], RED, MUG, True), (5, [2, 0.5, 3], BLUE, MUG, False))
    assert sorted(look(A, B, [move(A, B, 0, 0)]), key=str) == [("added", None, 5), ("moved", 1, 4)]


def test_a_piece_that_another_change_explains():
    box = [[0, 0, 0], [1, 1, 1]]
    assert explained({"center": [0.5, 0.5, 0.5]}, [box], np.zeros(9, bool))         # part of what went
    assert explained({"center": [5, 0, 5]}, [box], np.array([True, True, False]))   # floor under a new box
    assert not explained({"center": [1.2, 0.5, 0.5]}, [box], np.array([True, False, False]))  # just beside it


def test_a_speck_has_splats_of_its_own():
    # a mug whose splats were all counted as part of the desk (3) it stands on
    A = scan((1, [1, 0.5, 1], RED, MUG, False))
    A.splat_obj[A.splat_obj == 1] = 3
    A.specks = {1: list(range(len(FLOOR), len(FLOOR) + 60))}
    assert look(A, scan()) == [("removed", 1, None)]
    assert look(A, scan((4, [3, 0.5, 3], RED, MUG, False))) == [("moved", 1, 4)]
