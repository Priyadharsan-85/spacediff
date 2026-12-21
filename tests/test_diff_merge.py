"""One object split into pieces by a noisy reconstruction is still one change."""

from diff_scans import box_gap, merge_fragments


def change(kind, label, box, conf=0.9):
    key = "bbox_after" if kind == "added" else "bbox_before"
    return {"type": kind, "label": label, key: box, "confidence": conf}


BALL = [[0.0, -0.3, 0.5], [0.2, -0.1, 0.7]]
FLOOR_PATCH = [[0.17, -0.02, 0.42], [0.37, 0.01, 0.66]]  # under the ball, 9 cm gap


def test_box_gap():
    assert box_gap(BALL, BALL) == 0
    assert abs(box_gap(BALL, FLOOR_PATCH) - 0.08) < 1e-9


def test_pieces_of_one_object_merge_into_the_biggest():
    out = merge_fragments([change("removed", "green ball", BALL, 1.0),
                           change("removed", "green ball", FLOOR_PATCH, 0.6)], room=3.0)
    assert len(out) == 1
    assert out[0]["bbox_before"] == BALL and out[0]["confidence"] == 1.0 and out[0]["fragments"] == 2


def test_different_labels_types_or_far_apart_stay_apart():
    far = [[2.0, -0.3, 2.0], [2.2, -0.1, 2.2]]
    cases = [
        [change("removed", "green ball", BALL), change("removed", "red cube", FLOOR_PATCH)],
        [change("removed", "green ball", BALL), change("added", "green ball", FLOOR_PATCH)],
        [change("removed", "green ball", BALL), change("removed", "green ball", far)],
    ]
    for changes in cases:
        assert len(merge_fragments(changes, room=3.0)) == 2


def test_moved_is_never_merged():
    moved = {"type": "moved", "label": "green ball", "bbox_before": BALL, "bbox_after": BALL, "confidence": 0.9}
    assert len(merge_fragments([moved, dict(moved)], room=3.0)) == 2
