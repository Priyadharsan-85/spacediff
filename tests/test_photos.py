"""photos.py: which matches count (the matching itself needs OpenCV; this part does not)."""
import numpy as np

import align as al
from photos import matching_points, ratio_matches, spread


def test_a_clear_match_counts_and_a_repeated_pattern_does_not():
    cos = np.array([[0.99, 0.20, 0.10],    # clearly the first
                    [0.10, 0.90, 0.89]])   # two almost equal: a repeated pattern
    ia, ib = ratio_matches(cos)
    assert ia.tolist() == [0] and ib.tolist() == [0]


def test_many_points_matching_one_point_count_once():
    cos = np.tile([0.0, 0.95, 0.0], (30, 1))
    cos[4, 1] = 0.99
    ia, ib = ratio_matches(cos)
    assert ia.tolist() == [4] and ib.tolist() == [1]


def test_photos_are_spread_over_the_whole_path():
    assert spread(list(range(100)), 5) == [0, 25, 50, 74, 99]
    assert spread([1, 2], 5) == [1, 2]


def test_no_photos_means_cannot_tell(tmp_path, monkeypatch):
    monkeypatch.setattr(al, "SCANS_DIR", tmp_path)
    assert matching_points("a", "b") is None
