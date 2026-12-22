"""diff_scans.py: which object of one scan is which of the other."""
import numpy as np

from diff_scans import pair_up


def pairs(sim, dist, still=None, allowed=None):
    sim, dist = np.array(sim, float), np.array(dist, float)
    still = dist < 0.3 if still is None else np.array(still)
    allowed = np.ones(sim.shape, bool) if allowed is None else np.array(allowed)
    return pair_up(sim, dist, allowed, still, room=6.0, min_sim=0.9, place_weight=0.2)


def test_a_thing_that_moved_is_found_again():
    assert pairs([[0.98, 0.5], [0.5, 0.97]], [[2.0, 1.0], [1.0, 0.0]]) == [(0, 0), (1, 1)]


def test_what_stayed_is_not_given_away_to_something_that_is_gone():
    # a pillow (gone) and a shoe (still there); in the other scan the shoe and a new bowl, all white.
    # Alone, the shoe looks a bit different this time (0.88), and like the bowl (0.93).
    sim = [[0.95, 0.80], [0.88, 0.93]]
    assert pairs(sim, [[3.2, 1.9], [0.0, 2.9]]) == [(1, 0)]


def test_one_of_two_twins_moved():
    # both alike: the one that stands where one stood before is that one
    assert pairs([[0.99, 0.99], [0.99, 0.99]], [[1.0, 1.3], [0.0, 1.0]]) == [(0, 1), (1, 0)]


def test_a_different_size_or_colour_is_a_different_thing():
    assert pairs([[0.99]], [[0.0]], allowed=[[False]]) == []


def test_nothing_alike():
    assert pairs([[0.6, 0.7]], [[0.0, 2.0]]) == []
