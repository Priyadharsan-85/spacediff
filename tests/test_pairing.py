"""diff_scans.py: which object of one scan is which of the other."""
import numpy as np

from diff_scans import pair_up, reach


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


def test_one_good_fit_goes_before_two_poor_ones():
    # a stool walked off a rug. The rug is itself, not the stool that stands near it now
    sim = [[0.86, 0.97], [0.98, 0.83]]  # rug, stool x stool, rug
    assert pairs(sim, [[2.46, 0.99], [3.2, 1.34]], still=[[True, True], [False, True]]) == [(0, 1), (1, 0)]


def test_a_different_size_or_colour_is_a_different_thing():
    assert pairs([[0.99]], [[2.0]], allowed=[[False]]) == []


def test_on_the_same_spot_size_and_colour_may_differ_a_little_more():
    assert pairs([[0.99]], [[0.05]], allowed=[[False]], still=[[True]]) == [(0, 0)]


def test_nothing_alike():
    assert pairs([[0.6, 0.7]], [[0.0, 2.0]]) == []


def test_a_things_size_does_not_change_when_it_is_turned():
    rod = np.random.default_rng(0).uniform([-1, -0.1, -0.1], [1, 0.1, 0.1], (500, 3))
    a = np.radians(45)
    turned = rod @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    stray = np.vstack([turned + 7, [[60, 0, 0]]])
    assert abs(reach(stray) / reach(rod) - 1) < 0.02


def test_a_cup_across_the_room_is_itself_not_a_new_bottle_nearby():
    from diff_scans import unlikeness
    sim, dist = np.array([[0.912, 0.935]]), np.array([[0.09, 0.34]]) * 6  # the bottle, the cup itself
    cost = unlikeness(np.array([[1.37, 1.10]]), np.array([[0.16, 0.10]]))
    yes, no = np.ones((1, 2), bool), np.zeros((1, 2), bool)
    assert pair_up(sim, dist, yes, no, 6.0, 0.9, 0.2) == [(0, 0)]
    assert pair_up(sim, dist, yes, no, 6.0, 0.9, 0.2, cost) == [(0, 1)]
