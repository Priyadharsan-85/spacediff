"""grouping.py: cut-outs that hold two things must not join them."""
import numpy as np

from grouping import covers_two

STOOL, RUG = set(range(0, 100)), set(range(100, 300))


def judged(*photos):
    """`photos`: the cut-outs of each photo, as sets of splats."""
    masks = [(f, m) for f, cut in enumerate(photos) for m in cut]
    inter = np.array([[len(a & b) for _, b in masks] for _, a in masks], float)
    return covers_two(inter, np.array([len(m) for _, m in masks]), np.array([f for f, _ in masks])).tolist()


def test_a_stool_and_the_rug_under_it_in_one_piece():
    assert judged([STOOL, RUG], [STOOL | RUG], [STOOL, RUG]) == [False, False, True, False, False]


def test_a_big_thing_cut_in_two_once_stays_whole():
    bed = STOOL | RUG
    assert judged([bed], [bed], [STOOL, RUG], [bed]) == [False] * 5


def test_the_wall_behind_a_thing_is_no_part_of_it():
    ball, wall = set(range(40)), set(range(30, 2000))  # a few splats at the ball's edge are the wall's
    assert judged([ball], [ball, wall], [ball, wall]) == [False] * 5


def test_seen_once():
    assert judged([STOOL, RUG]) == [False, False]
