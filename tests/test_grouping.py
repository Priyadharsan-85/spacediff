"""grouping.py: cut-outs that hold two things must not join them."""
import numpy as np

from grouping import core, covers_two, same_specks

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


def test_a_things_middle_without_the_wall_behind_it():
    rng = np.random.default_rng(0)
    mug, wall = rng.normal(0, 0.05, (40, 3)), rng.normal(0, 0.05, (6, 3)) + [0, 0, 1.5]
    keep = core(np.vstack([mug, wall]))
    assert keep[:40].mean() > 0.9 and not keep[40:].any()


def test_small_cut_outs_of_one_thing_come_together():
    mug, pen = np.eye(4)[:2]
    centers = np.array([[0, 0, 0], [0.05, 0, 0], [0.05, 0, 0], [3, 0, 0]])
    reaches = np.full(4, 0.04)
    #        the mug, the mug again, a pen in it, a second mug across the room
    assert same_specks(centers, reaches, np.array([mug, mug, pen, mug]), 0.7) == [[0, 1], [2], [3]]
    assert same_specks(np.zeros((0, 3)), np.zeros(0), np.zeros((0, 4)), 0.7) == []
