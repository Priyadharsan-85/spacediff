"""The scan health check tells clean splats from ones full of floaters."""

import numpy as np

from check_scan import floater_share, grade


def room(n=30000, seed=0):
    """A floor and two boxes: dense surfaces, like a trained splat."""
    rng = np.random.default_rng(seed)
    floor = np.c_[rng.uniform(-1, 1, n), np.zeros(n), rng.uniform(-1, 1, n)]
    box = rng.uniform(-0.5, 0.5, (n // 3, 3))
    box[np.arange(len(box)), rng.integers(0, 3, len(box))] = 0.5 * np.sign(box[np.arange(len(box)), 0] + 1e-9)
    return np.vstack([floor, box * 0.4 + [0.3, 0.2, 0.0]])


def test_floaters_are_counted():
    clean = room()
    rng = np.random.default_rng(1)
    junk = rng.uniform(clean.min(0), clean.max(0), (len(clean) // 10, 3))
    assert floater_share(clean) < 0.01
    assert floater_share(np.vstack([clean, junk])) > 0.04


def test_grade():
    assert grade(0.95, 0.9, 0.6) == "ok" and grade(0.7, 0.9, 0.6) == "warn" and grade(0.5, 0.9, 0.6) == "bad"
    assert grade(3, 5, 15, higher_is_better=False) == "ok" and grade(20, 5, 15, higher_is_better=False) == "bad"
