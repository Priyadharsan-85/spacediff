"""Which cut-outs of the photos to trust when they are joined into 3D objects."""

from __future__ import annotations

import numpy as np


def covers_two(inter: np.ndarray, size: np.ndarray, frame: np.ndarray, enough: int = 30) -> np.ndarray:
    """Cut-outs that hold two things, going by the other photos.

    SAM sometimes cuts out a stool and the rug under it in one piece. Such a piece overlaps the
    stool's cut-outs and the rug's, so it would join the two into one object. Every other photo that
    shows the same splats has a say: does it have them in one cut-out, or in two or more?

      inter  splats that two cut-outs share (M x M)     size   splats in each
      frame  the photo each one is from                 enough smaller cut-outs are not judged"""
    split = np.zeros(len(size), int)
    whole = np.zeros(len(size), int)
    for f in np.unique(frame):
        here = np.flatnonzero(frame == f)
        shared = inter[:, here]
        seen = shared.sum(axis=1)
        asked = (frame != f) & (size >= enough) & (seen >= 0.5 * size)
        whole += asked & (shared.max(axis=1) >= 0.8 * seen)
        if len(here) > 1:
            # parts: mostly inside the cut-out, so the wall behind an object is none
            parts = np.where(shared >= 0.6 * size[here], shared, 0)
            second = np.sort(parts, axis=1)[:, -2]
            split += asked & (second >= 0.2 * seen)
    return split > whole
