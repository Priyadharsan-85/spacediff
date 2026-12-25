"""Which cut-outs of the photos to trust when they are joined into 3D objects."""

from __future__ import annotations

import numpy as np


def reach(xyz: np.ndarray) -> float:
    """How big a thing is, whichever way it is turned: three quarters of its splats are this close
    to its middle. A box along the scan's axes is no measure: it is up to 1.8 times as big when the
    same thing is turned, and a stray splat stretches it."""
    if len(xyz) == 0:
        return 1e-9
    return max(float(np.percentile(np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1), 75)), 1e-9)


def core(xyz: np.ndarray) -> np.ndarray:
    """Which of these points belong to the thing in the middle: its edge in a photo also catches a
    few points of the wall behind it."""
    far = np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1)
    return far <= 2.5 * np.median(far)


def same_specks(centers: np.ndarray, reaches: np.ndarray, embeddings: np.ndarray, min_cos: float) -> list[list[int]]:
    """Small cut-outs of the same thing in several photos: at the same place, and alike."""
    groups: list[list[int]] = []
    for i in range(len(centers)):
        for g in groups:
            if any(np.linalg.norm(centers[i] - centers[j]) <= reaches[i] + reaches[j]
                   and embeddings[i] @ embeddings[j] >= min_cos for j in g):
                g.append(i)
                break
        else:
            groups.append([i])
    return groups


def join(link: np.ndarray, strength: np.ndarray, frame: np.ndarray, apart: int = 3, share: float = 1 / 3) -> np.ndarray:
    """Which cut-outs are of one thing: a group number for each.

    Those that are linked belong together, directly or through others, and the strongest links go
    first. But two groups that photo after photo shows side by side are two things: one doubtful link
    among 33 photos made a stool part of the rug it stands on. They stay apart if at least `apart`
    photos, and more than `share` of those that show the rarer one, have a cut-out of each."""
    n = len(frame)
    group = np.arange(n)
    photos = [{int(f)} for f in frame]
    a, b = np.nonzero(np.triu(link, 1))
    for k in np.argsort(-strength[a, b], kind="stable"):
        g, h = group[a[k]], group[b[k]]
        if g == h:
            continue
        both = len(photos[g] & photos[h])
        if both >= apart and both > share * min(len(photos[g]), len(photos[h])):
            continue
        group[group == h] = g
        photos[g] |= photos[h]
    return np.unique(group, return_inverse=True)[1]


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
