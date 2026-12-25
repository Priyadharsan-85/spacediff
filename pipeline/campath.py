"""Could a person have walked this camera path? COLMAP's most dangerous mistake is a path that is
complete but wrong: where a pattern repeats (floor tiles, equal chairs), it can fold one half of the
room onto the other. It places more cameras than a careful solution does, so counting them picks the
wrong one. But the folded path has a leap in it, and somebody filming does not leap.
"""

from __future__ import annotations

import re

import numpy as np

LEAP = 0.5       # no step is longer than this share of the path's own radius...
TURN = 100.0     # ...or turns by more degrees than this (somebody filming a small room did 89 in half a
                 # second, and three independent solutions agreed on it)...
FASTER = 2.0     # ...except after a gap: as far as walking twice as fast as usual would get you...
HURRY = 1.5      # ...or next to a step that is nearly as long: somebody hurries for a second, and a
                 # wrong path jumps out of nowhere. (A right path of 69 cameras had a step of 0.55 after
                 # one of 0.42, and lost to one of 40: a bed and all that changed on it were not seen.)


def angle(a, b) -> float:
    """Degrees between the directions of two cameras (roll included)."""
    return float(np.degrees(np.arccos(np.clip((np.trace(a.R @ b.R.T) - 1) / 2, -1, 1))))


def split(images) -> list[list]:
    """The cameras in filming order, split into stretches without a leap, longest first. A camera
    placed wrongly on its own ends up in a stretch of one, and the path goes on after it."""
    cams = sorted(images, key=lambda i: i.name)
    if len(cams) < 3:
        return [cams] if cams else []
    centers = np.array([c.center for c in cams])
    # (the outer cameras, not the median one: somebody may stand still most of the time)
    radius = float(np.percentile(np.linalg.norm(centers - np.median(centers, axis=0), axis=1), 90))
    number = [int((re.findall(r"\d+", c.name) or [k])[-1]) for k, c in enumerate(cams)]
    gaps = np.maximum(np.diff(number), 1)
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1) / gaps
    pace = float(np.median(steps))
    # the longest step next to each one, unless that is a leap itself (there and back again)
    calm = np.pad(np.where(steps <= LEAP * radius, steps, 0), 1)
    beside = np.maximum(calm[:-2], calm[2:])
    spin = float(np.median([angle(a, b) for a, b in zip(cams, cams[1:])] / gaps))

    stretches: list[list[int]] = []
    for k, cam in enumerate(cams):
        # continue the latest stretch it fits: after a long gap nearly everything is within reach
        for s in sorted(stretches, key=lambda s: -s[-1]):
            last = s[-1]
            gap = number[k] - number[last]  # more than usual where COLMAP left frames out
            hurry = HURRY * beside[last] if last == k - 1 else 0
            if np.linalg.norm(centers[k] - centers[last]) <= max(LEAP * radius, FASTER * pace * gap, hurry) \
                    and angle(cam, cams[last]) <= max(TURN, FASTER * spin * gap):
                s.append(k)
                break
        else:
            stretches.append([k])
    return [[cams[k] for k in s] for s in sorted(stretches, key=len, reverse=True)]


def believable(images) -> int:
    """How good a solution is: cameras on its longest stretch, minus those that do not fit it."""
    stretches = split(images)
    return 2 * len(stretches[0]) - sum(map(len, stretches)) if stretches else 0
