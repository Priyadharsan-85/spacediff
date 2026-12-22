"""Do two scans' photos show the same place? SIFT points matched between their keyframes.

The number that counts is the best pair of photos: how many points match and also agree on one
camera motion (RANSAC on the fundamental matrix). Furniture that moved does not matter, as long as
some of the room (floor, walls, whatever stayed) is seen from a similar side in both scans.

Needs OpenCV (installed with the pipeline's dependencies). Without it, or without the photos,
matching_points() returns None and the caller has to decide some other way.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align as al  # noqa: E402

PHOTOS = 10      # per scan, spread evenly along the path
WIDTH = 640      # pixels
FEATURES = 700   # strongest SIFT points per photo


def spread(files: list[Path], n: int = PHOTOS) -> list[Path]:
    """n files spread evenly over the list (all of them if there are fewer)."""
    if len(files) <= n:
        return list(files)
    return [files[i] for i in np.linspace(0, len(files) - 1, n).round().astype(int)]


@lru_cache(maxsize=64)
def features(name: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """(points, descriptors) for each sampled photo of the scan."""
    import cv2

    folder = al.SCANS_DIR / name / "colmap" / "images"
    files = sorted(p for p in folder.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    sift, out = cv2.SIFT_create(FEATURES), []
    for f in spread(files):
        # imdecode, not imread: imread can't open paths with non-English letters on Windows
        img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (WIDTH, max(1, round(WIDTH * img.shape[0] / img.shape[1]))))
        points, desc = sift.detectAndCompute(img, None)
        if desc is not None and len(points) >= 8:
            desc = desc / np.linalg.norm(desc, axis=1, keepdims=True).clip(1e-6)
            out.append((np.float32([p.pt for p in points]), desc.astype(np.float32)))
    return out


def ratio_matches(cos: np.ndarray, ratio: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    """Lowe's ratio test on cosine similarities: keep a point only if its best match is clearly
    closer than its second best (a point on a repeated pattern matches many places equally), and
    only if the match is mutual. Without that, many points can all match one point, and RANSAC
    takes them for agreement: a different room scored over 50 that way (25 at most with it)."""
    if cos.shape[1] < 2:
        return np.empty(0, int), np.empty(0, int)
    j = cos.argmax(axis=1)
    rows = np.arange(len(cos))
    first = cos[rows, j]
    rest = cos.copy()
    rest[rows, j] = -1.0
    dist = lambda c: np.sqrt(np.clip(2 - 2 * c, 0, None))  # noqa: E731  (unit vectors)
    keep = (dist(first) < ratio * dist(rest.max(axis=1))) & (cos.argmax(axis=0)[j] == rows)
    return rows[keep], j[keep]


def matching_points(a: str, b: str) -> int | None:
    """Points that match between the best pair of photos of scans a and b (None: can't tell)."""
    try:
        import cv2
    except ImportError:
        return None
    fa, fb = features(a), features(b)
    if not fa or not fb:
        return None
    best = 0
    all_b = np.vstack([d for _, d in fb]).T
    starts = np.cumsum([0] + [len(p) for p, _ in fb])
    for pa, da in fa:
        cos = da @ all_b  # one multiplication for all of b's photos: far faster than photo by photo
        for k, (pb, _) in enumerate(fb):
            ia, ib = ratio_matches(cos[:, starts[k]:starts[k + 1]])
            if len(ia) <= max(best, 8):
                continue  # can't beat the best pair so far
            cv2.setRNGSeed(0)  # the same answer every time
            _, mask = cv2.findFundamentalMat(pa[ia], pb[ib], cv2.FM_RANSAC, 2.0)
            if mask is not None:
                best = max(best, int(mask.sum()))
    return best
