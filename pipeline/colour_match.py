"""Undo a lighting change between two scans of the same room.

A rescan has its own exposure, white balance and contrast, so "same colour" checks fail even
where nothing changed. We model the change per colour channel as a camera curve

    a = gain * b ** gamma        (exposure + white balance -> gain, contrast -> gamma)

which is a straight line in log space: log a = log gain + gamma * log b. Two fits:

1. Before alignment (no point pairs yet): fit on matching percentiles of the two scans' colour
   spreads (5th..95th). Most of the room is the same, so the spreads should match.
2. After alignment: the same fit, but only where both scans cover the room, so areas only
   one scan saw don't skew the spreads.

Full histogram matching was tried first and was worse: two scans of the same room have
slightly different colour *proportions* (different splats), and a free-form curve copies that
noise. Two numbers per channel can't overfit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

EPS = 0.02  # ignore near-black / near-white values: clipped, so they say nothing about the curve


@dataclass
class ColourMap:
    """Per-channel a = gain * b ** gamma."""
    gain: np.ndarray = field(default_factory=lambda: np.ones(3))
    gamma: np.ndarray = field(default_factory=lambda: np.ones(3))

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        return np.clip(self.gain * np.clip(rgb, 1e-6, 1) ** self.gamma, 0, 1)

    def then(self, other: "ColourMap") -> "ColourMap":
        """Apply self, then other (still one gain/gamma per channel)."""
        return ColourMap(other.gain * self.gain ** other.gamma, self.gamma * other.gamma)

    def brightness_ratio(self) -> float:
        """How much brighter the map makes a mid-grey: > 1 means B was darker than A."""
        return float(np.mean(self(np.full((1, 3), 0.5))) / 0.5)

    def residual(self, rgb: np.ndarray) -> float:
        """Mean |change| this map makes: ~0 when the lighting already matched."""
        return float(np.abs(self(rgb) - np.clip(rgb, 0, 1)).mean())

    def to_json(self) -> dict:
        return {"gain": np.round(self.gain, 4).tolist(), "gamma": np.round(self.gamma, 4).tolist()}

    @classmethod
    def from_json(cls, d: dict | None) -> "ColourMap":
        return cls(np.array(d["gain"]), np.array(d["gamma"])) if d else cls()


def _fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    m = (x > EPS) & (y > EPS) & (x < 1 - EPS) & (y < 1 - EPS)
    if m.sum() < 3:
        return 1.0, 1.0
    gamma, log_gain = np.polyfit(np.log(x[m]), np.log(y[m]), 1)
    return float(np.exp(log_gain)), float(np.clip(gamma, 0.5, 2.0))


def spread_map(b_rgb: np.ndarray, a_rgb: np.ndarray) -> ColourMap:
    """No pairs yet: fit the curve that maps B's 5th..95th percentiles onto A's."""
    q = np.linspace(0.05, 0.95, 37)
    fits = [_fit(np.quantile(b_rgb[:, c], q), np.quantile(a_rgb[:, c], q)) for c in range(3)]
    return ColourMap(np.array([f[0] for f in fits]), np.array([f[1] for f in fits]))


def overlap_map(a_xyz: np.ndarray, a_rgb: np.ndarray, b_xyz: np.ndarray, b_rgb: np.ndarray,
                radius: float) -> ColourMap:
    """Aligned clouds: the same percentile fit, but only where both scans cover the room
    (A points with a B point within `radius`, and B points with an A point within `radius`).
    Both clouds must be sampled alike (same voxel size), or their colour proportions differ.

    Not a regression of A colour on B colour: noisy nearest-neighbour pairs (tile edges, the
    odd wrong neighbour) flatten a regression's slope ("regression dilution"); that version
    fitted gamma = 0.5 where 1.0 was right. Percentiles don't care who is paired with whom."""
    dB, _ = cKDTree(a_xyz).query(b_xyz, distance_upper_bound=radius)
    dA, _ = cKDTree(b_xyz).query(a_xyz, distance_upper_bound=radius)
    okB, okA = np.isfinite(dB), np.isfinite(dA)
    if okA.sum() < 100 or okB.sum() < 100:
        return ColourMap()
    return spread_map(b_rgb[okB], a_rgb[okA])
