"""Similarity transforms ("Sim(3)"): x' = s * R @ x + t.

Two scans of one room differ by exactly this: COLMAP picks its own origin (t),
orientation (R) and size (s) every run. Everything here is plain numpy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Sim3:
    s: float = 1.0
    R: np.ndarray = None  # (3, 3)
    t: np.ndarray = None  # (3,)

    def __post_init__(self):
        self.R = np.eye(3) if self.R is None else np.asarray(self.R, dtype=np.float64)
        self.t = np.zeros(3) if self.t is None else np.asarray(self.t, dtype=np.float64)

    def apply(self, X: np.ndarray) -> np.ndarray:
        return self.s * np.asarray(X) @ self.R.T + self.t

    def inverse(self) -> "Sim3":
        return Sim3(1.0 / self.s, self.R.T, -(self.R.T @ self.t) / self.s)

    def compose(self, other: "Sim3") -> "Sim3":
        """(self ∘ other)(x) = self(other(x))."""
        return Sim3(self.s * other.s, self.R @ other.R, self.s * self.R @ other.t + self.t)

    def matrix(self) -> np.ndarray:
        """4x4 matrix (row-major), e.g. for three.js Matrix4.set()."""
        M = np.eye(4)
        M[:3, :3] = self.s * self.R
        M[:3, 3] = self.t
        return M

    def to_json(self) -> dict:
        return {"scale": float(self.s), "R": self.R.round(10).tolist(), "t": self.t.round(10).tolist(),
                "matrix": self.matrix().round(10).tolist()}

    @classmethod
    def from_json(cls, d: dict) -> "Sim3":
        return cls(d["scale"], np.array(d["R"]), np.array(d["t"]))


def umeyama(src: np.ndarray, dst: np.ndarray) -> Sim3:
    """Least-squares Sim3 with dst ≈ s R src + t for corresponding rows (Umeyama, 1991)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1  # no reflections
    R = U @ S @ Vt
    s = (D * np.diag(S)).sum() / ((xs ** 2).sum() / len(src))
    return Sim3(s, R, mu_d - s * R @ mu_s)


def rotation_error_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def axis_angle(axis: str, deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of (w, x, y, z) quaternions, row-wise for arrays (N, 4)."""
    aw, ax, ay, az = np.moveaxis(np.asarray(a), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b), -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def box_corners(lo, hi) -> np.ndarray:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]]
                     for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def transform_box(T: Sim3, lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned box after a transform: transform all 8 corners, take min/max."""
    c = T.apply(box_corners(lo, hi))
    return c.min(0), c.max(0)
