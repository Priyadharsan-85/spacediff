"""Align snapshot B onto snapshot A: find s, R, t so that x_A = s R x_B + t.

  coarse   hundreds of starting rotations: the 24 ways to line up the two clouds' principal
           axes, each swept in 15 deg steps around every axis, plus FPFH feature matching +
           RANSAC. Each is scored by how many B points land near an A point of the SAME colour
           (geometry alone can't tell a square floor's 4 sides apart).
  verify   the best dozen get a short colour-aware ICP and are scored again
  fine     trimmed ICP with scale, coarse-to-fine; the worst 30 % of pairs are ignored every
           round, which is mostly the stuff that changed between the scans

ICP pairs points by position AND colour (a 6-D nearest neighbour). On a flat floor plain ICP
can't feel an in-plane rotation at all; with colour, the floor pattern and the furniture pull it
into place from up to ~20 deg away (measured on the synthetic room), hence the 15 deg sweep.

Works in a normalised space first (both clouds centred and divided by their size) because
FPFH features are not scale-invariant and COLMAP's scale is arbitrary.

PARTIAL scans (one corner filmed again, or the first scan missed half the room) break "same
size after normalising". There the cameras give two physical priors: gravity (phones are held
upright, so up and the floor are known: only the turn about the vertical is left) and the
phone's height above the floor (about the same for every scan, so it gives the scale and tells
which scan is the smaller part). The smaller scan is then tried at every spot and heading on
the bigger one's floor.

  uv run pipeline/align.py --before test_before --after test_after_scrambled --debug
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim3 import Sim3, umeyama  # noqa: E402
from colmap_io import read_model  # noqa: E402
from colour_match import ColourMap, overlap_map, spread_map  # noqa: E402
from splat_io import read_ply_vertices, splat_colors  # noqa: E402

SCANS_DIR = Path(os.environ.get("SPACEDIFF_DATA", Path(__file__).resolve().parent.parent / "data")) / "scans"


@dataclass
class Cloud:
    xyz: np.ndarray  # (N, 3)
    rgb: np.ndarray  # (N, 3) in 0..1

    @classmethod
    def from_scan(cls, name: str, min_opacity: float = 0.2) -> "Cloud":
        v = read_ply_vertices(SCANS_DIR / name / "scene.ply")
        keep = 1 / (1 + np.exp(-v["opacity"].astype(np.float64))) >= min_opacity
        xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)[keep]
        return cls(xyz, splat_colors(v)[keep])

    def voxel(self, size: float) -> "Cloud":
        """One point per occupied voxel (the first one found), colours kept."""
        keys = np.floor(self.xyz / size).astype(np.int64)
        _, idx = np.unique(keys, axis=0, return_index=True)
        return Cloud(self.xyz[idx], self.rgb[idx])

    def normaliser(self) -> Sim3:
        """Maps the cloud to centre ~0 and size ~1 (robust to stray splats)."""
        lo, hi = np.percentile(self.xyz, [2, 98], axis=0)
        size = float(np.linalg.norm(hi - lo))
        centre = np.median(self.xyz, axis=0)
        return Sim3(1.0 / size, np.eye(3), -centre / size)

    def subset(self, keep: np.ndarray) -> "Cloud":
        return Cloud(self.xyz[keep], self.rgb[keep])

    def transformed(self, T: Sim3) -> "Cloud":
        return Cloud(T.apply(self.xyz), self.rgb)


@dataclass
class Gravity:
    """Which way is up, the floor's height along it, and how high the phone was held (scan units)."""
    up: np.ndarray
    floor: float
    camera_height: float

    @classmethod
    def from_scan(cls, name: str, cloud: Cloud) -> "Gravity | None":
        model = SCANS_DIR / name / "colmap" / "sparse" / "0"
        if not (model / "images.bin").exists():
            return None
        _, images = read_model(model)
        up = up_from_cameras(list(images.values()))
        centres = np.array([-img.R.T @ img.tvec for img in images.values()])
        return cls.estimate(up, cloud, centres)

    @classmethod
    def estimate(cls, up: np.ndarray, cloud: Cloud, camera_centres: np.ndarray) -> "Gravity | None":
        """Floor = the most crowded height in the lower half of the splats."""
        h = cloud.xyz @ up
        lo, mid = np.percentile(h, [1, 50])
        counts, edges = np.histogram(h[(h >= lo) & (h <= mid)], bins=60)
        k = int(counts.argmax())
        floor = float((edges[k] + edges[k + 1]) / 2)
        height = float(np.median(camera_centres @ up - floor))
        return cls(up, floor, height) if height > 0 else None

    def transformed(self, T: Sim3) -> "Gravity":
        up = T.R @ self.up
        on_floor = T.apply((self.floor * self.up)[None])[0]
        return Gravity(up, float(on_floor @ up), self.camera_height * T.s)


def up_from_cameras(images) -> np.ndarray:
    """A phone held upright keeps its picture's x axis level, whatever it points at: up is the
    direction most perpendicular to every camera's right vector. (Averaging the cameras' 'down'
    axes only works for a full circle: on one side of a room their downward tilt doesn't cancel.)"""
    right = np.array([img.R[0] for img in images])  # camera x axis in world coordinates
    down = np.array([img.R[1] for img in images])
    up = np.linalg.eigh(right.T @ right)[1][:, 0]
    return up if up @ down.mean(0) < 0 else -up


def lone(c: Cloud, k: int = 8, factor: float = 2.5) -> np.ndarray:
    """Splats far from their neighbours (the k-th is > factor x the typical distance away):
    floaters in mid-air rather than surfaces."""
    d, _ = cKDTree(c.xyz).query(c.xyz, k=k + 1, workers=-1)
    return d[:, -1] > factor * np.median(d[:, -1])


def spread(c: Cloud) -> float:
    """Rotation-invariant size: 90th percentile distance from the middle."""
    return float(np.percentile(np.linalg.norm(c.xyz - np.median(c.xyz, axis=0), axis=1), 90))


def rotation_angle(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector a to unit vector b."""
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        axis = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        return rotation_about(axis, 180)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


# ---------------------------------------------------------------- scoring

def agreement(A: Cloud, treeA: cKDTree, B: Cloud, T: Sim3, radius: float, max_rgb: float = 0.2) -> float:
    """Share of B points that, after T, have an A point within `radius` with a similar colour."""
    d, idx = treeA.query(T.apply(B.xyz), distance_upper_bound=radius)
    ok = np.isfinite(d)
    same = np.zeros(len(B.xyz), bool)
    same[ok] = np.abs(A.rgb[idx[ok]] - B.rgb[ok]).max(axis=1) <= max_rgb
    return float(same.mean())


# ---------------------------------------------------------------- fine: trimmed ICP with scale

def trimmed_icp(A: Cloud, B: Cloud, T: Sim3, keep: float = 0.7, iters: int = 300,
                colour_weight: float = 0.0, tol: float = 1e-6) -> tuple[Sim3, int]:
    """Each round: pair every B point with its nearest A point (in xyz + colour_weight * rgb),
    drop the worst (1-keep), solve Umeyama on the rest (xyz only), apply.
    Returns the refined transform and rounds used."""
    w = colour_weight
    tree = cKDTree(np.hstack([A.xyz, w * A.rgb]) if w else A.xyz)
    for i in range(iters):
        Bt = T.apply(B.xyz)
        dist, idx = tree.query(np.hstack([Bt, w * B.rgb]) if w else Bt)
        sel = dist <= np.quantile(dist, keep)
        dT = umeyama(Bt[sel], A.xyz[idx[sel]])
        T = dT.compose(T)
        if abs(dT.s - 1) < tol and np.abs(dT.R - np.eye(3)).max() < tol and np.abs(dT.t).max() < tol:
            return T, i + 1
    return T, iters


# ---------------------------------------------------------------- coarse guesses

def principal_axes(c: Cloud) -> np.ndarray:
    x = c.xyz - c.xyz.mean(0)
    _, vecs = np.linalg.eigh(x.T @ x)
    return vecs  # columns = axes, smallest spread first


def rotation_about(axis: np.ndarray, deg: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = np.radians(deg)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def sweep_guesses(A: Cloud, B: Cloud, step: float = 15.0) -> list[Sim3]:
    """The 24 proper rotations that map B's principal axes onto A's, each swept around
    every A axis in `step` degree increments; centroids matched; near-duplicates removed."""
    VA, VB = principal_axes(A), principal_axes(B)
    bases = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for i, (j, sg) in enumerate(zip(perm, signs)):
                M[j, i] = sg
            R = VA @ M @ VB.T
            if np.linalg.det(R) > 0:
                bases.append(R)
    rots: list[np.ndarray] = []
    for R0 in bases:
        for k in range(3):
            for deg in np.arange(0, 360, step):
                R = rotation_about(VA[:, k], deg) @ R0
                # keep if not within ~step/3 of one we already have
                if all(np.trace(R.T @ Q) < 1 + 2 * np.cos(np.radians(step / 3)) for Q in rots[-200:]):
                    rots.append(R)
    cA, cB = A.xyz.mean(0), B.xyz.mean(0)
    return [Sim3(1.0, R, cA - R @ cB) for R in rots]


def fpfh_guesses(A: Cloud, B: Cloud, voxel: float, seeds: int) -> list[Sim3]:
    if seeds <= 0:
        return []  # sweep only (and no Open3D needed)
    import open3d as o3d

    reg = o3d.pipelines.registration

    def prep(c: Cloud):
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(c.xyz))
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 2.5, max_nn=30))
        f = reg.compute_fpfh_feature(pc, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 5, max_nn=100))
        return pc, f

    pa, fa = prep(A)
    pb, fb = prep(B)
    out = []
    for seed in range(seeds):
        o3d.utility.random.seed(seed)
        res = reg.registration_ransac_based_on_feature_matching(
            pb, pa, fb, fa, True, voxel * 1.5,
            reg.TransformationEstimationPointToPoint(False), 3,
            [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9),
             reg.CorrespondenceCheckerBasedOnDistance(voxel * 1.5)],
            reg.RANSACConvergenceCriteria(100000, 0.999))
        M = np.asarray(res.transformation)
        out.append(Sim3(1.0, M[:3, :3], M[:3, 3]))
    return out


def partial_coarse(A: Cloud, B: Cloud, gA: Gravity, gB: Gravity, s0: float, log=print,
                   cell: float = 0.05, yaw_step: float = 10.0) -> list[tuple[float, Sim3]]:
    """B is a part of A (normalised clouds, s0 = expected scale). Up and floor are lined up from
    gravity; every heading x every spot on A's floor x 3 scales is scored, the best dozen get a
    short ICP. Returns every surviving (score, T), best first."""
    up = gA.up
    e1 = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    A0, A1 = A.voxel(0.04), A.voxel(0.02)
    tree0, tree1 = cKDTree(A0.xyz), cKDTree(A1.xyz)
    B0, B1 = B.voxel(0.04 / s0), B.voxel(0.02 / s0)
    # where B's middle may land: every occupied 5 % cell of A, seen from above
    uv = np.stack([A0.xyz @ e1, A0.xyz @ e2], 1)
    spots = np.unique(np.floor(uv / cell), axis=0) * cell + cell / 2
    spots = spots[:, :1] * e1 + spots[:, 1:] * e2  # (S, 3) in the floor plane
    R_up = rotation_between(gB.up, gA.up)
    cB = B0.xyz.mean(0)
    cands = []
    for yaw in np.arange(0, 360, yaw_step):
        R = rotation_about(up, yaw) @ R_up
        for s in s0 * np.array([0.85, 1.0, 1.18]):
            q = s * (B0.xyz - cB) @ R.T  # B around its middle, turned and scaled
            m = s * R @ cB
            # x -> s R x + t, with B's middle over each spot and B's floor on A's floor
            t = spots - (m - (m @ up) * up) + (gA.floor - s * gB.floor) * up  # (S, 3)
            pts = q[None, :, :] + (m + t)[:, None, :]
            d, idx = tree0.query(pts.reshape(-1, 3), distance_upper_bound=0.06, workers=-1)
            ok = np.isfinite(d)
            same = np.zeros(len(d), bool)
            rgb = np.tile(B0.rgb, (len(t), 1))
            same[ok] = np.abs(A0.rgb[idx[ok]] - rgb[ok]).max(axis=1) <= 0.2
            score = same.reshape(len(t), -1).mean(1)
            for k in np.argsort(-score)[:4]:
                cands.append((float(score[k]), Sim3(float(s), R, t[k])))
    cands.sort(key=lambda c: -c[0])
    scored = []
    for _, g in cands[:12]:
        T, _ = trimmed_icp(A1, B1, g, iters=80, colour_weight=0.15, tol=1e-5)
        if 0.6 * s0 < T.s < 1.6 * s0:
            scored.append((agreement(A1, tree1, B1, T, 0.03), T))
    if not scored:
        raise RuntimeError("partial alignment found no consistent placement")
    scored.sort(key=lambda x: -x[0])
    log(f"[align] partial: {len(spots)} spots x {int(360 / yaw_step)} headings x 3 scales; "
        f"best agreement {scored[0][0]:.3f} (runner-up {scored[1][0] if len(scored) > 1 else 0:.3f})")
    return scored


# ---------------------------------------------------------------- main entry

def align(A_full: Cloud, B_full: Cloud, seeds: int = 4, log=print,
          gravity: tuple["Gravity | None", "Gravity | None"] | None = None) -> tuple[Sim3, dict]:
    t0 = time.time()
    # Floaters first: voxel thinning keeps one point per voxel, which collapses dense surfaces
    # but keeps every lone floater, so 10 % floaters would become a third of the thinned cloud.
    na, nb = len(A_full.xyz), len(B_full.xyz)
    A_full, B_full = A_full.subset(~lone(A_full)), B_full.subset(~lone(B_full))
    floaters = (na - len(A_full.xyz), nb - len(B_full.xyz))
    NA, NB = A_full.normaliser(), B_full.normaliser()

    # Same area, or is one scan a part of the other? Phone height says how big each scan is.
    overlap, s0 = "same area", None
    gA = gB = None
    if gravity and gravity[0] and gravity[1]:
        gA, gB = gravity[0].transformed(NA), gravity[1].transformed(NB)
        s0 = gA.camera_height / gB.camera_height  # expected scale between the NORMALISED clouds
        # how much of A's room B covers, in real units (phone height = same scale in both)
        cover = (gravity[0].camera_height / gravity[1].camera_height) * spread(B_full) / spread(A_full)
        if cover < 0.85:
            overlap = "after is part of before"
        elif cover > 1 / 0.85:
            overlap = "before is part of after"
    partial = overlap != "same area"
    if partial:
        log(f"[align] {overlap} (size ratio {min(cover, 1 / cover):.2f}, from the phone's height)")

    # 0) a rescan has its own exposure / white balance: match B's colour spread to A's first,
    #    or every "same colour" test below fails even where nothing changed. Whole-scan spreads
    #    only compare when both scans show the same things; a part gets the overlap fit below.
    hist = ColourMap.from_json(None) if partial else spread_map(B_full.rgb, A_full.rgb)
    colour_shift = hist.residual(B_full.rgb)
    B_full = Cloud(B_full.xyz, hist(B_full.rgb))
    A, B = A_full.transformed(NA), B_full.transformed(NB)  # both ~unit size now

    A1, B1 = A.voxel(0.02), B.voxel(0.02 / s0 if s0 else 0.02)
    tree_a1, tree_b1 = cKDTree(A1.xyz), cKDTree(B1.xyz)
    b_is_smaller = s0 is None or cover <= 1
    move_a = s0 is not None and cover > 1.05  # ICP moves the clearly smaller scan onto the bigger

    def fit(T: Sim3) -> float:
        """Share of the SMALLER scan landing on same-coloured points of the bigger one."""
        if b_is_smaller:
            return agreement(A1, tree_a1, B1, T, 0.03)
        return agreement(B1, tree_b1, A1, T.inverse(), 0.03)

    def fit_objects(T: Sim3) -> float:
        """Like fit(), but only points clearly above the floor: furniture, not floor pattern."""
        if gA is None:
            return float("nan")
        if b_is_smaller:
            keep = (T.apply(B1.xyz) @ gA.up) > gA.floor + 0.03
            return agreement(A1, tree_a1, Cloud(B1.xyz[keep], B1.rgb[keep]), T, 0.03) if keep.any() else 0.0
        keep = A1.xyz @ gA.up > gA.floor + 0.03
        return agreement(B1, tree_b1, Cloud(A1.xyz[keep], A1.rgb[keep]), T.inverse(), 0.03) if keep.any() else 0.0

    candidates = []  # (kind, T) in the normalised frames
    if gA is not None:
        # gravity: every heading x every spot of the smaller scan on the bigger one's floor
        if b_is_smaller:
            candidates += [("gravity", T) for _, T in partial_coarse(A, B, gA, gB, s0, log)]
        else:
            candidates += [("gravity", T.inverse()) for _, T in partial_coarse(B, A, gB, gA, 1 / s0, log)]
    if not partial:
        # 1) many cheap guesses, scored without any ICP on a very sparse cloud
        A0, B0 = A.voxel(0.04), B.voxel(0.04)
        tree0 = cKDTree(A0.xyz)
        guesses = [("sweep", g) for g in sweep_guesses(A0, B0)]
        guesses += [("fpfh", g) for g in fpfh_guesses(A1, B.voxel(0.02), 0.02, seeds)]
        quick = sorted(((agreement(A0, tree0, B0, g, 0.06), kind, g) for kind, g in guesses),
                       key=lambda x: -x[0])
        # 2) the best dozen get a short colour-aware ICP
        for _, kind, g in quick[:12]:
            T, _ = trimmed_icp(A1, B.voxel(0.02), g, iters=80, colour_weight=0.15, tol=1e-5)
            if 0.8 < T.s < 1.25:  # both clouds are normalised: a big scale change is a collapse
                candidates.append((kind, T))
        log(f"[align] {len(guesses)} guesses from the clouds' shapes and FPFH features")
    if not candidates:
        raise RuntimeError("alignment failed: every guess collapsed. If one scan covers much less "
                           "of the room, make sure both have camera poses (colmap/sparse/0).")
    scored = sorted(((fit(T), kind, T) for kind, T in candidates), key=lambda x: -x[0])
    best_score, best_kind, T = scored[0]
    if os.environ.get("SPACEDIFF_ALIGN_DEBUG"):
        for sc, kind, Tr in scored[:8]:
            log(f"   cand {kind:7} {sc:.3f}  objects {fit_objects(Tr):.3f}  drot {rotation_angle(Tr.R @ T.R.T):6.1f}  dt {np.linalg.norm(Tr.t - T.t):.3f}  ds {Tr.s / T.s:.3f}")
    runner_up = next((sc for sc, _, Tr in scored[1:]  # best pose that is really somewhere else
                      if rotation_angle(Tr.R @ T.R.T) > 15 or np.linalg.norm(Tr.t - T.t) > 0.05
                      or abs(Tr.s / T.s - 1) > 0.1), 0.0)
    log(f"[align] best: {best_kind}, agreement {best_score:.3f} (best different pose {runner_up:.3f})")
    # A periodic floor or a symmetric corner can fit two ways equally well. Furniture breaks the
    # tie, unless the furniture in the shared part is exactly what changed: then say so rather
    # than report confident changes from a coin flip.
    objects_fit = fit_objects(T)
    if gA is None:
        ambiguous = runner_up >= 0.97 * best_score
    else:
        ambiguous = runner_up >= 0.95 * best_score and objects_fit < 0.5
    if ambiguous:
        log(f"[align] WARNING: another pose fits almost as well ({runner_up:.3f} vs {best_score:.3f}) and only "
            f"{objects_fit:.0%} of the furniture lines up: the scans share too little that did not change. "
            "Rescan more of the room.")

    # 3) now that points line up, a paired colour fit (ignores what changed), then fine ICP
    Ap, Bp = A.voxel(0.01), B.voxel(0.01 / T.s)
    cmap = overlap_map(Ap.xyz, Ap.rgb, T.apply(Bp.xyz), Bp.rgb, radius=0.01)
    B = Cloud(B.xyz, cmap(B.rgb))
    B_full = Cloud(B_full.xyz, cmap(B_full.rgb))

    # 4) fine: trimmed ICP with scale, coarse to fine; always the smaller scan onto the bigger
    #    one, since trimming assumes most of the moving cloud has a partner
    rounds = []
    for voxel, w in ((0.01, 0.1), (0.005, 0.05)):
        Av, Bv = A.voxel(voxel), B.voxel(voxel / T.s if partial else voxel)
        if move_a:
            Ti, n = trimmed_icp(Bv, Av, T.inverse(), iters=400, colour_weight=w)
            T = Ti.inverse()
        else:
            T, n = trimmed_icp(Av, Bv, T, iters=400, colour_weight=w)
        rounds.append(n)

    # back to real units: x_A = NA^-1 ( T ( NB x_B ) )
    full = NA.inverse().compose(T).compose(NB)

    # quality in A's units, measured on the smaller scan (the part that should all match);
    # the room is the bigger of the two scans (B's size in A units is full.s / NB.s)
    room = max(1.0 / NA.s, full.s / NB.s) if partial else 1.0 / NA.s
    radius = 0.01 * room  # 1 % of the room's size
    Av = A_full.voxel(0.005 * room)
    Bv = B_full.voxel(0.005 * room / full.s if partial else 0.005 * room)
    Bm = Cloud(full.apply(Bv.xyz), Bv.rgb)
    small, big = (Av, Bm) if move_a else (Bm, Av)
    tree_big = cKDTree(big.xyz)
    d, _ = tree_big.query(small.xyz)
    inl = d <= radius
    stats = {
        "method": f"{best_kind} + trimmed ICP",
        "overlap": overlap,
        "coarse_agreement": round(best_score, 4),
        "coarse_runner_up": round(runner_up, 4),
        "ambiguous": bool(ambiguous),
        "object_agreement": None if np.isnan(objects_fit) else round(objects_fit, 4),
        "icp_rounds": rounds,
        "fitness": round(float(inl.mean()), 4),  # share of the smaller scan with a partner within 1 % of room size
        "inlier_rmse": float(np.sqrt((d[inl] ** 2).mean())) if inl.any() else None,
        "colour_agreement": round(agreement(big, tree_big, small, Sim3(), radius), 4),
        "room_size": float(room),
        "colour_shift": round(colour_shift, 4),  # mean |rgb change| the lighting fix made (0 = same light)
        "colour_map": hist.then(cmap).to_json(),  # B colour -> A lighting; diff_scans.py applies it
        "floaters_ignored": [int(floaters[0]), int(floaters[1])],  # lone splats left out (before, after)
        "seconds": round(time.time() - t0, 1),
    }
    return full, stats


def write_debug_ply(path: Path, A: Cloud, B: Cloud, T: Sim3) -> None:
    """A in grey, aligned B in orange: open it in any point-cloud viewer."""
    import open3d as o3d
    xyz = np.vstack([A.xyz, T.apply(B.xyz)])
    rgb = np.vstack([np.full((len(A.xyz), 3), 0.6), np.tile([1.0, 0.55, 0.1], (len(B.xyz), 1))])
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    pc.colors = o3d.utility.Vector3dVector(rgb)
    path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(path), pc)


def diff_dir(before: str, after: str) -> Path:
    return SCANS_DIR / after / "diff" / before


def run(before: str, after: str, seeds: int = 4, debug: bool = False, log=print) -> tuple[Sim3, dict]:
    A, B = Cloud.from_scan(before), Cloud.from_scan(after)
    gravity = (Gravity.from_scan(before, A), Gravity.from_scan(after, B))
    T, stats = align(A, B, seeds=seeds, log=log, gravity=gravity)
    out = diff_dir(before, after)
    out.mkdir(parents=True, exist_ok=True)
    (out / "align.json").write_text(json.dumps({"before": before, "after": after,
                                                "after_to_before": T.to_json(), **stats}, indent=2) + "\n")
    if debug:
        write_debug_ply(out / "debug" / "aligned.ply", A.voxel(stats["room_size"] * 0.005),
                        B.voxel(stats["room_size"] * 0.005 / T.s), T)
    log(f"[align] scale {T.s:.4f}  fitness {stats['fitness']:.3f}  colour {stats['colour_agreement']:.3f}  "
        f"rmse {stats['inlier_rmse']:.4f}  ({stats['seconds']} s) -> {out / 'align.json'}")
    return T, stats


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--before", required=True, help="reference snapshot (A)")
    p.add_argument("--after", required=True, help="snapshot to move onto A (B)")
    p.add_argument("--seeds", type=int, default=4, help="RANSAC runs")
    p.add_argument("--debug", action="store_true", help="write diff/<before>/debug/aligned.ply")
    args = p.parse_args()
    run(args.before, args.after, args.seeds, args.debug)
    return 0


if __name__ == "__main__":
    sys.exit(main())
