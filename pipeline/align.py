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
from colour_match import overlap_map, spread_map  # noqa: E402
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

    def transformed(self, T: Sim3) -> "Cloud":
        return Cloud(T.apply(self.xyz), self.rgb)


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


# ---------------------------------------------------------------- main entry

def align(A_full: Cloud, B_full: Cloud, seeds: int = 4, log=print) -> tuple[Sim3, dict]:
    t0 = time.time()
    # 0) a rescan has its own exposure / white balance: match B's colour spread to A's first,
    #    or every "same colour" test below fails even where nothing changed
    hist = spread_map(B_full.rgb, A_full.rgb)
    colour_shift = hist.residual(B_full.rgb)
    B_full = Cloud(B_full.xyz, hist(B_full.rgb))
    NA, NB = A_full.normaliser(), B_full.normaliser()
    A, B = A_full.transformed(NA), B_full.transformed(NB)  # both ~unit size now

    # 1) many cheap guesses, scored without any ICP on a very sparse cloud
    A0, B0 = A.voxel(0.04), B.voxel(0.04)
    tree0 = cKDTree(A0.xyz)
    A1, B1 = A.voxel(0.02), B.voxel(0.02)
    guesses = [("sweep", g) for g in sweep_guesses(A0, B0)]
    guesses += [("fpfh", g) for g in fpfh_guesses(A1, B1, 0.02, seeds)]
    quick = sorted(((agreement(A0, tree0, B0, g, 0.06), kind, g) for kind, g in guesses),
                   key=lambda x: -x[0])

    # 2) the best dozen get a short colour-aware ICP and a second score
    tree1 = cKDTree(A1.xyz)
    scored = []
    for _, kind, g in quick[:12]:
        T, _ = trimmed_icp(A1, B1, g, iters=80, colour_weight=0.15, tol=1e-5)
        if not 0.8 < T.s < 1.25:  # both clouds are normalised: a big scale change is a collapse
            continue
        scored.append((agreement(A1, tree1, B1, T, 0.03), kind, T))
    scored.sort(key=lambda x: -x[0])
    best_score, best_kind, T = scored[0]
    runner_up = scored[1][0] if len(scored) > 1 else 0.0
    log(f"[align] {len(guesses)} guesses; best {best_kind} agreement {best_score:.3f} "
        f"(runner-up {runner_up:.3f})")

    # 3) now that points line up, a paired colour fit (ignores what changed), then fine ICP
    Ap, Bp = A.voxel(0.01), B.voxel(0.01 / T.s)
    cmap = overlap_map(Ap.xyz, Ap.rgb, T.apply(Bp.xyz), Bp.rgb, radius=0.01)
    B = Cloud(B.xyz, cmap(B.rgb))
    B_full = Cloud(B_full.xyz, cmap(B_full.rgb))

    # 4) fine: trimmed ICP with scale, coarse to fine
    rounds = []
    for voxel, w in ((0.01, 0.1), (0.005, 0.05)):
        Av, Bv = A.voxel(voxel), B.voxel(voxel)
        T, n = trimmed_icp(Av, Bv, T, iters=400, colour_weight=w)
        rounds.append(n)

    # back to real units: x_A = NA^-1 ( T ( NB x_B ) )
    full = NA.inverse().compose(T).compose(NB)

    # quality in A's units
    Av, Bv = A_full.voxel(0.005 / NA.s), B_full.voxel(0.005 / NA.s)
    treeA = cKDTree(Av.xyz)
    radius = 0.01 / NA.s  # 1 % of the room's size
    d, _ = treeA.query(full.apply(Bv.xyz))
    inl = d <= radius
    stats = {
        "method": f"{best_kind} + trimmed ICP",
        "coarse_agreement": round(best_score, 4),
        "coarse_runner_up": round(runner_up, 4),
        "icp_rounds": rounds,
        "fitness": round(float(inl.mean()), 4),  # share of B with an A neighbour within 1 % of room size
        "inlier_rmse": float(np.sqrt((d[inl] ** 2).mean())) if inl.any() else None,
        "colour_agreement": round(agreement(Av, treeA, Bv, full, radius), 4),
        "room_size": float(1.0 / NA.s),
        "colour_shift": round(colour_shift, 4),
        "colour_map": hist.then(cmap).to_json(),  # B colour -> A lighting; diff_scans.py applies it  # mean |rgb change| the lighting fix made (0 = same light)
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
    T, stats = align(A, B, seeds=seeds, log=log)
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
