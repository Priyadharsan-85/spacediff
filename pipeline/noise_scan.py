"""Copy a snapshot with the flaws of a real Gaussian-splat reconstruction.

Two synthetic scans of the same room are made of the same splats; two real phone scans never
are. A real reconstruction moves every splat a little, invents "floaters" in mid-air, leaves
holes where the phone barely looked, and colours drift with the view. This adds all four to the
splats only (the photos stay as they are: in real life the photos are clean and the
reconstruction is what's noisy), so masks and embeddings are reused:

  uv run pipeline/noise_scan.py --name test_after_scrambled --out noisy --jitter 0.01 --floaters 0.05
  uv run pipeline/index_scan.py --name noisy --from-step lift

Distances are in metres of the ORIGINAL synthetic room, whatever frame the copy is in.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan  # noqa: E402
from scramble_scan import COORD_OUTPUTS  # noqa: E402
from splat_io import SH_C0, read_ply_vertices, write_ply_vertices  # noqa: E402


def add_noise(v: np.ndarray, units_per_metre: float, jitter: float = 0.0, floaters: float = 0.0,
              drop: float = 0.0, colour: float = 0.0, seed: int = 0) -> np.ndarray:
    """v: splat rows from read_ply_vertices. Returns a new array (rows may be added and removed)."""
    rng = np.random.default_rng(seed)
    v = v.copy()
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    if jitter > 0:  # every splat a little off
        xyz += rng.normal(scale=jitter * units_per_metre, size=xyz.shape)
    if colour > 0:  # colours drift per splat (view-dependent effects, exposure flicker)
        for k in ("f_dc_0", "f_dc_1", "f_dc_2"):
            v[k] = v[k] + rng.normal(scale=colour / SH_C0, size=len(v)).astype(v[k].dtype)
    for i, k in enumerate("xyz"):
        v[k] = xyz[:, i].astype(v[k].dtype)
    if drop > 0:  # holes: whole patches go missing, not single splats
        cell = 0.15 * units_per_metre
        keys = np.floor(xyz / cell).astype(np.int64)
        _, inverse = np.unique(keys, axis=0, return_inverse=True)
        gone = rng.random(inverse.max() + 1) < drop
        v = v[~gone[inverse.ravel()]]
        xyz = xyz[~gone[inverse.ravel()]]
    if floaters > 0:  # junk in mid-air, mostly near the cameras' path: inside the room's box
        n = int(floaters * len(v))
        lo, hi = np.percentile(xyz, [2, 98], axis=0)
        f = v[rng.integers(0, len(v), n)].copy()
        p = rng.uniform(lo, hi, size=(n, 3))
        for i, k in enumerate("xyz"):
            f[k] = p[:, i].astype(f[k].dtype)
        for k in ("f_dc_0", "f_dc_1", "f_dc_2"):
            f[k] = ((rng.uniform(0.1, 0.9, n) - 0.5) / SH_C0).astype(f[k].dtype)
        v = np.concatenate([v, f])
    return v


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True, help="snapshot to copy")
    p.add_argument("--out", required=True)
    p.add_argument("--jitter", type=float, default=0.0, help="position noise, metres (std per axis)")
    p.add_argument("--floaters", type=float, default=0.0, help="extra junk splats, share of all splats")
    p.add_argument("--drop", type=float, default=0.0, help="share of 15 cm patches left as holes")
    p.add_argument("--colour", type=float, default=0.0, help="colour noise per splat (0..1 scale, std)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    src, dst = scan.SCANS_DIR / args.name, scan.SCANS_DIR / args.out
    if not (src / "scene.ply").exists():
        raise SystemExit(f"{src / 'scene.ply'} not found")
    if dst.exists():
        shutil.rmtree(dst)
    meta = json.loads((src / "meta.json").read_text()) if (src / "meta.json").exists() else {}
    # synthetic rooms are built in metres; a scrambled copy is scaled by the scramble's s
    units_per_metre = float(meta.get("scramble", {}).get("scale", 1.0))

    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("exports", "diff", *COORD_OUTPUTS, "*_proj.jpg"))
    v = add_noise(read_ply_vertices(src / "scene.ply"), units_per_metre, args.jitter, args.floaters,
                  args.drop, args.colour, args.seed)
    write_ply_vertices(dst / "scene.ply", v)

    meta.update({"name": args.out, "created": datetime.now().isoformat(timespec="seconds"),
                 "noise": {"from": args.name, "jitter_m": args.jitter, "floaters": args.floaters,
                           "drop": args.drop, "colour": args.colour, "seed": args.seed}})
    (dst / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    scan.log(f"'{args.out}': {len(v)} splats (jitter {args.jitter} m, floaters {args.floaters:.0%}, "
             f"holes {args.drop:.0%}, colour ±{args.colour})")
    scan.log(f"next: uv run pipeline/index_scan.py --name {args.out} --from-step lift")
    return 0


if __name__ == "__main__":
    sys.exit(main())
