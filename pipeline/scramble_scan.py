"""Copy a snapshot into a random coordinate frame, like a fresh COLMAP run would.

Synthetic before/after rooms share one coordinate frame, so diffing them directly would be
cheating. This applies a secret similarity transform x' = s R x + t to the splats AND the
camera poses (so the photos still line up), and stores the secret in meta.json for the eval:

  uv run pipeline/scramble_scan.py --name test_after --out test_after_scrambled --seed 1
  uv run pipeline/index_scan.py --name test_after_scrambled --from-step lift

Masks and embeddings don't depend on coordinates, so they are copied; only `lift` and
`group` need to run again.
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
from colmap_io import Image, read_model, rotmat2qvec, write_model  # noqa: E402
from sim3 import Sim3, axis_angle  # noqa: E402
from splat_io import read_ply_vertices, transform_splats, write_ply_vertices  # noqa: E402

# Recomputed by index_scan.py --from-step lift (they contain coordinates)
COORD_OUTPUTS = ["mask_splats.npz", "objects.json", "object_embeddings.npy", "splat_object_ids.npy"]


def random_sim3(rng: np.random.Generator, max_tilt: float, scale_range: tuple[float, float],
                max_shift: float) -> Sim3:
    yaw = rng.uniform(0, 360)
    tilt_x, tilt_z = rng.uniform(-max_tilt, max_tilt, 2)
    R = axis_angle("y", yaw) @ axis_angle("x", tilt_x) @ axis_angle("z", tilt_z)
    s = float(np.exp(rng.uniform(np.log(scale_range[0]), np.log(scale_range[1]))))
    t = rng.uniform(-max_shift, max_shift, 3)
    return Sim3(s, R, t)


def transform_cameras(images: dict[int, Image], T: Sim3) -> dict[int, Image]:
    """World->camera pose (Rc, tc) after moving the world by T.

    X = R^T (X' - t) / s, so  Xc = Rc X + tc = (Rc R^T X' - Rc R^T t) / s + tc.
    Scaling camera coordinates by s doesn't change the pixels, so
    Rc' = Rc R^T  and  tc' = s tc - Rc' t.
    """
    out = {}
    for k, img in images.items():
        Rc = img.R @ T.R.T
        out[k] = Image(img.id, rotmat2qvec(Rc), T.s * img.tvec - Rc @ T.t, img.camera_id, img.name)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True, help="snapshot to copy")
    p.add_argument("--out", help="new snapshot name (default: <name>_scrambled)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-tilt", type=float, default=10.0, help="degrees around x and z")
    p.add_argument("--scale", type=float, nargs=2, default=(0.5, 2.0), metavar=("MIN", "MAX"))
    p.add_argument("--max-shift", type=float, default=2.0)
    args = p.parse_args()

    src = scan.SCANS_DIR / args.name
    out_name = args.out or f"{args.name}_scrambled"
    dst = scan.SCANS_DIR / out_name
    if not (src / "scene.ply").exists():
        raise SystemExit(f"{src / 'scene.ply'} not found")
    if dst.exists():
        shutil.rmtree(dst)

    T = random_sim3(np.random.default_rng(args.seed), args.max_tilt, tuple(args.scale), args.max_shift)

    # Everything except the big intermediate exports; coordinate-dependent outputs are dropped.
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("exports", *COORD_OUTPUTS, "*_proj.jpg"))
    write_ply_vertices(dst / "scene.ply", transform_splats(read_ply_vertices(src / "scene.ply"), T.s, T.R, T.t))

    sparse = src / "colmap" / "sparse" / "0"
    if sparse.exists():
        cameras, images = read_model(sparse)
        write_model(dst / "colmap" / "sparse" / "0", cameras, transform_cameras(images, T))

    meta = json.loads((src / "meta.json").read_text()) if (src / "meta.json").exists() else {}
    meta.update({
        "name": out_name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "scrambled_from": args.name,
        # secret for the eval only: original frame -> this frame. diff_scans.py must not read it.
        "scramble": {**T.to_json(), "seed": args.seed},
    })
    (dst / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    scan.VIEWER_SCANS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dst / "scene.ply", scan.VIEWER_SCANS_DIR / f"{out_name}.ply")
    scan.update_viewer_manifest(dry_run=False)

    yaw = np.degrees(np.arctan2(T.R[0, 2], T.R[2, 2]))
    scan.log(f"'{out_name}': scale {T.s:.3f}, yaw {yaw:.1f} deg, shift {np.round(T.t, 2).tolist()}")
    scan.log(f"next: uv run pipeline/index_scan.py --name {out_name} --from-step lift")
    return 0


if __name__ == "__main__":
    sys.exit(main())
