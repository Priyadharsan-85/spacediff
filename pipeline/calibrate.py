"""Give a snapshot real-world units: store `metres_per_unit` in its meta.json.

COLMAP has no idea how big the room is: its "units" change every scan. One known length fixes
that. Three ways to give it:

  # an object whose size you know (longest / middle / shortest edge of its 3D box)
  uv run pipeline/calibrate.py --name my_room --object "door" --edge middle --metres 0.80

  # two 3D points (scan coordinates) and the real distance between them
  uv run pipeline/calibrate.py --name my_room --points 0.1 0.2 0.3  0.9 0.2 0.3 --metres 0.80

  # copy from an already calibrated scan of the same room, through the alignment
  uv run pipeline/calibrate.py --name my_room_tuesday --from my_room

Then diff_scans.py, the viewer and search report metres instead of "units".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align as al  # noqa: E402
import scan  # noqa: E402
from sim3 import Sim3  # noqa: E402
from splat_io import read_ply_vertices  # noqa: E402

EDGES = {"longest": 0, "middle": 1, "shortest": 2}


def object_edges(name: str, label: str | None = None, obj_id: int | None = None) -> tuple[dict, np.ndarray]:
    """The best-matching object and its 3D box edges, longest first, in scan units.

    The box is turned to fit the object (the smallest *rotated* box, not the axis-aligned one,
    which grows when the scan is tilted), and each edge is where the middle 90 % of the splats
    lie along it. A trained splat smears a little floor and blur onto every object's edges: the
    outermost splats measured a box 1.9x too big on a scan made from video; the middle 90 %
    measure it within about 10 %."""
    import open3d as o3d

    d = scan.SCANS_DIR / name
    objs = json.loads((d / "semantic" / "objects.json").read_text())["objects"]
    if obj_id is not None:
        cands = [o for o in objs if o["id"] == obj_id]
    else:
        cands = [o for o in objs if label.lower() in o["label"].lower() and not o["structure"]]
    if not cands:
        known = sorted({o["label"] for o in objs})
        raise SystemExit(f"no object matching {label or obj_id!r} in '{name}'. Labels: {', '.join(known)}")
    best = max(cands, key=lambda o: (o["num_splats"], o["num_views"]))  # flat mislabelled bits are small
    if len(cands) > 1:
        scan.log(f"{len(cands)} objects match; using #{best['id']} ({best['num_views']} views, "
                 f"{best['num_splats']} splats). Pick another with --id.")
    v = read_ply_vertices(d / "scene.ply")
    ids = np.load(d / "semantic" / "splat_object_ids.npy")
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1)[ids == best["id"]].astype(np.float64)
    r = np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1)
    xyz = xyz[r <= np.quantile(r, 0.98)]
    box = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz)).get_minimal_oriented_bounding_box(robust=True)
    local = (xyz - np.asarray(box.center)) @ np.asarray(box.R)
    extent = np.percentile(local, 95, axis=0) - np.percentile(local, 5, axis=0)
    return best, np.sort(extent)[::-1]


def read_meta(name: str) -> dict:
    p = scan.SCANS_DIR / name / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def write_mpu(name: str, mpu: float, how: str) -> None:
    meta = read_meta(name)
    meta.update({"metres_per_unit": mpu, "calibration": how})
    (scan.SCANS_DIR / name / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    scan.log(f"'{name}': 1 unit = {mpu:.4f} m  ({how})")


def from_other(name: str, other: str) -> tuple[float, str]:
    """x_other = s R x_name + t, so a length L in <name> units is s*L in <other> units."""
    mpu = read_meta(other).get("metres_per_unit")
    if not mpu:
        raise SystemExit(f"'{other}' has no metres_per_unit yet: calibrate it first")
    path = al.diff_dir(other, name) / "align.json"
    if not path.exists():
        al.run(other, name)
    T = Sim3.from_json(json.loads(path.read_text())["after_to_before"])
    return mpu * T.s, f"copied from '{other}' (alignment scale {T.s:.4f})"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True, help="snapshot to calibrate")
    how = p.add_mutually_exclusive_group(required=True)
    how.add_argument("--object", help="label of an object whose size you know (e.g. 'door')")
    how.add_argument("--id", type=int, help="object id (from objects.json / the viewer) instead of a label")
    how.add_argument("--points", type=float, nargs=6, metavar=("X1", "Y1", "Z1", "X2", "Y2", "Z2"))
    how.add_argument("--from", dest="other", help="calibrated snapshot of the same room")
    p.add_argument("--metres", type=float, help="the real length (for --object / --id / --points)")
    p.add_argument("--edge", choices=EDGES, default="longest", help="which edge of the object's box")
    args = p.parse_args()

    if args.other:
        mpu, note = from_other(args.name, args.other)
    else:
        if not args.metres:
            raise SystemExit("--metres is required")
        if args.points:
            a, b = np.array(args.points[:3]), np.array(args.points[3:])
            units, note = float(np.linalg.norm(a - b)), "two points"
        else:
            obj, edges = object_edges(args.name, args.object, args.id)
            units = float(edges[EDGES[args.edge]])
            note = f"{args.edge} edge of '{obj['label']}' #{obj['id']} = {args.metres} m"
            scan.log(f"#{obj['id']} '{obj['label']}' box edges: {np.round(edges, 4).tolist()} units")
        mpu = args.metres / units
    write_mpu(args.name, mpu, note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
