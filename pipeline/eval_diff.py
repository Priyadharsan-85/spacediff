"""Score Week 3: how well snapshots are aligned, and how well changes are found.

  uv run pipeline/eval_diff.py --before test_before --after test_after_scrambled --seeds 5

  alignment  scrambles <after> with N random similarity transforms (in memory, nothing is
             written) and reports rotation / scale / translation error of align.py
  changes    compares diff.json with the ground truth in both snapshots' meta.json
             (synthetic rooms): precision and recall per change type. A predicted change
             counts if its type is right and its 3D box overlaps the true one (IoU >= 0.25).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align as al  # noqa: E402
import diff_scans as ds  # noqa: E402
from colmap_io import project, read_model  # noqa: E402
from colour_match import ColourMap  # noqa: E402
from relight_scan import Lighting  # noqa: E402
from scramble_scan import random_sim3  # noqa: E402
from sim3 import Sim3, rotation_error_deg, transform_box  # noqa: E402

SCANS_DIR = al.SCANS_DIR


def eval_alignment(before: str, after: str, seeds: int, relight: bool = False) -> list[dict]:
    A = al.Cloud.from_scan(before)
    B0 = al.Cloud.from_scan(after)
    # the colours B would have under A's light: undo <after>'s own relighting, if any
    true_rgb = Lighting.from_meta(json.loads((SCANS_DIR / after / "meta.json").read_text())).undo(B0.rgb)
    frame_b, frame_a = original_meta(before)[1], original_meta(after)[1]
    rows = []
    for seed in range(100, 100 + seeds):
        S = random_sim3(np.random.default_rng(seed), 10.0, (0.5, 2.0), 2.0)
        B = B0.transformed(S)
        L = Lighting.random(np.random.default_rng(seed + 1000)) if relight else Lighting()
        B = al.Cloud(B.xyz, L.apply(B.rgb))
        # truth: undo this scramble, undo <after>'s own scramble (back to the shared original
        # frame), then apply <before>'s scramble (into the frame diff.json speaks in)
        truth = frame_b.compose(frame_a.inverse()).compose(S.inverse())
        T, stats = al.align(A, B, log=lambda *_: None)
        rows.append({"seed": seed,
                     "rot_deg": rotation_error_deg(T.R, truth.R),
                     "scale_pct": abs(T.s / truth.s - 1) * 100,
                     "shift_pct": np.linalg.norm(T.t - truth.t) / stats["room_size"] * 100,
                     "fitness": stats["fitness"], "seconds": stats["seconds"],
                     # how far the lighting fix lands from B's true colours (0 = perfect)
                     "colour_err": float(np.abs(ColourMap.from_json(stats["colour_map"])(B.rgb) - true_rgb).max(1).mean())})
        r = rows[-1]
        print(f"  seed {seed}: rotation {r['rot_deg']:.3f} deg  scale {r['scale_pct']:.3f} %  "
              f"shift {r['shift_pct']:.3f} % of room  colour error {r['colour_err']:.3f}  ({r['seconds']} s)"
              + (f"   [light: exposure x{L.exposure:.2f}, gamma {L.gamma:.2f}]" if relight else ""))
    return rows


def original_meta(name: str) -> tuple[dict, Sim3]:
    """meta.json of the unscrambled scan + the transform from its frame into <name>'s frame."""
    meta = json.loads((SCANS_DIR / name / "meta.json").read_text())
    if "scrambled_from" in meta:
        return json.loads((SCANS_DIR / meta["scrambled_from"] / "meta.json").read_text()), \
            Sim3.from_json(meta["scramble"])
    return meta, Sim3()


def truth_objects(meta: dict, frame: Sim3) -> dict[str, dict]:
    """meta.json objects ('centre_y_up') -> boxes in the y-down scan frame, then moved by `frame`."""
    if "objects" not in meta:
        raise SystemExit("no ground truth (not a synthetic scene); check diff.json by eye")
    out = {}
    for key, o in meta["objects"].items():
        x, y, z = o["centre_y_up"]
        c = np.array([x, -y, z])
        half = np.broadcast_to(np.asarray(o["size"], float), 3) / 2  # one number, or x, y, z
        lo, hi = transform_box(frame, c - half, c + half)
        out[key] = {"centre": frame.apply(c), "lo": lo, "hi": hi}
    return out


class Coverage:
    """Which spots a scan's cameras saw (a partial scan only knows about those)."""

    def __init__(self, name: str, frame_into_before: Sim3):
        _, own = original_meta(name)  # original frame -> this scan's frame
        self.to_scan = own.compose(frame_into_before.inverse())  # before's frame -> this scan's
        model = SCANS_DIR / name / "colmap" / "sparse" / "0"
        self.cameras, self.images = read_model(model) if (model / "images.bin").exists() else (None, None)

    def saw(self, point_in_before: np.ndarray, min_views: int = 2) -> bool:
        if self.images is None:
            return True  # no poses: assume the whole room was filmed
        x = self.to_scan.apply(point_in_before[None])
        n = 0
        for img in self.images.values():
            cam = self.cameras[img.camera_id]
            u, v, z = project(x, img, cam)
            n += bool(z[0] > 0 and 0 <= u[0] < cam.width and 0 <= v[0] < cam.height)
        return n >= min_views


def truth_changes(before: str, after: str) -> list[dict]:
    """Synthetic before/after rooms share one original frame; diff.json speaks in <before>'s
    frame, so both truths are moved by <before>'s scramble (if it has one).

    Coverage-aware: an object is in a scan only if that scan's cameras saw it, and "removed" /
    "added" need the OTHER scan to have looked at the spot (otherwise the right answer is
    "not scanned", which is not scored). For two full scans this is the plain comparison."""
    meta_a, frame = original_meta(before)
    meta_b, _ = original_meta(after)
    A, B = truth_objects(meta_a, frame), truth_objects(meta_b, frame)
    cov_a, cov_b = Coverage(before, frame), Coverage(after, frame)
    A = {k: o for k, o in A.items() if cov_a.saw(o["centre"])}
    B = {k: o for k, o in B.items() if cov_b.saw(o["centre"])}
    changes = []
    for k in sorted(A.keys() | B.keys()):
        if k in A and k in B:
            if np.linalg.norm(A[k]["centre"] - B[k]["centre"]) > 1e-6:
                changes.append({"type": "moved", "key": k, "before": A[k], "after": B[k]})
        elif k in A:
            if cov_b.saw(A[k]["centre"]):
                changes.append({"type": "removed", "key": k, "before": A[k]})
        elif cov_a.saw(B[k]["centre"]):
            changes.append({"type": "added", "key": k, "after": B[k]})
    return changes


def iou(box, t) -> float:
    lo, hi = np.sort(np.array(box), axis=0)
    inter = np.prod(np.clip(np.minimum(hi, t["hi"]) - np.maximum(lo, t["lo"]), 0, None))
    union = np.prod(hi - lo) + np.prod(t["hi"] - t["lo"]) - inter
    return float(inter / union) if union > 0 else 0.0


def is_hit(pred: dict, true: dict, min_iou: float) -> bool:
    if pred["type"] != true["type"]:
        return False
    ok = True
    if "before" in true:
        ok &= iou(pred["bbox_before"], true["before"]) >= min_iou
    if "after" in true:
        ok &= iou(pred["bbox_after"], true["after"]) >= min_iou
    return bool(ok)


def eval_changes(before: str, after: str, min_iou: float, rerun: bool) -> dict:
    path = al.diff_dir(before, after) / "diff.json"
    if rerun or not path.exists():
        ds_args = ds.build_parser().parse_args(["--before", before, "--after", after])
        ds.diff(before, after, ds_args, log=lambda *_: None)
    pred = [c for c in json.loads(path.read_text())["changes"] if c["type"] != "not_scanned"]
    truth = truth_changes(before, after)
    used, hits = set(), []
    for t in truth:
        j = next((j for j, p in enumerate(pred) if j not in used and is_hit(p, t, min_iou)), None)
        if j is not None:
            used.add(j)
        hits.append((t, j))
    print(f"  {'truth':<22}{'found':<8}predicted")
    for t, j in hits:
        print(f"  {t['type'] + ' ' + t['key']:<22}{'yes' if j is not None else 'NO':<8}"
              f"{ds.describe(pred[j], None) if j is not None else '-'}")
    for j, p in enumerate(pred):
        if j not in used:
            print(f"  {'(false alarm)':<22}{'':<8}{ds.describe(p, None)}")
    tp = len(used)
    per_type = {}
    for kind in ("moved", "removed", "added"):
        n_true = sum(t["type"] == kind for t in truth)
        n_pred = sum(p["type"] == kind for p in pred)
        n_hit = sum(1 for t, j in hits if j is not None and t["type"] == kind)
        per_type[kind] = {"precision": n_hit / n_pred if n_pred else None,
                          "recall": n_hit / n_true if n_true else None}
    return {"precision": tp / len(pred) if pred else 1.0, "recall": tp / len(truth) if truth else 1.0,
            "per_type": per_type, "true": len(truth), "predicted": len(pred)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--seeds", type=int, default=5, help="random scrambles for the alignment test (0 = skip)")
    p.add_argument("--min-iou", type=float, default=0.25)
    p.add_argument("--rerun", action="store_true", help="recompute diff.json first")
    p.add_argument("--relight", action="store_true",
                   help="alignment test: also give each scramble a random lighting change")
    args = p.parse_args()

    if args.seeds:
        extra = " + random lighting" if args.relight else ""
        print(f"alignment ({args.seeds} random scrambles{extra} of {args.after}):")
        rows = eval_alignment(args.before, args.after, args.seeds, args.relight)
        print(f"  mean: rotation {np.mean([r['rot_deg'] for r in rows]):.3f} deg, "
              f"scale {np.mean([r['scale_pct'] for r in rows]):.3f} %, "
              f"shift {np.mean([r['shift_pct'] for r in rows]):.3f} % of room; "
              f"worst rotation {max(r['rot_deg'] for r in rows):.3f} deg, "
              f"mean colour error {np.mean([r['colour_err'] for r in rows]):.3f}")
    print(f"\nchanges ({args.before} -> {args.after}):")
    r = eval_changes(args.before, args.after, args.min_iou, args.rerun)
    print(f"\n  precision {r['precision']:.2f}  recall {r['recall']:.2f}  "
          f"({r['predicted']} predicted, {r['true']} true)")
    for kind, m in r["per_type"].items():
        f = lambda x: "-" if x is None else f"{x:.2f}"
        print(f"    {kind:<8} precision {f(m['precision'])}  recall {f(m['recall'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
