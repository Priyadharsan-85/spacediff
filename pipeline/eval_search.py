"""Measure 3D search quality: top-1 / top-3 hit rate.

Synthetic scans (make_test_scene.py) carry ground truth, so they're scored automatically:
  uv run pipeline/eval_search.py --name test_before

Real scans: pass your own queries and judge the printed results yourself
(note them in docs/devlog.md):
  uv run pipeline/eval_search.py --name scan_001 --queries "laptop,black backpack,water bottle"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search import SCANS_DIR, SceneIndex, search  # noqa: E402
from semantic import Siglip  # noqa: E402


def box_iou(lo1, hi1, lo2, hi2) -> float:
    inter = np.prod(np.clip(np.minimum(hi1, hi2) - np.maximum(lo1, lo2), 0, None))
    union = np.prod(hi1 - lo1) + np.prod(hi2 - lo2) - inter
    return float(inter / union) if union > 0 else 0.0


def hit(result: dict, centre: np.ndarray, size: float, min_iou: float = 0.25) -> bool:
    """Right object = its 3D box overlaps the true box (3D IoU >= min_iou).

    Strict on purpose: a box that swallows two objects has a low IoU and does NOT count.
    """
    lo, hi = np.sort(np.stack([result["bbox_min"], result["bbox_max"]]), axis=0)
    return box_iou(lo, hi, centre - size / 2, centre + size / 2) >= min_iou


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True)
    p.add_argument("--queries", help="comma-separated queries (real scans)")
    p.add_argument("-k", type=int, default=3)
    args = p.parse_args()

    index = SceneIndex.load(args.name)
    siglip = Siglip()
    meta = json.loads((SCANS_DIR / args.name / "meta.json").read_text())

    if args.queries:
        for q in [q.strip() for q in args.queries.split(",") if q.strip()]:
            print(f"\n'{q}'")
            for rank, r in enumerate(search(index, siglip, q, k=args.k), 1):
                print(f"  {rank}. object #{r['id']} ({r['label']}), score {r['score']:.3f}, "
                      f"centre {r['center']}")
        return 0

    if not meta.get("synthetic"):
        sys.exit("No ground truth for a real scan: use --queries and judge the results yourself.")

    top1 = top3 = 0
    print(f"{'query':<14} {'top-1':<6} {'top-3':<6} best match")
    for key, gt in meta["objects"].items():
        query = key.replace("_", " ")
        x, y, z = gt["centre_y_up"]
        centre = np.array([x, -y, z])  # synthetic scenes are stored "y down", like COLMAP
        results = search(index, siglip, query, k=args.k)
        hits = [hit(r, centre, gt["size"]) for r in results]
        h1, h3 = bool(hits[:1] and hits[0]), any(hits)
        top1 += h1
        top3 += h3
        best = results[0] if results else None
        desc = f"#{best['id']} {best['label']} ({best['score']:.3f})" if best else "-"
        print(f"{query:<14} {'yes' if h1 else 'no':<6} {'yes' if h3 else 'no':<6} {desc}")
    n = len(meta["objects"])
    print(f"\ntop-1: {top1}/{n}   top-3: {top3}/{n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
