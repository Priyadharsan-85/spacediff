"""Week 2: find the objects in a snapshot and make them searchable by meaning.

"Segment in 2D, lift to 3D" -- no training needed:

  keyframes  pick sharp, evenly spaced photos from colmap/images
  segment    SAM 2.1 cuts out every object in each keyframe (masks)
  embed      SigLIP 2 gives every mask a "meaning code" (embedding)
  lift       project every splat into every keyframe (camera math + depth test)
             -> each splat votes for the masks it lands in
  group      masks from different photos that share splats = the same 3D object

Usage:
  uv run pipeline/index_scan.py --name scan_001
  uv run pipeline/index_scan.py --name scan_001 --from-step lift --debug

Output in data/scans/<name>/semantic/:
  keyframes.json, masks/*.npz, masks.json, mask_embeddings.npy, mask_splats.npz,
  objects.json, object_embeddings.npy, splat_object_ids.npy, debug/*.png
"""

from __future__ import annotations

import argparse
import os
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image as PILImage, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colmap_io import project, read_model  # noqa: E402
from grouping import core, covers_two, reach, same_specks  # noqa: E402
from splat_io import read_ply_vertices, read_splat_centers, solid_splats  # noqa: E402

SCANS_DIR = Path(os.environ.get("SPACEDIFF_DATA", Path(__file__).resolve().parent.parent / "data")) / "scans"
STAGES = ["keyframes", "segment", "embed", "lift", "group"]


def log(msg: str) -> None:
    print(f"[index] {msg}", flush=True)


def save_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def load_json(path: Path):
    return json.loads(path.read_text())


class Scan:
    """Paths + lazily loaded data for one snapshot."""

    def __init__(self, name: str):
        self.dir = SCANS_DIR / name
        self.images_dir = self.dir / "colmap" / "images"
        self.model_dir = self.dir / "colmap" / "sparse" / "0"
        self.ply = self.dir / "scene.ply"
        self.out = self.dir / "semantic"
        self.debug = self.out / "debug"
        self._model = None
        for path in (self.images_dir, self.model_dir, self.ply):
            if not path.exists():
                sys.exit(f"[index] missing {path}. Run scan.py (or make_test_scene.py + "
                         "render_test_views.py) first.")
        self.out.mkdir(exist_ok=True)

    @property
    def model(self):
        if self._model is None:
            self._model = read_model(self.model_dir)
        return self._model

    def image_by_name(self, name: str):
        cameras, images = self.model
        img = next(i for i in images.values() if i.name == name)
        return img, cameras[img.camera_id]

    def keyframes(self) -> list[dict]:
        return load_json(self.out / "keyframes.json")


# ---------------------------------------------------------------- stages

def sharpness(path: Path) -> float:
    """Variance of the Laplacian: high = sharp edges, low = blurry."""
    g = PILImage.open(path).convert("L")
    g.thumbnail((480, 480))
    a = np.asarray(g, dtype=np.float32)
    lap = 4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
    return float(lap.var())


def stage_keyframes(scan: Scan, args) -> None:
    cameras, images = scan.model
    imgs = sorted(images.values(), key=lambda i: i.name)
    pinhole = all(cameras[i.camera_id].is_pinhole for i in imgs)
    if not pinhole:
        log("WARNING: cameras are not PINHOLE. Use COLMAP's undistorted output (colmap/).")
    k = min(args.keyframes, len(imgs))
    chunks = np.array_split(np.arange(len(imgs)), k)
    chosen = []
    for chunk in chunks:  # sharpest photo in each evenly spaced window
        scores = [(sharpness(scan.images_dir / imgs[j].name), j) for j in chunk]
        best_score, best = max(scores)
        chosen.append({"image_id": imgs[best].id, "name": imgs[best].name,
                       "sharpness": round(best_score, 1)})
    save_json(scan.out / "keyframes.json", chosen)
    log(f"{len(chosen)} keyframes chosen from {len(imgs)} registered photos")


def sam_file(name: str) -> str:
    """Where the model is kept, and downloaded to on first use: one place, wherever this is started."""
    return name if Path(name).name != name else str(Path(__file__).resolve().parent.parent / name)


def full_size(raw: np.ndarray | None, W: int, H: int) -> np.ndarray:
    """SAM's masks at the size of the photo. A photo of a bare wall may have none at all."""
    if raw is None or not len(raw):
        return np.zeros((0, H, W), bool)
    if raw.shape[1:] != (H, W):
        raw = np.stack([np.asarray(PILImage.fromarray(m).resize((W, H), PILImage.NEAREST)) for m in raw])
    return raw


def stage_segment(scan: Scan, args) -> None:
    from ultralytics import SAM

    import torch

    sam = SAM(sam_file(args.sam_model))
    # FP16 on a GPU: about 2x faster, same masks (IoU >= 0.995 against FP32 on the demo frames)
    quantize = 16 if args.precision == "fp16" and torch.cuda.is_available() else 32
    masks_dir = scan.out / "masks"
    masks_dir.mkdir(exist_ok=True)
    scan.debug.mkdir(exist_ok=True)
    table = []
    rng = np.random.default_rng(0)

    for kf_index, kf in enumerate(scan.keyframes()):
        path = scan.images_dir / kf["name"]
        image = PILImage.open(path).convert("RGB")
        W, H = image.size
        result = sam(str(path), verbose=False, quantize=quantize)[0]
        raw = full_size(None if result.masks is None else result.masks.data.cpu().numpy() > 0.5, W, H)
        areas = raw.mean(axis=(1, 2))
        keep = (areas >= args.min_area) & (areas <= args.max_area)
        raw, areas = raw[keep], areas[keep]

        # Give every pixel to ONE mask. "large" = whole objects win over their parts.
        order = np.argsort(areas if args.prefer == "large" else -areas)
        label = np.full((H, W), -1, np.int16)
        for m in order:
            label[raw[m]] = m
        entries = []
        for m in range(len(raw)):
            pix = label == m
            area = pix.mean()
            if area < args.min_area:
                label[pix] = -1
                continue
            ys, xs = np.nonzero(pix)
            entries.append({"keyframe": kf_index, "image": kf["name"], "label": int(m),
                            "area": round(float(area), 5),
                            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]})
        np.savez_compressed(masks_dir / f"{Path(kf['name']).stem}.npz", label=label)
        table.extend(entries)

        # Debug overlay: every mask in a random colour.
        colours = rng.integers(40, 255, size=(len(raw) + 1, 3))
        overlay = np.asarray(image, np.float32)
        has = label >= 0
        overlay[has] = 0.45 * overlay[has] + 0.55 * colours[label[has]]
        PILImage.fromarray(overlay.astype(np.uint8)).save(scan.debug / f"{Path(kf['name']).stem}_masks.jpg")
        log(f"{kf['name']}: {len(entries)} masks")

    save_json(scan.out / "masks.json", table)
    log(f"{len(table)} masks over {len(scan.keyframes())} keyframes")


def mask_crop(image: PILImage.Image, label: np.ndarray, entry: dict, pad: float = 0.1) -> PILImage.Image:
    """Crop around the mask; grey out what's outside it so SigLIP looks at the object only."""
    x0, y0, x1, y1 = entry["bbox"]
    W, H = image.size
    p = max(8, int(pad * max(x1 - x0, y1 - y0)))
    x0, y0, x1, y1 = max(0, x0 - p), max(0, y0 - p), min(W, x1 + p), min(H, y1 + p)
    crop = np.asarray(image, np.float32)[y0:y1, x0:x1].copy()
    outside = label[y0:y1, x0:x1] != entry["label"]
    crop[outside] = 0.25 * crop[outside] + 0.75 * 128  # mostly grey, a hint of context
    return PILImage.fromarray(crop.astype(np.uint8))


def photo_crop(image: PILImage.Image, entry: dict, pad: float = 0.25) -> PILImage.Image:
    """The same place in the photo, nothing greyed out: what is around a thing helps to name it."""
    x0, y0, x1, y1 = entry["bbox"]
    p = max(8, int(pad * max(x1 - x0, y1 - y0)))
    return image.crop((max(0, x0 - p), max(0, y0 - p), min(image.width, x1 + p), min(image.height, y1 + p)))


def name_things(scan: Scan, objects: list[dict], embeddings: list[np.ndarray], table: list[dict], siglip, args) -> None:
    """Choose the name of everything that is not a piece of the room (labels.name_of)."""
    from semantic import THINGS, name_of

    things = [k for k, o in enumerate(objects) if not o["structure"] or o.get("unsure")]
    masks = sorted({m for k in things for m in objects[k]["masks"]}, key=lambda m: table[m]["image"])
    if not masks:
        return
    crops, name, image = [], None, None
    for m in masks:
        if table[m]["image"] != name:
            name = table[m]["image"]
            image = PILImage.open(scan.images_dir / name).convert("RGB")
        crops.append(photo_crop(image, table[m]))
    row = {m: k for k, m in enumerate(masks)}
    photos = siglip.embed_images(crops, batch_size=args.batch_size)
    words = siglip.embed_texts([f"a photo of a {w}." for w in THINGS])
    for k in things:
        objects[k]["label"] = name_of(embeddings[k], photos[[row[m] for m in objects[k]["masks"]]].mean(axis=0), words)


def stage_embed(scan: Scan, args) -> None:
    from semantic import Siglip

    table = load_json(scan.out / "masks.json")
    siglip = Siglip(args.siglip_model)
    crops, cache = [], {}
    for entry in table:
        name = entry["image"]
        if name not in cache:
            cache = {name: (PILImage.open(scan.images_dir / name).convert("RGB"),
                            np.load(scan.out / "masks" / f"{Path(name).stem}.npz")["label"])}
        image, label = cache[name]
        crops.append(mask_crop(image, label, entry))
    emb = siglip.embed_images(crops, batch_size=args.batch_size)
    np.save(scan.out / "mask_embeddings.npy", emb.astype(np.float32))
    log(f"embedded {len(emb)} masks -> {emb.shape[1]}-d vectors on {siglip.device}")


def visible_splats(X: np.ndarray, image, camera, cell: int, tol_rel: float, tol_abs: float):
    """Indices + pixel coords of splats that are in front of the camera AND not hidden.

    Occlusion test with a coarse depth buffer: per cell x cell pixel block keep the nearest
    depth; a splat counts as visible if it's within tolerance of that nearest depth.
    """
    u, v, z = project(X, image, camera)
    W, H = camera.width, camera.height
    inside = np.nonzero((z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H))[0]
    u, v, z = u[inside], v[inside], z[inside]
    cw, ch = (W + cell - 1) // cell, (H + cell - 1) // cell
    cu, cv = (u // cell).astype(int), (v // cell).astype(int)
    depth = np.full((ch, cw), np.inf)
    np.minimum.at(depth, (cv, cu), z)
    front = z <= depth[cv, cu] * (1 + tol_rel) + tol_abs
    return inside[front], u[front].astype(int), v[front].astype(int), z[front]


def stage_lift(scan: Scan, args) -> None:
    X = read_splat_centers(scan.ply)
    table = load_json(scan.out / "masks.json")
    # (keyframe, label) -> global mask index
    lookup = {(e["keyframe"], e["label"]): i for i, e in enumerate(table)}
    rows, cols = [], []
    visible_count = np.zeros(len(X), np.int32)  # in how many keyframes each splat is visible
    scan.debug.mkdir(exist_ok=True)

    for kf_index, kf in enumerate(scan.keyframes()):
        image, camera = scan.image_by_name(kf["name"])
        label = np.load(scan.out / "masks" / f"{Path(kf['name']).stem}.npz")["label"]
        if label.shape != (camera.height, camera.width):
            sys.exit(f"[index] {kf['name']} is {label.shape[::-1]} but the camera says "
                     f"{camera.width}x{camera.height}. Use the undistorted colmap/images.")
        idx, u, v, z = visible_splats(X, image, camera, args.depth_cell, args.depth_tol, args.depth_tol_abs)
        visible_count[idx] += 1
        hit = label[v, u]
        for lab in np.unique(hit[hit >= 0]):
            m = lookup.get((kf_index, int(lab)))
            if m is not None:
                sel = idx[hit == lab]
                rows.append(np.full(len(sel), m, np.int32))
                cols.append(sel.astype(np.int32))

        if args.debug:  # dots on the photo: they must sit exactly on the objects
            photo = PILImage.open(scan.images_dir / kf["name"]).convert("RGB")
            draw = ImageDraw.Draw(photo)
            pick = np.random.default_rng(0).choice(len(u), size=min(4000, len(u)), replace=False)
            zn = (z[pick] - z.min()) / max(1e-6, np.ptp(z))
            for x_, y_, d in zip(u[pick], v[pick], zn):
                draw.point((int(x_), int(y_)), fill=(int(255 * (1 - d)), 60, int(255 * d)))
            photo.save(scan.debug / f"{Path(kf['name']).stem}_proj.jpg")

    rows = np.concatenate(rows) if rows else np.zeros(0, np.int32)
    cols = np.concatenate(cols) if cols else np.zeros(0, np.int32)
    np.savez_compressed(scan.out / "mask_splats.npz", rows=rows, cols=cols, visible_count=visible_count,
                        num_masks=len(table), num_splats=len(X))
    log(f"{len(rows)} splat->mask votes from {len(scan.keyframes())} keyframes, {len(X)} splats")


def stage_group(scan: Scan, args) -> None:
    from scipy import sparse

    from semantic import (NAMES, SMALLEST, SPECK, STRUCTURE_LABELS, VOCABULARY, Siglip, is_thing, may_be_speck,
                          may_be_thing)

    table = load_json(scan.out / "masks.json")
    E = np.load(scan.out / "mask_embeddings.npy")
    data = np.load(scan.out / "mask_splats.npz")
    M, N = int(data["num_masks"]), int(data["num_splats"])
    A = sparse.csr_matrix((np.ones(len(data["rows"]), np.float32), (data["rows"], data["cols"])), shape=(M, N))
    A.data[:] = 1  # duplicates -> 1
    size = np.asarray(A.sum(axis=1)).ravel()
    visible_count = data["visible_count"]

    # Pairwise splat overlap + meaning similarity.
    #   iou: shared / union -- a mask that covers TWO objects can't chain them together
    #   min: shared / smaller set -- more forgiving for partial views, but can over-merge
    inter = (A @ A.T).toarray()
    if args.merge_metric == "iou":
        overlap = inter / np.maximum(1, size[:, None] + size[None, :] - inter)
    else:
        overlap = inter / np.maximum(1, np.minimum(size[:, None], size[None, :]))
    cos = E @ E.T
    frame = np.array([e["keyframe"] for e in table])
    double = covers_two(inter, size, frame)
    if double.any():
        log(f"{double.sum()} masks left out: other photos show two things there")
        A = sparse.diags((~double).astype(np.float32)) @ A  # they vote for no object either
    same_frame = frame[:, None] == frame[None, :]
    link = (overlap > args.merge_overlap) & (cos > args.merge_cos) & ~same_frame
    link &= ~(double[:, None] | double[None, :])
    link &= (size[:, None] >= args.min_mask_splats) & (size[None, :] >= args.min_mask_splats)

    # Union-find: masks linked directly or through others become one object.
    parent = list(range(M))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in zip(*np.nonzero(np.triu(link, 1))):
        parent[find(i)] = find(j)
    roots = np.array([find(i) for i in range(M)])
    _, group = np.unique(roots, return_inverse=True)
    G = sparse.csr_matrix((np.ones(M, np.float32), (group, np.arange(M))))

    # Every splat goes to the object it was voted into most often (needs >= min_views votes).
    V = (G @ A).tocsc()
    votes = np.asarray(V.max(axis=0).todense()).ravel()
    assign = np.asarray(V.argmax(axis=0)).ravel().astype(np.int32)
    assign[votes < args.min_views] = -1
    # haze (big, nearly transparent splats in mid-air) shows through masks but is no object
    solid = solid_splats(read_ply_vertices(scan.ply))
    assign[~solid] = -1
    if (~solid).any():
        log(f"{(~solid).sum()} haze splats left out of objects ({(~solid).mean():.0%})")

    X = read_splat_centers(scan.ply)
    scene_diag = float(np.linalg.norm(np.percentile(X, 98, axis=0) - np.percentile(X, 2, axis=0)))
    siglip = Siglip(args.siglip_model)
    vocab = siglip.embed_texts([f"a photo of a {w}." for w in VOCABULARY])

    room = np.array([n in STRUCTURE_LABELS for n in NAMES])

    objects, embeddings, used = [], [], set()
    final = np.full(N, -1, np.int32)
    for g in range(G.shape[0]):
        members = np.nonzero(group == g)[0]
        splat_idx = np.nonzero(assign == g)[0]
        if len(splat_idx) < SMALLEST:
            continue
        # Core splats only: when you can see a real part of the object, it is (almost) always
        # inside the object's mask. Neighbours that leaked in (floor next to a cube) are not.
        ratio = votes[splat_idx] / np.maximum(1, visible_count[splat_idx])
        splat_idx = splat_idx[ratio >= args.core_ratio]
        if len(splat_idx) < SMALLEST:
            continue
        P = X[splat_idx]
        lo, hi = np.percentile(P, 5, axis=0), np.percentile(P, 95, axis=0)
        emb = E[members].mean(axis=0)
        emb /= np.linalg.norm(emb)
        likeness = vocab @ emb
        views = len({table[m]["keyframe"] for m in members})
        in_sight = float(np.median(visible_count[splat_idx]))
        ahead = float(likeness[~room].max() - likeness[room].max())
        sure = is_thing(len(splat_idx), views, in_sight, ahead, args.min_splats)
        if not sure and not may_be_thing(len(splat_idx), views, ahead):
            continue
        oid = len(objects)
        used.update(members.tolist())
        final[splat_idx] = oid
        label = NAMES[int(np.argmax(likeness))]
        objects.append({
            "id": oid,
            "label": label,
            "num_splats": int(len(splat_idx)),
            "num_masks": int(len(members)),
            "num_views": views,
            "masks": [int(m) for m in members],  # lets search score the best views
            "center": np.median(P, axis=0).round(4).tolist(),
            "bbox_min": lo.round(4).tolist(),
            "bbox_max": hi.round(4).tolist(),
            # very big objects are usually floor / walls, and so is anything labelled as such:
            # hidden from search by default, never a change
            "structure": bool(np.linalg.norm(hi - lo) > 0.6 * scene_diag
                              or label in STRUCTURE_LABELS or not sure),
        })
        if not sure:  # hidden as well, but diff_scans.py looks whether it went or came
            objects[-1]["unsure"] = True
        embeddings.append(emb)

    # What single photos show and no object came of. These have a list of splats of their own: some of
    # the splats may count as part of the desk they stand on.
    found = []
    for m in set(range(M)) - used:
        idx = A[m].indices[A[m].data > 0]
        idx = idx[solid[idx]]
        if len(idx) < SPECK:
            continue
        idx = np.sort(idx[core(X[idx])])
        likeness = vocab @ E[m]
        if may_be_speck(len(idx), reach(X[idx]) / scene_diag, likeness[~room].max() - likeness[room].max()):
            found.append((m, idx))
    centers = np.array([np.median(X[idx], axis=0) for _, idx in found]).reshape(-1, 3)
    for g in same_specks(centers, np.array([reach(X[idx]) for _, idx in found]), E[[m for m, _ in found]], args.merge_cos):
        members = [found[k][0] for k in g]
        idx = np.unique(np.concatenate([found[k][1] for k in g]))
        emb = E[members].mean(axis=0)
        emb /= np.linalg.norm(emb)
        lo, hi = np.percentile(X[idx], 5, axis=0), np.percentile(X[idx], 95, axis=0)
        objects.append({"id": len(objects), "label": NAMES[int(np.argmax(vocab @ emb))], "num_splats": len(idx),
                        "num_masks": len(members), "num_views": len({table[m]["keyframe"] for m in members}),
                        "masks": [int(m) for m in members], "center": np.median(X[idx], axis=0).round(4).tolist(),
                        "bbox_min": lo.round(4).tolist(), "bbox_max": hi.round(4).tolist(),
                        "structure": True, "unsure": True, "splats": idx.tolist()})
        embeddings.append(emb)

    name_things(scan, objects, embeddings, table, siglip, args)
    np.save(scan.out / "object_embeddings.npy", np.array(embeddings, np.float32).reshape(len(objects), -1))
    np.save(scan.out / "splat_object_ids.npy", final)
    save_json(scan.out / "objects.json", {"scan": scan.dir.name, "num_splats": N, "objects": objects})
    known = [o for o in objects if not o.get("unsure")]
    log(f"{M} masks -> {len(known)} objects; {int((final >= 0).sum())}/{N} splats labelled"
        + (f"; {len(objects) - len(known)} more may be something" if len(known) < len(objects) else ""))
    for o in sorted(known, key=lambda o: -o["num_splats"])[:12]:
        tag = " (structure)" if o["structure"] else ""
        log(f"  #{o['id']:<3} {o['label']:<14} {o['num_splats']:>7} splats  {o['num_views']} views{tag}")


# ---------------------------------------------------------------- main

def main() -> int:
    p = argparse.ArgumentParser(description="Index a snapshot: find objects and make them searchable",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--name", required=True, help="snapshot name in data/scans/")
    p.add_argument("--from-step", choices=STAGES, default=STAGES[0])
    p.add_argument("--only", choices=STAGES, help="run just this stage")
    p.add_argument("--debug", action="store_true", help="save projection overlays (lift stage)")
    g = p.add_argument_group("keyframes / segment")
    # 20 of 73 left two seconds between them: two pillows and a bottle, in view for a moment, were
    # not found, and nobody could miss them later
    g.add_argument("--keyframes", type=int, default=40, help="photos to look for things in")
    g.add_argument("--sam-model", default="sam2.1_t.pt", help="sam2.1_t/s/b/l.pt (t fits 4 GB GPUs)")
    g.add_argument("--min-area", type=float, default=0.0005,  # a mug across the room is about 0.001
                   help="drop masks smaller than this image fraction (default %(default)s)")
    g.add_argument("--max-area", type=float, default=0.5, help="drop masks bigger than this (walls/floor)")
    g.add_argument("--prefer", choices=["large", "small"], default="large", help="whole objects or parts")
    g.add_argument("--precision", choices=["fp16", "fp32"], default="fp16",
                   help="SAM precision on a GPU (fp16: about 2x faster, same masks)")
    g = p.add_argument_group("embed")
    g.add_argument("--siglip-model", default="google/siglip2-base-patch16-224")
    g.add_argument("--batch-size", type=int, default=16)
    g = p.add_argument_group("lift / group")
    g.add_argument("--depth-cell", type=int, default=4, help="depth-buffer cell size in pixels")
    g.add_argument("--depth-tol", type=float, default=0.03, help="relative depth tolerance")
    g.add_argument("--depth-tol-abs", type=float, default=0.02, help="absolute depth tolerance (scene units)")
    g.add_argument("--merge-metric", choices=["iou", "min"], default="iou", help="how splat overlap is measured")
    g.add_argument("--merge-overlap", type=float, default=0.3, help="splat overlap needed to merge two masks")
    g.add_argument("--merge-cos", type=float, default=0.7, help="embedding similarity to merge two masks")
    g.add_argument("--min-mask-splats", type=int, default=30)
    g.add_argument("--min-views", type=int, default=2, help="votes a splat needs to join an object")
    g.add_argument("--min-splats", type=int, default=150, help="fewer splats need more evidence (labels.py)")
    g.add_argument("--core-ratio", type=float, default=0.5,
                   help="keep splats that are inside the object's mask in at least this share "
                        "of the views where they are visible")
    args = p.parse_args()

    scan = Scan(args.name)
    stages = [args.only] if args.only else STAGES[STAGES.index(args.from_step):]
    funcs = {"keyframes": stage_keyframes, "segment": stage_segment, "embed": stage_embed,
             "lift": stage_lift, "group": stage_group}
    for stage in stages:
        log(f"== {stage} ==")
        t0 = time.perf_counter()
        funcs[stage](scan, args)
        log(f"{stage} done in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
