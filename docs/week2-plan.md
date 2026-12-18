# Week 2 — find objects and search them by meaning, in 3D

**Goal by Sunday:** type *"charger"* in the viewer → the camera flies to it and a box lights up
around it in your 3D room.

> **Reference implementation is in the repo.** The code for every day below already exists:
> `pipeline/index_scan.py` (Days 2–5), `pipeline/semantic.py` (SigLIP), `pipeline/colmap_io.py`
> (camera math), `pipeline/server.py` + `viewer/src/main.ts` (Day 6), `pipeline/eval_search.py` (Day 7).
> Best way to learn: read the day's section, try writing it yourself, then compare with the
> reference and run it.
>
> **No real scan yet?** Test everything on the synthetic room, which comes with rendered photos
> and camera poses:
>
> ```powershell
> uv sync
> uv run pipeline/make_test_scene.py --variant before
> uv run pipeline/render_test_views.py --name test_before
> uv run pipeline/index_scan.py --name test_before --debug
> uv run pipeline/eval_search.py --name test_before
> ```

**Needs:** one real scan from Week 1 (`data/scans/scan_001` with `colmap/` + `scene.ply`).
No scan yet? Use a public scene with COLMAP data (e.g. the *room* / *counter* / *kitchen*
scenes of the Mip-NeRF 360 dataset), then train it with Brush as in Week 1.

## The big idea (no training needed)

You already have **photos + exact camera positions** (COLMAP) and **3D splats** (Brush).
So you can do the hard AI work in **2D**, where models are great, and then **lift** it to 3D:

```
keyframes ──► SAM 2.1: cut out every object (masks) ──► SigLIP 2: "meaning code" per mask
                                                                │
splat centres ──► project into each photo (camera math) ──► each splat votes for the masks it lands in
                                                                │
                          group masks that share splats across photos ──► 3D objects + embeddings
                                                                │
"charger" ──► SigLIP 2 text embedding ──► most similar 3D object ──► box + fly-to in the viewer
```

This "segment in 2D, lift to 3D" recipe is how research systems like OpenMask3D and
ConceptGraphs work. You're building a lean version of it on your own scans.

## Output of the week

```
data/scans/scan_001/semantic/
├── keyframes.json        which photos were used
├── masks/                SAM masks per keyframe (.npz)
├── mask_embeddings.npy   one SigLIP vector per mask
├── splat_object_ids.npy  for every splat in scene.ply: its object id (-1 = none)
└── objects.json          id, label guess, splat count, bbox_min, bbox_max
```

| Day | Task | Done when |
|---|---|---|
| 1 | ML setup + play with embeddings | SigLIP picks the right frame for "a chair" |
| 2 | 2D segmentation with SAM 2.1 | Coloured mask overlays saved for ~20 keyframes |
| 3 | Embed every mask | 2D search: "charger" returns the right crop |
| 4 | **Project splats into photos (camera math)** | Splat dots drawn on a photo line up with the real objects |
| 5 | Group masks into 3D objects | `objects.json` with sensible object sizes |
| 6 | Search server + viewer search box | Typing a word highlights the object in 3D |
| 7 | Measure accuracy, record GIF, devlog | Top-1 / top-3 hit rate on 10 queries written down |

---

## Day 1 — ML setup + what an embedding is

The ML dependencies live in `pyproject.toml` at the repo root (scan.py stays dependency-free):

```toml
[project]
name = "spacediff"
requires-python = ">=3.11"
dependencies = [
  "numpy", "pillow", "scipy", "torch", "torchvision", "transformers",
  "sentencepiece", "protobuf", "ultralytics", "fastapi", "uvicorn",
]

[tool.uv.sources]
torch = { index = "pytorch-cu128" }
torchvision = { index = "pytorch-cu128" }

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true
```

```powershell
uv sync          # Python 3.12 is pinned in .python-version
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Then write `pipeline/play_siglip.py`: embed 5 of your frames + 3 text queries, print the
similarity table.

```python
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

MODEL = "google/siglip2-base-patch16-224"
model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
proc = AutoProcessor.from_pretrained(MODEL)

images = [Image.open(p).convert("RGB") for p in paths]
texts = ["a chair", "a laptop", "a water bottle"]
with torch.no_grad():
    img = model.get_image_features(**proc(images=images, return_tensors="pt").to("cuda", torch.float16))
    txt = model.get_text_features(**proc(text=texts, padding="max_length", max_length=64,
                                         return_tensors="pt").to("cuda"))
img, txt = [torch.nn.functional.normalize(x.float(), dim=-1) for x in (img, txt)]
print(txt @ img.T)   # rows = texts, columns = images; highest = best match
```

**Learn:** an embedding is a list of numbers where *similar meaning = similar direction*.
Cosine similarity (dot product of normalised vectors) measures it.

## Day 2 — cut out every object with SAM 2.1

Write `pipeline/index_scan.py` with stages like scan.py (`keyframes → segment → embed → lift → group`).

- **keyframes:** pick ~20 evenly spaced images from `colmap/images/` (the *undistorted* ones —
  their camera model is a simple PINHOLE, which makes Day 4 easier). Skip blurry ones
  (variance of the Laplacian is a classic sharpness score).
- **segment:** SAM 2.1 "segment everything" mode, tiny model (fits 4 GB GPUs):

```python
from ultralytics import SAM
sam = SAM("sam2.1_t.pt")              # downloads once
res = sam(str(image_path))[0]         # no prompts = segment everything
masks = res.masks.data.cpu().numpy()  # (num_masks, H, W) booleans
```

Filter out tiny masks (< 0.2 % of the image) and huge ones (> 60 %, usually walls/floor).
Save an overlay PNG per keyframe so you can *see* what SAM found.

**Learn:** SAM doesn't know *what* things are, only *where* they are. Meaning comes tomorrow.

> Licence note: Ultralytics is AGPL — fine for learning. If SpaceDiff becomes a product,
> switch to Meta's own `sam2` package (Apache 2.0).

## Day 3 — give every mask a meaning code

For each mask: crop its bounding box (+10 % padding), grey out pixels outside the mask, embed
the crop with SigLIP 2. Store all vectors in `mask_embeddings.npy` and a table of
`(keyframe, mask_index, bbox)` next to it.

Build a 2D search first: text → most similar mask → show the crop. If "charger" returns a
cable, try prompt templates like `"a photo of a {query}"` and average several.

**Learn:** crop strategy matters a lot (tight crop vs. context). Try both and note the difference.

## Day 4 — the camera math (the key concept of the week)

Every splat centre is a 3D point **X** in COLMAP's world. To find where it appears in a photo:

```
X_cam = R · X + t                 world → camera  (R from the image's quaternion, t its translation)
u = fx · X_cam.x / X_cam.z + cx   camera → pixel  (pinhole model)
v = fy · X_cam.y / X_cam.z + cy
```

The repo has a small reader for COLMAP's binary files in `pipeline/colmap_io.py`
(read it: the file format is simple), and a .ply reader in `pipeline/splat_io.py`:

```python
import numpy as np
from colmap_io import read_model, qvec2rotmat
from splat_io import read_splat_centers

cameras, images = read_model(scan / "colmap/sparse/0")
X = read_splat_centers(scan / "scene.ply")                # (N, 3) splat centres

img = next(i for i in images.values() if i.name == keyframe_name)
cam = cameras[img.camera_id]
fx, fy, cx, cy = cam.intrinsics()                         # PINHOLE
Xc = X @ qvec2rotmat(img.qvec).T + img.tvec
z = Xc[:, 2]
u = fx * Xc[:, 0] / z + cx
v_ = fy * Xc[:, 1] / z + cy
inside = (z > 0) & (u >= 0) & (u < cam.width) & (v_ >= 0) & (v_ < cam.height)
```

**Occlusion:** splats *behind* the sofa also land on the sofa's pixels. Fix with a coarse
depth buffer — keep only splats near the closest depth at their pixel:

```python
S = 4                                                     # 4×4 pixel cells
iu = np.clip((u[inside] / S).astype(int), 0, cam.width // S - 1)
iv = np.clip((v_[inside] / S).astype(int), 0, cam.height // S - 1)
depth = np.full((cam.height // S, cam.width // S), np.inf)
np.minimum.at(depth, (iv, iu), z[inside])
front = z[inside] <= depth[iv, iu] * 1.05                # within 5 % of the nearest
```

✅ **Sanity check (do not skip):** draw the projected `front` splats as dots on the photo.
They must sit exactly on the objects. If they're shifted or mirrored, your R/t or
intrinsics are wrong — fix this before going on. Also check that the keyframe's image size
matches `cam.width × cam.height`.

Then: every front splat that lands inside mask *m* gets a vote for *m*.

## Day 5 — from 2D masks to 3D objects

The same mug appears as different masks in different photos. Merge them:

1. For each mask, its **splat set** = splats that voted for it.
2. Two masks (from different keyframes) are the same object if their splat sets overlap a lot
   (IoU > 0.3 is a good start) **and** their embeddings are similar (cosine > 0.7).
3. Merge with **union-find**. Each group = one 3D object.
4. Object embedding = normalised mean of its masks' embeddings.
   Each splat gets the object it voted for most → `splat_object_ids.npy`.
5. `objects.json`: id, splat count, `bbox_min` / `bbox_max` (use 5th/95th percentiles of
   the splat positions, not min/max — stray splats would make huge boxes).

Drop objects with < 200 splats. Print the 10 biggest objects with their best-matching word
from a small vocabulary (chair, table, laptop, bottle, bag, book, lamp, plant, cup, phone…).

**Learn:** multi-view consistency — one photo can lie, many photos rarely agree on a lie.

## Day 6 — search from the viewer

`pipeline/server.py` (FastAPI) loads SigLIP once and serves:

```
GET /api/search?scan=scan_001&q=charger
→ {"results": [{"id": 7, "score": 0.31, "bbox_min": [...], "bbox_max": [...]}, ...]}
```

Run it: `uv run uvicorn server:app --app-dir pipeline --port 8000`

Viewer — add the proxy in `viewer/vite.config.ts`:

```ts
server: { port: 5173, proxy: { "/api": "http://localhost:8000" } },
```

Add a search box to `index.html`, and in `main.ts`:

```ts
const res = await fetch(`/api/search?scan=${scanName}&q=${encodeURIComponent(query)}`);
const best = (await res.json()).results[0];
const box = new THREE.Box3(new THREE.Vector3(...best.bbox_min), new THREE.Vector3(...best.bbox_max));
const helper = new THREE.Box3Helper(box, 0xffcc00);
current!.add(helper);   // child of the splat → follows Flip automatically
// then fly the camera: move controls.target to the box centre (convert with current.localToWorld)
```

Stretch: instead of a box, tint the object's splats using `splat_object_ids.npy`
(see Spark's docs on splat editing / colour modifiers).

## Day 7 — measure it, show it

1. Write 10 queries for objects you know are in your scan in `docs/eval-queries.md`
   (e.g. "laptop", "black backpack", "water bottle").
2. For each: is the right object **top-1**? In the **top-3**? Record both numbers.
   This is your first real metric — the resume line gets a number.
3. Record a GIF: type a word → camera flies → box appears. Put it in the README.
4. Devlog + post: "Week 2 of SpaceDiff: I can search my room in 3D with words."

## Troubleshooting

| Problem | Fix |
|---|---|
| CUDA out of memory | SAM tiny model, resize keyframes to max 1024 px, embed crops in batches of 16 |
| `torch.cuda.is_available()` is False | You installed the CPU wheel — check the `pytorch-cu128` index in pyproject |
| Dots don't line up on Day 4 | Use images from `colmap/images` (undistorted) with the PINHOLE intrinsics, not `input/` |
| Every query returns the floor/wall | Filter masks > 60 % of the image; drop the biggest objects |
| One object split into many | Lower the IoU threshold or add more keyframes |
| Two objects merged | Raise the cosine threshold |

## Commit as you go

One commit per finished day, e.g.
`feat(semantic): add keyframe selection + SAM segmentation`,
`feat(semantic): lift masks to 3D splats with depth test`,
`feat(viewer): text search with 3D highlight`.

**Next week (the unique part):** align two scans of the same room and diff them —
moved / added / removed objects, scored against the ground truth in `test_before` / `test_after`
and your Day-7 real rescan.
