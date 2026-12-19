# Week 3: align two snapshots and diff them

**Goal by Sunday:** scan your room, move your mug, rescan. SpaceDiff says
*"mug moved 1.2 m"*, draws an arrow from the old spot to the new one, and marks what was
**added** (green) and **removed** (red), all in the 3D viewer.

This is the part nobody else has built as a product. Weeks 1–2 gave you snapshots and searchable
3D objects; this week turns them into **git diff for rooms**.

> **Reference implementation is in the repo.** `pipeline/scramble_scan.py` (Day 1),
> `pipeline/align.py` (Days 2–3), `pipeline/diff_scans.py` (Days 4–5), `pipeline/server.py` +
> `viewer/src/main.ts` (Day 6), `pipeline/eval_diff.py` (Day 7), helpers in `pipeline/sim3.py`.
> Read the day, try it yourself, then compare. Two things changed from this plan while building it:
>
> - **Coarse step:** FPFH + RANSAC alone failed on the synthetic room (a uniform flat floor has no
>   distinctive features). `align.py` adds a brute-force sweep: the 24 principal-axis alignments, each
>   rotated in 15° steps around every axis, about 670 guesses, scored by how many points land next
>   to a point of the same colour.
> - **ICP pairs by colour too** (nearest neighbour in xyz + w·rgb). Plain ICP couldn't fix even 10°
>   on a flat floor; colour-aware ICP fixes about 20°, hence the 15° sweep.
>
> Matching also gained a colour gate: whole-object SigLIP embeddings of different small objects
> scored 0.83–0.95, so the median splat colour must match too.

**Needs:** two indexed snapshots of the same room (`index_scan.py` done on both).
No second real scan yet? Everything below works on the synthetic pair `test_before` /
`test_after`, whose ground truth is in their `meta.json`: the red cube **moved**, the green ball was
**removed** and a yellow cube was **added**.

## The big idea

Two scans of the same room don't share coordinates. COLMAP picks a **new origin, rotation and
scale** every time you run it (the "gauge freedom"), so `(1, 0, 2)` in scan A and `(1, 0, 2)` in
scan B are unrelated places. Diffing has two halves:

```
            ┌────────────── 1. ALIGN (geometry) ──────────────┐
scan B ───► │ coarse: FPFH features + RANSAC  ──►  fine: ICP  │ ──► B in A's coordinates
            │   (works from any start)         (trims changes)│      (scale s, rotation R, shift t)
            └─────────────────────────────────────────────────┘
                                   │
            ┌────────────── 2. DIFF (objects) ────────────────┐
objects A ─►│ match by meaning (SigLIP) + place (Hungarian)   │
objects B ─►│ matched & far apart ─► MOVED                    │ ──► diff.json ──► viewer
            │ only in A, region now empty ─► REMOVED          │
            │ only in B, region was empty  ─► ADDED           │
            └─────────────────────────────────────────────────┘
```

The one transform that maps B onto A is a **similarity transform** (7 numbers: 1 scale,
3 rotation, 3 translation):

$$
\mathbf{x}_A = s\,R\,\mathbf{x}_B + \mathbf{t}
$$

Moved objects are the hard part: they're *wrong* for alignment (they'd drag the room towards
them), yet they're exactly what you want to find. The trick is **robust** alignment, which fits the
static 80 % of the room and ignores the rest.

## Output of the week

```
data/scans/test_after/diff/test_before/
├── align.json      s, R, t (B → A), ICP fitness + inlier RMSE, how it was found
├── diff.json       every change: type, label, boxes in A's frame, distance, confidence
└── debug/          aligned point clouds (.ply) + top-down change map (.png)
```

| Day | Task | Done when |
|---|---|---|
| 1 | Make a fair test: scramble a scan's coordinates | `test_after_scrambled` exists with a known secret transform |
| 2 | Coarse alignment: FPFH + RANSAC | Recovers the secret rotation within ~5° |
| 3 | **Fine alignment: trimmed ICP with scale** (key concept) | Rotation < 1°, scale < 1 %, shift < 1 % of room size |
| 4 | Match objects between scans | Red cube in A paired with red cube in B; blue box unchanged |
| 5 | Verify with geometry: moved / added / removed / not scanned | `diff.json` has exactly the 3 true changes |
| 6 | Diff mode in the viewer | Arrows and coloured boxes over a before/after crossfade |
| 7 | Measure, real rescan, GIF, devlog | Alignment error + change precision/recall written down |

Add one dependency first:

```powershell
uv add "open3d>=0.19"
```

---

## Day 1: make a fair test

`test_before` and `test_after` were generated in the **same** coordinates, so diffing them now
would be cheating. Write `pipeline/scramble_scan.py`, which copies a scan and applies a random
similarity transform to **both** `scene.ply` and the COLMAP cameras:

```powershell
uv run pipeline/scramble_scan.py --name test_after --out test_after_scrambled --seed 1
uv run pipeline/index_scan.py --name test_after_scrambled --from-step lift
```

- Random yaw from 0–360°, a small tilt (±10°), shift ±2, scale between 0.5 and 2.
- Splats: transform positions; multiply `scale_*` by *s* (log-space: add `log s`); rotate the
  splat quaternions by *R*.
- Cameras: a camera with world→camera pose $(R_c, t_c)$ becomes
  $R_c' = R_c R^\top$, $t_c' = s\,t_c - R_c' \mathbf{t}$. Check it with Week 2's projection test:
  splat dots must still land on the same pixels.
- Save the true transform as `scramble` in the new scan's `meta.json`. The aligner must
  **not** read it; only the eval does.
- Copy `semantic/masks*` and `mask_embeddings.npy` so you only re-run `lift` + `group`.

**Learn:** rotation matrices vs quaternions, why a similarity transform keeps shapes but not sizes,
and why COLMAP has no idea how big your room is.

## Day 2: coarse alignment (works from any starting pose)

ICP (Day 3) only works if the scans already roughly overlap. First get close with **features**:

1. Take splat centres, drop see-through splats (opacity < 0.2), and downsample with a voxel grid
   (~2 % of the room's size).
2. **Normalise scale first**, because FPFH isn't scale-invariant: divide each cloud by its robust size,
   e.g. the distance between the 5th and 95th percentile corners. Undo it at the end.
3. Compute **FPFH** descriptors (a 33-number histogram of the surface shape around each point).
4. `open3d.pipelines.registration.registration_ransac_based_on_feature_matching`: pick 3 random
   feature matches, fit a transform, count how many points agree, repeat 100 000 times, keep the best.

Done when the recovered rotation is within ~5° of the secret one. Save a debug `.ply` with
A in grey and aligned B in orange; open it in the viewer or Brush and look at it.

**Learn:** RANSAC (fit to a random minimal sample, keep the fit most points agree with), local
shape descriptors, and why a symmetric empty room is a nightmare (add furniture!).

> **Real scans, upgrade path:** with COLMAP installed you can instead register B's keyframes into
> A's sparse model (`colmap image_registrator`). Then fit B's own camera centres onto the same
> cameras' centres in A's frame with Umeyama (below). Photos match more reliably than shapes on
> plain walls.

## Day 3: fine alignment, trimmed ICP with scale (the key concept)

**Umeyama** gives the best $s, R, \mathbf{t}$ for point pairs you already know. Write it yourself,
it's 12 lines:

```python
def umeyama(src, dst):
    """s, R, t minimising |dst - (s R src + t)|^2 over corresponding rows."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1                      # no reflections
    R = U @ S @ Vt
    s = (D * np.diag(S)).sum() / ((xs ** 2).sum() / len(src))
    t = mu_d - s * R @ mu_s
    return s, R, t
```

**ICP** guesses the pairs (each B point ↔ its nearest A point), solves Umeyama, moves B and
repeats. **Trimmed** ICP throws away the worst 30 % of pairs each round. Those are mostly the
objects that moved, so they can't pull the room off:

```python
tree = cKDTree(A)
for _ in range(300):
    Bt = s * B @ R.T + t
    dist, idx = tree.query(Bt)
    keep = dist <= np.quantile(dist, 0.7)
    ds, dR, dt = umeyama(Bt[keep], A[idx[keep]])
    s, R, t = ds * s, dR @ R, ds * dR @ t + dt      # compose the update
    if abs(ds - 1) < 1e-5 and np.allclose(dR, np.eye(3), atol=1e-5):
        break
```

Expect it to be **slow but exact**: on a test room (floor, two walls, a box, a moved cube; start
5° and 8 % off) this loop reaches the true scale, rotation and shift to 4 decimals in ~290
iterations, because pairs slide along flat walls only a little each round. Run it coarse-to-fine
(voxel 2 % → 1 % → 0.5 %) so the slow part happens on few points. Point-to-plane ICP converges
in far fewer rounds: try it as a stretch, and use Open3D's `registration_icp` with
`TransformationEstimationPointToPoint(with_scaling=True)` to check your answer. Write `align.json` with s, R, t, the
**fitness** (share of points with a partner within 1 %) and the inlier RMSE.

Done when, on the scrambled pair: rotation error < 1°, scale error < 1 %, translation error
< 1 % of the room's diagonal. Rotation error is $\arccos\big((\operatorname{tr}(R_{est}^\top R_{true}) - 1)/2\big)$.

**Learn:** least squares with SVD, KD-trees, robust estimation, local minima.

## Day 4: match objects between the two scans

Transform every B object into A's frame (centre: apply s, R, t; box: transform all 8 corners,
then take the min/max). Skip `structure` objects (walls, floor). Then match:

```python
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

sim  = EA @ EB.T                                   # meaning (SigLIP, already normalised)
dist = cdist(cA, cB) / room_diag                   # place, in room-sizes
cost = (1 - sim) + 0.2 * np.minimum(dist, 1)       # place only breaks ties (two identical mugs)
cost[sim < 0.8] = 1e3                              # never pair a mug with a chair
cost[size_ratio(A, B) > 2] = 1e3                   # ...or a mug with a sofa-sized blob
rows, cols = linear_sum_assignment(cost)
pairs = [(i, j) for i, j in zip(rows, cols) if cost[i, j] < 1e3]
```

- Matched and centres more than `max(0.5 × object size, 3 % of room)` apart: **moved** candidate.
- Matched and close: **unchanged**.
- Unmatched in A: **removed** candidate. Unmatched in B: **added** candidate.

Done when the red cube pairs with the red cube, the blue box comes out unchanged, and the green ball
and the yellow cube are left unmatched.

**Learn:** the assignment problem and the Hungarian algorithm (O(n³), optimal; greedy isn't).

## Day 5: verify with geometry ("is it really gone?")

Segmentation can miss an object, and a miss looks exactly like "removed". So check the space itself:

1. **Occupancy:** count B's splats (aligned) inside A's box for a removed candidate. If B has
   < 20 % of A's count there, it's really empty: **removed**. If it's still full, SAM just missed it in
   scan B, so drop the change. Do the same, reversed, for **added**.
2. **Was it even scanned?** Project the box centre into B's cameras (Week 2 math, with B's poses
   moved into A's frame). If no B camera saw that spot, the answer is **not scanned**, not
   "removed". Honest uncertainty is a feature.
3. **Confidence** = embedding similarity × occupancy contrast. Sort changes by it.
4. Write `diff.json`:

```json
{
  "before": "test_before", "after": "test_after_scrambled",
  "align": {"scale": 0.71, "rotation_deg": 143.2, "fitness": 0.93},
  "changes": [
    {"type": "moved",   "label": "red cube",    "from": [..], "to": [..],
     "distance": 0.81, "bbox_before": [[..],[..]], "bbox_after": [[..],[..]], "confidence": 0.94},
    {"type": "removed", "label": "green ball",  "bbox_before": [[..],[..]], "confidence": 0.88},
    {"type": "added",   "label": "yellow cube", "bbox_after":  [[..],[..]], "confidence": 0.91}
  ]
}
```

5. Debug image: a top-down map of A (grey dots) with coloured boxes and arrows. You'll use it all week.

**Stretch:** splat-level change map. For every A splat, find the distance to its nearest B splat plus
the colour difference, cluster the outliers with DBSCAN, and report blobs no object explains as
*"something changed here"*. This is the idea behind research like 3DGS-CD.

```powershell
uv run pipeline/diff_scans.py --before test_before --after test_after_scrambled --debug
```

## Day 6: diff mode in the viewer

- API: `GET /api/diff?before=…&after=…` returns `diff.json` (404 → "run diff_scans.py first").
- Viewer: a **Diff** button next to the snapshot picker, then a second picker for "compare with".
  - Load both splats; give B's `SplatMesh` the matrix from `align.json`, so it sits on top of A.
  - A **before ↔ after slider** that crossfades the two splats' opacity.
  - Boxes: **red** = removed (ghost at the old place), **green** = added, **yellow** = moved, with a
    `THREE.ArrowHelper` from old centre to new.
  - A changes list ("↗ red cube moved 0.8 m"); click → fly-to, reusing Week 2's `showResult`.
- Pulse the boxes (scale 1 → 1.05 → 1) so changes catch the eye.

Done when you can scrub the slider and watch the red cube slide along its arrow.

## Day 7: measure it, rescan for real, show it

1. `pipeline/eval_diff.py`:
   - **Alignment:** scramble with 5 seeds and report the mean rotation, scale and translation error.
   - **Changes:** ground truth from both `meta.json` files (same object, different place → moved;
     only before → removed; only after → added). Report precision and recall per change type.
2. **The real test:** scan your room, then move 2 things, remove 1 and add 1, and rescan. Write the
   truth in `docs/eval-diff.md` and score it.
3. **Units:** COLMAP's scale is arbitrary, so "moved 0.81" means nothing to a person. Measure one
   known length per room once (door width ≈ 0.8 m), store `metres_per_unit` in `meta.json`, and
   print real metres.
4. GIF: slider scrub + arrows. Put it in the README "See it" table.
5. Devlog + post: *"Week 3 of SpaceDiff: git diff for my bedroom."*

## Troubleshooting

| Problem | Fix |
|---|---|
| ICP converges upside-down or rotated 90° | Bad coarse step: better FPFH voxel size, more RANSAC iterations, or try 4 yaw starts and keep the best fitness |
| Scale drifts towards 0 | Trim before solving (not after), and stop if *s* changes > 20 % in one round |
| Everything is flagged "moved" | Alignment is off: check `align.json` fitness (> 0.8) and the debug `.ply` before blaming matching |
| False "removed" behind furniture | Day 5 visibility check: not seen in B = not scanned |
| Two identical mugs swap places | Expected (they look the same); raise the distance weight if it matters |
| Wall chunks show up as changes | Skip `structure` objects; raise `--min-splats` |

## Commit as you go

One commit per finished day, e.g.
`feat(diff): scramble scans with a known similarity transform`,
`feat(diff): coarse FPFH+RANSAC and trimmed-ICP alignment`,
`feat(diff): object matching and change verification`,
`feat(viewer): diff mode with arrows and before/after slider`.

**Next week:** a timeline of many snapshots, and questions over history:
*"when did the plant disappear?"*, *"where was my charger on Monday?"*
