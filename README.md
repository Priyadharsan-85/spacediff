<div align="center">

<img src="docs/assets/hero.svg" alt="SpaceDiff: scan a room, see what changed, ask where things are" width="100%">

<h3>Scan a room with your phone. Every scan becomes a 3D snapshot.<br>
SpaceDiff shows <em>what moved, appeared or vanished</em> and lets you search the room with words.</h3>

[![CI](https://github.com/Priyadharsan-85/spacediff/actions/workflows/ci.yml/badge.svg)](https://github.com/Priyadharsan-85/spacediff/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.8-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-6-3178C6?style=for-the-badge&logo=typescript&logoColor=white)
![three.js](https://img.shields.io/badge/three.js-Spark%20splats-000000?style=for-the-badge&logo=threedotjs&logoColor=white)

**[See it](#see-it)** ·
**[How it works](#how-it-works)** ·
**[Try it in 2 minutes](#try-it-in-2-minutes)** ·
**[Search with words](#search-a-room-with-words)** ·
**[Diff two scans](#diff-two-snapshots)** ·
**[Ask the history](#ask-a-rooms-history)** ·
**[Reports](#share-a-change-report)** ·
**[Real scans](#real-scans)** ·
**[Roadmap](#roadmap)** ·
**[FAQ](#faq)**

</div>

---

## See it

<table>
<tr>
<td width="50%" align="center"><b>1 · A scan is a 3D snapshot</b><br>
<img src="docs/assets/orbit.gif" alt="Orbiting a Gaussian-splat room" width="100%"><br>
<sub>Millions of tiny coloured blobs (Gaussian splats) you can fly around in the browser.</sub></td>
<td width="50%" align="center"><b>2 · Two snapshots → a diff</b><br>
<img src="docs/assets/diff.gif" alt="Three changes are boxed; then the camera goes to each one and the picture fades from before to after: the red cube moves, the green ball vanishes, a yellow cube appears" width="100%"><br>
<sub>Red cube <b>moved</b>, green ball <b>removed</b>, yellow cube <b>added</b>: click a change and see it happen.</sub></td>
</tr>
<tr>
<td width="50%" align="center"><b>3 · Search the room with words</b><br>
<img src="docs/assets/search.gif" alt="Typing red cube; the camera flies to the red cube and a yellow 3D box lights up" width="100%"><br>
<sub>Type <i>"red cube"</i>: SpaceDiff finds the 3D object, boxes it and flies the camera there.</sub></td>
<td width="50%" align="center"><b>4 · Align two scans, then diff them</b><br>
<img src="docs/assets/align.gif" alt="A rescan in a different scale and rotation snaps onto the first scan, then moved, removed and added objects are boxed" width="100%"><br>
<sub>A rescan in its own scale and rotation <b>snaps onto</b> the first one; then the changes are <b>found automatically</b>.</sub></td>
</tr>
</table>

> [!NOTE]
> The GIFs above are real renders of the synthetic test rooms that ship with the repo
> (`pipeline/make_test_scene.py`), so you can reproduce every frame without a camera.
> Rebuild all README art with `uv run docs/assets/build_art.py`.

---

## How it works

<img src="docs/assets/pipeline.svg" alt="Pipeline: video, frames, camera poses, 3D splat, objects, search and diff" width="100%">

### The idea in one sentence

**Git, but the files are rooms:** every scan is a commit, and SpaceDiff computes the *diff*
between two scans, at the level of objects rather than pixels.

```mermaid
gitGraph
   commit id: "scan_001 · Mon"
   commit id: "scan_002 · Tue"
   branch diff
   checkout diff
   commit id: "red cube moved" type: HIGHLIGHT
   commit id: "green ball removed" type: REVERSE
   commit id: "yellow cube added"
   checkout main
   commit id: "scan_003 · Fri"
```

### The full pipeline

```mermaid
flowchart TB
    subgraph W1["Capture"]
        direction LR
        V["Phone video"] --> F["Frames<br/><sub>ffmpeg</sub>"]
        F --> P["Camera poses<br/><sub>COLMAP</sub>"]
        P --> S["3D Gaussian splat<br/><sub>Brush</sub>"]
    end

    subgraph W2["Understand"]
        direction LR
        K["40 keyframes"] --> M["Masks<br/><sub>SAM 2.1</sub>"]
        M --> E["Meaning vectors<br/><sub>SigLIP 2</sub>"]
        E --> L["Lift to 3D<br/><sub>project splats</sub>"]
        L --> O["3D objects"]
    end

    subgraph W3["Diff"]
        direction LR
        A["Align snapshots<br/><sub>sweep + trimmed ICP</sub>"] --> H["Match objects<br/><sub>Hungarian</sub>"]
        H --> C["Verify in 3D<br/><sub>is it really gone?</sub>"]
        C --> D["moved / added / removed"]
    end

    subgraph OUT["You"]
        direction LR
        Q["Text search API<br/><sub>FastAPI</sub>"] --> UI["Viewer<br/><sub>three.js + Spark</sub>"]
    end

    W1 -- "splat + camera poses" --> W2
    W2 -- "3D objects" --> W3
    W2 -- "objects + meaning vectors" --> OUT
    W3 -. "diff boxes" .-> OUT

    classDef done fill:#1d3b2a,stroke:#7ee08a,color:#e6e8ee
    class V,F,P,S,K,M,E,L,O,Q,UI,A,H,C,D done
```

| Stage | Tool | What it does |
|---|---|---|
| Frames | `ffmpeg` | Pulls sharp still images out of the video |
| Camera poses | COLMAP | Works out where the phone was for each frame |
| 3D scene | Brush | Trains millions of Gaussian splats (Rust + WebGPU) |
| Snapshot | `pipeline/scan.py` | Saves `scene.ply` + `meta.json` as a dated "commit" |
| Viewer | three.js + Spark | Spin, zoom and switch between snapshots in the browser |
| Objects | SAM 2.1 | Cuts out every object in 40 keyframes |
| Meaning | SigLIP 2 | Gives every cut-out a 768-number "meaning vector" |
| Lift to 3D | `pipeline/index_scan.py` | Projects splats into the photos, groups cut-outs into 3D objects |
| Search | FastAPI + viewer | Text → best 3D object → highlight box + camera fly-to |
| Align | `pipeline/align.py` | Finds the scale, rotation and shift between two scans |
| Diff | `pipeline/diff_scans.py` | Matches objects, checks the space itself, writes `diff.json` |
| Diff view | viewer + `/api/diff` | Before ↔ after slider, arrows, coloured boxes, change list |
| Lighting fix | `pipeline/colour_match.py` | Undoes a rescan's different exposure / white balance before any colour test |
| Metres | `pipeline/calibrate.py` | One known length per room turns COLMAP units into metres |
| History | `pipeline/history.py` | Chains many snapshots into one frame and follows every object through them |
| Questions | `pipeline/ask.py` + viewer | *"When did the red cube move?"* answered from the history, camera flies there |
| Report | `pipeline/report.py` | One self-contained HTML page: summary, map, before/after photos of every change |

### How "segment in 2D, lift to 3D" works

Segmenting 3D blobs directly is hard. Segmenting **photos** is a solved problem. So SpaceDiff cuts
objects out of the photos and lets every splat **vote** for the cut-outs it lands in:

```mermaid
flowchart TB
    subgraph views["Same red cube, seen from 3 keyframes"]
        direction LR
        m1["mask in view 3"]
        m2["mask in view 9"]
        m3["mask in view 14"]
    end
    splats(["splats project into each photo<br/>(camera pose + depth test)"])
    splats --> m1 & m2 & m3
    m1 & m2 & m3 --> link{"share splats? IoU > 0.3<br/>look alike? cos > 0.7"}
    link -- yes --> obj["one 3D object: red cube<br/>keeps splats that land in its masks<br/>in ≥ 50% of the views where they're visible"]
    link -- no --> sep["kept as separate objects"]
```

SAM sometimes cuts out two things in one piece, for example a stool and the rug under it. That piece
would join them into one object, so the other photos vote: a piece that most of them show as two is
left out. And two groups of masks that photo after photo shows side by side are never merged
([grouping.py](pipeline/grouping.py)).

### What happens when you search

```mermaid
sequenceDiagram
    autonumber
    actor You
    participant V as Viewer
    participant API as FastAPI
    participant S as SigLIP 2
    participant I as Scene index

    You->>V: types "red cube"
    V->>API: GET /api/search?scan=test_after&q=red cube
    API->>S: embed "a photo of a red cube." (+2 templates)
    S-->>API: 768-d text vector
    API->>I: score every object by its 3 best views
    I-->>API: #11 red cube · 98% match
    API-->>V: label, 3D box, centre, score
    V->>V: draw yellow box, ease camera over 0.9 s
    V-->>You: there it is
```

<details>
<summary><b>The camera maths (click to expand)</b></summary>

<br>

Every splat centre $\mathbf{X}$ (world space) is projected into keyframe $i$ with the COLMAP pose
$(R_i, \mathbf{t}_i)$ and pinhole intrinsics $(f_x, f_y, c_x, c_y)$:

$$
\mathbf{x}_c = R_i\,\mathbf{X} + \mathbf{t}_i, \qquad
u = f_x \frac{x_c}{z_c} + c_x, \qquad
v = f_y \frac{y_c}{z_c} + c_y
$$

A splat is **visible** only if it is in front of the camera ($z_c > 0$), inside the image, and not
hidden behind something closer. That last test uses a coarse depth buffer (4 × 4 px cells):

$$
z_c \le z_{\min}(\text{cell}) \cdot 1.03 + 0.02
$$

Two masks $a, b$ from different views are linked when they cover the same splats **and** look alike:

$$
\frac{|S_a \cap S_b|}{|S_a \cup S_b|} > 0.3
\quad\text{and}\quad
\cos(\mathbf{e}_a, \mathbf{e}_b) > 0.7
$$

Linked masks are merged, the strongest links first. A splat joins an object only if it lands inside that
object's masks in at least half of the views where it is visible. This stops the floor under a
cube from being swallowed by it.

Search scores an object by the **mean of its 3 best views** instead of one averaged embedding:
a cube photographed head-on is a better match for *"red cube"* than a blurry side view. SigLIP's
sigmoid head turns the score into a probability:

$$
p = \sigma\big(s \cdot \cos(\mathbf{q}, \mathbf{e}) + b\big)
$$

**Naming a thing takes two looks.** A cut-out with everything around it greyed out says which thing is
meant, but not always what it is: a doormat without its floor was a *pencil case*. So the name is the
word that fits the cut-out and the untouched photo best together. Of 88 things in two scans of a real,
crowded room, 71 get a right name this way (checked by eye), where the cut-outs alone got 60. A wrong
name can be corrected in the viewer.

</details>

---

## Try it in 2 minutes

No camera, no COLMAP, no GPU: generate a synthetic before/after room and open the viewer.

```powershell
uv run pipeline/make_test_scene.py --variant before
uv run pipeline/make_test_scene.py --variant after
cd viewer
npm install
npm run dev
```

Open <http://localhost:5173> and switch between `test_before` and `test_after`. Spot the
three differences, then check them against the diff GIF above.

**The whole demo in one command** (needs the GPU setup below; about 15 minutes the first time,
mostly SAM 2.1 indexing): builds all ten demo scans (a partial rescan and a second room among them), calibrates them, builds the history,
writes a change report and prints every score.

```powershell
uv run pipeline/demo.py            # skips what already exists; --fresh rebuilds, --scores only scores
```

**Tests** run on any CPU in about 30 seconds (no models are downloaded), and run on every push:

```powershell
uv run python -m pytest tests -q
```

---

## Search a room with words

Needs an NVIDIA GPU (a 4 GB laptop GPU is enough) or patience on CPU.
First time only: `uv sync` (installs PyTorch with CUDA, transformers and ultralytics, a few GB).

```powershell
uv run pipeline/render_test_views.py --name test_before   # synthetic photos + cameras
uv run pipeline/index_scan.py --name test_before --debug  # find + embed + lift + group objects
uv run pipeline/eval_search.py --name test_before         # top-1 / top-3 accuracy
uv run uvicorn server:app --app-dir pipeline --port 8000  # search API (keep running)
```

With the viewer running, pick `test_before` and type *red cube*, *something green* or
*a big blue object*.

### Results

| Room | Masks → 3D objects | Top-1 | Top-3 |
|---|---|:-:|:-:|
| `test_before` (red cube, blue box, green ball) | 491 → 35 | **3 / 3** | **3 / 3** |
| `test_after` (cube moved, ball gone, yellow cube added) | 497 → 34 | **3 / 3** | **3 / 3** |

A hit only counts if the returned **3D box** overlaps the true object with IoU ≥ 0.25, so a box
that also swallows the floor does not count.

The viewer looks in your other snapshots at the same time. If the thing is not in the open one, it
says when this room last had it, and which other rooms do; a click opens that snapshot at the object.

A thing that is small or far away may not look clearly like the words. If its guessed name is what you
typed, it is still shown, after all clear matches, and marked *maybe*.

The names are guesses. If one is wrong, select the object in the search results or in a list of
changes and choose *Rename*. The new name counts for the same thing in every snapshot it was
compared with, in reports and timelines too, and search finds it by that name: *grandma's vase*.
An empty name brings the guess back. Only the computer SpaceDiff runs on can rename.

<details>
<summary><b>Index stages and options</b></summary>

<br>

`index_scan.py` runs five stages; resume with `--from-step <stage>` or run one with `--only <stage>`.

| Stage | Output in `data/scans/<name>/semantic/` | Key options |
|---|---|---|
| `keyframes` | `keyframes.json` (sharpest frame per chunk) | `--keyframes 40` |
| `segment` | `masks/*.npz`, `masks.json`, `debug/*_masks.jpg` | `--sam-model sam2.1_t.pt`, `--prefer large`, `--min-area 0.0005` (smallest thing, as a share of the photo), `--precision fp16` (2x faster, same masks) |
| `embed` | `mask_embeddings.npy` | `--siglip-model google/siglip2-base-patch16-224` |
| `lift` | `mask_splats.npz`, `debug/*_proj.jpg` | `--debug`, `--depth-cell 4` |
| `group` | `objects.json`, `object_embeddings.npy`, `splat_object_ids.npy` | `--merge-overlap 0.3 --merge-cos 0.7 --core-ratio 0.5` |

For a real scan: `uv run pipeline/index_scan.py --name scan_001 --debug`, then open
`semantic/debug/*_proj.jpg`. **The projected dots must sit on the objects.** If they don't,
the camera poses or the splat orientation are off.

</details>

---

## Diff two snapshots

Two scans of one room never share coordinates: COLMAP picks a new origin, rotation **and size**
every run. So SpaceDiff first **aligns** them, then **diffs objects**, then **double-checks every
change against the 3D space itself**.

```powershell
uv run pipeline/scramble_scan.py --name test_after --out test_after_scrambled --seed 1   # fair test: random frame
uv run pipeline/index_scan.py --name test_after_scrambled --from-step lift
uv run pipeline/diff_scans.py --before test_before --after test_after_scrambled --debug
uv run pipeline/eval_diff.py --before test_before --after test_after_scrambled --seeds 5
```

```text
[align] 671 guesses; best sweep agreement 0.920
[diff] test_before -> test_after_scrambled: 35 vs 34 objects, 33 matched, 32 unchanged
    ↗ red cube moved 0.89 units  (confidence 0.94)
    − green ball removed  (confidence 1.00)
    + yellow cube added  (confidence 0.95)
[diff] 2 candidates rejected by the geometry check
```

**Real rescans need two more things:** the phone picks a new exposure and white balance,
and COLMAP's "1 unit" is a different length every time.

```powershell
uv run pipeline/relight_scan.py --name test_after_scrambled --out test_after_dim --exposure 0.6 --wb 1.1 1.0 0.8
uv run pipeline/index_scan.py --name test_after_dim --from-step segment
uv run pipeline/calibrate.py --name test_before --object "blue box" --edge shortest --metres 0.5
uv run pipeline/diff_scans.py --before test_before --after test_after_dim
uv run pipeline/eval_diff.py --before test_before --after test_after_dim --relight
```

```text
[align] scale 0.5369  fitness 0.886  colour 0.768
    ↗ red cube moved 0.89 m  (confidence 0.93)
    − green ball removed  (confidence 1.00)
    + yellow cube added  (confidence 0.94)
```

In the viewer, open `test before` and press **Compare** next to `test after scrambled`: the second
scan lands on top of the first, the bar below fades from before to after, and each change gets a
box fitted to the object (yellow moved + arrow, red removed, green added). Click a change to fly there.

Click a change and the camera goes to where you stood when you filmed it, then the picture fades from
before to after, so you see the thing vanish, appear or move. The boxes of the other changes are dimmed
until you press *Reset view*. From any other side a small thing is lost
in the blur of what was never filmed.

### Results

| Test | Result |
|---|---|
| Alignment, 5 random scrambles (yaw 0–360°, tilt ±10°, scale 0.5–2×, shift ±2) | rotation < 0.001°, scale < 0.001 %, shift < 0.001 % of room, ~6 s each |
| Changes, `test_before` → scrambled `test_after` | **precision 1.00, recall 1.00** (moved, removed, added all found) |
| Same diff, reversed direction | **precision 1.00, recall 1.00** |
| Room vs a scrambled copy of itself | **0 changes** (no false alarms) |
| Alignment, 10 scrambles **+ random lighting** (exposure ×0.6–1.5, channels ±15 %, gamma 0.8–1.25) | rotation < 0.01°, colours within 0.01–0.03 of the truth (was: 3 of 4 off by 28–100°) |
| Changes, `test_before` → scrambled **40 % darker, warmer** `test_after` | **precision 1.00, recall 1.00** (was: 38 fake changes without the lighting fix) |
| A scan vs a **40 % darker, warmer** copy of itself | **0 changes** (no false alarms) |
| Room vs a scrambled, **40 % brighter, cooler** copy of itself | **0 changes** (2 candidates rejected by the 3D check) |
| Calibration: blue box's 0.5 m edge → metres per unit | 0.5369 on the scrambled rescan (truth 0.5369), same when copied through the alignment |

A change only counts if its type is right **and** its 3D box overlaps the true one (IoU ≥ 0.25).

#### A lived-in room

The rooms above hold three objects on an empty floor. `home` is a furnished bedroom of 4.4 x 3.6 m
with walls and 18 things, among them two identical stools, two identical pillows and small things
on the desk. Between the two scans three things move, three go and three are new.

| Version | Changes found | False changes |
|---|:-:|:-:|
| As it was | 6 of 9 | 0 |
| What stayed in place is settled before the rest is paired | 8 of 9 | 0 |
| Things down to 0.05 % of a photo are kept (was 0.2 %) | **9 of 9** | **0** |

Those are ideal pictures of the room. The same room *filmed*, as a 30-second video at 12 pictures a
second with hand shake and motion blur, then rebuilt from the video alone:

| Version | Changes found | False changes |
|---|:-:|:-:|
| As it was | 5 of 9 | 2 |
| Pieces that hold two things (a stool and its rug) are left out; sizes don't depend on how a thing is turned | 6 of 9 | 0 |
| A small thing counts if the few photos that can show it do | 6 of 9, and the mug at its new place | 1 (the mug, *added* instead of *moved*) |
| Things that indexing was unsure of get a second look | 8 of 9, and the mug at its new place | 1 (the same) |
| One clear photo of a small thing is enough for that second look | **9 of 9** | **0** |

These rules were made with this room in view, so 9 of 9 is the best case, not a promise. Two more
films of it, made later in other ways, give the same ([phone video](#film-from-your-phone)).

**A room the rules had never seen.** So there is a second furnished room, in greys and browns, made
after all of the above (`--variant living`): sofa, TV, plant, coffee table with a cup and a remote.

| Its first film pair | Changes found | False ones |
|---|---|---|
| The rules as they were | 5 of 9 | 6 |
| The other film's photos can take a change back | 5 of 9 | 3 |
| Size and colour count when pairing, not only as a limit | **7 of 9** | **1** |

What is left is one mix-up: a beige cushion that went and a beige box that came, 2 % apart in size,
are shown as one thing that *moved*. The first row is what to expect of a new room; the last one was
reached with this room in view.

The names are often wrong here: the drawn stool is called *orange ball*. These are plain coloured
shapes, not photos of real things.

<details>
<summary><b>Run it yourself</b></summary>

<br>

```powershell
uv run pipeline/make_test_scene.py --variant home
uv run pipeline/make_test_scene.py --variant home_after
uv run pipeline/render_test_views.py --name home --orbit 1.25 --elevation 1.4 --look 1.0 --views 40
uv run pipeline/render_test_views.py --name home_after --orbit 1.25 --elevation 1.4 --look 1.0 --views 40
uv run pipeline/index_scan.py --name home
uv run pipeline/index_scan.py --name home_after
uv run pipeline/eval_diff.py --before home --after home_after --seeds 0
```

</details>

**Reconstruction noise.** Synthetic splats are cleaner than anything a phone produces, so
`noise_scan.py` adds the defects real reconstructions have, to *both* scans independently:
position jitter, floater splats in mid-air, holes (15 cm patches dropped), and colour noise.
`eval_noise.py` sweeps the levels, re-indexes each noisy copy from the 3D lifting step, and scores
the changed pair and an unchanged pair (the room vs a re-lit, scrambled copy of itself).
"phone" is 1 cm jitter, 5 % floaters, 10 % holes and colour ±0.04 at once; "bad phone" is
2 cm, 10 %, 25 % and ±0.08.

| Noise (both scans) | Alignment error | Changes: precision / recall | False changes on an unchanged room |
|---|---|---|---|
| clean | 0.00° | 1.00 / 1.00 | 0 |
| jitter 5 mm | 0.02° | 1.00 / 1.00 | 0 |
| jitter 1 cm | 0.12° | 1.00 / 1.00 | 0 |
| jitter 2 cm | 0.19° | 1.00 / 1.00 | 0 |
| jitter 4 cm | 0.41° | 1.00 / 1.00 | 0 |
| floaters 5 % | 0.00° | 1.00 / 1.00 | 0 |
| floaters 10 % | 0.00° | 1.00 / 1.00 | 0 |
| floaters 20 % | 0.00° | 1.00 / 1.00 | 0 |
| holes 20 % | 0.00° | 1.00 / 1.00 | 0 |
| holes 40 % | 0.04° | 1.00 / 1.00 | 0 |
| colour ±0.05 | 0.00° | 1.00 / 1.00 | 0 |
| colour ±0.10 | 0.03° | 1.00 / 1.00 | 0 |
| phone | 0.03° | 1.00 / 1.00 | 0 |
| bad phone | 0.39° | 1.00 / 1.00 | 0 |

Getting every row to 1.00 took four fixes, each found by this sweep: a change split into pieces
is merged back into one (and keeps the piece with the most splats), anything labelled floor or
wall is part of the room rather than a change, and lone splats are left out before alignment
(voxel thinning keeps every isolated floater but collapses dense surfaces, so 10 % floaters had
become a third of the thinned cloud and made alignment unsure of itself).

**Partial rescans.** People rarely film the whole room twice. `test_partial` films only one
corner of the original room (red cube and green ball, never the blue box), and
`test_partial_scrambled` puts it in a random frame. The ground truth is coverage-aware: an object
only counts as removed or added if the other scan's cameras looked at its spot.

| Test | Result |
|---|---|
| Full room ↔ scrambled corner scan, both directions | rotation < 0.003°, scale < 0.001 %, shift < 0.002 % of room |
| Same pair, changes | **0 false changes**; the 15 objects outside the corner are listed as *not scanned*, not removed |
| Changed room → corner scan of the original | **precision 1.00, recall 1.00**, flagged *uncertain* |
| Corner scan of the original → changed room | wrong (a 180° flip), **flagged *uncertain*** |
| Every full-room pair above, re-run | unchanged: precision 1.00, recall 1.00 |

The last two rows are honest failures rather than bugs. Both objects in the corner changed (the
cube moved away, the ball was removed), so all the two scans share is a checkerboard floor that
looks the same turned 180°. No method can tell those two poses apart from this data, so the
diff, the viewer and the report say the alignment is uncertain instead of presenting the changes
as fact. In a real room the walls and the furniture that did not move break the tie.

<details>
<summary><b>How alignment works (click to expand)</b></summary>

<br>

We need the **similarity transform** that puts scan B onto scan A:

$$
\mathbf{x}_A = s\,R\,\mathbf{x}_B + \mathbf{t}
$$

1. **Normalise** both clouds (centre them, divide by their size), because FPFH features and ICP
   both care about scale and COLMAP's scale is arbitrary.
2. **~670 starting guesses**: the 24 ways to line up the two clouds' principal axes, each swept
   in 15° steps around every axis, plus FPFH feature matching with RANSAC. Each guess is scored by
   how many B points land next to an A point **of the same colour**. Geometry alone can't tell a
   square floor's four sides apart, but the furniture and the floor pattern can.
3. **Trimmed ICP with scale** on the best dozen, then coarse-to-fine on the winner. Each round
   pairs every B point with its nearest A point in *xyz + colour*, throws away the worst 30 %
   (mostly the things that changed), and solves Umeyama's closed form:

$$
\min_{s,R,\mathbf{t}} \sum_i \big\| \mathbf{a}_i - (s R\,\mathbf{b}_i + \mathbf{t}) \big\|^2
\;\Rightarrow\; R = U S V^\top,\quad
s = \frac{\operatorname{tr}(D S)}{\sigma_b^2},\quad
\mathbf{t} = \boldsymbol{\mu}_a - s R\,\boldsymbol{\mu}_b
$$

Why colour matters: on the synthetic room, plain ICP can't correct even a 10° error (a flat floor
doesn't "feel" an in-plane rotation), while colour-aware ICP pulls back errors up to ~20°. That's
why the sweep uses 15° steps.

**When one scan covers only part of the room**, "normalise both to unit size and line up the
middles" is wrong. The cameras give two physical facts instead:

- **Gravity.** A phone held upright keeps its picture's x axis level, so *up* is the direction
  perpendicular to every camera's right vector (averaging the cameras' "down" axes, the obvious
  idea, leaned 42° off vertical on a one-sided scan, because the downward tilt doesn't cancel).
  The floor is the most crowded height. Only the turn about the vertical is left to find.
- **Phone height.** People hold the phone at about the same height in every scan, so the ratio of
  camera heights above the floor gives the scale, and with it which scan is the smaller part.

The smaller scan is then tried at every 5 % spot of the bigger one's floor × 36 headings × 3
scales (about 25 000 placements, scored in one batched nearest-neighbour query), and the fine ICP
always moves the smaller scan onto the bigger one. These candidates compete with the shape-based
ones on one score: how much of the smaller scan lands on same-coloured points of the bigger one.

If a clearly different pose (> 15° or > 5 % of the room away) scores within 5 % of the best one
**and** less than half of the furniture lines up, the alignment is marked *uncertain*.

</details>

<details>
<summary><b>How the lighting fix works (click to expand)</b></summary>

<br>

Each colour channel of the rescan gets a camera curve with just two numbers, which is a straight
line in log space:

$$
a = g\,b^{\gamma} \quad\Longleftrightarrow\quad \log a = \log g + \gamma \log b
$$

- **Before alignment** there are no point pairs yet, but most of the room is the same, so the two
  scans' colour *spreads* should match: fit the line through their matching percentiles.
- **After alignment**, fit it again on only the parts both scans cover. The curve is saved in
  `align.json` and applied to the rescan's colours before every same-colour test.

Two simpler ideas failed. Full histogram matching copied noise in the colour proportions (mean
error 0.112 against 0.049). Regressing one scan's colour on the other's nearest neighbour fitted
gamma = 0.5 where 1.0 was right, because noisy pairs flatten a regression's slope (*regression
dilution*).

</details>

<details>
<summary><b>How a change is decided (click to expand)</b></summary>

<br>

```mermaid
flowchart TB
    P["object pair from the Hungarian match<br/><sub>SigLIP similarity ≥ 0.9 · same colour · size within 1.6×</sub>"] --> Dd{"centres apart?"}
    Dd -- no --> U["unchanged"]
    Dd -- yes --> E1{"old spot empty now<br/>AND new spot empty before?"}
    E1 -- yes --> MV["↗ MOVED"]
    E1 -- no --> U2["unchanged<br/><sub>(mismatched lookalikes, e.g. floor tiles)</sub>"]
    A1["object only in BEFORE"] --> E2{"its spot empty now?<br/><sub>no same-coloured splats left</sub>"}
    E2 -- no --> X1["ignore: segmentation missed it"]
    E2 -- yes --> S2{"did the AFTER cameras<br/>look there?"}
    S2 -- yes --> RM["− REMOVED"]
    S2 -- no --> NS["? NOT SCANNED"]
    B1["object only in AFTER"] --> E3{"its spot empty before?"}
    E3 -- no --> X2["ignore: was already there"]
    E3 -- yes --> S3{"did the BEFORE cameras<br/>look there?"}
    S3 -- yes --> AD["+ ADDED"]
    S3 -- no --> NS2["? NOT SCANNED"]
```

**A second look at the doubtful.** A vase that only two photos show is too little to be called an
object, and so is a loose piece of floor. Indexing keeps both, hidden. The comparison then asks what
one scan alone cannot tell: did it go, or come? The floor is still there. The vase is gone, so it
counts, unless another change explains it (the floor under a new box is gone as well). In 18
comparisons of the test rooms this found two more real changes and no new false one.

A mug across the room is smaller still: 30 pixels wide in one or two photos, too few for any object.
One cut-out is enough to be kept if it is small and clearly looks like something. The mug does (its
likeness to a thing is ahead of floor and wall by 0.085 or more); bits of floor and wall of that size
do not (0.01 at most). That makes it *moved*, not *added*.

**The photos have a veto.** A plain surface gives a 3D scan little to hold on to: a TV that nobody
touched came out as 41 splats one time and 349 the next, and looked new. So before a change counts,
the thing's own pixels are compared with a photo of the other film from nearly the same spot
(`photo_check.py`). In seven pairs of films real changes differ by 0.47 or more of the thing's
contrast with what is around it, and the false ones by 0.11 or less; below 0.25 the change is taken
back. It needs two photos within 15 degrees of each other; without them the splats decide alone.

That needs two photos from nearly the same spot, and two handheld films rarely have them. So a thing
also counts as still there if the other photos show it from up to 45 degrees further round
(`recognise.py`): by details that lie the same way to each other (print, keys, a pattern), or by a
cut-out in the same place that is as big, looks alike and has the same colour. If the scan had a
second thing like it nearby, that one is no proof. And where the other film never looked from a
similar side, nothing is claimed.

The first pair of films of a real, crowded room (handheld, 640 x 480), every entry checked by eye:

| | Entries | Real changes | False | Can't tell, or hardly moved |
|---|---|---|---|---|
| Pixels only | 38 | 14 | 19 | 5 |
| With details and cut-outs | 25 | **15** | **6** | 4 |

The rules were made on this pair, so the next room may do worse. Some real changes are still missed
(clothes put on a table, a sheet on the floor), and small things often get the wrong name.

**What it can't be sure of is called a maybe.** A change counts as certain only if the films show it
well. Otherwise it goes into a separate Maybe list, with the reason: seen clearly in only one photo,
always cut off at the edge of the photo, hardly filmed from that side by the other video, much the
same there in both, something like it still shows, there are many just like it (a printed pattern), or
it came into view where something else was taken away. The headline counts only the certain ones. In
two builds of the real room above, every entry checked by eye:

| | Entries | Real changes | False | Can't tell, or hardly moved |
|---|---|---|---|---|
| Certain | 27 | **22** | **2** | 3 |
| Maybe | 24 | 8 | 10 | 6 |

So a maybe is worth a look, but don't count on it. These limits too were chosen on this one room. In
the 17 film pairs of the made-up rooms, 4 of 69 changes are maybes, and those 4 are real.

**The second real room** was filmed in 1080p, with four changes that can be seen in the films. At
first none of them was found, and that led to four fixes: the choice of the camera path, things that
only two photos show, more photos to look for things in, and printed patterns. Now all four are
there, three as certain and one as a maybe, next to eight false maybes.
Both rooms have been used to repair the program, so neither is a fair score: that takes a room it
has not seen. In two of the made-up rooms 16 of 18 changes are fully right, with 40 photos as with 20.

The certain changes in both real rooms as the program is now, every one checked by eye:

| | Certain changes | Real | False | Can't tell |
|---|---|---|---|---|
| First room | 16 | **13** | 2 | 1 |
| Second room | 3 | **3** | 0 | 0 |
| Both | 19 | **16 (84%)** | 2 | 1 |

**Is it right? You say.** Only the person who was in the room knows what really changed. Click a
change in the 3D view and mark it *Right* or *Wrong*, and write down what it missed. A wrong one
leaves the count, the 3D view and the report (which says so); a maybe that is right joins the
certain ones. The answers are kept by place, so they still count when the room is compared again,
and a real change that is no longer reported counts as missed. This prints the score of every
comparison you checked:

```powershell
uv run pipeline/answers.py
```

```text
flat_before -> flat_after
  certain changes that are right  9 of 10 (90%)
  maybes that are right           2 of 5 (40%)
  real changes found              11 of 13 (85%)
  missed: folded clothes, charger
```

(Illustration of the output format.) What was found is only as complete as your list of what it missed.

The geometry check is what makes this trustworthy. SAM splits the synthetic checkerboard floor into
about 30 tiles per scan, and some of them get odd labels. Two of them came out as candidate
changes, and both were rejected because the floor was clearly still there.

</details>

---

## Which room is this?

A home has more than one room, and you shouldn't have to say which one you just filmed. Give
`compare.py` only the new video and it works out the room itself:

```powershell
uv run pipeline/compare.py friday.mp4
uv run pipeline/locate.py --scan friday_scan      # just the question, no diff
```

```text
[locate]   hdr_before                       143 matching photo points, objects alike 0.952
[locate]   test_study                       12 matching photo points, objects alike 0.939
[locate] phone_after is the room of hdr_before (143 matching photo points, objects alike 0.952)
```

It decides in this order:

1. **Which snapshots have similar objects?** Every object has a SigLIP embedding, so two scans can
   be compared as two sets of objects in milliseconds. This only picks which snapshots to look at.
2. **Do the photos show the same place?** SIFT points are matched between the two scans' photos
   (`photos.py`), keeping only mutual matches that agree on one camera motion. If the best pair of
   photos shares 40 points or more, that settles it, whatever furniture moved in between.
3. **Does the layout line up?** Only when no photos match, for example a scan of one corner filmed
   from another side: the objects must be alike and the scan must align with the snapshot.

If nothing passes, the scan is saved as a new room and the next scan of it will be compared with
it. When a room has many snapshots, the new scan is compared with the **latest earlier** one, so
the diff answers "what changed since last time".

Tested with a second synthetic room, `test_study`, with a wooden plank floor, a purple box, an
orange ball, and a red cube identical to the one in the first room, and with scans of the first
room trained by Brush from video:

| Test | Result |
|---|---|
| Best photo pair, different rooms (every pair, both directions) | at most 25 points |
| Best photo pair, full scans of the same room | 62 points or more; 19 to 43 between the dimmed synthetic scan and scans made from video |
| Every scan finds its own room, from 2 references per library, both directions (9 cases) | **9 / 9** |
| A room nobody scanned before is called a new room (4 cases) | **4 / 4** |
| A changed room made from video, next to a lookalike | found, 143 points against 12 |
| Changes in the study, `test_study` -> scrambled `test_study_after` | **precision 1.00, recall 1.00** |

The photo step was added because objects and layout alone failed on scans made from video. The
changed room lined up at only 0.79 to 0.80, just under the cutoff of the time, while the study, a
different room, reached 0.81 with objects 0.94 alike. Alignment is built to forgive lighting
changes, so its colour fix will turn one room's grey floor into another's brown one. Two rooms are
still not many: the cutoffs need checking on real rooms.

## Ask a room's history

A diff compares two scans. A **history** chains many: every snapshot is placed in the first one's
coordinates, and every object is followed as a *track*. A track can have gaps: an object that
leaves and later comes back is recognised as the same object (same label, near-identical meaning
vector, similar size), not counted as a new one.

```powershell
uv run pipeline/history.py --name demo_room --scans test_before test_after_scrambled test_after_dim test_restored
uv run pipeline/ask.py --history demo_room "when did the green ball come back?"
uv run pipeline/eval_history.py --history demo_room
```

```text
[history] 'green ball' came back in test_restored (similarity 0.994)
  track   0  [####]  red cube       moved 0.89 m @ test_after_scrambled, moved 0.89 m @ test_restored
  track   1  [#..#]  green ball     removed @ test_after_scrambled, added @ test_restored
  track   2  [.##.]  yellow cube    added @ test_after_scrambled, removed @ test_restored

> how far did the red cube move?
The red cube moved 1.78 m in total in 2 moves, and ended back where it started.
> is the yellow cube still there?
No: the yellow cube was last seen in test_after_dim (2026-12-19).
```

The four snapshots are the synthetic room: the original, the changed room in a random frame,
the same changed room 40 % darker and warmer, and the original layout again, scrambled and 40 %
brighter and cooler.

Questions run locally, without a chatbot. A few patterns work out what kind of question it is
(*when* did it move / disappear / appear, *where* is it, *how far*, *is it still there*,
*what changed between A and B*). SigLIP 2 then finds the object the remaining words describe, the
same way search does, so *"something yellow"* finds the yellow cube. If nothing clearly fits, the
answer says so before it talks about the closest thing. A change that is only a maybe is told as one
(*"may have moved"*), and changes you called wrong are left out.

In the viewer, every room with two or more snapshots has a timeline, built when you open it and kept
up to date as snapshots come and go; the commands above are only needed for a history of your own
choice. A slider steps through the snapshots (all in one
frame, with the changes of each step boxed), and the **Ask** box answers, jumps the timeline to
the right snapshot and flies the camera to the object.

| Test | Result |
|---|---|
| Questions generated from the ground truth (when moved / removed / appeared, still there?, what changed between each pair) | **13 / 13 right** |
| Same room, lighting change only (step 2 of the history) | **0 changes** |
| Object that left and came back | joined into one track (similarity 0.994) |

---

## Share a change report

A diff is easiest to explain with photos. `report.py` writes one self-contained HTML file (no
viewer, no server, works offline) that you can email or attach to a ticket:

```powershell
uv run pipeline/report.py --before test_before --after test_after_dim --out report.html
```

For every change it projects the change's 3D box into the cameras of **both** scans and crops the
photo that sees that spot best. A removed object therefore gets a "before" photo with the object
and an "after" photo of the empty spot. The page also has a top-down map, the alignment and
lighting notes, and distances in metres when the room is calibrated. In the viewer, the diff
panel links to the same report (`/api/report`).

<p align="center"><img src="docs/assets/report.jpg" alt="A change report: 3 things changed, a floor plan of the room from above with the changes outlined, and for every change a photo of the spot before and after" width="90%"></p>

---

## Real scans

Film the room twice (before and after), then one command does everything else: build both
snapshots, find the objects, check that both scans are good enough, align them, list the changes
and write the report.

```powershell
uv run pipeline/compare.py monday.mp4 friday.mp4 --name desk --calibrate door 2.0
```

```text
[compare] done in 23.4 min
  3 change(s)
    moved    chair (0.62 m)
    removed  backpack
    added    mug
  report: data/scans/desk_after/diff/desk_before/report.html
```

(Illustration of the output format.) Each side can also be the name of a snapshot you already
have, so a new video can be compared with an older scan. Finished steps are skipped, so after a
failure you run the same command again and it carries on where it stopped (even in the middle of
COLMAP or training). `--dry-run` prints the steps, and a scan that fails its health check stops the
run before the diff unless you pass `--force`. `--calibrate` gives distances in metres: name an
object in the before scan and its longest edge.

### Film from your phone

No cables, no copying files: open the capture page on your phone, film, and it uploads the video
to your computer, runs the whole pipeline (build, find the room, check, diff, report) and shows
the result when it's done. You can lock the phone in the meantime; the page picks the job up
again when you come back.

```powershell
git clone https://github.com/Priyadharsan-85/spacediff C:\spacediff    # once
uv --directory C:\spacediff run pipeline/start.py                       # works from any folder
```

On Windows, clone into a short path like this one: PyTorch has files nested so deeply that
installing it in a long folder path goes over the 260-character limit. The first start installs
the packages (a few GB) and takes a few minutes.
The first video also downloads the two models that recognise things (1.6 GB): the page shows how far
it is, and it happens only once.

It starts the API and the viewer, checks that the tools are installed, and shows a QR code: scan
it with the phone (on the same Wi-Fi) and the capture page opens. Allow Node.js through the
Windows firewall if asked. Anyone on the same network can open the page while it runs, so use it
on a network you trust; the API itself is only reachable through the viewer. Ctrl+C stops both,
and `--local` keeps it to this computer.

When a newer version is on GitHub, it says so. Get it and start it with:

```powershell
uv --directory C:\spacediff run pipeline/start.py --update
```

Files you changed yourself are never overwritten: then it says why it could not update, and starts
the version you have.

On a college, office or hotel network devices often can't reach each other. Turn on the phone's
hotspot and connect the computer to it instead, then start again for a new QR code.

**Build** picks how long to train: *Quick* (7,000 steps, frames up to 1280 px wide, about 10
minutes per video on a laptop RTX 3050) found every change in the end-to-end test; *Best detail*
(30,000 steps, about 35 minutes) gives a sharper snapshot to look around in.

A build is long, so it is made to survive what happens meanwhile:

| What happens | What SpaceDiff does |
|---|---|
| Nobody touches the computer | It is kept from falling asleep by itself while `start.py` or a build runs (Windows). Keep a laptop plugged in and open: closing the lid still puts it to sleep, and on battery the graphics card may run at a fraction of its speed (292 of 2100 MHz on the one used here). The phone page says so during a build. |
| The server stops or the computer restarts | Unfinished jobs are saved in `data/jobs/` and continue when `start.py` runs again, after the steps that were finished. A job interrupted three times is given up. |
| You change your mind | *Stop building* on the phone ends it, COLMAP and Brush included. *Continue building* picks it up later without sending the video again. |
| Someone searches in the 3D view meanwhile | Search runs on the processor, so the build keeps the whole graphics card. |
| The graphics card fails while finding the objects | That step is tried a second time. |
| The Wi-Fi drops while the video is being sent | Sending pauses and goes on by itself from the last 8 MB piece. If the page was closed, choosing the same video again continues it. |
| The phone loses the Wi-Fi while filming | The page and the video stay. If the phone closed the page to make room for the camera app, it says so and asks to choose the video from the gallery. |
| The disk is nearly full | The upload is refused before it starts, with how much space is needed. |

A step that was cut off starts over: training interrupted at the end begins again.
Meanwhile the phone shows which part is running and for how long, for example "training the 3D
model, the longest part, 3 min so far".

<p align="center"><img src="docs/assets/capture.png" alt="On a phone: the start page with a floor plan showing the path to walk; the result with three changes; the same changes boxed in the 3D view" width="100%"></p>

**Short and shaky videos.** Someone who films for 15 seconds walks faster and shakes more. So a
short video gives as many pictures as a long one (60 instead of 30 for 15 s), each one the sharpest
of three neighbouring moments. If COLMAP still loses the path, it gets a second try with every
picture compared to every other one. The result is only used if a person could have walked it: where
a floor pattern repeats, COLMAP can fold half the room onto the other half, and *more* cameras fit
than in the correct solution (`campath.py`). On a simulated 15 s lap with hand shake, where the true
camera positions are known:

| Pictures from the same 15 s | COLMAP's first try | Second try |
|---|---|---|
| 2 a second (before) | 2 of 30 cameras | 2 of 30 |
| 4 a second | 28 of 60 | 56 of 60, but folded: nearly half of them **metres off**, now noticed and not used |
| 4 a second, the sharpest of 3 | 24 to 51 of 60 (it varies) | **53 of 60, within 2 cm** (median) |

The whole way from that shaky 15 s video, compared with the "after" room filmed calmly: all 3 changes
found and none made up (red cube moved, green ball removed, yellow cube added), in 9.7 minutes. The
ball had only 131 splats in that model. Things that small now count if a quarter of the photos show
them and they look clearly unlike bare floor or wall.

**The lens.** COLMAP works out the lens together with the camera path, but it starts from a guess, a
mild zoom, and a phone's main camera is a wide angle. The first scan of a real room (36 s, handheld,
640 x 480) got stuck in between, and the whole room came out bent. Many phones write the lens into the
video, so now it is read from there; for the others the guess is a phone's main camera.

| The first real film | Focal length (true: 444) | Pictures placed | In the right place |
|---|---|---|---|
| COLMAP's own guess | 605 to 662 | 49 of 73 | none |
| Lens read from the video | 445 to 457 | **72 of 73** | **all 72** |
| Lens unknown, a phone's assumed | 445 to 457 | **72 of 73** | **all 72** |

"Right" means that three solutions agree, within 3 % of the path's size: this film alone with two
different solvers, and together with a second film of the room.

Before anything is built, the video gets a few-second check (`check_video.py`), so a bad video
is caught at once instead of after 20 minutes of COLMAP. The page also warns, before you film,
if the computer is missing COLMAP or Brush.

| Video check | Catches | On the generated test videos |
|---|---|---|
| length | under 10 s (bad), under 25 s (warning) | a 15 s video: **warning** |
| resolution | short side under 720 px | 800x600: **warning** |
| light | median brightness under 40 / 255 | a 42 % darker video: **bad** |
| blur | frames far blurrier than the video's own typical frame | blurred 40 % of the time: **bad** |
| speed | the picture sliding more than 80 % of its width in a second (phase correlation) | a far too fast pan: **bad**; a shaky 15 s lap: ok |
| movement | a camera that barely moves | a fixed camera: **bad** |

A good 40 s pan passes every check, and each bad video fails only the check it was made to fail.
The check takes a few seconds.

Phone video comes in more shapes than a test video, and each is handled before anything is built:

| Phone video | What would go wrong | What happens now |
|---|---|---|
| portrait, stored sideways with a rotation flag | measured sideways | measured and extracted upright |
| on its side, because the phone lay flat when recording started | *up* found 90° wrong, objects seen lying down | noticed from the camera path (whoever films turns around the vertical), and turned upright (`upright.py`) |
| 4K portrait | frames left at 1280 x 2276 (only the width was capped) | the longer side is capped |
| HEVC in a `.mov` (iPhone) | nothing | read as is |
| HDR (HLG or PQ, the default on many phones) | grey, washed-out frames: 40 % (HLG) and 64 % (PQ) of the colour saturation lost on a test video | tone-mapped to standard colours (Mobius): 96 % of the saturation kept |

The furnished room's "after" film was made once more the way a phone does it: portrait, while the
"before" is landscape, brightness and colour set by the phone as it pans, HEVC, uneven time
between pictures. Compared with the "before" film: 9 of 9 changes and no false one. Compared with the
other film of the same state: *no changes*. With the rotation flag taken out, so that the whole video
lies on its side: turned upright, and again 9 of 9 with no false one.

The HLG version of the "before" test video, built and compared with the "after" snapshot: blue box,
green ball and red cube labelled right, and the same 3 changes (red cube moved 0.86 m, green ball
removed, yellow cube added) in 10 minutes.

**Tidying up.** *Edit* next to the open snapshot in the viewer renames it, or deletes it with its video
and comparisons, after showing how much space that frees. Both only work on the computer SpaceDiff
runs on: other devices on the network can look, not delete.

The page uses the phone's own camera app, so it works on plain `http` and on any phone. Only
the viewer is opened to the network; it forwards `/api` to the API on `localhost`. Videos are
saved in `data/uploads/` and never leave your computer. Use this on your home network only, and
stop the viewer when you are done.

**Tested end to end on video.** Two 30 s videos circling the test room (before and after, rendered
from the synthetic scenes and encoded as H.264) went through the real tools: the video check,
ffmpeg, COLMAP 4.2.1 and Brush 0.3.0, then indexing, alignment and the diff, on a laptop
RTX 3050 with 4 GB.

| Step (per video) | Time | Result |
|---|---|---|
| video check | 2 s | every check ok |
| frames (2 per second) | under 1 s | 60 frames |
| COLMAP | 60 s | 60 of 60 cameras placed |
| Brush, 7,000 steps | 7 min | about 12,900 splats |
| find objects | 2.5 min | blue box, red cube, green ball (before); blue box, red cube, yellow cube (after) |

```text
[compare] done in 20.8 min
  3 change(s)
    moved    red cube (0.86 m)      truth 0.89 m, calibrated from the blue box's 0.5 m edge
    removed  green ball
    added    yellow cube
```

<p align="center"><img src="docs/assets/video_diff.jpg" alt="The viewer showing a snapshot trained by Brush from video: a checker floor, a blue box, the red cube with an arrow from where it was, and the new yellow cube, each change in a box, with the list of three changes in the side panel and a before/after bar below" width="100%"></p>

The same diff again, uploaded through the phone page (`Quick`): 10.3 minutes from upload to
result, the same 3 changes, the move at 0.84 m.

The run found problems that synthetic scans could not show, all now fixed:

- **Haze.** A trained splat fills the air with big, nearly transparent blobs (about 28 % of
  splats here). Seen through a mask they were voted into objects: one became a "red cube" five
  times the size of the room. Splats under 15 % opacity, or more than 5x the usual size, are now
  left out of objects.
- **Calibration.** The edge of a trained splat object is smeared with a little floor and blur,
  so the outermost splats measured the 0.5 m box at 0.93 m. Edges are now measured where the
  middle 90 % of the object's splats lie (within about 10 % here, within 0.4 % on the synthetic
  scans).
- **The 3D view.** The viewer framed the whole splat from outside, but a trained splat wraps the
  room in a shell (the walls, or the background of the photos), so it showed a dark ball. It now
  starts at one of the scan's real cameras, looking where the phone looked.

Brush's default of 30,000 steps takes about 30 minutes per video on this GPU.

The sections below are the same steps one at a time.

<details open>
<summary><b>1 · Install the tools (Windows)</b></summary>

<br>

```powershell
winget install Gyan.FFmpeg
winget install astral-sh.uv
winget install OpenJS.NodeJS.LTS
```

Then download and unzip:

- **COLMAP**: GitHub releases of `colmap/colmap` (pick the CUDA build if you have an NVIDIA GPU)
- **Brush**: GitHub releases of `ArthurBrussee/brush` (`brush-app-x86_64-pc-windows-msvc.zip`)

Tested with COLMAP 4.2.1 (CUDA build) and Brush 0.3.0. Tell SpaceDiff where they are (or put
them on your `PATH`), then check:

```powershell
$env:SPACEDIFF_COLMAP = "C:\tools\colmap\COLMAP.bat"
$env:SPACEDIFF_BRUSH  = "C:\tools\brush\brush_app.exe"
uv run pipeline/scan.py --check
```

To keep the two paths for every new terminal (and for the API server), save them once:

```powershell
[Environment]::SetEnvironmentVariable("SPACEDIFF_COLMAP", "C:\tools\colmap\COLMAP.bat", "User")
[Environment]::SetEnvironmentVariable("SPACEDIFF_BRUSH", "C:\tools\brush\brush_app.exe", "User")
```

</details>

<details open>
<summary><b>2 · Turn a video into a snapshot</b></summary>

<br>

```powershell
uv run pipeline/scan.py room.mp4 --name scan_001
```

| Option | What it does |
|---|---|
| `--fps 2` | Frames per second to use (default: 2, more for a video under 30 s, less for one over 2 minutes) |
| `--max-width 1600` | Cap on the longer side of the frames |
| `--steps 30000` | Training steps |
| `--from-step train` | Resume from a stage |
| `--dry-run` | Print the commands only |
| `--import-ply export.ply` | Use a splat you trained in the Brush GUI |
| `--list` | Show all snapshots |

> [!TIP]
> On 4 GB GPUs use `--max-width 1280 --fps 1` to save memory.

> [!WARNING]
> Brush's CLI flags change between releases (the ones in `scan.py` match Brush 0.3.0). If
> training fails on an unknown flag, run `brush_app --help` and adjust `BRUSH_FLAGS` at the top
> of `pipeline/scan.py`.

</details>

<details open>
<summary><b>Check it before you trust a diff</b></summary>

<br>

```powershell
uv run pipeline/check_scan.py --name scan_001
```

```text
[check] vidroom_before
  ok    registration  60 of 60 frames placed
  ok    camera path   one walk without a leap
  ok    level phone   median roll 0.1 deg (90 % under 0.2)
  ok    phone height  2.02 units above the floor, varies ±16%
  ok    floaters      8.3% of splats are lone
  ok    sharpness     0% of keyframes much blurrier than the rest
  ok    indexed       3 objects, 1 walls/floors
  ok    calibrated    1 unit = 0.4963 m
  ready to diff
```

Each line is something a diff relies on: alignment finds *up* from the phone being held level,
partial rescans get their scale from the phone's height, and floaters turn into fake "added"
objects. (The output above is the "before" scan of the end-to-end video test. Floaters warn above
12 %: good scans from Brush measure 8 to 10 % and diff exactly, and the noise sweep stays exact up
to about 14 %. Above 20 % the run stops.)

</details>

<details open>
<summary><b>3 · View it</b></summary>

<br>

```powershell
cd viewer
npm install
npm run dev
```

Open <http://localhost:5173> and pick your scan from the list.

</details>

<details>
<summary><b>Capture tips</b></summary>

<br>

| Do | Avoid |
|---|---|
| Walk **slowly** around the room for 30–60 s | Fast pans and motion blur |
| Bright, even light | Mirrors and glass |
| Lots of overlap between frames | Blank white walls |
| Keep the scene still | People or pets walking through |

</details>

---

## Roadmap

- [x] Phone video to a 3D Gaussian splat, viewed in the browser; every scan saved as a snapshot
- [x] Find objects (SAM 2.1) and search them by meaning (SigLIP 2): *"red cube"* lights it up in 3D
- [x] Align two snapshots and diff them: moved / added / removed objects, verified in 3D
- [x] Robust to lighting changes between scans; distances in real metres
- [x] Partial rescans: align a scanned corner into the whole room; say when the answer is uncertain
- [x] A real before/after rescan of a real room
- [x] A second real room, to check the limits chosen on the first
- [ ] A third one, scored without changing anything, for a fair number
- [x] Timeline across many snapshots, with objects followed through gaps
- [x] Plain-English questions over the history (*"when did the red cube move?"*)
- [x] Many rooms: work out which room a new scan shows, and compare it with that room's last snapshot
- [x] Film from a phone: a capture page that uploads to your computer and shows the result
- [ ] A native capture app with live guidance (level, speed), live updates from AR glasses and robots

---

## Repo layout

```
spacediff/
├── pipeline/               Python
│   ├── scan.py                 video → 3D snapshot (ffmpeg → COLMAP → Brush)
│   ├── index_scan.py           snapshot → searchable 3D objects (SAM 2.1 + SigLIP 2)
│   ├── search.py               score objects against a text query
│   ├── server.py               FastAPI: search, diff, report, history, ask, upload, jobs
│   ├── uploads.py              videos arriving in pieces, continued after a lost connection
│   ├── library.py              titles, sizes, renaming and deleting snapshots
│   ├── names.py                names people give to objects, carried from snapshot to snapshot
│   ├── viewpoints.py           where to stand to see a thing: from where it was filmed
│   ├── boxes.py                upright boxes that fit the objects, for drawing
│   ├── eval_search.py          top-1 / top-3 accuracy
│   ├── align.py                align snapshot B onto A (sweep + RANSAC + trimmed ICP)
│   ├── diff_scans.py           moved / added / removed objects -> diff.json
│   ├── eval_diff.py            alignment error + change precision / recall
│   ├── answers.py              what people say about the changes of a real room, and the score
│   ├── scramble_scan.py        put a snapshot in a random frame (fair tests)
│   ├── sim3.py                 similarity transforms, Umeyama
│   ├── relight_scan.py         put a snapshot under different lighting (fair tests)
│   ├── noise_scan.py           add reconstruction noise: jitter, floaters, holes, colour
│   ├── eval_noise.py           diff accuracy across noise levels -> data/eval/noise.json
│   ├── check_scan.py           health check of a scan before trusting a diff
│   ├── check_video.py          a few-second check of a video before building it
│   ├── compare.py              two videos or snapshots -> checked diff + report, resumable
│   ├── start.py                one command to start everything, with a QR code for the phone
│   ├── locate.py               which known room is this scan? (or a new one)
│   ├── photos.py               do two scans' photos show the same place? (SIFT)
│   ├── jobs.py                 background jobs for the server: one at a time, continued after a restart
│   ├── proctree.py             stop a command with everything it started (COLMAP, Brush)
│   ├── awake.py                keep the computer from sleeping during a build
│   ├── eval_locate.py          right room / new room accuracy on the synthetic rooms
│   ├── colour_match.py         undo a lighting change: gain * b^gamma per channel
│   ├── calibrate.py            metres_per_unit from one known length
│   ├── grouping.py             which cut-outs to trust when they are joined into objects
│   ├── photo_check.py          do the other scan's photos still show a thing in its place?
│   ├── recognise.py            the same from another point of view, by its details and its cut-out
│   ├── labels.py               the names objects can get; floor, wall and ceiling are the room, not changes
│   ├── upright.py              stands a video up that was filmed on its side
│   ├── campath.py              could a person have walked this camera path?
│   ├── history.py              many snapshots -> one frame, object tracks with gaps
│   ├── ask.py                  plain-English questions over a history
│   ├── eval_history.py         questions made from the ground truth, scored
│   ├── report.py               shareable HTML change report with before/after photos
│   ├── demo.py                 build + score the whole synthetic demo in one command
│   ├── make_test_scene.py      synthetic rooms: before/after, and a second room (study)
│   └── render_test_views.py    synthetic photos + COLMAP cameras
├── tests/                  pytest, CPU only (geometry, colour, alignment, noise, history)
├── .github/workflows/      CI: tests + viewer build on every push
├── viewer/                 Vite + TypeScript + three.js + Spark; capture.html for phones
├── data/scans/             your scans (git-ignored, can be large)
└── docs/                   notes and README art (docs/assets/build_art.py)
```

---

## FAQ

<details>
<summary><b>Why Gaussian splats and not a mesh or a point cloud?</b></summary>

<br>
Splats train in minutes from ordinary phone video, look photo-real from any angle and render at
60 fps in a browser. Each splat is also a tiny, addressable piece of the room, which is what makes
"which splats belong to the red cube?" a question you can answer.
</details>

<details>
<summary><b>Why not segment the 3D scene directly?</b></summary>

<br>
3D segmentation models need 3D training data, which barely exists for messy real rooms. 2D models
like SAM 2.1 were trained on over a billion masks. Lifting their answers into 3D with camera
geometry gets the best of both.
</details>

<details>
<summary><b>Does it need the cloud?</b></summary>

<br>
No. Everything (COLMAP, Brush, SAM 2.1, SigLIP 2, the API and the viewer) runs on one laptop.
It was built and tested on a 4 GB RTX 3050.
</details>

<details>
<summary><b>Windows: "path too long" errors</b></summary>

<br>

Some tools still hit Windows' 260-character path limit. Either clone the repo to a short path
(for example `C:\dev\spacediff`), enable long paths (`LongPathsEnabled` in the registry, then
reboot), or keep scans outside the repo:

```powershell
$env:SPACEDIFF_DATA = "C:\sd"   # scans go to C:\sd\scans\<name>
```

</details>

<details>
<summary><b>The search box says the server is not running</b></summary>

<br>

Start the API in a second terminal: `uv run uvicorn server:app --app-dir pipeline --port 8000`.
The first search takes a few seconds while SigLIP 2 loads; after that it's fast. A scan only
shows up in search once `index_scan.py` has run on it.

</details>

---

## License

The code of SpaceDiff is under the [MIT License](LICENSE): use it, change it and share it, as long as the
license text stays with it.

The libraries and tools it uses keep their own licenses. One is stricter: SAM 2.1 runs through
[Ultralytics](https://github.com/ultralytics/ultralytics), which is under the AGPL-3.0. If you
build a product or a public service on SpaceDiff, read that license first, or run SAM 2.1 another way
(only `stage_segment` in `pipeline/index_scan.py` uses Ultralytics).

<div align="center">
<sub>A learning project · 3D Gaussian Splatting · SAM 2.1 · SigLIP 2 · three.js</sub>
</div>
