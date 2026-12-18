<div align="center">

<img src="docs/assets/hero.svg" alt="SpaceDiff: scan a room, see what changed, ask where things are" width="100%">

<h3>Scan a room with your phone. Every scan becomes a 3D snapshot.<br>
SpaceDiff shows <em>what moved, appeared or vanished</em> and lets you search the room with words.</h3>

![Status](https://img.shields.io/badge/status-week%202%20%E2%80%94%20search%20by%20words-ffcc00?style=for-the-badge)
![Python](https://img.shields.io/badge/python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.8-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-6-3178C6?style=for-the-badge&logo=typescript&logoColor=white)
![three.js](https://img.shields.io/badge/three.js-Spark%20splats-000000?style=for-the-badge&logo=threedotjs&logoColor=white)

**[See it](#-see-it)** ·
**[How it works](#-how-it-works)** ·
**[Try it in 2 minutes](#-try-it-in-2-minutes)** ·
**[Search with words](#-search-a-room-with-words)** ·
**[Real scans](#-real-scans)** ·
**[Roadmap](#%EF%B8%8F-roadmap)** ·
**[FAQ](#-faq)**

</div>

---

## 👀 See it

<table>
<tr>
<td width="50%" align="center"><b>1 · A scan is a 3D snapshot</b><br>
<img src="docs/assets/orbit.gif" alt="Orbiting a Gaussian-splat room" width="100%"><br>
<sub>Millions of tiny coloured blobs (Gaussian splats) you can fly around in the browser.</sub></td>
<td width="50%" align="center"><b>2 · Two snapshots → a diff</b><br>
<img src="docs/assets/diff.gif" alt="Before/after with moved, added and removed boxes" width="100%"><br>
<sub>Red cube <b>moved</b>, green ball <b>removed</b>, yellow cube <b>added</b>.</sub></td>
</tr>
<tr>
<td colspan="2" align="center"><b>3 · Search the room with words</b><br>
<img src="docs/assets/search.gif" alt="Typing red cube; the camera flies to the red cube and a yellow 3D box lights up" width="70%"><br>
<sub>Type <i>"red cube"</i>: SpaceDiff finds the 3D object, draws a box around it and flies the camera there.</sub></td>
</tr>
</table>

> [!NOTE]
> The GIFs above are real renders of the synthetic test rooms that ship with the repo
> (`pipeline/make_test_scene.py`), so you can reproduce every frame without a camera.
> Rebuild all README art with `uv run docs/assets/build_art.py`.

---

## 🧠 How it works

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
    subgraph W1["🧊 Week 1 · Capture"]
        direction LR
        V["📱 Phone video"] --> F["🎞️ Frames<br/><sub>ffmpeg</sub>"]
        F --> P["📍 Camera poses<br/><sub>COLMAP</sub>"]
        P --> S["🧊 3D Gaussian splat<br/><sub>Brush</sub>"]
    end

    subgraph W2["🔍 Week 2 · Understand"]
        direction LR
        K["🖼️ ~20 keyframes"] --> M["✂️ Masks<br/><sub>SAM 2.1</sub>"]
        M --> E["🧬 Meaning vectors<br/><sub>SigLIP 2</sub>"]
        E --> L["📐 Lift to 3D<br/><sub>project splats</sub>"]
        L --> O["📦 3D objects"]
    end

    subgraph W3["🔀 Week 3–4 · Diff"]
        direction LR
        A["🧭 Align snapshots"] --> D["➕➖↗️ moved / added / removed"]
    end

    subgraph OUT["🌐 You"]
        direction LR
        Q["🔎 Text search API<br/><sub>FastAPI</sub>"] --> UI["🌐 Viewer<br/><sub>three.js + Spark</sub>"]
    end

    W1 -- "splat + camera poses" --> W2
    W2 -- "3D objects" --> W3
    W2 -- "objects + meaning vectors" --> OUT
    W3 -. "diff boxes" .-> OUT

    classDef done fill:#1d3b2a,stroke:#7ee08a,color:#e6e8ee
    classDef todo fill:#1a1d26,stroke:#5c6378,color:#9aa1b2,stroke-dasharray:4 3
    class V,F,P,S,K,M,E,L,O,Q,UI done
    class A,D todo
```

| Stage | Tool | What it does | Status |
|---|---|---|:-:|
| Frames | `ffmpeg` | Pulls sharp still images out of the video | ✅ |
| Camera poses | COLMAP | Works out where the phone was for each frame | ✅ |
| 3D scene | Brush | Trains millions of Gaussian splats (Rust + WebGPU) | ✅ |
| Snapshot | `pipeline/scan.py` | Saves `scene.ply` + `meta.json` as a dated "commit" | ✅ |
| Viewer | three.js + Spark | Spin, zoom and switch between snapshots in the browser | ✅ |
| Objects | SAM 2.1 | Cuts out every object in ~20 keyframes | ✅ |
| Meaning | SigLIP 2 | Gives every cut-out a 768-number "meaning vector" | ✅ |
| Lift to 3D | `pipeline/index_scan.py` | Projects splats into the photos, groups cut-outs into 3D objects | ✅ |
| Search | FastAPI + viewer | Text → best 3D object → highlight box + camera fly-to | ✅ |
| Diff | *Week 3–4* | Align two snapshots and match objects between them | 🔜 |

### How "segment in 2D, lift to 3D" works

Segmenting 3D blobs directly is hard. Segmenting **photos** is a solved problem. So SpaceDiff cuts
objects out of the photos and lets every splat **vote** for the cut-outs it lands in:

```mermaid
flowchart TB
    subgraph views["Same red cube, seen from 3 keyframes"]
        direction LR
        m1["✂️ mask in view 3"]
        m2["✂️ mask in view 9"]
        m3["✂️ mask in view 14"]
    end
    splats(["🧊 splats project into each photo<br/>(camera pose + depth test)"])
    splats --> m1 & m2 & m3
    m1 & m2 & m3 --> link{"share splats? IoU > 0.3<br/>look alike? cos > 0.7"}
    link -- yes --> obj["📦 one 3D object: red cube<br/>keeps splats that land in its masks<br/>in ≥ 50% of the views where they're visible"]
    link -- no --> sep["kept as separate objects"]
```

### What happens when you search

```mermaid
sequenceDiagram
    autonumber
    actor You
    participant V as 🌐 Viewer
    participant API as ⚡ FastAPI
    participant S as 🧬 SigLIP 2
    participant I as 📦 Scene index

    You->>V: types "red cube"
    V->>API: GET /api/search?scan=test_after&q=red cube
    API->>S: embed "a photo of a red cube." (+2 templates)
    S-->>API: 768-d text vector
    API->>I: score every object by its 3 best views
    I-->>API: #11 red cube · 98% match
    API-->>V: label, 3D box, centre, score
    V->>V: draw yellow box, ease camera over 0.9 s
    V-->>You: 🎯 there it is
```

<details>
<summary><b>📐 The camera maths (click to expand)</b></summary>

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

Linked masks are merged with union-find. A splat joins an object only if it lands inside that
object's masks in at least half of the views where it is visible. This stops the floor under a
cube from being swallowed by it.

Search scores an object by the **mean of its 3 best views** instead of one averaged embedding:
a cube photographed head-on is a better match for *"red cube"* than a blurry side view. SigLIP's
sigmoid head turns the score into a probability:

$$
p = \sigma\big(s \cdot \cos(\mathbf{q}, \mathbf{e}) + b\big)
$$

</details>

---

## 🚀 Try it in 2 minutes

No camera, no COLMAP, no GPU: generate a synthetic before/after room and open the viewer.

```powershell
uv run pipeline/make_test_scene.py --variant before
uv run pipeline/make_test_scene.py --variant after
cd viewer
npm install
npm run dev
```

Open <http://localhost:5173> and switch between `test_before` and `test_after`. Spot the
three differences, then check them against the diff GIF above. 😉

---

## 🔎 Search a room with words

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

### 📊 Results so far

| Room | Masks → 3D objects | Top-1 | Top-3 |
|---|---|:-:|:-:|
| `test_before` (red cube, blue box, green ball) | 467 → 35 | **3 / 3** | **3 / 3** |
| `test_after` (cube moved, ball gone, yellow cube added) | 476 → 34 | **3 / 3** | **3 / 3** |

A hit only counts if the returned **3D box** overlaps the true object with IoU ≥ 0.25, so a box
that also swallows the floor does not count.

<details>
<summary><b>⚙️ Index stages and options</b></summary>

<br>

`index_scan.py` runs five stages; resume with `--from-step <stage>` or run one with `--only <stage>`.

| Stage | Output in `data/scans/<name>/semantic/` | Key options |
|---|---|---|
| `keyframes` | `keyframes.json` (sharpest frame per chunk) | `--keyframes 20` |
| `segment` | `masks/*.npz`, `masks.json`, `debug/*_masks.jpg` | `--sam-model sam2.1_t.pt`, `--prefer large` |
| `embed` | `mask_embeddings.npy` | `--siglip-model google/siglip2-base-patch16-224` |
| `lift` | `mask_splats.npz`, `debug/*_proj.jpg` | `--debug`, `--depth-cell 4` |
| `group` | `objects.json`, `object_embeddings.npy`, `splat_object_ids.npy` | `--merge-overlap 0.3 --merge-cos 0.7 --core-ratio 0.5` |

For a real scan: `uv run pipeline/index_scan.py --name scan_001 --debug`, then open
`semantic/debug/*_proj.jpg`. **The projected dots must sit on the objects.** If they don't,
the camera poses or the splat orientation are off.

</details>

---

## 📱 Real scans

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

Tell SpaceDiff where they are (or put them on your `PATH`), then check:

```powershell
$env:SPACEDIFF_COLMAP = "C:\tools\colmap\COLMAP.bat"
$env:SPACEDIFF_BRUSH  = "C:\tools\brush\brush_app.exe"
uv run pipeline/scan.py --check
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
| `--fps 2` | Frames per second to extract |
| `--steps 30000` | Training steps |
| `--from-step train` | Resume from a stage |
| `--dry-run` | Print the commands only |
| `--import-ply export.ply` | Use a splat you trained in the Brush GUI |
| `--list` | Show all snapshots |

> [!TIP]
> On 4 GB GPUs use `--max-width 1280 --fps 1` to save memory.

> [!WARNING]
> Brush's CLI flags change between releases. If training fails on an unknown flag, run
> `brush --help` and adjust `BRUSH_FLAGS` at the top of `pipeline/scan.py`.

</details>

<details open>
<summary><b>3 · View it</b></summary>

<br>

```powershell
cd viewer
npm install
npm run dev
```

Open <http://localhost:5173> and pick your scan from the dropdown.

</details>

<details>
<summary><b>🎥 Capture tips</b></summary>

<br>

| ✅ Do | ❌ Avoid |
|---|---|
| Walk **slowly** around the room for 30–60 s | Fast pans and motion blur |
| Bright, even light | Mirrors and glass |
| Lots of overlap between frames | Blank white walls |
| Keep the scene still | People or pets walking through |

</details>

---

## 🗺️ Roadmap

```mermaid
timeline
    title SpaceDiff build plan
    Week 1 : Video to splat : Snapshots as commits : Browser viewer
    Week 2 : SAM 2.1 masks : SigLIP 2 search : Lift 2D masks to 3D objects
    Week 3-4 : Align two snapshots : Match objects : Moved / added / removed
    Week 5-6 : Timeline slider : Questions over history
    Later : Multi-room : Mobile capture app : AR glasses and robots
```

- [x] **Week 1**: video → splat → browser viewer, snapshots as commits
- [x] **Week 2**: find objects (SAM) + search by meaning (SigLIP): *"red cube"* highlights it in 3D
- [ ] **Week 3–4**: align two snapshots and diff them: moved / added / removed objects
- [ ] **Week 5–6**: timeline slider + plain-English questions over history
- [ ] **Later**: multi-room, mobile capture app, live updates from AR glasses / robots

Day-by-day plans: [Week 1](docs/week1-plan.md) · [Week 2](docs/week2-plan.md) ·
[Week 3](docs/week3-plan.md) ·
progress notes in [docs/devlog.md](docs/devlog.md).

---

## 🗂️ Repo layout

```
spacediff/
├── pipeline/               Python
│   ├── scan.py                 video → 3D snapshot (ffmpeg → COLMAP → Brush)
│   ├── index_scan.py           snapshot → searchable 3D objects (SAM 2.1 + SigLIP 2)
│   ├── search.py               score objects against a text query
│   ├── server.py               FastAPI search API
│   ├── eval_search.py          top-1 / top-3 accuracy
│   ├── make_test_scene.py      synthetic before/after rooms
│   └── render_test_views.py    synthetic photos + COLMAP cameras
├── viewer/                 Vite + TypeScript + three.js + Spark
├── data/scans/             your scans (git-ignored, can be large)
└── docs/                   week plans, devlog, README art (docs/assets/build_art.py)
```

---

## ❓ FAQ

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
<summary><b>🪟 Windows: "path too long" errors</b></summary>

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

<div align="center">
<sub>Built week by week as a learning project · 3D Gaussian Splatting · SAM 2.1 · SigLIP 2 · three.js</sub>
</div>
