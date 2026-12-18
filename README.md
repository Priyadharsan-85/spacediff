# SpaceDiff — git for the physical world

> Scan a room with your phone. Every scan becomes a **3D snapshot** ("commit").
> SpaceDiff lines snapshots up, shows **what moved, appeared or disappeared**, and lets you
> ask in plain English: *"Where did I leave my charger?"*

**Status:** 🚧 Week 1 — phone video → 3D Gaussian splat → viewable in the browser.

---

## How it works

```
📱 Video ─► 🎞️ Frames ─► 📍 Camera poses ─► 🧊 3D Gaussian splat ─► 💾 Snapshot (commit)
 (phone)    (ffmpeg)      (COLMAP)            (Brush)                 data/scans/<name>/
                                                                           │
          🌐 Web viewer (Three.js + Spark) ◄────────────────────────────────┘
```

| Stage | Tool | What it does |
|---|---|---|
| Frames | `ffmpeg` | Pulls sharp still images out of the video |
| Camera poses | COLMAP | Works out where the phone was for each frame |
| 3D scene | Brush | Trains millions of tiny coloured blobs (Gaussian splats) |
| Snapshot | `pipeline/scan.py` | Saves `scene.ply` + `meta.json` as a dated commit |
| Viewer | Three.js + Spark | Spin, zoom and switch between snapshots in the browser |

## Repo layout

```
spacediff/
├── pipeline/       Python: video → 3D snapshot (scan.py), synthetic test scenes
├── viewer/         Web app: shows snapshots in 3D
├── data/scans/     Your scans (git-ignored, can be large)
└── docs/           Week plans + devlog
```

## Try it in 2 minutes (no camera, no COLMAP)

Generate a synthetic before/after room and open the viewer:

```powershell
uv run pipeline/make_test_scene.py --variant before
uv run pipeline/make_test_scene.py --variant after
cd viewer
npm install
npm run dev
```

Open <http://localhost:5173> and switch between `test_before` and `test_after`: the red cube
moved, the green ball is gone and a yellow cube appeared. That's what SpaceDiff will detect
automatically in Week 3.

## Quickstart (real scans)

### 1. Install the tools (Windows)

```powershell
winget install Gyan.FFmpeg
winget install astral-sh.uv
winget install OpenJS.NodeJS.LTS
```

Then download and unzip:

- **COLMAP** — GitHub releases of `colmap/colmap` (pick the CUDA build if you have an NVIDIA GPU)
- **Brush** — GitHub releases of `ArthurBrussee/brush` (`brush-app-x86_64-pc-windows-msvc.zip`)

Tell SpaceDiff where they are (or put them on your `PATH`):

```powershell
$env:SPACEDIFF_COLMAP = "C:\tools\colmap\COLMAP.bat"
$env:SPACEDIFF_BRUSH  = "C:\tools\brush\brush_app.exe"
```

Check everything is found:

```powershell
uv run pipeline/scan.py --check
```

### 2. Turn a video into a snapshot

```powershell
uv run pipeline/scan.py room.mp4 --name scan_001
```

Useful options: `--fps 2` (frames per second to extract), `--steps 30000` (training steps),
`--from-step train` (resume from a stage), `--dry-run` (print commands only),
`--import-ply export.ply` (use a splat you trained in the Brush GUI), `--list` (show snapshots).

> Brush's CLI flags change between releases. If training fails on an unknown flag, run
> `brush --help` and adjust `BRUSH_FLAGS` at the top of `pipeline/scan.py`.
> On 4 GB GPUs use `--max-width 1280 --fps 1` to save memory.

### 3. View it

```powershell
cd viewer
npm install
npm run dev
```

Open <http://localhost:5173> and pick your scan from the dropdown.

## Roadmap

- [x] **Week 1** — video → splat → browser viewer, snapshots as commits
- [ ] **Week 2** — find objects (SAM) + search by meaning (SigLIP): *"red mug"* highlights it in 3D
- [ ] **Week 3–4** — align two snapshots and diff them: moved / added / removed objects
- [ ] **Week 5–6** — timeline slider + plain-English questions over history
- [ ] **Later** — multi-room, mobile capture app, live updates from AR glasses / robots

Day-by-day plans: [Week 1](docs/week1-plan.md) · [Week 2](docs/week2-plan.md). See
[docs/devlog.md](docs/devlog.md) for progress notes.

## Capture tips

Walk **slowly** around the room for 30–60 s, bright even light, lots of overlap between frames.
Avoid mirrors, glass, blank white walls and moving people.
