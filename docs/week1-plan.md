# Week 1 — phone video → 3D room in the browser

**Goal by Sunday:** record your room, turn it into a 3D Gaussian splat, view it in the SpaceDiff
viewer, and save every scan as a dated snapshot. About 2–3 hours a day.

| Day | Task | Done when |
|---|---|---|
| 1 | Install tools, clone repo, `uv run pipeline/scan.py --check`, try the test scenes | `--check` is all green and the viewer shows `test_before` / `test_after` |
| 2 | Record a good video, extract frames | ~60–120 sharp frames in `data/scans/scan_001/input/` |
| 3 | COLMAP camera poses (GUI first, then `--from-step colmap`) | Point cloud + camera path visible; most frames registered |
| 4 | Train the splat with Brush (GUI or `--from-step train`) | `scan_001` looks like your room |
| 5 | Read and tweak `viewer/src/main.ts` | You can explain every line; add one feature (e.g. auto-rotate) |
| 6 | Run the whole pipeline in one command on a second video | `scan.py room.mp4 --name scan_002` works end to end |
| 7 | Move 3 things, rescan, write the README GIF + post your progress | Two real scans with **known** changes, written in `docs/devlog.md` |

## Day 1 — setup

```powershell
uv run pipeline/scan.py --check
uv run pipeline/make_test_scene.py --variant before
uv run pipeline/make_test_scene.py --variant after
cd viewer; npm install; npm run dev
```

Learn: watch one "3D Gaussian Splatting explained" video. Key idea: *a scene made of millions
of tiny, soft, coloured, see-through blobs.*

## Day 2 — capture

- Walk **slowly** in a loop, 30–60 s, phone steady, bright even light
- Lots of overlap between moments; avoid mirrors, glass, blank walls, moving people

```powershell
uv run pipeline/scan.py room.mp4 --name scan_001 --dry-run   # see what will run
uv run pipeline/scan.py room.mp4 --name scan_001             # stops at COLMAP if not installed yet
```

Open `data/scans/scan_001/input/` and delete blurry frames.

## Day 3 — camera poses (the key concept of the week)

1. COLMAP GUI → *Reconstruction → Automatic reconstruction* on `input/`. Look at the camera pyramids.
2. Then: `uv run pipeline/scan.py --name scan_001 --from-step colmap`
3. Learn: open `colmap/sparse/0` in the COLMAP GUI (*File → Import model*) and read about
   `images.bin` — every photo's **rotation (quaternion) + position**.

## Day 4 — train the splat

- Easiest: open Brush, load `data/scans/scan_001/colmap`, train, export `.ply`, then
  `uv run pipeline/scan.py --name scan_001 --import-ply path\to\export.ply`
- Or headless: `uv run pipeline/scan.py --name scan_001 --from-step train`
  (run `brush --help` first; if a flag differs in your Brush version, edit `BRUSH_FLAGS` in `scan.py`)

## Day 5 — understand the viewer

Read `viewer/src/main.ts` top to bottom. Ideas to add yourself:
auto-rotate toggle, a splat count in the info bar, keyboard shortcuts for next/previous snapshot.

## Day 6 — one command, end to end

`uv run pipeline/scan.py room2.mp4 --name scan_002` and compare timings in `meta.json`.

## Day 7 — prepare for change detection

Move 3 objects, write exactly what you changed in `docs/devlog.md`, rescan as `scan_003`.
This is your real-world before/after dataset with known answers (the synthetic one is
`test_before` / `test_after`).

## Troubleshooting

| Problem | Fix |
|---|---|
| COLMAP registers few frames | Video too fast/dark: re-record slower, brighter |
| Foggy splat / floating blobs | More overlap, more steps, delete blurry frames |
| Out of GPU memory (4 GB cards) | `--max-width 1280`, fewer frames (`--fps 1`), fewer `--steps` |
| Scene upside-down in viewer | Click **Flip** |
| No GPU at all | Run COLMAP + Brush on Colab or a rented GPU, view locally |

**Next week:** find objects with SAM + search by meaning with SigLIP — typing "red mug" highlights it in 3D.
