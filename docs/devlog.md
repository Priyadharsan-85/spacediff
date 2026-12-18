# Devlog

Three lines a day: what I did, what I learned, what's next. Future-you (and recruiters) will love this.

## 2026-12-18 — Day 0: repo started

- **Did:** scaffolded the repo — `scan.py` pipeline, Three.js + Spark viewer, synthetic before/after test scenes.
- **Learned:** a 3DGS `.ply` stores per-splat position, colour (spherical harmonics), opacity, scale and rotation.
- **Next:** install COLMAP + Brush, record the first real scan.

## 2026-12-18 — Week 2: search a room with words

- **Did:** SAM 2.1 masks + SigLIP 2 embeddings on 20 keyframes, lifted to 3D by projecting splats into each photo (depth-tested), grouped into objects with union-find; FastAPI search + viewer box/fly-to. Synthetic rooms: **3/3 top-1** on both `test_before` and `test_after` (strict 3D-IoU ≥ 0.25 hit rule).
- **Learned:** averaging an object's embeddings over all views blurs it, so scoring by its 3 best views fixed "red cube" ranking below the blue box. Merging masks on "overlap / smaller mask" let one floor mask chain the red cube to the blue box; IoU (overlap / union) can't chain like that. Windows' 260-char path limit bites uv, PIL and tsc: `SPACEDIFF_DATA` keeps scans on a short path.
- **Next:** record a real room, check `semantic/debug/*_proj.jpg`, then Week 3: align two snapshots and diff objects.

<!-- Template:
## YYYY-MM-DD — Day N: <title>

- **Did:**
- **Learned:**
- **Next:**
-->
