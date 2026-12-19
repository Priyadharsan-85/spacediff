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

## 2026-12-19 — Week 3: git diff for rooms

- **Did:** `scramble_scan.py` (fair test: random scale/rotation/shift applied to splats + cameras), `align.py` (~670 starting rotations scored by same-colour overlap, then colour-aware trimmed ICP with scale), `diff_scans.py` (Hungarian matching + "is it really gone?" checks against the splats and cameras), `eval_diff.py`, and a viewer diff mode with a before/after slider, arrows and a change list. Synthetic room: alignment error < 0.001° / 0.001 % over 5 scrambles; changes precision 1.00, recall 1.00 in both directions; 0 false changes against a scrambled copy of itself.
- **Learned:** plain ICP can't fix even a 10° error on a flat floor, because nothing in a plane "feels" an in-plane rotation. Pairing points by xyz + colour pulls back ~20°, which set the sweep step to 15°. FPFH+RANSAC failed on the uniform synthetic floor, but a brute-force sweep scored by colour overlap never did. Whole-object SigLIP embeddings barely separate different small objects (0.83–0.95), so the splats' own median colour became the second matching gate. SAM cuts the floor into ~30 tiles per scan; the geometry check (old spot empty? new spot empty before?) rejected the 2 that looked like changes.
- **Next:** a real before/after rescan of my room, metres instead of units (`metres_per_unit`), and colour checks that survive different lighting.

## 2026-12-19 — Week 4: lighting and metres

- **Did:** `relight_scan.py` (new exposure / white balance / gamma on splats and photos, then re-index), `colour_match.py` (per-channel `a = gain · b^gamma`, fitted on matching percentiles before alignment and on the overlap after), the curve stored in `align.json` and applied before every colour test, `eval_diff.py --relight`, `calibrate.py` (metres from an object's edge, two points, or copied through an alignment), and a "lighting fixed" note in the viewer.
- **Numbers:** before the fix, 3 of 4 relit rescans misaligned by 28–100° and a 40 % darker rescan gave 38 fake changes. After: 10/10 align to < 0.01°, colours within 0.01–0.03 of the truth, and the dim rescan gives exactly the 3 real changes. Calibration recovers 0.5369 m/unit on the scrambled rescan (truth 0.5369).
- **Learned:** my first two colour fixes were worse than nothing. Free-form histogram matching copies noise in the colour proportions; regressing A colour on B colour over nearest-neighbour pairs fitted gamma 0.5 instead of 1.0 (regression dilution). A two-number curve on percentiles can't overfit and doesn't care who is paired with whom. Also: thin both clouds to the same voxel size before comparing their colour spreads.
- **Next:** a real before/after rescan with lamp light in the evening; tune `--radius` / `--empty` on real phone noise.

## 2026-12-19 — History and questions

- **Did:** `history.py` chains many snapshots into the first one's frame and follows every object as a track (from each diff's matched pairs, now saved in `diff.json`); `ask.py` answers *when / where / how far / still there / what changed* questions locally; `eval_history.py` builds questions from the ground truth; `/api/history`, `/api/ask`, and a timeline + Ask box in the viewer.
- **Numbers:** 4-snapshot synthetic history (changed, relit, restored): 13/13 questions right; the relight-only step gives 0 changes; the room vs a scrambled, 40 % brighter copy of itself gives 0 changes.
- **Learned:** a track needs gaps. The green ball leaves and comes back, and without rejoining (same label, embedding similarity 0.994, similar size) it would be two objects with half a story each.
- **Next:** see the timeline in the browser on a real multi-day scan of my room.

<!-- Template:
## YYYY-MM-DD — Day N: <title>

- **Did:**
- **Learned:**
- **Next:**
-->
