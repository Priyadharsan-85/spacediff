# Week 4: make the diff survive the real world

**Goal by Sunday:** scan your room in the afternoon, move one thing, rescan in the evening under
lamp light. SpaceDiff still says *"mug moved 1.20 m"*, in **metres**, with no fake changes.

Week 3 worked on a synthetic room where both scans had identical colours and nobody cared about
units. A real rescan breaks both: the phone picks a new exposure and white balance, and COLMAP's
"1 unit" is a different length every run. This week fixes those two things with tests you can run
without leaving your desk, and then tries it on a real rescan.

> **Reference implementation is in the repo** for Days 1–3 and 6: `pipeline/relight_scan.py`,
> `pipeline/colour_match.py`, `pipeline/calibrate.py`, `eval_diff.py --relight` and the lighting
> note in the viewer's diff panel. Days 4–5 need your phone and your room.

## Why lighting breaks everything

Every "is it the same?" test in Week 3 compares colours:

| Where | Test | What a 40 % darker rescan does to it |
|---|---|---|
| `align.py` coarse score | same-colour neighbour within 6 % of the room | most guesses score ~0, wrong one wins |
| `align.py` ICP | nearest neighbour in xyz + w·rgb | colour term pulls toward the wrong spots |
| `diff_scans.py` matching | median colours differ ≤ 0.25 | same object looks like a different one |
| `diff_scans.py` presence | same-colour splat within 1.5 % of the room | **every** surface looks "gone" |

Measured before the fix: 3 of 4 randomly relit rescans misaligned by **28–100°**, and the dim
rescan's diff reported **38 fake changes** (walls and floor "added").

## Day 1: a lighting test you control

Same trick as Week 3's scramble: make the change yourself, so you know the right answer.

```powershell
uv run pipeline/relight_scan.py --name test_after_scrambled --out test_after_dim --exposure 0.6 --wb 1.1 1.0 0.8
uv run pipeline/index_scan.py --name test_after_dim --from-step segment
```

`rgb' = clip(exposure · wb · rgb^gamma, 0, 1)`, applied to the splats **and the photos**, so SAM's
masks and SigLIP's embeddings see the new light too (that's why indexing restarts at `segment`;
it takes ~10 min on a 4 GB GPU). The relit copy keeps the scramble, so `eval_diff.py` still
knows the truth.

## Day 2: undo the lighting (the key concept)

Model the change per channel as a camera curve, a straight line in log space:

```
a = gain · b^gamma        ⇔        log a = log gain + gamma · log b
```

Two numbers per channel. Fit them twice:

1. **Before alignment** there are no point pairs, but most of the room is the same, so the two
   scans' colour *spreads* should match. Fit the line through matching percentiles (5th…95th).
2. **After alignment**, fit again on just the overlap: points of A with a B point nearby and vice
   versa, with both clouds thinned to the same voxel size.

Store the result in `align.json` and apply it to B's colours before **every** colour test.

Three things that went wrong while building it, each worth a sentence in your write-up:

- **Full histogram matching** (a free-form curve) was worse than no fix in good light: two scans of
  one room have slightly different colour *proportions*, and a free curve copies that noise.
  Mean colour error 0.112 against 0.049 for the two-number curve.
- **Regressing A's colour on B's** across nearest-neighbour pairs fitted gamma = 0.5 where 1.0 was
  right. Noisy pairs flatten a regression's slope (*regression dilution*). Percentiles don't care
  who is paired with whom.
- **Unequal sampling:** comparing a voxel-thinned A against every B splat changes the colour
  proportions again. Thin both the same way.

```powershell
uv run pipeline/eval_diff.py --before test_before --after test_after_dim --seeds 5 --relight
```

**Done when:** 10 random lightings (exposure ×0.6–1.5, each channel ±15 %, gamma 0.8–1.25) all
align to < 0.01°, colour error < 0.03, and the dim rescan finds exactly the 3 real changes.

## Day 3: metres, not units

One known length fixes the scale for a whole room:

```powershell
uv run pipeline/calibrate.py --name scan_001 --object "door" --edge middle --metres 0.80
uv run pipeline/calibrate.py --name scan_002 --from scan_001
```

- An object's size comes from the **smallest rotated box** around its splats (the axis-aligned box
  grows when the scan is tilted), after dropping the outer 2 % of splats (floaters).
- Pick the right edge: a door's *longest* edge is its height, the *middle* one its width.
- `--from` uses the alignment: `x_A = s R x_B + t`, so `metres_per_unit_B = metres_per_unit_A · s`.
  Calibrate a room once; every rescan inherits it.

**Done when:** on the synthetic pair, the blue box (0.5 m) gives 1.000 m/unit on the original and
the same number as `1 / scramble scale` on the scrambled rescan, both by object and by `--from`.

## Day 4: record a real before / after

1. Install COLMAP and Brush (README → *Real scans*), run `uv run pipeline/scan.py --check`.
2. **Before:** a slow 60–90 s loop around the room, phone at chest height, then a second loop
   lower down. Daylight. `uv run pipeline/scan.py before.mp4 --name room_before`
3. Change **three** things: move a mug ≥ 1 m, remove a bag, add a box. Write them down: that's
   your ground truth.
4. **After:** same path, evening, lamps on. `uv run pipeline/scan.py after.mp4 --name room_after`
5. Index both, calibrate `room_before` with a door or a sheet of A4 paper (0.297 m long edge).

## Day 5: diff it and tune

```powershell
uv run pipeline/diff_scans.py --before room_before --after room_after --debug
```

Open `data/scans/room_after/diff/room_before/debug/changes.png` and the viewer's **Compare with**. Expect to tune:

| Symptom | Knob |
|---|---|
| Real phone noise makes walls "removed" | `--radius` up (0.015 → 0.025) or `--empty` up (0.6 → 0.7) |
| A moved mug comes out as removed + added | `--min-sim` down (0.9 → 0.85) or `--max-colour` up |
| Things at the edge of one scan come out removed | they should be `not_scanned`: check `--min-seen` |
| Alignment fitness < 0.5 | rescan with more overlap; the sweep can't fix a room scanned half |

Write down each knob you changed and why. That table goes in the README.

## Day 6: show it

The viewer's diff panel now ends with *"lighting fixed: after scan was 40% darker"* when the
correction was noticeable, and distances read in metres once the room is calibrated.

## Day 7: measure and write up

- Synthetic: `eval_diff.py --relight` numbers in the README, before vs after the fix.
- Real: for your 3 changes, found / missed / false alarms, and the distance error in cm for the
  moved one (tape-measure it).
- Devlog: what broke on real data that the synthetic room never showed you.

## Commit as you go

```
feat(diff): survive lighting changes between scans
feat: real-world metres with calibrate.py
feat(viewer): say when the lighting was corrected
docs: week 4 plan, README and devlog
```
