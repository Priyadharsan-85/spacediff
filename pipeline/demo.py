"""Build the whole synthetic demo with one command, and score it.

  uv run pipeline/demo.py            # skips steps whose output already exists
  uv run pipeline/demo.py --fresh    # rebuild everything
  uv run pipeline/demo.py --scores   # only print the scores

What it makes (all in data/scans/ unless SPACEDIFF_DATA says otherwise):

  test_before            original room: red cube, blue box, green ball
  test_after             changed room: cube moved, ball gone, yellow cube added
  test_after_scrambled   test_after in a random frame (scale, rotation, shift)
  test_after_dim         ...and 40 % darker, warmer
  test_restored          the original layout again, in another frame, 40 % brighter, cooler
  test_partial           only one corner of the original room filmed (red cube, green ball)
  test_partial_scrambled ...in a random frame
  test_study             a second, different room: wooden floor, purple box, orange ball, red cube
  test_study_after       ...changed: ball moved, red cube gone, white ball added
  test_study_after_scrambled  ...in a random frame
  history demo_room      the four as one timeline (before, scrambled, dim, restored)

Indexing runs SAM 2.1 and SigLIP 2: under 2 minutes per scan on a 4 GB laptop GPU (SAM in FP16).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scan  # noqa: E402
from scan import SCANS_DIR  # noqa: E402

HISTORY_SCANS = ["test_before", "test_after_scrambled", "test_after_dim", "test_restored"]


def run(script: str, *args: str) -> None:
    cmd = [sys.executable, str(HERE / script), *args]
    print(f"\n$ uv run pipeline/{script} {' '.join(args)}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"  ({time.time() - t0:.0f} s)", flush=True)


def has(name: str, what: str = "scene.ply") -> bool:
    return (SCANS_DIR / name / what).exists()


def indexed(name: str) -> bool:
    return has(name, "semantic/objects.json")


def drop(name: str) -> None:
    """Delete a snapshot, its copy in the viewer and its manifest entry."""
    shutil.rmtree(SCANS_DIR / name, ignore_errors=True)
    (scan.VIEWER_SCANS_DIR / f"{name}.ply").unlink(missing_ok=True)
    scan.update_viewer_manifest(dry_run=False)


def build(fresh: bool) -> None:
    if fresh:
        for n in ["test_before", "test_after", "test_after_scrambled", "test_after_dim", "test_restored",
                  "_restored_frame", "test_partial", "test_partial_scrambled", "test_study", "test_study_after",
                  "test_study_after_scrambled"]:
            drop(n)

    for variant in ("before", "after"):
        name = f"test_{variant}"
        if not has(name):
            run("make_test_scene.py", "--variant", variant)
        if not has(name, "colmap/sparse/0/images.bin"):
            run("render_test_views.py", "--name", name)
        if not indexed(name):
            run("index_scan.py", "--name", name)

    if not indexed("test_after_scrambled"):
        run("scramble_scan.py", "--name", "test_after", "--out", "test_after_scrambled", "--seed", "1")
        run("index_scan.py", "--name", "test_after_scrambled", "--from-step", "lift")
    if not indexed("test_after_dim"):
        run("relight_scan.py", "--name", "test_after_scrambled", "--out", "test_after_dim",
            "--exposure", "0.6", "--wb", "1.1", "1.0", "0.8")
        run("index_scan.py", "--name", "test_after_dim", "--from-step", "segment")
    if not indexed("test_restored"):
        run("scramble_scan.py", "--name", "test_before", "--out", "_restored_frame", "--seed", "7")
        run("relight_scan.py", "--name", "_restored_frame", "--out", "test_restored",
            "--exposure", "1.4", "--wb", "0.9", "1.0", "1.1", "--gamma", "1.15")
        drop("_restored_frame")  # only a stepping stone
        run("index_scan.py", "--name", "test_restored", "--from-step", "segment")

    if not indexed("test_partial"):  # one corner only: red cube and green ball, no blue box
        run("make_test_scene.py", "--variant", "before", "--name", "test_partial")
        run("render_test_views.py", "--name", "test_partial", "--target", "-0.3", "0.4", "--orbit", "0.8",
            "--elevation", "0.9", "--arc", "225", "315", "--keep-seen")
        run("index_scan.py", "--name", "test_partial")
    if not indexed("test_partial_scrambled"):
        run("scramble_scan.py", "--name", "test_partial", "--out", "test_partial_scrambled", "--seed", "3")
        run("index_scan.py", "--name", "test_partial_scrambled", "--from-step", "lift")

    # a second, different room: telling rooms apart (locate.py)
    for variant in ("study", "study_after"):
        name = f"test_{variant}"
        if not indexed(name):
            run("make_test_scene.py", "--variant", variant, "--name", name)
            run("render_test_views.py", "--name", name, "--orbit", "2.3", "--elevation", "1.2")
            run("index_scan.py", "--name", name)
    if not indexed("test_study_after_scrambled"):
        run("scramble_scan.py", "--name", "test_study_after", "--out", "test_study_after_scrambled", "--seed", "5")
        run("index_scan.py", "--name", "test_study_after_scrambled", "--from-step", "lift")

    run("calibrate.py", "--name", "test_before", "--object", "blue box", "--edge", "shortest", "--metres", "0.5")
    run("history.py", "--name", "demo_room", "--scans", *HISTORY_SCANS)
    run("report.py", "--before", "test_before", "--after", "test_after_dim")


def scores() -> None:
    run("eval_search.py", "--name", "test_before")
    run("eval_diff.py", "--before", "test_before", "--after", "test_after_scrambled", "--seeds", "3")
    run("eval_diff.py", "--before", "test_before", "--after", "test_after_dim", "--seeds", "3", "--relight")
    run("eval_diff.py", "--before", "test_before", "--after", "test_restored", "--seeds", "0")
    run("eval_diff.py", "--before", "test_before", "--after", "test_partial_scrambled", "--seeds", "0")
    run("eval_diff.py", "--before", "test_partial_scrambled", "--after", "test_before", "--seeds", "0")
    run("eval_diff.py", "--before", "test_study", "--after", "test_study_after_scrambled", "--seeds", "0")
    run("eval_history.py", "--history", "demo_room")
    run("eval_locate.py")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fresh", action="store_true", help="delete the demo scans and rebuild them")
    p.add_argument("--scores", action="store_true", help="skip building; only run the evaluations")
    args = p.parse_args()
    t0 = time.time()
    try:
        if not args.scores:
            build(args.fresh)
        scores()
    except subprocess.CalledProcessError as e:
        print(f"\nstep failed (exit {e.returncode}): {' '.join(map(str, e.cmd[1:]))}")
        return 1
    print(f"\ndemo ready in {(time.time() - t0) / 60:.1f} min. Viewer: cd viewer; npm run dev")
    print("API (search, diff, history, ask): uv run uvicorn server:app --app-dir pipeline --port 8000")
    return 0


if __name__ == "__main__":
    sys.exit(main())
