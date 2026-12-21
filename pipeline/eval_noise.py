"""How much reconstruction noise can the diff take? A sweep over the flaws of real splat scans.

For every noise level, BOTH scans get their own random noise (real rescans are noisy on both
sides), then two diffs are scored:

  changes      original room  ->  changed room (scrambled)            3 true changes
  false alarm  original room  ->  original room (scrambled, relit)    0 true changes

  uv run pipeline/eval_noise.py                  # the standard sweep, about 1 minute per level
  uv run pipeline/eval_noise.py --only phone     # one level

Results go to data/eval/noise.json and a Markdown table on stdout.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import align as al  # noqa: E402
import eval_diff as ev  # noqa: E402
import scan  # noqa: E402
from sim3 import Sim3, rotation_error_deg  # noqa: E402

BEFORE, AFTER, SAME = "test_before", "test_after_scrambled", "test_restored"

# name: (jitter metres, floaters share, holes share, colour std)
LEVELS = {
    "clean": (0.0, 0.0, 0.0, 0.0),
    "jitter 5 mm": (0.005, 0, 0, 0),
    "jitter 1 cm": (0.01, 0, 0, 0),
    "jitter 2 cm": (0.02, 0, 0, 0),
    "jitter 4 cm": (0.04, 0, 0, 0),
    "floaters 5 %": (0, 0.05, 0, 0),
    "floaters 10 %": (0, 0.10, 0, 0),
    "floaters 20 %": (0, 0.20, 0, 0),
    "holes 20 %": (0, 0, 0.20, 0),
    "holes 40 %": (0, 0, 0.40, 0),
    "colour ±0.05": (0, 0, 0, 0.05),
    "colour ±0.10": (0, 0, 0, 0.10),
    "phone": (0.01, 0.05, 0.10, 0.04),
    "bad phone": (0.02, 0.10, 0.25, 0.08),
}


def run(script: str, *args: str) -> None:
    subprocess.run([sys.executable, str(HERE / script), *args], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def noisy_copy(src: str, out: str, level: tuple, seed: int) -> None:
    j, f, d, c = level
    run("noise_scan.py", "--name", src, "--out", out, "--jitter", str(j), "--floaters", str(f),
        "--drop", str(d), "--colour", str(c), "--seed", str(seed))
    run("index_scan.py", "--name", out, "--from-step", "lift")


def alignment_error(before: str, after: str) -> dict:
    info = json.loads((al.diff_dir(before, after) / "align.json").read_text())
    T = Sim3.from_json(info["after_to_before"])
    _, fa = ev.original_meta(before)
    _, fb = ev.original_meta(after)
    truth = fa.compose(fb.inverse())  # after's frame -> original -> before's frame
    return {"rot_deg": rotation_error_deg(T.R, truth.R),
            "scale_pct": abs(T.s / truth.s - 1) * 100,
            "shift_pct": float(np.linalg.norm(T.t - truth.t) / info["room_size"] * 100),
            "ambiguous": bool(info.get("ambiguous"))}


def score(before: str, after: str) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        r = ev.eval_changes(before, after, 0.25, rerun=True)
    diff = json.loads((al.diff_dir(before, after) / "diff.json").read_text())
    return {**r, **alignment_error(before, after),
            "kinds": sorted(c["type"] for c in diff["changes"] if c["type"] != "not_scanned")}


def evaluate(name: str, level: tuple) -> dict:
    tag = "nz_" + "".join(ch for ch in name if ch.isalnum())[:12]
    names = {k: f"{tag}_{k}" for k in ("b", "a", "s")}
    try:
        for (k, src), seed in zip({"b": BEFORE, "a": AFTER, "s": SAME}.items(), (1, 2, 3)):
            noisy_copy(src, names[k], level, seed)
        # history.py and the viewer must not see these: subprocess diffs only, cleaned up below
        al.run(names["b"], names["a"], log=lambda *_: None)
        al.run(names["b"], names["s"], log=lambda *_: None)
        return {"changes": score(names["b"], names["a"]), "false_alarm": score(names["b"], names["s"])}
    finally:
        for n in names.values():
            shutil.rmtree(scan.SCANS_DIR / n, ignore_errors=True)
            (scan.VIEWER_SCANS_DIR / f"{n}.ply").unlink(missing_ok=True)
        scan.update_viewer_manifest(dry_run=False)


def table(results: dict) -> str:
    rows = ["| Noise (both scans) | Alignment error | Changes: precision / recall | False changes on an unchanged room |",
            "|---|---|---|---|"]
    for name, r in results.items():
        c, f = r["changes"], r["false_alarm"]
        rot = max(c["rot_deg"], f["rot_deg"])
        align = f"{rot:.2f}°" + (" (flagged uncertain)" if c["ambiguous"] or f["ambiguous"] else "")
        rows.append(f"| {name} | {align} | {c['precision']:.2f} / {c['recall']:.2f} | {f['predicted']} |")
    return "\n".join(rows)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--only", nargs="*", help="level names to run (default: all)")
    args = p.parse_args()
    out = scan.SCANS_DIR.parent / "eval" / "noise.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    for name, level in LEVELS.items():
        if args.only and not any(o in name for o in args.only):
            continue
        t0 = time.time()
        results[name] = {"level": dict(zip(("jitter_m", "floaters", "holes", "colour"), level)),
                         **evaluate(name, level)}
        c, f = results[name]["changes"], results[name]["false_alarm"]
        print(f"{name:<14} rot {c['rot_deg']:.3f}/{f['rot_deg']:.3f} deg  changes P {c['precision']:.2f} "
              f"R {c['recall']:.2f} {c['kinds']}  false {f['kinds']}  ({time.time() - t0:.0f} s)", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2) + "\n")
    print("\n" + table({k: results[k] for k in LEVELS if k in results}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
