"""Two videos (or snapshots) of the same room in, a change report out: the whole pipeline.

  uv run pipeline/compare.py monday.mp4 friday.mp4 --name desk
  uv run pipeline/compare.py scan_001 friday.mp4                  # reuse a snapshot you already have
  uv run pipeline/compare.py friday.mp4                           # which room is it? (locate.py) then diff
  uv run pipeline/compare.py monday.mp4 friday.mp4 --name desk --calibrate door 2.0
  uv run pipeline/compare.py monday.mp4 friday.mp4 --name desk --dry-run

Each side is a video file or the name of an existing snapshot. For a video it runs
  check_video.py a few seconds: too short, dark, blurred or fast? stops on BAD unless --force
  scan.py        video -> splat (ffmpeg, COLMAP, Brush)       snapshot <name>_before / <name>_after
  index_scan.py  splat -> 3D objects (SAM 2.1, SigLIP 2)
then, for the pair,
  check_scan.py  is each scan good enough? stops on BAD unless --force
  calibrate.py   optional: metres from one object you know, copied to the other scan
  diff_scans.py  align, then what moved / appeared / disappeared
  report.py      a shareable HTML page with before/after photos

With one input, the new scan is built and indexed, locate.py finds which known snapshot shows the
same room, and that one is the before. A room nobody scanned before is just saved as a snapshot.

Steps whose output already exists are skipped, so after a failure just run the same command again.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scan import SCANS_DIR  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


@dataclass
class Side:
    name: str                 # snapshot name
    video: Path | None = None  # set when it has to be built from a video


@dataclass
class Step:
    script: str
    args: list[str] = field(default_factory=list)
    why: str = ""

    def command(self) -> str:
        quoted = [f'"{a}"' if " " in a else a for a in self.args]
        return f"uv run pipeline/{self.script} {' '.join(quoted)}"


def resolve(arg: str, default_name: str, exists: Callable[[Path], bool] = Path.exists) -> Side:
    """A video path becomes a new snapshot; anything else must be an existing snapshot's name."""
    p = Path(arg)
    if p.suffix.lower() in VIDEO_EXT:
        if not exists(p):
            raise SystemExit(f"video not found: {p}")
        return Side(default_name, p)
    if not exists(SCANS_DIR / arg / "scene.ply"):
        raise SystemExit(f"'{arg}' is neither a video ({', '.join(sorted(VIDEO_EXT))}) nor a snapshot in {SCANS_DIR}")
    return Side(arg)


def side_steps(side: Side, *, exists: Callable[[Path], bool] = Path.exists, fps: float | None = None,
               max_width: int | None = None, steps: int | None = None) -> list[Step]:
    """Build (from its video) and index one snapshot, skipping what is already on disk."""
    out: list[Step] = []
    d = SCANS_DIR / side.name
    if side.video is not None and not exists(d / "scene.ply"):
        out.append(Step("check_video.py", [str(side.video)], f"check the video for {side.name}"))
        extra = []
        if fps:
            extra += ["--fps", str(fps)]
        if max_width:
            extra += ["--max-width", str(max_width)]
        if steps:
            extra += ["--steps", str(steps)]
        # resume where an earlier run stopped, instead of re-extracting frames
        # (frames count as done only if the first one was written: a failed ffmpeg leaves input/ empty)
        resume = ["--from-step", "colmap"] if exists(d / "input" / "frame_0001.jpg") and not exists(d / "colmap" / "sparse" / "0") \
            else ["--from-step", "train"] if exists(d / "colmap" / "sparse" / "0") else []
        args = ([str(side.video)] if not resume else []) + ["--name", side.name] + resume + extra
        out.append(Step("scan.py", args, f"build snapshot {side.name}"))
    if not exists(d / "semantic" / "objects.json"):
        out.append(Step("index_scan.py", ["--name", side.name], f"find objects in {side.name}"))
    return out


def plan(before: Side, after: Side, *, exists: Callable[[Path], bool] = Path.exists,
         fps: float | None = None, max_width: int | None = None, steps: int | None = None,
         calibrate: tuple[str, float] | None = None, realign: bool = False) -> list[Step]:
    """The steps still to run, skipping what is already on disk."""
    out: list[Step] = []
    for side in (before, after):
        out += side_steps(side, exists=exists, fps=fps, max_width=max_width, steps=steps)
    out.append(Step("check_scan.py", ["--name", before.name], "health check"))
    out.append(Step("check_scan.py", ["--name", after.name], "health check"))
    if calibrate:
        label, metres = calibrate
        out.append(Step("calibrate.py", ["--name", before.name, "--object", label, "--metres", str(metres)],
                        "metres from a known length"))
    diff = ["--before", before.name, "--after", after.name] + (["--realign"] if realign else [])
    out.append(Step("diff_scans.py", diff, "align and compare"))
    if calibrate:
        out.append(Step("calibrate.py", ["--name", after.name, "--from", before.name], "copy metres through the alignment"))
    out.append(Step("report.py", ["--before", before.name, "--after", after.name], "shareable report"))
    return out


def health(name: str) -> tuple[str, list[str]]:
    """Worst status of a scan's health check, and its problem lines."""
    from check_scan import check  # numpy/scipy only

    checks = check(name)
    worst = "bad" if any(c.status == "bad" for c in checks) else "warn" if any(c.status == "warn" for c in checks) else "ok"
    lines = [f"{c.status.upper():4} {c.name}: {c.value}" + (f" -> {c.advice}" if c.advice else "")
             for c in checks if c.status in ("warn", "bad")]
    return worst, lines


def summary(before: str, after: str) -> list[str]:
    from align import diff_dir
    from answers import shown
    from names import on_diff

    d = diff_dir(before, after)
    diff = shown(on_diff(json.loads((d / "diff.json").read_text())))
    # diff_scans.py works this out from either snapshot (an uncalibrated new scan of a room gets
    # the calibrated old scan's scale, through the alignment)
    mpu = diff.get("metres_per_unit")
    real = [c for c in diff["changes"] if c["type"] != "not_scanned"]
    unseen = len(diff["changes"]) - len(real)
    real.sort(key=lambda c: "doubt" in c)
    maybe = sum("doubt" in c for c in real)
    lines = [f"{len(real) - maybe} change(s)" + (f" and {maybe} maybe" if maybe else "") + (f", {unseen} object(s) only one scan looked at" if unseen else "")]
    for c in real:
        if c["type"] == "moved":
            far = f"{c['distance'] * mpu:.2f} m" if mpu else f"{c['distance']:.2f} units"
            line = f"  moved    {c['label']} ({far})"
        else:
            line = f"  {c['type']:<8} {c['label']}"
        lines.append(line + (f"   maybe: {c['doubt']}" if "doubt" in c else ""))
    if diff.get("align", {}).get("ambiguous"):
        lines.append("  WARNING: the alignment is uncertain; rescan more of the room before trusting this")
    report = d / "report.html"
    if report.exists():
        lines.append(f"report: {report}")
    return lines


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__.split("\n", 2)[2])
    p.add_argument("scans", nargs="+", metavar="BEFORE AFTER",
                   help="two videos or snapshot names; or just the new one, to find its room first")
    p.add_argument("--name", help="two videos: names them <name>_before / <name>_after (default room); "
                                  "one video: the new snapshot's name (default scan_<date>_<time>)")
    p.add_argument("--calibrate", nargs=2, metavar=("OBJECT", "METRES"),
                   help="an object in the before scan and its longest edge in metres, e.g. door 2.0")
    p.add_argument("--fps", type=float, help="passed to scan.py")
    p.add_argument("--max-width", type=int, help="passed to scan.py (1280 on 4 GB GPUs)")
    p.add_argument("--steps", type=int, help="Brush training steps, passed to scan.py")
    p.add_argument("--realign", action="store_true", help="recompute the alignment even if one is saved")
    p.add_argument("--force", action="store_true", help="diff even if a health check says BAD")
    p.add_argument("--dry-run", action="store_true", help="print the steps without running them")
    p.add_argument("--result", type=Path, help="also write the outcome as JSON here (used by the server)")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # names may be in any script, a Windows log file may not

    def done(**out) -> int:
        if args.result:
            args.result.write_text(json.dumps(out, indent=2) + "\n")
        return 0

    if len(args.scans) > 2:
        p.error("give one or two videos / snapshots")
    if not args.dry_run:
        from awake import stay_awake
        stay_awake()
    t_all = time.time()
    build = dict(fps=args.fps, max_width=args.max_width, steps=args.steps)
    if len(args.scans) == 1:
        after = resolve(args.scans[0], args.name or datetime.now().strftime("scan_%Y%m%d_%H%M%S"))
        pre = side_steps(after, **build)
        if args.dry_run:
            pre.append(Step("locate.py", ["--scan", after.name], "which room is it? the diff steps follow"))
            show(pre)
            return done(dry_run=True, after=after.name, steps=[s.command() for s in pre])
        code = execute(pre, args.force)
        if code:
            return code
        from locate import locate, previous, remember

        print(f"\n[compare] which room is {after.name}?", flush=True)
        best, _ = locate(after.name)
        if best is None:
            remember(after.name, after.name)
            print(f"\n[compare] {after.name} is a room no snapshot shows yet: saved, nothing to compare with. "
                  "Your next scan of this room will be compared with it.")
            return done(new_room=True, after=after.name, before=None, changes=[])
        last = previous(after.name, best)
        print(f"[compare] same room as {best.name}" + ("; the alignment is uncertain" if best.ambiguous else "")
              + (f"; its latest earlier snapshot is {last}" if last != best.name else ""))
        before = Side(last)
    else:
        name = args.name or "room"
        videos = sum(Path(x).suffix.lower() in VIDEO_EXT for x in args.scans)
        # two videos: <name>_before / <name>_after; one video next to a snapshot: just <name>
        before = resolve(args.scans[0], f"{name}_before" if videos == 2 or not args.name else name)
        after = resolve(args.scans[1], f"{name}_after" if videos == 2 or not args.name else name)
    if before.name == after.name:
        p.error("before and after are the same snapshot")
    cal = (args.calibrate[0], float(args.calibrate[1])) if args.calibrate else None
    steps = plan(before, after, calibrate=cal, realign=args.realign, **build)

    print(f"[compare] {before.name} -> {after.name}: {len(steps)} steps")
    if args.dry_run:
        show(steps)
        return done(dry_run=True, before=before.name, after=after.name, steps=[s.command() for s in steps])
    code = execute(steps, args.force)
    if code:
        return code
    from locate import same_room

    same_room(before.name, after.name)
    print(f"\n[compare] done in {(time.time() - t_all) / 60:.1f} min")
    for line in summary(before.name, after.name):
        print(f"  {line}")
    from align import diff_dir
    from answers import shown
    from names import on_diff

    diff = shown(on_diff(json.loads((diff_dir(before.name, after.name) / "diff.json").read_text())))
    real = [c for c in diff["changes"] if c["type"] != "not_scanned"]
    return done(new_room=False, before=before.name, after=after.name,
                ambiguous=bool(diff.get("align", {}).get("ambiguous")),
                metres_per_unit=diff.get("metres_per_unit"),
                changes=[{k: c.get(k) for k in ("type", "label", "distance", "confidence", "doubt")} for c in real],
                not_scanned=len(diff["changes"]) - len(real), summary=summary(before.name, after.name))


def show(steps: list[Step]) -> None:
    for i, s in enumerate(steps, 1):
        print(f"  {i}. {s.command():<70}  # {s.why}")


def execute(steps: list[Step], force: bool) -> int:
    """Run the steps in order; health checks run in-process and stop on BAD unless forced."""
    for i, s in enumerate(steps, 1):
        print(f"\n[compare] {i}/{len(steps)} {s.why}\n$ {s.command()}", flush=True)
        if s.script == "check_video.py":
            from check_video import check, worst

            checks = check(Path(s.args[0]))
            status = worst(checks)
            print(f"  {Path(s.args[0]).name}: {status}")
            problems = [c for c in checks if c.status in ("warn", "bad")]
            for c in problems:
                print(f"    {c.status.upper():4} {c.name}: {c.value}" + (f" -> {c.advice}" if c.advice else ""))
            if status == "bad" and not force:
                bad = "; ".join(f"{c.name} {c.value}" for c in problems if c.status == "bad")
                print(f"\n[compare] stopped: the video failed its check ({bad}). Film again, "
                      "or pass --force to go on anyway.")
                return 2
            continue
        if s.script == "check_scan.py":
            worst, problems = health(s.args[1])
            print(f"  {s.args[1]}: {worst}")
            for line in problems:
                print(f"    {line}")
            if worst == "bad" and not force:
                print(f"\n[compare] stopped: {s.args[1]} failed its health check. Fix it and run again, "
                      "or pass --force to diff anyway.")
                return 2
            continue
        t0 = time.time()
        cmd = [sys.executable, str(HERE / s.script), *s.args]
        env = {**os.environ, "PYTHONUTF8": "1"}  # else a step stops at the first "↗" if its output goes to a file
        r = subprocess.run(cmd, env=env)
        if r.returncode != 0 and s.script == "index_scan.py":
            # Another program can disturb the graphics card for a moment. Trying again costs a
            # minute; giving up would leave ten minutes of building waiting for a person.
            print("\n[compare] finding the objects failed: trying once more", flush=True)
            time.sleep(5)
            r = subprocess.run(cmd, env=env)
        if r.returncode != 0:
            print(f"\n[compare] stopped: step {i} failed (exit {r.returncode}). Run the same command again "
                  "to resume; finished steps are skipped.")
            return r.returncode
        print(f"  ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
