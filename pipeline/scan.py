# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pillow"]
# ///
"""SpaceDiff scan pipeline: phone video -> 3D Gaussian splat snapshot ("commit").

Stages (run in order, resume any time with --from-step):
  frames   ffmpeg pulls still images out of the video        -> input/
  colmap   COLMAP works out where the camera was per frame    -> colmap/images + colmap/sparse/0
  train    Brush trains the Gaussian splat                    -> exports/*.ply
  publish  save scene.ply + meta.json, copy into the viewer   -> scene.ply, viewer/public/scans/

Examples:
  uv run pipeline/scan.py --check
  uv run pipeline/scan.py room.mp4 --name scan_001
  uv run pipeline/scan.py --name scan_001 --from-step train
  uv run pipeline/scan.py --name scan_001 --import-ply my_export.ply   # trained in the Brush GUI
  uv run pipeline/scan.py --list

Tool locations: put ffmpeg / COLMAP / Brush on PATH, or set
SPACEDIFF_FFMPEG, SPACEDIFF_COLMAP, SPACEDIFF_BRUSH to the executables.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
# Scans can live elsewhere (e.g. a bigger drive): set SPACEDIFF_DATA to a folder.
SCANS_DIR = Path(os.environ.get("SPACEDIFF_DATA", REPO_ROOT / "data")) / "scans"
VIEWER_SCANS_DIR = REPO_ROOT / "viewer" / "public" / "scans"
STAGES = ["frames", "colmap", "train", "publish"]

TOOLS = {
    # name: (env var, candidate executables on PATH)
    "ffmpeg": ("SPACEDIFF_FFMPEG", ["ffmpeg"]),
    "colmap": ("SPACEDIFF_COLMAP", ["colmap", "COLMAP.bat", "colmap.exe"]),
    "brush": ("SPACEDIFF_BRUSH", ["brush", "brush_app", "brush-app"]),
}

# Flags passed to Brush for headless training. Brush's CLI changes between releases:
# if your version rejects one of these, run `brush --help` and adjust here,
# or add extra flags with --brush-args "...".
BRUSH_FLAGS = ["--total-steps", "{steps}", "--export-every", "{steps}",
               "--export-path", "{export_dir}", "--export-name", "export_{{iter}}.ply"]


FRAMES_MIN, FRAMES_MAX = 60, 240  # pictures per video, unless --fps says otherwise
PHONE_LENS = 0.75  # focal length of a phone's main camera, as a share of the picture's longer side
PLACED_ENOUGH = 0.85              # share of the pictures COLMAP must place, or it gets a second try
CANDIDATES = 3                    # look at this many times as many pictures, keep the sharpest ones


# ---------------------------------------------------------------- helpers

def log(msg: str) -> None:
    print(f"[spacediff] {msg}", flush=True)


def find_tool(name: str) -> str | None:
    env_var, candidates = TOOLS[name]
    override = os.environ.get(env_var)
    if override:
        return override if Path(override).exists() or shutil.which(override) else None
    for candidate in candidates:
        found = shutil.which(candidate)
        if found:
            return found
    return None


def require_tool(name: str, dry_run: bool) -> str:
    path = find_tool(name)
    if path:
        return path
    if dry_run:
        return name
    env_var, _ = TOOLS[name]
    sys.exit(f"[spacediff] ERROR: {name} not found. Add it to PATH or set {env_var}. "
             f"Run `uv run pipeline/scan.py --check`.")


def run(cmd: list[str], dry_run: bool, cwd: Path | None = None, fatal: bool = True) -> None:
    printable = " ".join(shlex.quote(str(c)) for c in cmd)
    log(f"$ {printable}")
    if dry_run:
        return
    try:
        subprocess.run([str(c) for c in cmd], check=True, cwd=cwd)
    except subprocess.CalledProcessError as err:
        if fatal:
            sys.exit(f"[spacediff] ERROR: command failed with exit code {err.returncode}")
        log(f"that command failed with exit code {err.returncode}")


def count_registered_images(sparse_model: Path) -> int:
    """images.bin starts with a uint64 count of registered images."""
    images_bin = sparse_model / "images.bin"
    if not images_bin.exists():
        return 0
    with images_bin.open("rb") as f:
        return struct.unpack("<Q", f.read(8))[0]


def trusted_cameras(sparse_model: Path) -> int:
    """Cameras placed on one walkable path, minus those that contradict it (see campath.py)."""
    from campath import believable
    from colmap_io import read_model

    if not count_registered_images(sparse_model):
        return 0
    return believable(read_model(sparse_model)[1].values())


def load_meta(scan_dir: Path) -> dict:
    meta_path = scan_dir / "meta.json"
    return json.loads(meta_path.read_text()) if meta_path.exists() else {}


def save_meta(scan_dir: Path, meta: dict) -> None:
    (scan_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def pick_fps(seconds: float) -> float:
    """Pictures per second to use: 2, but a short video still gives FRAMES_MIN pictures (someone who
    films for 15 seconds walks faster, so 2 a second would be too far apart), and a long one no more
    than FRAMES_MAX (they would mostly repeat each other, and COLMAP's time grows fast)."""
    if seconds <= 0:
        return 2.0
    return round(min(max(2.0, min(FRAMES_MIN / seconds, 6.0)), max(FRAMES_MAX / seconds, 0.5)), 3)


def sharpest(scores: list[float], group: int) -> list[int]:
    """The position of the best score in every group of `group` neighbours, in order."""
    return [max(range(i, min(i + group, len(scores))), key=lambda k: scores[k])
            for i in range(0, len(scores), group)]


def keep_sharpest(folder: Path, group: int) -> int:
    """Of every `group` pictures that follow each other keep the sharpest, named frame_0001.jpg on.
    A hand shakes many times a second, so a blurred moment has a clear one right next to it."""
    from check_video import picture_sharpness

    files = sorted(folder.glob("raw_*.jpg"))
    with ThreadPoolExecutor() as pool:
        keep = sharpest(list(pool.map(picture_sharpness, files)), group)
    for n, k in enumerate(keep, 1):
        files[k].rename(folder / f"frame_{n:04d}.jpg")
    for f in folder.glob("raw_*.jpg"):
        f.unlink()
    return len(keep)


# ---------------------------------------------------------------- stages

def stage_frames(video: Path, scan_dir: Path, fps: float | None, max_width: int,
                 dry_run: bool, meta: dict) -> None:
    ffmpeg = require_tool("ffmpeg", dry_run)
    input_dir = scan_dir / "input"
    # Extract into a folder of its own and rename it when all frames are there: compare.py resumes
    # after this stage if input/ has frames, so a stopped extraction must not leave some in it.
    part = scan_dir / "input.part"
    if not dry_run:
        for d in (input_dir, part):
            if d.exists():
                shutil.rmtree(d)
        part.mkdir(parents=True)

    # HDR video (many phones film it by default) is tone-mapped to standard colours first.
    from check_video import HDR, probe, sdr_filter
    try:
        info = probe(video)
    except (ValueError, OSError, SystemExit):
        info = {}  # ffmpeg itself will say what is wrong with the file
    transfer = info.get("transfer")
    fps = fps or pick_fps(info.get("duration", 0))
    if transfer in HDR:
        log(f"HDR video ({HDR[transfer]}): converting to standard colours")
        meta["hdr"] = HDR[transfer]
    # Downscale very large frames: faster COLMAP + training, little quality loss. The longer side
    # is capped, so a portrait 4K video is not left at 1280 x 2276.
    scale = (f"scale='if(gte(iw,ih),min({max_width},iw),-2)':'if(gte(iw,ih),-2,min({max_width},ih))'")
    vf = ",".join(f for f in (f"fps={fps * CANDIDATES:g}", sdr_filter(transfer), scale) if f)
    run([ffmpeg, "-hide_banner", "-loglevel", "error", "-i", video,
         "-vf", vf, "-q:v", "2", part / "raw_%05d.jpg"], dry_run)
    if not dry_run:
        keep_sharpest(part, CANDIDATES)
        part.rename(input_dir)

    frames = len(list(input_dir.glob("*.jpg")))
    meta.update(video=video.name, fps=fps, frames=frames, lens_mm=info.get("lens_mm"))
    log(f"extracted {frames} frames ({fps:g} a second, the sharpest of {CANDIDATES} each time) -> {input_dir}")
    if not dry_run and frames < 20:
        log("WARNING: fewer than 20 frames. Use a longer video or a higher --fps.")


def lens_args(pictures: Path, lens_mm: float | None) -> list[str]:
    """What to tell COLMAP about the lens. Its own guess is a focal length of 1.2 x the longer side,
    a mild zoom; the main camera of a phone is a wide angle of 0.65 to 0.85. From so far off it can
    settle in between, and then the whole room is bent: that happened to the first real scan (605 to
    662 pixels instead of 444, and no camera in its true place)."""
    first = next(iter(sorted(pictures.glob("*.jpg"))), None)
    if lens_mm and first:
        from PIL import Image

        with Image.open(first) as im:
            w, h = im.size
        f = lens_mm / 34.6 * max(w, h)  # 34.6 mm: the longer side of a 4:3 sensor of that size
        return ["--ImageReader.camera_params", f"{f:.1f},{f:.1f},{w / 2:g},{h / 2:g},0,0,0,0"]
    return ["--ImageReader.default_focal_length_factor", str(PHONE_LENS)]


def stage_colmap(scan_dir: Path, dry_run: bool, meta: dict) -> None:
    colmap = require_tool("colmap", dry_run)
    input_dir = scan_dir / "input"
    db = scan_dir / "colmap.db"
    sparse_raw = scan_dir / "sparse_raw"
    out_dir = scan_dir / "colmap"

    if not dry_run:
        db.unlink(missing_ok=True)
        for d in (sparse_raw, scan_dir / "sparse_again", out_dir):
            if d.exists():
                shutil.rmtree(d)
    sparse_raw.mkdir(parents=True, exist_ok=True)

    # 1. Find distinctive points (corners, textures) in every frame.
    run([colmap, "feature_extractor", "--database_path", db, "--image_path", input_dir,
         "--ImageReader.single_camera", "1", "--ImageReader.camera_model", "OPENCV",
         *lens_args(input_dir, meta.get("lens_mm"))], dry_run)
    # 2. Match points between neighbouring frames (video -> sequential is ideal).
    run([colmap, "sequential_matcher", "--database_path", db], dry_run)
    # 3. Solve camera positions + a sparse 3D point cloud.
    def solve(out: Path) -> tuple[Path | None, int]:
        """COLMAP may split a video into several models (0, 1, ...): the best one, and how many
        cameras it places on a path somebody could have walked."""
        out.mkdir(parents=True, exist_ok=True)
        run([colmap, "mapper", "--database_path", db, "--image_path", input_dir,
             "--output_path", out], dry_run, fatal=False)
        models = [m for m in out.iterdir() if m.is_dir()]
        best = max(models, key=trusted_cameras, default=None)
        return best, trusted_cameras(best) if best else 0

    total = len(list(input_dir.glob("*.jpg")))
    best, placed = solve(sparse_raw)
    if not dry_run and placed < PLACED_ENOUGH * total and total <= FRAMES_MAX:
        # Where neighbours do not match (a blurred turn, a blank wall), the path breaks there. The
        # same spot is often in view again later, so compare every picture with every other one.
        log(f"only {placed}/{total} cameras placed: trying again, every frame against every other")
        # (fewer attempts per pair: most pairs show different things, and proving that takes longest)
        run([colmap, "exhaustive_matcher", "--database_path", db,
             "--TwoViewGeometry.max_num_trials", "2000"], dry_run)
        again, placed_again = solve(scan_dir / "sparse_again")
        log(f"second try: {placed_again}/{total} cameras placed")
        if placed_again > placed:
            best, placed = again, placed_again
    if dry_run:
        best = sparse_raw / "0"
    elif best is None:
        sys.exit("[spacediff] ERROR: COLMAP could not reconstruct the scene. "
                 "Record again more slowly, with more light and overlap.")

    # 4. Remove lens distortion so Brush gets simple pinhole cameras.
    run([colmap, "image_undistorter", "--image_path", input_dir, "--input_path", best,
         "--output_path", out_dir, "--output_type", "COLMAP"], dry_run)

    if dry_run:
        return
    # Brush / 3DGS expect colmap/sparse/0/*.bin
    sparse = out_dir / "sparse"
    model0, part = sparse / "0", sparse / "0.part"  # renamed last: sparse/0 means "this stage is done"
    part.mkdir(parents=True, exist_ok=True)
    for f in sparse.iterdir():
        if f.is_file():
            shutil.move(str(f), part / f.name)
    from upright import stand_up

    if stand_up(out_dir / "images", part):
        log("the video lies on its side: pictures and cameras turned upright")
        meta["turned"] = True
    part.rename(model0)

    registered = count_registered_images(model0)
    meta["registered_frames"] = registered
    total = meta.get("frames") or len(list(input_dir.glob("*.jpg")))
    log(f"COLMAP placed {registered}/{total} cameras -> {out_dir}")
    if total and registered < 0.6 * total:
        log("WARNING: many frames were not placed. Expect a blurry splat; "
            "consider re-recording more slowly.")


def stage_train(scan_dir: Path, steps: int, brush_args: str, dry_run: bool,
                meta: dict) -> None:
    brush = require_tool("brush", dry_run)
    export_dir = scan_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    flags = [f.format(steps=steps, export_dir=export_dir) for f in BRUSH_FLAGS]
    run([brush, scan_dir / "colmap", *flags, *shlex.split(brush_args)], dry_run)
    meta["train_steps"] = steps


def stage_publish(scan_dir: Path, name: str, dry_run: bool, meta: dict) -> None:
    export_dir = scan_dir / "exports"
    plys = sorted(export_dir.glob("*.ply"), key=lambda p: p.stat().st_mtime) if export_dir.exists() else []
    if not plys:
        if dry_run:
            log(f"(dry run) would copy newest {export_dir}/*.ply -> scene.ply")
            return
        sys.exit(f"[spacediff] ERROR: no .ply found in {export_dir}. "
                 "Train first, or use --import-ply <file>.")
    latest = plys[-1]
    scene = scan_dir / "scene.ply"
    if not dry_run:
        part = scan_dir / "scene.ply.part"  # a half-copied scene.ply would count as a finished build
        shutil.copy2(latest, part)
        part.replace(scene)
        VIEWER_SCANS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(scene, VIEWER_SCANS_DIR / f"{name}.ply")
    meta["scene_mb"] = round(latest.stat().st_size / 1e6, 1)
    log(f"snapshot saved: {scene} ({meta['scene_mb']} MB)")
    update_viewer_manifest(dry_run)


def start_view(scan_dir: Path) -> dict | None:
    """Where the viewer should start: at a real camera of the scan (the one nearest the middle of
    the path), looking the way it looked, at the typical distance of what it saw. Framing the whole
    splat from outside does not work for trained splats: they wrap the room in a shell (walls, or
    the background of the photos) that hides everything inside."""
    try:
        import numpy as np
        from align import up_from_cameras
        from colmap_io import read_model
        from splat_io import read_ply_vertices, solid_splats
        _, images = read_model(scan_dir / "colmap" / "sparse" / "0")
        v = read_ply_vertices(scan_dir / "scene.ply")
    except Exception:  # no camera poses (imported splat) or no numpy: the viewer frames the box
        return None
    if not images:
        return None
    C = np.array([im.center for im in images.values()])
    F = np.array([im.R.T @ np.array([0.0, 0.0, 1.0]) for im in images.values()])  # viewing directions
    i = int(np.argmin(np.linalg.norm(C - np.median(C, axis=0), axis=1)))
    X = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)[solid_splats(v)]
    d = X - C[i]
    dist = np.linalg.norm(d, axis=1)
    ahead = (d @ F[i]) > 0.9 * dist  # within about 25 degrees of straight ahead
    depth = float(np.median(dist[ahead])) if ahead.sum() >= 10 else 1.0
    up = up_from_cameras(images.values())  # so the viewer can stand the room upright
    view = {"position": C[i].round(4).tolist(), "target": (C[i] + F[i] * depth).round(4).tolist(),
            "up": np.asarray(up, float).round(4).tolist()}
    return view


def update_viewer_manifest(dry_run: bool) -> None:
    """viewer/public/scans/scans.json lists every published snapshot for the dropdown."""
    entries = []
    for scan_dir in sorted(d for d in SCANS_DIR.iterdir() if d.is_dir()) if SCANS_DIR.exists() else []:
        meta = load_meta(scan_dir)
        if (VIEWER_SCANS_DIR / f"{scan_dir.name}.ply").exists():
            entries.append({
                "name": scan_dir.name,
                "file": f"scans/{scan_dir.name}.ply",
                "title": meta.get("title"),
                "created": meta.get("created"),
                "frames": meta.get("frames"),
                "view": start_view(scan_dir),
            })
    entries.sort(key=lambda e: e["created"] or "")  # oldest first, newest last
    if not dry_run:
        VIEWER_SCANS_DIR.mkdir(parents=True, exist_ok=True)
        (VIEWER_SCANS_DIR / "scans.json").write_text(json.dumps(entries, indent=2) + "\n")
    log(f"viewer manifest updated ({len(entries)} scans)")


# ---------------------------------------------------------------- commands

def cmd_check() -> int:
    ok = True
    for name, (env_var, _) in TOOLS.items():
        path = find_tool(name)
        status = path if path else f"NOT FOUND  (put on PATH or set {env_var})"
        print(f"  {name:<7} {status}")
        ok &= path is not None
    gpu = shutil.which("nvidia-smi")
    if gpu:
        out = subprocess.run([gpu, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True)
        print(f"  gpu     {out.stdout.strip() or 'nvidia-smi found'}")
    else:
        print("  gpu     no NVIDIA GPU detected (COLMAP will use CPU, Brush still works)")
    print("\nAll tools found. Ready to scan!" if ok else "\nSome tools are missing (see above).")
    return 0 if ok else 1


def cmd_list() -> int:
    scans = sorted(d for d in SCANS_DIR.iterdir() if d.is_dir()) if SCANS_DIR.exists() else []
    if not scans:
        print("No scans yet. Try: uv run pipeline/scan.py room.mp4 --name scan_001")
        return 0
    for scan_dir in scans:
        meta = load_meta(scan_dir)
        done = "ok" if (scan_dir / "scene.ply").exists() else "incomplete"
        print(f"  {scan_dir.name:<24} {meta.get('created', '?'):<20} "
              f"frames={meta.get('frames', '?'):<5} {done}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="SpaceDiff: phone video -> 3D snapshot",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__.split("Examples:")[1])
    p.add_argument("video", nargs="?", type=Path, help="phone video of the space")
    p.add_argument("--name", help="snapshot name (default: scan_<date>_<time>)")
    p.add_argument("--fps", type=float, help="frames per second to use (default: 2, more for a short video)")
    p.add_argument("--max-width", type=int, default=1600,
                   help="downscale frames whose longer side is bigger than this")
    p.add_argument("--steps", type=int, default=30000, help="Brush training steps (default 30000)")
    p.add_argument("--brush-args", default="", help="extra flags passed to Brush")
    p.add_argument("--from-step", choices=STAGES, default="frames", help="resume from this stage")
    p.add_argument("--import-ply", type=Path, help="use a .ply you exported yourself, then publish")
    p.add_argument("--dry-run", action="store_true", help="print commands without running them")
    p.add_argument("--check", action="store_true", help="check that the tools are installed")
    p.add_argument("--list", action="store_true", help="list existing snapshots")
    args = p.parse_args()

    if args.check:
        return cmd_check()
    if args.list:
        return cmd_list()

    start = "publish" if args.import_ply else args.from_step
    if start == "frames" and not args.video:
        p.error("a video is required (or use --from-step / --import-ply with --name)")
    if start != "frames" and not args.name:
        p.error("--name is required when resuming or importing")
    if args.video and not args.video.exists():
        p.error(f"video not found: {args.video}")

    name = args.name or datetime.now().strftime("scan_%Y%m%d_%H%M%S")
    scan_dir = SCANS_DIR / name
    if start != "frames" and not scan_dir.exists() and not args.import_ply:
        p.error(f"no existing scan named {name} in {SCANS_DIR}")
    scan_dir.mkdir(parents=True, exist_ok=True)

    meta = load_meta(scan_dir)
    meta.setdefault("name", name)
    meta.setdefault("created", datetime.now().isoformat(timespec="seconds"))
    timings = meta.setdefault("timings_s", {})

    if args.import_ply:
        if not args.import_ply.exists():
            p.error(f"ply not found: {args.import_ply}")
        (scan_dir / "exports").mkdir(exist_ok=True)
        if not args.dry_run:
            shutil.copy2(args.import_ply, scan_dir / "exports" / args.import_ply.name)

    log(f"snapshot '{name}' -> {scan_dir}")
    for stage in STAGES[STAGES.index(start):]:
        log(f"== {stage} ==")
        t0 = time.perf_counter()
        if stage == "frames":
            stage_frames(args.video.resolve(), scan_dir, args.fps, args.max_width, args.dry_run, meta)
        elif stage == "colmap":
            stage_colmap(scan_dir, args.dry_run, meta)
        elif stage == "train":
            stage_train(scan_dir, args.steps, args.brush_args, args.dry_run, meta)
        elif stage == "publish":
            stage_publish(scan_dir, name, args.dry_run, meta)
        timings[stage] = round(time.perf_counter() - t0, 1)
        log(f"{stage} done in {timings[stage]}s")
        if not args.dry_run:
            save_meta(scan_dir, meta)

    log("all done! View it with: cd viewer; npm run dev")
    return 0


if __name__ == "__main__":
    sys.exit(main())
