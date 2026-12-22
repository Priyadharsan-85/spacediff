# /// script
# requires-python = ">=3.10"
# dependencies = []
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


def run(cmd: list[str], dry_run: bool, cwd: Path | None = None) -> None:
    printable = " ".join(shlex.quote(str(c)) for c in cmd)
    log(f"$ {printable}")
    if dry_run:
        return
    try:
        subprocess.run([str(c) for c in cmd], check=True, cwd=cwd)
    except subprocess.CalledProcessError as err:
        sys.exit(f"[spacediff] ERROR: command failed with exit code {err.returncode}")


def count_registered_images(sparse_model: Path) -> int:
    """images.bin starts with a uint64 count of registered images."""
    images_bin = sparse_model / "images.bin"
    if not images_bin.exists():
        return 0
    with images_bin.open("rb") as f:
        return struct.unpack("<Q", f.read(8))[0]


def load_meta(scan_dir: Path) -> dict:
    meta_path = scan_dir / "meta.json"
    return json.loads(meta_path.read_text()) if meta_path.exists() else {}


def save_meta(scan_dir: Path, meta: dict) -> None:
    (scan_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


# ---------------------------------------------------------------- stages

def stage_frames(video: Path, scan_dir: Path, fps: float, max_width: int,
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
        transfer = probe(video).get("transfer")
    except (ValueError, OSError):
        transfer = None  # ffmpeg itself will say what is wrong with the file
    if transfer in HDR:
        log(f"HDR video ({HDR[transfer]}): converting to standard colours")
        meta["hdr"] = HDR[transfer]
    # Downscale very large frames: faster COLMAP + training, little quality loss. The longer side
    # is capped, so a portrait 4K video is not left at 1280 x 2276.
    scale = (f"scale='if(gte(iw,ih),min({max_width},iw),-2)':'if(gte(iw,ih),-2,min({max_width},ih))'")
    vf = ",".join(f for f in (f"fps={fps}", sdr_filter(transfer), scale) if f)
    run([ffmpeg, "-hide_banner", "-loglevel", "error", "-i", video,
         "-vf", vf, "-q:v", "2", part / "frame_%04d.jpg"], dry_run)
    if not dry_run:
        part.rename(input_dir)

    frames = len(list(input_dir.glob("*.jpg")))
    meta.update(video=video.name, fps=fps, frames=frames)
    log(f"extracted {frames} frames -> {input_dir}")
    if not dry_run and frames < 20:
        log("WARNING: fewer than 20 frames. Use a longer video or a higher --fps.")


def stage_colmap(scan_dir: Path, dry_run: bool, meta: dict) -> None:
    colmap = require_tool("colmap", dry_run)
    input_dir = scan_dir / "input"
    db = scan_dir / "colmap.db"
    sparse_raw = scan_dir / "sparse_raw"
    out_dir = scan_dir / "colmap"

    if not dry_run:
        db.unlink(missing_ok=True)
        for d in (sparse_raw, out_dir):
            if d.exists():
                shutil.rmtree(d)
    sparse_raw.mkdir(parents=True, exist_ok=True)

    # 1. Find distinctive points (corners, textures) in every frame.
    run([colmap, "feature_extractor", "--database_path", db, "--image_path", input_dir,
         "--ImageReader.single_camera", "1", "--ImageReader.camera_model", "OPENCV"], dry_run)
    # 2. Match points between neighbouring frames (video -> sequential is ideal).
    run([colmap, "sequential_matcher", "--database_path", db], dry_run)
    # 3. Solve camera positions + a sparse 3D point cloud.
    run([colmap, "mapper", "--database_path", db, "--image_path", input_dir,
         "--output_path", sparse_raw], dry_run)

    # COLMAP may split into several models (0, 1, ...). Keep the one with most cameras.
    best = sparse_raw / "0"
    if not dry_run:
        models = [m for m in sparse_raw.iterdir() if m.is_dir()]
        if not models:
            sys.exit("[spacediff] ERROR: COLMAP could not reconstruct the scene. "
                     "Record again more slowly, with more light and overlap.")
        best = max(models, key=count_registered_images)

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
    p.add_argument("--fps", type=float, default=2.0, help="frames per second to extract (default 2)")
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
