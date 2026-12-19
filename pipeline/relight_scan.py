"""Copy a snapshot under different lighting, like a rescan on a cloudy evening would look.

A real rescan never has the same colours: the phone picks a new exposure and white balance,
and the sun moves. This applies one global lighting change to the splat colours AND the
photos (so masks and embeddings see it too):

    rgb' = clip(exposure * white_balance * rgb ** gamma, 0, 1)

  uv run pipeline/relight_scan.py --name test_after_scrambled --out test_after_dim --exposure 0.6 --wb 1.1 1.0 0.8
  uv run pipeline/index_scan.py --name test_after_dim --from-step segment

The photos changed, so the masks and embeddings are recomputed (from `segment` on).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan  # noqa: E402
from splat_io import SH_C0, read_ply_vertices, splat_colors, write_ply_vertices  # noqa: E402


@dataclass
class Lighting:
    exposure: float = 1.0
    wb: tuple[float, float, float] = (1.0, 1.0, 1.0)  # per-channel gain (white balance)
    gamma: float = 1.0

    def apply(self, rgb: np.ndarray) -> np.ndarray:
        """rgb in 0..1, any shape (..., 3)."""
        out = self.exposure * np.asarray(self.wb) * np.clip(rgb, 0, 1) ** self.gamma
        return np.clip(out, 0, 1)

    def undo(self, rgb: np.ndarray) -> np.ndarray:
        """Inverse of apply (exact except where apply clipped)."""
        return np.clip(np.clip(rgb, 0, 1) / (self.exposure * np.asarray(self.wb)), 0, 1) ** (1 / self.gamma)

    @classmethod
    def from_meta(cls, meta: dict) -> "Lighting":
        """The lighting a relit snapshot was given (identity for a normal one)."""
        d = meta.get("lighting")
        return cls(d["exposure"], tuple(d["wb"]), d["gamma"]) if d else cls()

    @classmethod
    def random(cls, rng: np.random.Generator, exposure=(0.6, 1.5), wb=0.15, gamma=(0.8, 1.25)) -> "Lighting":
        """Exposure x0.6-x1.5, each channel +-15 %, gamma 0.8-1.25: a dim/bright, warm/cool rescan."""
        return cls(float(np.exp(rng.uniform(*np.log(exposure)))),
                   tuple(float(g) for g in rng.uniform(1 - wb, 1 + wb, 3)),
                   float(np.exp(rng.uniform(*np.log(gamma)))))


def relight_splats(v: np.ndarray, light: Lighting) -> np.ndarray:
    """New splat array whose DC colour is the relit colour (no higher SH bands to fix)."""
    v = v.copy()
    rgb = light.apply(splat_colors(v))
    for c in range(3):
        v[f"f_dc_{c}"] = ((rgb[:, c] - 0.5) / SH_C0).astype(v[f"f_dc_{c}"].dtype)
    return v


def relight_image(src: Path, dst: Path, light: Lighting) -> None:
    im = PILImage.open(src)
    mode = im.mode
    a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    out = PILImage.fromarray((light.apply(a) * 255 + 0.5).astype(np.uint8))
    if mode == "RGBA":
        out.putalpha(im.getchannel("A"))
    out.save(dst)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True, help="snapshot to copy")
    p.add_argument("--out", help="new snapshot name (default: <name>_relit)")
    p.add_argument("--exposure", type=float, default=0.6)
    p.add_argument("--wb", type=float, nargs=3, default=(1.1, 1.0, 0.8), metavar=("R", "G", "B"))
    p.add_argument("--gamma", type=float, default=1.0)
    args = p.parse_args()

    src = scan.SCANS_DIR / args.name
    out_name = args.out or f"{args.name}_relit"
    dst = scan.SCANS_DIR / out_name
    if not (src / "scene.ply").exists():
        raise SystemExit(f"{src / 'scene.ply'} not found")
    if dst.exists():
        shutil.rmtree(dst)
    light = Lighting(args.exposure, tuple(args.wb), args.gamma)

    # Keep the photos' poses and the keyframe choice; drop everything computed from pixels.
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("exports", "debug", "diff", "masks",
                                                            "masks.json", "*.npy", "*.npz", "objects.json"))
    write_ply_vertices(dst / "scene.ply", relight_splats(read_ply_vertices(src / "scene.ply"), light))
    images = sorted((dst / "colmap" / "images").glob("*"))
    for im in images:
        relight_image(im, im, light)

    meta = json.loads((src / "meta.json").read_text()) if (src / "meta.json").exists() else {}
    meta.update({"name": out_name, "created": datetime.now().isoformat(timespec="seconds"),
                 "relit_from": args.name, "lighting": asdict(light)})
    (dst / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    scan.VIEWER_SCANS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dst / "scene.ply", scan.VIEWER_SCANS_DIR / f"{out_name}.ply")
    scan.update_viewer_manifest(dry_run=False)
    scan.log(f"'{out_name}': exposure x{light.exposure}, white balance {light.wb}, gamma {light.gamma}; "
             f"{len(images)} photos relit")
    scan.log(f"next: uv run pipeline/index_scan.py --name {out_name} --from-step segment")
    return 0


if __name__ == "__main__":
    sys.exit(main())
