"""A change report you can send to someone: one self-contained HTML file, no viewer needed.

  uv run pipeline/report.py --before test_before --after test_after_dim
  uv run pipeline/report.py --before test_before --after test_after_dim --out report.html

For every change it shows the same spot in both scans: each change's 3D box is projected into
the cameras of the before AND after scan, and the photo that sees it best is cropped. So a
removed object gets a "before" photo with the object and an "after" photo of the empty spot.
A top-down map of the room shows where everything happened.

Written next to diff.json (data/scans/<after>/diff/<before>/report.html) unless --out is given.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image as PILImage, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align as al  # noqa: E402
import diff_scans as ds  # noqa: E402
from colmap_io import project, read_model  # noqa: E402
from colour_match import ColourMap  # noqa: E402
from sim3 import Sim3, box_corners  # noqa: E402

COLOURS = {"moved": "#ffcc00", "removed": "#ff6b6b", "added": "#7ee08a", "not_scanned": "#9696aa"}
WORDS = {"moved": "Moved", "removed": "Removed", "added": "Added", "not_scanned": "Not scanned"}


class Photos:
    """A scan's photos and cameras; points come in the BEFORE scan's frame, `to_scan` maps them in."""

    def __init__(self, scan: str, to_scan: Sim3):
        d = ds.SCANS_DIR / scan / "colmap"
        self.images_dir = d / "images"
        self.cameras, self.images = read_model(d / "sparse" / "0")
        self.to_scan = to_scan

    def best_view(self, box: list, colour: str, out_px: int = 260) -> str | None:
        """Data URL of the photo crop that shows this box largest while fully in frame."""
        corners = self.to_scan.apply(box_corners(*box))
        best, best_area = None, 0.0
        for img in self.images.values():
            cam = self.cameras[img.camera_id]
            u, v, z = project(corners, img, cam)
            if np.any(z <= 0):
                continue
            x0, x1, y0, y1 = u.min(), u.max(), v.min(), v.max()
            if x0 < 0 or y0 < 0 or x1 >= cam.width or y1 >= cam.height:
                continue
            area = (x1 - x0) * (y1 - y0)
            if area > best_area:
                best, best_area = (img, (x0, y0, x1, y1)), area
        if best is None:
            return None
        img, (x0, y0, x1, y1) = best
        photo = PILImage.open(self.images_dir / img.name).convert("RGB")
        W, H = photo.size
        side = max(x1 - x0, y1 - y0) * 2.0 + 24  # the spot plus plenty of room around it
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        crop = tuple(int(round(c)) for c in (max(0, cx - side / 2), max(0, cy - side / 2),
                                             min(W, cx + side / 2), min(H, cy + side / 2)))
        draw = ImageDraw.Draw(photo)
        draw.rectangle([x0, y0, x1, y1], outline=colour, width=max(2, int(side / 120)))
        out = photo.crop(crop)
        out.thumbnail((out_px, out_px))
        return data_url(out, "JPEG")


def data_url(im: PILImage.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    im.save(buf, format=fmt, quality=88)
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode()}"


def scan_date(name: str) -> str:
    p = ds.SCANS_DIR / name / "meta.json"
    created = json.loads(p.read_text()).get("created") if p.exists() else None
    return created.replace("T", " ")[:16] if created else ""


def build(before: str, after: str, out: Path | None = None) -> Path:
    diff_path = al.diff_dir(before, after) / "diff.json"
    if not diff_path.exists():
        args = ds.build_parser().parse_args(["--before", before, "--after", after])
        ds.diff(before, after, args, log=lambda *_: None)
    d = json.loads(diff_path.read_text())
    T = Sim3.from_json(d["align"]["after_to_before"])
    mpu = ds.metres_per_unit(before, after, T)  # fresh: the room may have been calibrated since
    A_photos, B_photos = Photos(before, Sim3()), Photos(after, T.inverse())

    A = ds.Snapshot.load(before)
    with tempfile.TemporaryDirectory() as tmp:
        plan = Path(tmp) / "plan.png"
        ds.plan_view(plan, A, d["changes"])
        plan_url = data_url(PILImage.open(plan))

    real = [c for c in d["changes"] if c["type"] != "not_scanned"]
    unseen = [c for c in d["changes"] if c["type"] == "not_scanned"]
    cards = []
    for c in real:
        colour = COLOURS[c["type"]]
        box_b = c.get("bbox_before") or c.get("bbox_after")
        box_a = c.get("bbox_after") or c.get("bbox_before")
        shots = [("Before", A_photos.best_view(box_b, colour)), ("After", B_photos.best_view(box_a, colour))]
        figs = "".join(
            f'<figure><img src="{url}" alt="{label}: {html.escape(c["label"])}"><figcaption>{label}</figcaption></figure>'
            if url else f'<figure class="none"><div>no photo sees this spot</div><figcaption>{label}</figcaption></figure>'
            for label, url in shots)
        text = ds.describe(c, mpu).split("  (")[0][2:]  # drop the icon and the confidence
        cards.append(f'''<article style="--c:{colour}">
  <header><span class="tag">{WORDS[c["type"]]}</span><h3>{html.escape(text)}</h3>
  <span class="conf" title="confidence">{round(c["confidence"] * 100)}%</span></header>
  <div class="shots">{figs}</div></article>''')

    counts = {k: sum(c["type"] == k for c in real) for k in ("moved", "removed", "added")}
    summary = ", ".join(f"{n} {k}" for k, n in counts.items() if n)
    headline = (f"{len(real)} change{'s' if len(real) != 1 else ''}: {summary}." if real
                else "No changes: nothing moved, appeared or disappeared.")
    lighting = ""
    if (d["align"].get("colour_shift") or 0) >= 0.03 and d["align"].get("colour_map"):
        g = ColourMap.from_json(d["align"]["colour_map"]).brightness_ratio()
        if abs(1 - 1 / g) >= 0.02:
            lighting = (f" The after scan was {round(abs(1 - 1 / g) * 100)}% {'darker' if g > 1 else 'brighter'}"
                        " than the before scan; its colours were corrected before comparing.")
    coverage = ""
    if unseen:
        names = sorted({c["label"] for c in unseen})
        coverage = (f'<p class="meta"><b>Not scanned in both:</b> {len(unseen)} object'
                    f'{"s" if len(unseen) != 1 else ""} ({html.escape(", ".join(names))}) sit where only one scan '
                    "looked, so the report cannot say whether they changed. They are not counted as removed or "
                    "added.</p>")
    warning = ""
    if d["align"].get("ambiguous"):
        warning = ('<p class="warn">The alignment is uncertain: another placement fits almost as well, because'
                   " the two scans share little that did not change. Treat these changes with care and rescan"
                   " more of the room.</p>")
    o = d["objects"]
    page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SpaceDiff report: {html.escape(before)} to {html.escape(after)}</title>
<style>
:root {{ color-scheme: dark; }}
body {{ margin: 0; background: #0b0d12; color: #e6e8ee; font: 15px/1.5 system-ui, -apple-system, Segoe UI, sans-serif; }}
main {{ max-width: 980px; margin: 0 auto; padding: 32px 20px 48px; }}
h1 {{ margin: 0; font-size: 28px; }} h1 span {{ color: #ffcc00; }}
.sub {{ color: #a5abba; margin: 4px 0 24px; }}
.summary {{ display: grid; grid-template-columns: 1fr 340px; gap: 20px; align-items: start; }}
.summary img {{ width: 100%; border-radius: 12px; border: 1px solid #2c3242; }}
.big {{ font-size: 20px; font-weight: 650; margin: 0 0 8px; }}
.meta {{ color: #8a90a0; font-size: 13px; }}
article {{ margin-top: 18px; background: #11141b; border: 1px solid #2c3242; border-left: 4px solid var(--c); border-radius: 12px; padding: 14px 16px; }}
article header {{ display: flex; align-items: center; gap: 12px; }}
article h3 {{ margin: 0; font-size: 17px; flex: 1; }}
.tag {{ background: var(--c); color: #0b0d12; font-weight: 700; font-size: 12px; padding: 2px 8px; border-radius: 99px; }}
.conf {{ color: #8a90a0; font-size: 13px; }}
.shots {{ display: flex; gap: 14px; margin-top: 12px; flex-wrap: wrap; }}
figure {{ margin: 0; }} figure img {{ display: block; border-radius: 8px; max-width: 260px; }}
figcaption {{ color: #8a90a0; font-size: 12px; margin-top: 4px; }}
.none div {{ width: 200px; height: 140px; display: grid; place-items: center; border: 1px dashed #2c3242; border-radius: 8px; color: #5c6378; font-size: 12px; }}
.warn {{ background: #3a2a10; border: 1px solid #ffcc00; color: #ffe08a; border-radius: 10px; padding: 10px 14px; }}
@media (max-width: 760px) {{ .summary {{ grid-template-columns: 1fr; }} }}
</style></head>
<body><main>
<h1>Space<span>Diff</span> change report</h1>
<p class="sub">{html.escape(before)} ({scan_date(before)}) &rarr; {html.escape(after)} ({scan_date(after)})</p>
{warning}
<section class="summary">
  <div><p class="big">{headline}</p>
  <p class="meta">{o["matched"]} of {o["before"]} objects matched between the scans, {o["unchanged"]} unchanged.
  The two scans were aligned with {round(d["align"]["fitness"] * 100)}% overlap.{lighting}
  {"Distances are in metres." if mpu else "Distances are in scan units (the room is not calibrated)."}</p>
  <p class="meta">Every change was checked against the 3D scan itself: a "removed" object's spot is
  empty in the after scan, an "added" one's spot was empty before.</p></div>
  <figure><img src="{plan_url}" alt="Top-down map of the room with the changes marked"><figcaption>Top-down map</figcaption></figure>
</section>
{coverage}
{"".join(cards)}
<p class="meta" style="margin-top:28px">Made by SpaceDiff on {datetime.now():%Y-%m-%d %H:%M}.</p>
</main></body></html>
'''
    out = out or al.diff_dir(before, after) / "report.html"
    out.write_text(page, encoding="utf-8")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--out", type=Path, help="where to write the HTML (default: next to diff.json)")
    args = p.parse_args()
    out = build(args.before, args.after, args.out)
    print(f"[report] {out} ({out.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
