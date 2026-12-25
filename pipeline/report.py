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
from boxes import boxes  # noqa: E402
from library import title_of  # noqa: E402
from answers import settle, on_diff as with_answers  # noqa: E402
from names import on_diff  # noqa: E402
from sim3 import Sim3, box_corners  # noqa: E402

COLOURS = {"moved": "#ffcc00", "removed": "#ff6b6b", "added": "#7ee08a"}  # boxes on photos, as in the viewer
SIGNS = {"moved": "&rarr;", "removed": "&minus;", "added": "+"}


class Photos:
    """A scan's photos and cameras; points come in the BEFORE scan's frame, `to_scan` maps them in."""

    def __init__(self, scan: str, to_scan: Sim3):
        d = ds.SCANS_DIR / scan / "colmap"
        self.images_dir = d / "images"
        self.cameras, self.images = read_model(d / "sparse" / "0")
        self.to_scan = to_scan

    def best_view(self, corners: np.ndarray, colour: str, out_px: int = 460) -> str | None:
        """Data URL of the photo crop that shows this box largest while fully in frame."""
        corners = self.to_scan.apply(corners)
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


def snug_corners(b: dict) -> np.ndarray:
    """The 8 corners of an upright box from boxes.py, in its scan's coordinates."""
    signs = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T
    return np.array(b["center"]) + (signs * np.array(b["half"])) @ np.array(b["axes"])


def build(before: str, after: str, out: Path | None = None) -> Path:
    diff_path = al.diff_dir(before, after) / "diff.json"
    if not diff_path.exists():
        args = ds.build_parser().parse_args(["--before", before, "--after", after])
        ds.diff(before, after, args, log=lambda *_: None)
    d = with_answers(on_diff(json.loads(diff_path.read_text())))
    wrong = sum(c.get("answer") == "wrong" for c in d["changes"])
    d = settle(d)
    T = Sim3.from_json(d["align"]["after_to_before"])
    mpu = ds.metres_per_unit(before, after, T)  # fresh: the room may have been calibrated since
    A_photos, B_photos = Photos(before, Sim3()), Photos(after, T.inverse())

    real = [c for c in d["changes"] if c["type"] != "not_scanned"]
    sure = [c for c in real if "doubt" not in c]
    unseen = [c for c in d["changes"] if c["type"] == "not_scanned"]
    snug = []
    for scan in (before, after):
        try:
            snug.append(boxes(scan))
        except OSError:
            snug.append({})  # the looser boxes of the diff are used instead

    def corners(c: dict, side: str) -> np.ndarray | None:
        """Where the changed object is in one scan, in the BEFORE scan's coordinates."""
        b = snug[side == "after"].get(c.get(f"id_{side}"))
        if b:
            return T.apply(snug_corners(b)) if side == "after" else snug_corners(b)
        return box_corners(*c[f"bbox_{side}"]) if c.get(f"bbox_{side}") else None

    A = ds.Snapshot.load(before)
    with tempfile.TemporaryDirectory() as tmp:
        plan = Path(tmp) / "plan.png"
        ds.plan_view(plan, A, sure or real, corners=corners)
        plan_url = data_url(PILImage.open(plan))

    cards, maybes = [], []
    for c in real:
        colour = COLOURS[c["type"]]
        was, now = corners(c, "before"), corners(c, "after")
        # an object only one scan has: the other photo shows the same spot
        shots = [("Before", A_photos.best_view(was if was is not None else now, colour)),
                 ("After", B_photos.best_view(now if now is not None else was, colour))]
        figs = "".join(
            f'<figure><img src="{url}" alt="{label}: {html.escape(c["label"])}"><figcaption>{label}</figcaption></figure>'
            if url else f'<figure class="none"><div>No photo shows this spot</div><figcaption>{label}</figcaption></figure>'
            for label, url in shots)
        far = f' <span class="far">{c["distance"] * mpu:.2f} m</span>' if c["type"] == "moved" and mpu else ""
        why = f'<p class="why">{html.escape(c["doubt"][0].upper() + c["doubt"][1:])}.</p>' if "doubt" in c else ""
        (maybes if why else cards).append(f'''<article class="{c["type"]}">
  <header><span class="sign">{SIGNS[c["type"]]}</span><h2><b>{html.escape(c["label"])}</b> {c["type"]}{far}</h2></header>
  {why}  <div class="shots">{figs}</div></article>''')

    headline = (f"{len(sure)} thing{'s' if len(sure) != 1 else ''} changed" if sure
                else "No certain changes" if real else "Nothing changed")
    if maybes:
        maybes.insert(0, f"""<h2 class="maybe">Maybe ({len(maybes)})</h2>
<p class="sub">The videos don't show these well enough to be sure. Some of them are likely wrong.</p>""")
    lighting = ""
    if (d["align"].get("colour_shift") or 0) >= 0.03 and d["align"].get("colour_map"):
        g = ColourMap.from_json(d["align"]["colour_map"]).brightness_ratio()
        if abs(1 - 1 / g) >= 0.02:
            lighting = (f" The after scan was {round(abs(1 - 1 / g) * 100)}% {'darker' if g > 1 else 'brighter'}"
                        " than the before scan. Its colours were corrected before comparing.")
    coverage = ""
    if unseen:
        names = sorted({c["label"] for c in unseen})
        coverage = (f'<p class="note"><b>Seen by one scan only:</b> {html.escape(", ".join(names))}. The other '
                    "scan didn't look there, so whether they changed can't be said, and they are not counted.</p>")
    if wrong:
        coverage += (f'<p class="note"><b>Checked by hand:</b> {wrong} reported change{"s were" if wrong > 1 else " was"} '
                     "marked as wrong and left out.</p>")
    warning = ""
    if d["align"].get("ambiguous"):
        warning = ('<p class="note warn"><b>The two scans may not line up correctly.</b> Another placement fits almost '
                   "as well, because little in them stayed the same. Film more of the room before trusting this.</p>")
    o = d["objects"]
    a, b = (html.escape(title_of(n)) for n in (before, after))
    when = [scan_date(n) for n in (before, after)]
    page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{headline}: {a} to {b}</title>
<style>
/* the colours of viewer/src/tokens.css; this file must work on its own */
:root {{ color-scheme: light; --film: #e9eeec; --sheet: #fff; --ink: #15201e; --ink-2: #51605b; --rule: #cfd8d4; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--film); color: var(--ink); font: 16px/1.5 "Archivo Variable", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }}
main {{ max-width: 1000px; margin: 0 auto; padding: 28px 20px 48px; }}
.brand {{ display: flex; align-items: center; gap: 9px; font-weight: 650; }} .brand svg {{ width: 22px; }}
h1 {{ margin: 26px 0 6px; font-size: clamp(28px, 5vw, 40px); line-height: 1.1; letter-spacing: -0.015em; }}
.sub, .why, .far, figcaption, .how {{ color: var(--ink-2); }}
.sub {{ margin: 0; }}
.top {{ display: grid; grid-template-columns: 1fr 340px; gap: 28px; align-items: start; }}
.map {{ margin: 0; }} .map img {{ display: block; width: 100%; border-radius: 10px; }}
.how {{ font-size: 14px; }}
article {{ --c: #8f5600; --bg: #fbe8c4; margin-top: 16px; background: var(--sheet); border-radius: 10px; overflow: hidden; }}
article.added {{ --c: #17774a; --bg: #dcf0e4; }} article.removed {{ --c: #bd3128; --bg: #fadfdb; }}
article header {{ display: flex; align-items: center; background: color-mix(in srgb, var(--bg) 45%, #fff); }}
.sign {{ align-self: stretch; width: 44px; display: grid; place-items: center; background: var(--bg); color: var(--c); font-weight: 700; font-size: 20px; }}
h2 {{ flex: 1; margin: 0; padding: 11px 14px; font-size: 18px; font-weight: 400; }} h2 b {{ font-weight: 650; }}
.far {{ font-size: 14px; margin-left: 6px; }} .why {{ margin: 12px 14px 0; font-size: 14px; }}
h2.maybe {{ margin: 34px 0 0; padding: 0; font-size: 24px; font-weight: 650; }}
.shots {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; padding: 14px; }}
figure {{ margin: 0; }} .shots img {{ display: block; width: 100%; aspect-ratio: 4 / 3; object-fit: cover; border-radius: 6px; }}
figcaption {{ margin-top: 5px; font-size: 14px; }}
.none div {{ aspect-ratio: 4 / 3; display: grid; place-items: center; border: 1px dashed var(--rule); border-radius: 6px; color: var(--ink-2); font-size: 14px; }}
.note {{ margin: 16px 0 0; padding: 12px 14px; background: var(--sheet); border-radius: 10px; }} .warn {{ background: #fbe8c4; }}
footer {{ margin-top: 28px; color: var(--ink-2); font-size: 14px; }}
@media (max-width: 760px) {{ .top {{ grid-template-columns: 1fr; gap: 18px; }} .shots {{ gap: 8px; padding: 10px; }} }}
@media print {{ body {{ background: #fff; }} article {{ break-inside: avoid; border: 1px solid var(--rule); }} * {{ print-color-adjust: exact; -webkit-print-color-adjust: exact; }} }}
</style></head>
<body><main>
<div class="brand"><svg viewBox="0 0 22 22" aria-hidden="true"><rect x="1.5" y="1.5" width="12" height="12" rx="1.5" fill="none" stroke="#51605b" stroke-width="1.6" stroke-dasharray="3 2.4"/><rect x="8" y="8" width="12.5" height="12.5" rx="1.5" fill="#2142c4"/></svg>SpaceDiff</div>
<section class="top">
  <div><h1>{headline}</h1>
  <p class="sub">From {a}{f" ({when[0]})" if when[0] else ""} to {b}{f" ({when[1]})" if when[1] else ""}</p>
  {warning}{coverage}
  <p class="how">{o["matched"]} of {o["before"]} objects were found in both scans, {o["unchanged"]} of them unchanged. Each change was
  checked in 3D: where something was removed the spot is now empty, and where something was added it was empty before.{lighting}</p></div>
  <figure class="map"><img src="{plan_url}" alt="The room from above, with the changes marked"><figcaption>The room from above</figcaption></figure>
</section>
{"".join(cards + maybes)}
<footer>Made on your computer by SpaceDiff, {datetime.now():%Y-%m-%d %H:%M}.</footer>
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
