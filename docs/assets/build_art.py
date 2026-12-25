"""Build the README artwork: animated SVGs (pure CSS animation) + GIFs from real renders.

  python docs/assets/build_art.py            # everything
  python docs/assets/build_art.py --gif diff # one GIF
  python docs/assets/build_art.py --svg-only # just the SVGs (no numpy/Pillow needed)

GIFs need the synthetic scenes first:
  uv run pipeline/make_test_scene.py --variant before
  uv run pipeline/make_test_scene.py --variant after
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

ASSETS = Path(__file__).resolve().parent
REPO = ASSETS.parent.parent

FONT = "font-family:'Segoe UI',Inter,system-ui,-apple-system,Helvetica,Arial,sans-serif"
LOOP = 12  # seconds for the hero animation

# ---------------------------------------------------------------- isometric helpers

S, OX, OY = 135, 905, 250  # pixels per metre, scene origin on screen


def iso(x: float, y: float, z: float) -> tuple[float, float]:
    """Isometric projection, y up."""
    return OX + (x - z) * S * 0.866, OY + (x + z) * S * 0.5 - y * S


def pts(points) -> str:
    return " ".join(f"{px:.1f},{py:.1f}" for px, py in points)


def cube(cx, cz, size, colour_top, colour_x, colour_z, extra="") -> str:
    h = size / 2
    x0, x1, z0, z1, y0, y1 = cx - h, cx + h, cz - h, cz + h, 0.0, size
    top = [iso(x0, y1, z0), iso(x1, y1, z0), iso(x1, y1, z1), iso(x0, y1, z1)]
    fx = [iso(x1, y0, z0), iso(x1, y1, z0), iso(x1, y1, z1), iso(x1, y0, z1)]
    fz = [iso(x0, y0, z1), iso(x1, y0, z1), iso(x1, y1, z1), iso(x0, y1, z1)]
    return (f'<g {extra}><polygon points="{pts(fx)}" fill="{colour_x}"/>'
            f'<polygon points="{pts(fz)}" fill="{colour_z}"/>'
            f'<polygon points="{pts(top)}" fill="{colour_top}"/></g>')


def cube_outline(cx, cz, size) -> str:
    h = size / 2
    x0, x1, z0, z1 = cx - h, cx + h, cz - h, cz + h
    hull = [iso(x0, size, z0), iso(x1, size, z0), iso(x1, 0, z0), iso(x1, 0, z1), iso(x0, 0, z1), iso(x0, size, z1)]
    return f'<polygon points="{pts(hull)}" fill="none"/>'


def chip(x, y, text, colour, cls) -> str:
    w = 9 * len(text) + 22
    return (f'<g class="{cls}"><rect x="{x - w / 2:.0f}" y="{y - 13:.0f}" width="{w}" height="26" rx="13" '
            f'fill="#0b0d12" stroke="{colour}" stroke-width="1.5"/>'
            f'<text x="{x:.0f}" y="{y + 5:.0f}" text-anchor="middle" fill="{colour}" '
            f'style="{FONT};font-size:14px;font-weight:600">{text}</text></g>')


# ---------------------------------------------------------------- hero.svg

def build_hero() -> str:
    W, H = 1280, 460
    rnd = random.Random(3)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           f'role="img" aria-label="SpaceDiff: scan a room, see what changed, search it with words">']
    out.append(f"""<defs>
<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0b0d12"/><stop offset="1" stop-color="#171c2a"/></linearGradient>
<linearGradient id="beam" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#5ad1ff" stop-opacity="0"/><stop offset=".5" stop-color="#5ad1ff" stop-opacity=".35"/><stop offset="1" stop-color="#5ad1ff" stop-opacity="0"/></linearGradient>
<radialGradient id="ball" cx=".35" cy=".3" r=".7"><stop offset="0" stop-color="#7ee08a"/><stop offset="1" stop-color="#1f8a35"/></radialGradient>
<pattern id="grid" width="32" height="32" patternUnits="userSpaceOnUse"><path d="M32 0H0V32" fill="none" stroke="#ffffff" stroke-opacity=".035"/></pattern>
</defs>
<style>
.t{{{FONT}}}
@keyframes beam{{0%{{transform:translateX(-380px);opacity:0}}2%{{opacity:1}}16%{{transform:translateX(380px);opacity:1}}18%,100%{{transform:translateX(380px);opacity:0}}}}
@keyframes dot{{0%{{opacity:0}}3%{{opacity:1}}12%{{opacity:.15}}100%{{opacity:.15}}}}
@keyframes moveRed{{0%,30%{{transform:translate(0,0)}}42%,100%{{transform:translate(var(--dx),var(--dy))}}}}
@keyframes fadeOut{{0%,30%{{opacity:1}}40%,96%{{opacity:0}}100%{{opacity:1}}}}
@keyframes popIn{{0%,34%{{opacity:0;transform:scale(.2)}}42%{{opacity:1;transform:scale(1.08)}}45%,96%{{opacity:1;transform:scale(1)}}100%{{opacity:0}}}}
@keyframes show{{0%,44%{{opacity:0}}50%,92%{{opacity:1}}97%,100%{{opacity:0}}}}
@keyframes ghost{{0%,40%{{opacity:0}}46%,92%{{opacity:.9}}97%,100%{{opacity:0}}}}
@keyframes type{{0%,60%{{transform:translateX(0)}}74%,100%{{transform:translateX(330px)}}}}
@keyframes pill{{0%,56%{{opacity:0}}60%,94%{{opacity:1}}98%,100%{{opacity:0}}}}
@keyframes ring{{0%,76%{{opacity:0;transform:scale(.6)}}80%{{opacity:1;transform:scale(1)}}86%{{opacity:.2;transform:scale(1.35)}}90%{{opacity:1;transform:scale(1)}}94%{{opacity:0}}100%{{opacity:0}}}}
@keyframes label{{0%{{opacity:0}}4%,26%{{opacity:1}}30%,100%{{opacity:0}}}}
@keyframes label2{{0%,30%{{opacity:0}}34%,56%{{opacity:1}}60%,100%{{opacity:0}}}}
@keyframes label3{{0%,62%{{opacity:0}}66%,94%{{opacity:1}}98%,100%{{opacity:0}}}}
.beam{{animation:beam {LOOP}s linear infinite}}
.dot{{animation:dot {LOOP}s linear infinite}}
.red{{--dx:0px;--dy:0px;animation:moveRed {LOOP}s cubic-bezier(.6,0,.3,1) infinite}}
.ballg{{animation:fadeOut {LOOP}s ease infinite}}
.yellow{{transform-box:fill-box;transform-origin:50% 100%;animation:popIn {LOOP}s ease infinite}}
.chipA{{animation:show {LOOP}s ease infinite}}
.ghost{{animation:ghost {LOOP}s ease infinite}}
.cover{{animation:type {LOOP}s steps(26) infinite}}
.pill{{animation:pill {LOOP}s ease infinite}}
.ring{{transform-box:fill-box;transform-origin:center;animation:ring {LOOP}s ease infinite}}
.l1{{animation:label {LOOP}s ease infinite}}.l2{{animation:label2 {LOOP}s ease infinite}}.l3{{animation:label3 {LOOP}s ease infinite}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}
</style>
<rect width="{W}" height="{H}" fill="url(#bg)"/><rect width="{W}" height="{H}" fill="url(#grid)"/>""")

    # left: title
    out.append(f"""<g class="t">
<text x="70" y="150" fill="#ffffff" style="font-size:64px;font-weight:800;letter-spacing:-1px">SpaceDiff</text>
<text x="72" y="196" fill="#ffcc00" style="font-size:26px;font-weight:600">git for the physical world</text>
<circle cx="78" cy="242" r="3.5" fill="#ffcc00"/><text x="92" y="248" fill="#a5abba" style="font-size:18px">Scan a room with your phone</text>
<circle cx="78" cy="274" r="3.5" fill="#ffcc00"/><text x="92" y="280" fill="#a5abba" style="font-size:18px">Every scan becomes a 3D snapshot</text>
<circle cx="78" cy="306" r="3.5" fill="#ffcc00"/><text x="92" y="312" fill="#a5abba" style="font-size:18px">See what moved, appeared or vanished</text>
<circle cx="78" cy="338" r="3.5" fill="#ffcc00"/><text x="92" y="344" fill="#a5abba" style="font-size:18px">Ask: “where did I leave my charger?”</text>
</g>
<g class="t" style="font-size:15px;font-weight:600">
<text class="l1" x="72" y="404" fill="#5ad1ff">● scanning… building snapshot #1</text>
<text class="l2" x="72" y="404" fill="#ffcc00">● snapshot #2 · diffing against #1</text>
<text class="l3" x="72" y="404" fill="#7ee08a">● searching the 3D room with words</text>
</g>""")

    # floor
    tiles = []
    for i in range(6):
        for j in range(6):
            x0, z0 = -1.2 + 0.4 * i, -1.2 + 0.4 * j
            quad = [iso(x0, 0, z0), iso(x0 + 0.4, 0, z0), iso(x0 + 0.4, 0, z0 + 0.4), iso(x0, 0, z0 + 0.4)]
            colour = "#2b313d" if (i + j) % 2 else "#222731"
            tiles.append(f'<polygon points="{pts(quad)}" fill="{colour}"/>')
    edge = [iso(1.2, 0, -1.2), iso(1.2, 0, 1.2), iso(-1.2, 0, 1.2)]
    low = [(x, y + 10) for x, y in edge]
    out.append("<g>" + "".join(tiles) +
               f'<polygon points="{pts(edge + low[::-1])}" fill="#151922"/></g>')

    # objects (painter's order: far -> near)
    red_a, red_b = (-0.55, -0.25), (-0.4, 0.8)
    ax, ay = iso(red_a[0], 0, red_a[1])
    bx, by = iso(red_b[0], 0, red_b[1])
    out.append(cube(0.55, -0.35, 0.5, "#5b7cff", "#2f50d6", "#2440ad"))
    yellow_at = (0.8, 0.45)
    out.append(f'<g class="yellow">{cube(*yellow_at, 0.22, "#ffe066", "#e0b400", "#b88f00")}</g>')
    bcx, bcy = iso(0.05, 0.11, 0.55)
    out.append(f'<g class="ballg"><ellipse cx="{bcx:.1f}" cy="{bcy + 14:.1f}" rx="16" ry="6" fill="#000" opacity=".35"/>'
               f'<circle cx="{bcx:.1f}" cy="{bcy:.1f}" r="15" fill="url(#ball)"/></g>')
    # ghosts + chips
    out.append(f'<g class="ghost" stroke="#ffcc00" stroke-width="2" stroke-dasharray="6 5">{cube_outline(*red_a, 0.3)}</g>')
    out.append(f'<g class="ghost"><circle cx="{bcx:.1f}" cy="{bcy:.1f}" r="17" fill="none" stroke="#ff6b6b" '
               f'stroke-width="2" stroke-dasharray="5 4"/></g>')
    out.append(f'<g class="ghost"><path d="M{ax:.0f} {ay - 20:.0f} Q {(ax + bx) / 2 - 40:.0f} {(ay + by) / 2 - 10:.0f} '
               f'{bx - 6:.0f} {by - 30:.0f}" fill="none" stroke="#ffcc00" stroke-width="2" stroke-dasharray="4 5"/></g>')
    out.append(f'<g class="red" style="--dx:{bx - ax:.1f}px;--dy:{by - ay:.1f}px">'
               f'{cube(*red_a, 0.3, "#ff7a7a", "#e03b3b", "#b32b2b")}</g>')
    yx, yy = iso(yellow_at[0], 0.4, yellow_at[1])
    out.append(chip(yx + 10, yy - 12, "+ added", "#7ee08a", "chipA"))
    out.append(chip(bcx + 40, bcy - 42, "− removed", "#ff6b6b", "chipA"))
    out.append(chip(bx - 70, by - 62, "↗ moved", "#ffcc00", "chipA"))
    gx, gy = iso(red_b[0], 0.15, red_b[1])
    out.append(f'<circle class="ring" cx="{gx:.1f}" cy="{gy:.1f}" r="52" fill="none" stroke="#ffcc00" stroke-width="3"/>')

    # scan particles + beam
    for _ in range(90):
        x, z = rnd.uniform(-1.2, 1.2), rnd.uniform(-1.2, 1.2)
        px, py = iso(x, rnd.uniform(0, 0.05), z)
        delay = (px - (OX - 380)) / 760 * 0.16 * LOOP
        out.append(f'<circle class="dot" cx="{px:.1f}" cy="{py:.1f}" r="{rnd.uniform(1.2, 2.6):.1f}" '
                   f'fill="#5ad1ff" style="animation-delay:{delay:.2f}s"/>')
    out.append(f'<rect class="beam" x="{OX - 60}" y="40" width="120" height="380" fill="url(#beam)"/>')

    # search pill with typewriter
    px0, py0 = 760, 392
    out.append(f"""<clipPath id="pillclip"><rect x="{px0}" y="{py0}" width="400" height="44" rx="22"/></clipPath>
<g class="pill">
<rect x="{px0}" y="{py0}" width="400" height="44" rx="22" fill="#11141b"/>
<g clip-path="url(#pillclip)">
<circle cx="{px0 + 27}" cy="{py0 + 20}" r="7" fill="none" stroke="#a5abba" stroke-width="2.2"/>
<line x1="{px0 + 32}" y1="{py0 + 25}" x2="{px0 + 37}" y2="{py0 + 30}" stroke="#a5abba" stroke-width="2.6" stroke-linecap="round"/>
<text x="{px0 + 48}" y="{py0 + 28}" class="t" fill="#e6e8ee" style="font-size:17px">where did the red cube go?</text>
<rect class="cover" x="{px0 + 46}" y="{py0 + 4}" width="350" height="36" fill="#11141b"/>
</g>
<rect x="{px0}" y="{py0}" width="400" height="44" rx="22" fill="none" stroke="#ffcc00" stroke-opacity=".6"/>
</g>""")
    out.append("</svg>")
    return "\n".join(out)


# ---------------------------------------------------------------- pipeline.svg

def build_pipeline() -> str:
    steps = [
        ("1", "Video", "phone walk-around"),
        ("2", "Frames", "ffmpeg"),
        ("3", "Camera poses", "COLMAP"),
        ("4", "3D splat", "Brush"),
        ("5", "Objects", "SAM 2.1 + SigLIP 2"),
        ("6", "Search &amp; diff", "viewer + API"),
    ]
    W, H, n = 1280, 230, len(steps)
    gap = W / n
    dur = 9
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           f'role="img" aria-label="Pipeline: video, frames, camera poses, 3D splat, objects, search and diff">']
    out.append(f"""<style>
.t{{{FONT}}}
@keyframes flow{{to{{stroke-dashoffset:-40}}}}
@keyframes glow{{0%,100%{{stroke:#2c3242;filter:none}}6%,14%{{stroke:#ffcc00}}22%{{stroke:#2c3242}}}}
@keyframes pop{{0%,100%{{transform:translateY(0)}}8%{{transform:translateY(-6px)}}16%{{transform:translateY(0)}}}}
@keyframes travel{{0%{{transform:translateX(0);opacity:0}}5%{{opacity:1}}95%{{opacity:1}}100%{{transform:translateX({gap * (n - 1):.0f}px);opacity:0}}}}
.line{{stroke-dasharray:8 12;animation:flow 1s linear infinite}}
.node{{animation:glow {dur}s ease infinite}}
.icon{{animation:pop {dur}s ease infinite}}
.packet{{animation:travel {dur}s linear infinite}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}
</style>
<rect width="{W}" height="{H}" rx="18" fill="#0f121a"/>""")
    y = 100
    out.append(f'<line class="line" x1="{gap / 2:.0f}" y1="{y}" x2="{W - gap / 2:.0f}" y2="{y}" '
               f'stroke="#5ad1ff" stroke-opacity=".55" stroke-width="3"/>')
    out.append(f'<circle class="packet" cx="{gap / 2:.0f}" cy="{y}" r="7" fill="#ffcc00"/>')
    for i, (icon, title, sub) in enumerate(steps):
        cx = gap / 2 + i * gap
        delay = i * dur / n
        out.append(f'<g><rect class="node" x="{cx - 82:.0f}" y="{y - 52}" width="164" height="104" rx="16" '
                   f'fill="#171b26" stroke="#2c3242" stroke-width="2.5" style="animation-delay:{delay:.2f}s"/>'
                   f'<text class="icon" x="{cx:.0f}" y="{y - 6}" text-anchor="middle" '
                   f'style="font-size:30px;font-weight:800;fill:#ffcc00;font-family:system-ui,sans-serif;animation-delay:{delay:.2f}s">{icon}</text>'
                   f'<text class="t" x="{cx:.0f}" y="{y + 26}" text-anchor="middle" fill="#ffffff" '
                   f'style="font-size:16px;font-weight:700">{title}</text>'
                   f'<text class="t" x="{cx:.0f}" y="{y + 72}" text-anchor="middle" fill="#8a90a0" '
                   f'style="font-size:13px">{sub}</text></g>')
    groups = [("Capture", 0, 3), ("Understand", 4, 4), ("Compare", 5, 5)]
    for label, a, b in groups:
        x0, x1 = gap / 2 + a * gap - 82, gap / 2 + b * gap + 82
        out.append(f'<line x1="{x0:.0f}" y1="200" x2="{x1:.0f}" y2="200" stroke="#ffcc00" stroke-opacity=".5" stroke-width="2"/>'
                   f'<text class="t" x="{(x0 + x1) / 2:.0f}" y="221" text-anchor="middle" fill="#ffcc00" '
                   f'style="font-size:13px;font-weight:600">{label}</text>')
    out.append("</svg>")
    return "\n".join(out)


# ---------------------------------------------------------------- GIFs from real renders

def build_gifs(only: str | None = None) -> None:
    import numpy as np
    from PIL import Image as PILImage, ImageDraw, ImageFilter, ImageFont

    sys.path.insert(0, str(REPO / "pipeline"))
    from colmap_io import Camera, Image, project, rotmat2qvec
    from render_test_views import look_at, make_background, render
    from splat_io import read_ply_vertices, splat_colors

    scans = Path(os.environ.get("SPACEDIFF_DATA", REPO / "data")) / "scans"

    def load(name):
        v = read_ply_vertices(scans / name / "scene.ply")
        xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(float)
        return xyz, splat_colors(v), np.exp(v["scale_0"]).astype(float)

    try:
        font = ImageFont.truetype("segoeuib.ttf", 18)
        small = ImageFont.truetype("segoeuib.ttf", 14)
    except OSError:
        font = ImageFont.load_default(size=18)
        small = ImageFont.load_default(size=14)

    W, H = 560, 380
    f = 0.85 * W
    cam = Camera(1, "PINHOLE", W, H, np.array([f, f, W / 2, H / 2]))
    bg = make_background(W, H)
    target = np.array([0.0, -0.15, 0.0])

    def view(angle, height=1.15, orbit=2.1):
        c = np.array([orbit * math.cos(angle), -height, orbit * math.sin(angle)])
        R = look_at(c, target)
        return Image(1, rotmat2qvec(R), -R @ c, 1, "v")

    def shot(scene, img):
        px = render(*scene, img, cam, bg)
        return PILImage.fromarray((px * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))

    def tag(im, text, colour):
        d = ImageDraw.Draw(im)
        w = d.textlength(text, font=font) + 24
        d.rounded_rectangle([12, 12, 12 + w, 44], 16, fill=(11, 13, 18))
        d.text((24, 16), text, font=font, fill=colour)
        return im

    def to_gif(frames, path, ms, colours=128):
        pal = [fr.convert("P", palette=PILImage.ADAPTIVE, colors=colours) for fr in frames]
        pal[0].save(path, save_all=True, append_images=pal[1:], duration=ms, loop=0, optimize=True, disposal=2)
        print(f"wrote {path.relative_to(REPO)} ({path.stat().st_size / 1e6:.2f} MB, {len(frames)} frames)")

    def wanted(name):
        return only in (None, name)

    before, after = load("test_before"), load("test_after")

    # 1) orbit around the "before" room
    if wanted("orbit"):
        frames = [tag(shot(before, view(2 * math.pi * i / 48 + 0.6, 1.15 + 0.15 * math.sin(4 * math.pi * i / 48))),
                      "3D snapshot  ·  test_before", (230, 232, 238)) for i in range(48)]
        to_gif(frames, ASSETS / "orbit.gif", 70)

    # 2) before -> after, then every change by itself, the way the viewer shows a clicked one
    #    (what changed is taken from meta.json, where the made-up room says it)
    meta_b = json.loads((scans / "test_before" / "meta.json").read_text())["objects"]
    meta_a = json.loads((scans / "test_after" / "meta.json").read_text())["objects"]

    def clutter(im):
        """Total overlap of all object boxes (lower = clearer picture); inf if one is cut off."""
        rs = []
        for o in list(meta_b.values()) + list(meta_a.values()):
            x, y, z = o["centre_y_up"]
            h = o["size"] / 2 + 0.03
            c = np.array([[x + sx * h, -(y + sy * h), z + sz * h] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            u, v, _ = project(c, im, cam)
            rs.append([u.min(), v.min(), u.max(), v.max()])
        if any(r[0] < 10 or r[1] < 60 or r[2] > W - 10 or r[3] > H - 10 for r in rs):
            return float("inf")
        total = 0.0
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                iw = max(0, min(rs[i][2], rs[j][2]) - max(rs[i][0], rs[j][0]))
                ih = max(0, min(rs[i][3], rs[j][3]) - max(rs[i][1], rs[j][1]))
                total += iw * ih
        return total

    angles = [k / 24 * 2 * math.pi for k in range(24)]
    img = min((view(ang, 1.6, 2.3) for ang in angles), key=clutter)
    YELLOW, RED, GREEN, WHITE = (255, 204, 0), (255, 107, 107), (126, 224, 138), (230, 232, 238)
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]

    def corners_of(obj, margin):
        x, y, z = obj["centre_y_up"]
        h = obj["size"] / 2 + margin
        return np.array([[x + sx * h, -(y + sy * h), z + sz * h] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])

    # the changes, in the order they are clicked: (key, what happened, colour, before, after)
    changes = [(k, "moved", YELLOW, meta_b[k], o) for k, o in meta_a.items()
               if k in meta_b and o["centre_y_up"] != meta_b[k]["centre_y_up"]]
    changes += [(k, "removed", RED, o, None) for k, o in meta_b.items() if k not in meta_a]
    changes += [(k, "added", GREEN, None, o) for k, o in meta_a.items() if k not in meta_b]

    def mark(im, img_, alpha=1.0, clicked=None):
        """Every change in a 3D box, as in the viewer: the others are dimmed when one is clicked."""
        if alpha <= 0:
            return im
        if clicked:
            im = mark(im, img_, 0.15)
        over = im.copy()
        d = ImageDraw.Draw(over)
        for key, what, colour, old, new in changes:
            if clicked not in (None, key):
                continue
            for o in (old, new):
                if o:
                    u, v, _ = project(corners_of(o, 0.02), img_, cam)
                    for i, j in edges:
                        d.line([u[i], v[i], u[j], v[j]], fill=colour, width=3)
            if what == "moved":
                u, v, _ = project(np.array([corners_of(o, 0).mean(axis=0) for o in (old, new)]), img_, cam)
                d.line([u[0], v[0], u[1], v[1]], fill=colour, width=4)
                turn = math.atan2(v[1] - v[0], u[1] - u[0])
                d.polygon([(u[1], v[1])] + [(u[1] - 16 * math.cos(turn + a), v[1] - 16 * math.sin(turn + a))
                                            for a in (-0.45, 0.45)], fill=colour)
        return PILImage.blend(im, over, alpha)

    def slider(im, t):
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([W / 2 - 150, H - 46, W / 2 + 150, H - 12], 10, fill=(240, 243, 243))
        d.text((W / 2 - 138, H - 39), "Before", font=small, fill=(20, 26, 28))
        d.text((W / 2 + 100, H - 39), "After", font=small, fill=(20, 26, 28))
        x0, x1 = W / 2 - 78, W / 2 + 84
        d.line([x0, H - 29, x1, H - 29], fill=(190, 198, 200), width=5)
        x = x0 + (x1 - x0) * t
        d.line([x0, H - 29, x, H - 29], fill=(33, 62, 196), width=5)
        d.ellipse([x - 8, H - 37, x + 8, H - 21], fill=(33, 62, 196))
        return im

    def ease(t):
        return t * t * (3 - 2 * t)

    def between(p, q, t):
        """A camera on the way from one (place, looking at) to the other."""
        c, at = (p[k] * (1 - ease(t)) + q[k] * ease(t) for k in (0, 1))
        R = look_at(c, at)
        return Image(1, rotmat2qvec(R), -R @ c, 1, "v")

    def mixed(img_, t):
        """Before and after on top of each other, as the slider shows them."""
        if t in (0, 1):
            return shot(after if t else before, img_)
        return PILImage.blend(shot(before, img_), shot(after, img_), t)

    overview = (img.center, target)
    a, b = shot(before, img), shot(after, img)
    frames = [slider(tag(a.copy(), "Monday  ·  snapshot 1", WHITE), 0)] * 9
    frames += [slider(tag(PILImage.blend(a, b, t / 8), "Monday to Friday", WHITE), t / 8) for t in range(1, 8)]
    frames += [slider(tag(mark(b, img, t / 3), "3 things changed", YELLOW), 1) for t in range(4)]
    frames += [frames[-1]] * 9
    here = overview
    for key, what, colour, old, new in changes:  # click each one: fly there, then see it happen
        seen = np.vstack([corners_of(o, 0) for o in (old, new) if o])
        centre = (seen.min(axis=0) + seen.max(axis=0)) / 2
        back = overview[0] - centre
        there = (centre + back / np.linalg.norm(back) * max(1.15, 1.9 * np.linalg.norm(np.ptp(seen, axis=0))), centre)
        text = f"{key.replace('_', ' ')} {what}"
        for k in range(1, 9):
            v_ = between(here, there, k / 8)
            frames.append(slider(tag(mark(shot(before, v_), v_, clicked=key), text, colour), 0))
        frames += [frames[-1]] * 4
        for k in range(1, 9):
            frames.append(slider(tag(mark(mixed(v_, k / 8), v_, clicked=key), text, colour), k / 8))
        frames += [frames[-1]] * 8
        here = there
    for k in range(1, 9):
        v_ = between(here, overview, k / 8)
        frames.append(slider(tag(mark(shot(after, v_), v_), "3 things changed", YELLOW), 1))
    frames += [frames[-1]] * 6
    if wanted("diff"):
        to_gif(frames, ASSETS / "diff.gif", 100, colours=64)

    if not wanted("search") and not wanted("align"):
        return

    # 3) search: type a query, camera flies to the object, 3D box lights up
    red = meta_a["red_cube"]
    rx, ry, rz = red["centre_y_up"]
    centre = np.array([rx, -ry, rz])
    corners = corners_of(red, 0.02)
    start_c = np.array([2.1 * math.cos(2.2), -1.4, 2.1 * math.sin(2.2)])
    end_c = centre + (start_c - centre) / np.linalg.norm(start_c - centre) * 1.35
    end_c[1] = min(end_c[1], centre[1] - 0.45)

    def cam_at(t):
        e = t * t * (3 - 2 * t)  # smoothstep
        c = start_c * (1 - e) + end_c * e
        tgt = np.array([0.0, -0.15, 0.0]) * (1 - e) + centre * e
        R = look_at(c, tgt)
        return Image(1, rotmat2qvec(R), -R @ c, 1, "v")

    def pill(im, text, cursor):
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([12, H - 52, W - 12, H - 12], 20, fill=(17, 20, 27), outline=(255, 204, 0))
        d.text((32, H - 44), "Search:  " + text + ("|" if cursor else ""), font=font, fill=(230, 232, 238))
        return im

    def boxed(im, img_, alpha):
        if alpha <= 0:
            return im
        u, v, _ = project(corners, img_, cam)
        d = ImageDraw.Draw(im)
        col = (255, 204, 0)
        for i, j in edges:
            d.line([u[i], v[i], u[j], v[j]], fill=col, width=3)
        return im

    query = "red cube"
    frames = []
    base = shot(after, cam_at(0.0))
    for k in range(len(query) + 1):
        frames.append(pill(tag(base.copy(), "test_after", (230, 232, 238)), query[:k], True))
    frames += [frames[-1]] * 4
    for k in range(1, 19):
        t = k / 18
        img_ = cam_at(t)
        frames.append(pill(boxed(tag(shot(after, img_), "flying to: red cube", (255, 204, 0)), img_, t), query, False))
    frames += [frames[-1]] * 18
    if wanted("search"):
        to_gif(frames, ASSETS / "search.gif", 90)
    if not wanted("align"):
        return

    # 4) Week 3: a scrambled rescan snaps onto the first scan, then the changes light up
    diff_path = scans / "test_after_scrambled" / "diff" / "test_before" / "diff.json"
    if not diff_path.exists():
        print("skip align.gif: run scramble_scan.py + index_scan.py + diff_scans.py first (see README)")
        return
    from scipy.spatial.transform import Rotation, Slerp
    from sim3 import Sim3, box_corners

    diff = json.loads(diff_path.read_text())
    T = Sim3.from_json(diff["align"]["after_to_before"])
    bxyz, brgb, brad = load("test_after_scrambled")
    axyz, argb, arad = before
    cB = bxyz.mean(0)
    slerp = Slerp([0, 1], Rotation.from_matrix([np.eye(3), T.R]))

    def tint(rgb, colour, k):
        return rgb * (1 - k) + np.array(colour) * k

    BLUE, ORANGE = (0.35, 0.55, 1.0), (1.0, 0.55, 0.15)

    def b_at(t):
        e = t * t * (3 - 2 * t)
        s_t = math.exp(e * math.log(T.s))
        R_t = slerp([e]).as_matrix()[0]
        c_t = cB * (1 - e) + T.apply(cB) * e
        return s_t * (bxyz - cB) @ R_t.T + c_t, brad * s_t

    far = view(2.35, height=5.0, orbit=7.5)    # both scans fit, however scrambled
    wide = view(2.35, height=2.3, orbit=3.6)
    close = view(2.35, height=1.6, orbit=2.4)

    bg_px = np.asarray(PILImage.fromarray((bg * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6)),
                       dtype=np.float32)

    def both(t, k_tint, img_):
        """Rescan (orange) rendered normally, the first scan (blue) as a see-through ghost on top,
        so both stay visible however they overlap."""
        bx, br = b_at(t)
        b_im = np.asarray(shot((bx, tint(brgb, ORANGE, k_tint), br), img_), dtype=np.float32)
        a_im = np.asarray(shot((axyz, tint(argb, BLUE, 0.6), arad), img_), dtype=np.float32)
        ghost = np.abs(a_im - bg_px).sum(axis=2, keepdims=True) > 18
        out = np.where(ghost, 0.55 * a_im + 0.45 * b_im, b_im)
        return PILImage.fromarray(out.astype(np.uint8))

    def lerp_view(a, b, t):
        e = t * t * (3 - 2 * t)
        ca, cb = -a.R.T @ a.tvec, -b.R.T @ b.tvec
        c = ca * (1 - e) + cb * e
        R = look_at(c, target)
        return Image(1, rotmat2qvec(R), -R @ c, 1, "v")

    COL = {"moved": (255, 204, 0), "removed": (255, 107, 107), "added": (126, 224, 138)}

    def draw_changes(im, img_, alpha):
        if alpha <= 0:
            return im
        layer = im.copy()
        d = ImageDraw.Draw(layer)
        edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
        placed = []  # label rectangles so far, to avoid overlaps
        for c in diff["changes"]:
            col = COL.get(c["type"])
            if not col:
                continue
            for key in ("bbox_before", "bbox_after"):
                if key in c and not (c["type"] == "moved" and key == "bbox_before" and alpha < 1):
                    u, v, _ = project(box_corners(*c[key]), img_, cam)
                    w = 2 if (c["type"] == "moved" and key == "bbox_before") else 3
                    for i, j in edges:
                        d.line([u[i], v[i], u[j], v[j]], fill=col, width=w)
            if c["type"] == "moved":
                u, v, _ = project(np.array([c["from"], c["to"]]), img_, cam)
                d.line([u[0], v[0], u[1], v[1]], fill=col, width=3)
                d.ellipse([u[1] - 6, v[1] - 6, u[1] + 6, v[1] + 6], fill=col)
            anchor = c.get("to") or c.get("center")
            u, v, _ = project(np.array([anchor]), img_, cam)
            label = {"moved": "moved", "removed": "removed", "added": "added"}[c["type"]] + ": " + c["label"]
            tw = d.textlength(label, font=small) + 14
            x0 = min(max(float(u[0]) + 14, 8), W - tw - 8)
            y0 = float(v[0]) - 40
            while any(x0 < r[2] and r[0] < x0 + tw and y0 < r[3] and r[1] < y0 + 22 for r in placed):
                y0 -= 26  # stack upwards until free
            placed.append((x0, y0, x0 + tw, y0 + 22))
            d.rounded_rectangle([x0, y0, x0 + tw, y0 + 22], 11, fill=(11, 13, 18), outline=col)
            d.text((x0 + 7, y0 + 3), label, font=small, fill=col)
        return PILImage.blend(im, layer, alpha)

    frames = []
    start = tag(both(0.0, 0.45, far), "2 scans, 2 coordinate systems", (230, 232, 238))
    frames += [start] * 12
    for k in range(1, 31):
        t = k / 30
        frames.append(tag(both(t, 0.45, lerp_view(far, wide, t)),
                          f"aligning: scale x{math.exp(t * math.log(T.s)):.2f}", (255, 204, 0)))
    frames += [frames[-1]] * 5
    for k in range(1, 13):  # zoom in, colours back to normal, before -> after
        t = k / 12
        img_ = lerp_view(wide, close, t)
        bx, br = b_at(1.0)
        a_keep = np.random.default_rng(1).random(len(axyz)) > t  # dissolve the first scan
        xyz = np.vstack([axyz[a_keep], bx])
        rgb = np.vstack([tint(argb[a_keep], BLUE, 0.45 * (1 - t)), tint(brgb, ORANGE, 0.45 * (1 - t))])
        frames.append(tag(shot((xyz, rgb, np.concatenate([arad[a_keep], br])), img_), "aligned", (126, 224, 138)))
    final = shot((b_at(1.0)[0], brgb, b_at(1.0)[1]), close)
    for k in range(1, 9):
        frames.append(tag(draw_changes(final.copy(), close, k / 8), "diff: 3 changes", (255, 204, 0)))
    frames += [frames[-1]] * 22
    to_gif(frames, ASSETS / "align.gif", 90)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--svg-only", action="store_true")
    p.add_argument("--gif", choices=["orbit", "diff", "search", "align"], help="only this one, and no SVGs")
    args = p.parse_args()
    if args.gif:
        build_gifs(args.gif)
        return 0
    for name, svg in (("hero.svg", build_hero()), ("pipeline.svg", build_pipeline())):
        (ASSETS / name).write_text(svg, encoding="utf-8")
        print(f"wrote docs/assets/{name}")
    if not args.svg_only:
        build_gifs()
    return 0


if __name__ == "__main__":
    sys.exit(main())
