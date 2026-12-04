#!/usr/bin/env python
"""Rasterise the TorusPlot Studio brand into PNG, ICO and installer bitmaps.

The vector masters live in ``desktop/assets/brand/*.svg``. This script draws the same
geometry (same coordinates, colours and gradient stops) with matplotlib's anti-aliased
Agg renderer at 4x supersampling, so no browser or SVG library is needed at build time.
Sizes up to 32 px use the simplified small-icon geometry so the mark stays legible in
the taskbar and Explorer's small views.

    python tools/build_brand_assets.py

Outputs (committed): desktop/assets/TorusPlot.ico, desktop/assets/png/*.png,
desktop/assets/installer/*.bmp, and copies of the SVG marks for the interface.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgba  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
BRAND = ROOT / "desktop" / "assets" / "brand"
OUT = ROOT / "desktop" / "assets"
ICON_SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)
RING = LinearSegmentedColormap.from_list("ring", ["#54E8D4", "#4F8FFF", "#BD79FF"])
SS = 4  # supersampling factor
#: Brand geometry (SVG user units). The SVG masters are written from these same numbers.
BIG = {"view": 256, "tile": (8, 8, 240, 240, 56), "ring": (128, 132, 82, 52, -30), "ring_w": 28,
       "line": [(56, 186), (96, 160), (132, 118), (198, 82)], "line_w": 9, "halo_w": 21, "dot_r": 11,
       "halo_r": 17}
SMALL = {"view": 32, "tile": (0.5, 0.5, 31, 31, 7), "ring": (16, 16.4, 11, 7, -30), "ring_w": 4.2,
         "line": [(7, 23.4), (12, 20), (16.5, 14.8), (24.8, 10)], "line_w": 2.1, "halo_w": 4.2}
MARK = {"view": 64, "ring": (32, 33, 21, 13.4, -30), "ring_w": 7.2,
        "line": [(14, 47), (24, 40.5), (33, 30), (49.5, 20.5)], "line_w": 2.4, "halo_w": 5.4,
        "dot_r": 2.9, "halo_r": 4.6}
MARK_POINTS = MARK["line"]
TILE_TOP, TILE_BOTTOM = "#1D2233", "#101218"


class Canvas:
    """Pixel canvas whose data coordinates are an SVG viewBox (y pointing down)."""

    def __init__(self, view_w: float, view_h: float, px_w: int, px_h: int) -> None:
        self.px_w, self.px_h = px_w, px_h
        self.fig = plt.figure(figsize=(px_w * SS / 100, px_h * SS / 100), dpi=100)
        self.fig.patch.set_alpha(0)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, view_w)
        self.ax.set_ylim(view_h, 0)
        self.ax.axis("off")
        #: points per viewBox unit (matplotlib line widths are in points; 100 dpi -> 0.72 pt/px)
        self.pt = (px_w * SS / view_w) * 0.72

    def save(self, out: Path, transparent: bool = True) -> Image.Image:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".ss.png")
        self.fig.savefig(tmp, dpi=100, transparent=transparent)
        plt.close(self.fig)
        img = Image.open(tmp).convert("RGBA").resize((self.px_w, self.px_h), Image.LANCZOS)
        tmp.unlink()
        img.save(out)
        return img


def ellipse(cx: float, cy: float, rx: float, ry: float, angle_deg: float, n: int = 1440) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n)
    x, y = rx * np.cos(t), ry * np.sin(t)
    a = np.deg2rad(angle_deg)  # SVG rotate(): positive turns clockwise on screen (y down)
    return np.column_stack([cx + x * np.cos(a) - y * np.sin(a), cy + x * np.sin(a) + y * np.cos(a)])


def gradient_stroke(c: Canvas, pts: np.ndarray, width: float) -> None:
    """Stroke with the brand gradient (SVG objectBoundingBox x1=.08 y1=.18 x2=.92 y2=.82)."""
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    start, end = lo + (hi - lo) * np.array([0.08, 0.18]), lo + (hi - lo) * np.array([0.92, 0.82])
    vec = end - start
    mids = (pts[:-1] + pts[1:]) / 2
    t = np.clip(((mids - start) @ vec) / (vec @ vec), 0, 1)
    c.ax.add_collection(LineCollection(np.stack([pts[:-1], pts[1:]], axis=1), colors=RING(t),
                                       linewidths=width * c.pt, capstyle="round"))


def polyline(c: Canvas, pts: list[tuple[float, float]], width: float, color: str, z: float = 3) -> None:
    xs, ys = zip(*pts)
    c.ax.plot(xs, ys, color=color, lw=width * c.pt, solid_capstyle="round", solid_joinstyle="round", zorder=z)


def dots(c: Canvas, pts: list[tuple[float, float]], r: float, color: str, z: float = 3) -> None:
    for cx, cy in pts:
        c.ax.add_patch(Circle((cx, cy), r, color=color, lw=0, zorder=z))


def tile(c: Canvas, x: float, y: float, w: float, h: float, r: float, top: str, bottom: str, sheen: bool) -> None:
    patch = FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}",
                           facecolor="none", edgecolor="none")
    c.ax.add_patch(patch)
    grad = LinearSegmentedColormap.from_list("tile", [top, bottom])(np.linspace(0, 1, 256))[:, None, :]
    im = c.ax.imshow(grad, extent=(x, x + w, y + h, y), aspect="auto", interpolation="bilinear", zorder=0)
    im.set_clip_path(patch)
    if sheen:
        white = np.ones((256, 1, 4))
        white[..., 3] = np.clip(0.10 * (1 - np.linspace(0, 1, 256) / 0.5), 0, 0.10)[:, None]
        s = c.ax.imshow(white, extent=(x, x + w, y + h, y), aspect="auto", interpolation="bilinear", zorder=0.5)
        s.set_clip_path(patch)


def _line_with_halo(c: Canvas, g: dict, ink: str, halo: str | None) -> None:
    if halo:
        polyline(c, g["line"], g["halo_w"], halo, z=3)
        if "halo_r" in g:
            dots(c, g["line"], g["halo_r"], halo, z=3)
    polyline(c, g["line"], g["line_w"], ink, z=4)
    if "dot_r" in g:
        dots(c, g["line"], g["dot_r"], ink, z=5)


def draw_icon(px: int, out: Path) -> Image.Image:
    """BIG geometry (icon.svg) above 32 px, SMALL geometry (icon-small.svg) otherwise."""
    g = SMALL if px <= 32 else BIG
    c = Canvas(g["view"], g["view"], px, px)
    tile(c, *g["tile"], TILE_TOP if g is BIG else "#141725", TILE_BOTTOM if g is BIG else "#141725",
         sheen=g is BIG)
    ring = ellipse(*g["ring"])
    gradient_stroke(c, ring, g["ring_w"])
    if g is BIG:
        seg = ring[760:1080]  # soft highlight along the upper-left of the ring
        c.ax.plot(seg[:, 0], seg[:, 1], color=to_rgba("#FFFFFF", 0.18), lw=5 * c.pt, solid_capstyle="round")
    _line_with_halo(c, g, "#FFFFFF", "#141A28")
    return c.save(out)


def draw_mark(px: int, out: Path, ink: str, halo: str) -> Image.Image:
    c = Canvas(64, 64, px, px)
    gradient_stroke(c, ellipse(*MARK["ring"]), MARK["ring_w"])
    _line_with_halo(c, MARK, ink, halo)
    return c.save(out)


# ------------------------------------------------------------------------------ SVG masters
_GRAD = ('<linearGradient id="ring" x1="0.08" y1="0.18" x2="0.92" y2="0.82"><stop offset="0" stop-color="#54E8D4"/>'
         '<stop offset="0.5" stop-color="#4F8FFF"/><stop offset="1" stop-color="#BD79FF"/></linearGradient>')


def _svg_ring(g: dict) -> str:
    cx, cy, rx, ry, a = g["ring"]
    return (f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" transform="rotate({a} {cx} {cy})" fill="none" '
            f'stroke="url(#ring)" stroke-width="{g["ring_w"]}"/>')


def _svg_line(g: dict, ink: str, halo: str) -> str:
    pts = " ".join(f"{x},{y}" for x, y in g["line"])
    out = [f'<polyline points="{pts}" fill="none" stroke="{halo}" stroke-width="{g["halo_w"]}" '
           'stroke-linecap="round" stroke-linejoin="round"/>']
    if "halo_r" in g:
        out += [f'<circle cx="{x}" cy="{y}" r="{g["halo_r"]}" fill="{halo}"/>' for x, y in g["line"]]
    out.append(f'<polyline points="{pts}" fill="none" stroke="{ink}" stroke-width="{g["line_w"]}" '
               'stroke-linecap="round" stroke-linejoin="round"/>')
    if "dot_r" in g:
        out += [f'<circle cx="{x}" cy="{y}" r="{g["dot_r"]}" fill="{ink}"/>' for x, y in g["line"]]
    return "".join(out)


def write_svg_masters() -> None:
    BRAND.mkdir(parents=True, exist_ok=True)
    x, y, w, h, r = BIG["tile"]
    (BRAND / "icon.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256">'
        f'<title>TorusPlot Studio</title><defs>{_GRAD}<linearGradient id="tile" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0" stop-color="{TILE_TOP}"/><stop offset="1" stop-color="{TILE_BOTTOM}"/></linearGradient></defs>'
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="url(#tile)"/>'
        f'{_svg_ring(BIG)}{_svg_line(BIG, "#FFFFFF", "#141A28")}</svg>\n', encoding="utf-8")
    x, y, w, h, r = SMALL["tile"]
    (BRAND / "icon-small.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" width="32" height="32"><defs>{_GRAD}</defs>'
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="#141725"/>'
        f'{_svg_ring(SMALL)}{_svg_line(SMALL, "#FFFFFF", "#141A28")}</svg>\n', encoding="utf-8")
    for name, ink, halo in (("mark-dark-bg.svg", "#F5F6F8", "#101218"), ("mark-light-bg.svg", "#20242B", "#F6F5F1")):
        (BRAND / name).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64"><defs>{_GRAD}</defs>'
            f'{_svg_ring(MARK)}{_svg_line(MARK, ink, halo)}</svg>\n', encoding="utf-8")


def draw_splash(px_w: int, px_h: int, out: Path) -> Image.Image:
    # Inter (OFL-1.1), bundled with TorusPlot
    from torusplot.plot.fonts import register_bundled_fonts

    register_bundled_fonts()
    c = Canvas(640, 360, px_w, px_h)
    yy, xx = np.mgrid[0:360, 0:640]
    glow = np.exp(-(((xx - 320) / 300.0) ** 2 + ((yy - 150) / 210.0) ** 2) * 1.6)
    base, blue = np.array(to_rgba("#101218")), np.array(to_rgba("#4F8FFF"))
    img = base + (blue - base) * (0.22 * glow)[..., None]
    img[..., 3] = 1
    c.ax.imshow(img, extent=(0, 640, 360, 0), aspect="auto", zorder=0)
    k, ox, oy = 1.6, 320 - 32 * 1.6, 88
    g = {**MARK, "ring": (MARK["ring"][0] * k + ox, MARK["ring"][1] * k + oy, MARK["ring"][2] * k,
                          MARK["ring"][3] * k, MARK["ring"][4]),
         "ring_w": MARK["ring_w"] * k, "line": [(x * k + ox, y * k + oy) for x, y in MARK["line"]],
         "line_w": MARK["line_w"] * k, "halo_w": MARK["halo_w"] * k, "dot_r": MARK["dot_r"] * k,
         "halo_r": MARK["halo_r"] * k}
    gradient_stroke(c, ellipse(*g["ring"]), g["ring_w"])
    _line_with_halo(c, g, "#F5F6F8", "#152038")
    fs = 34 * c.pt
    a = c.ax.text(0, 250, "TorusPlot", ha="left", va="baseline", fontsize=fs, fontweight="bold",
                  color="#F5F6F8", family="Inter")
    b = c.ax.text(0, 250, "\u2009Studio", ha="left", va="baseline", fontsize=fs, color="#7DDECF", family="Inter")
    renderer = c.fig.canvas.get_renderer()
    inv = c.ax.transData.inverted()
    wa = inv.transform(a.get_window_extent(renderer))[:, 0]
    wb = inv.transform(b.get_window_extent(renderer))[:, 0]
    total = (wa[1] - wa[0]) + (wb[1] - wb[0])
    left = 320 - total / 2
    a.set_x(left)
    b.set_x(left + (wa[1] - wa[0]))
    c.ax.text(320, 284, "Scientific figures and validated statistics, on your own computer", ha="center",
              va="baseline", fontsize=13 * c.pt, color="#A1A7B5", family="Inter")
    return c.save(out, transparent=False)


def main() -> None:
    write_svg_masters()
    png_dir = OUT / "png"
    images = [draw_icon(size, png_dir / f"icon-{size}.png") for size in ICON_SIZES]
    images[-1].save(OUT / "TorusPlot.ico", format="ICO", sizes=[(s, s) for s in ICON_SIZES],
                    append_images=images[:-1])
    draw_icon(512, png_dir / "icon-512.png")
    draw_mark(128, png_dir / "mark-dark-bg.png", "#F5F6F8", "#101218")
    draw_mark(128, png_dir / "mark-light-bg.png", "#20242B", "#F6F5F1")
    splash = draw_splash(1280, 720, png_dir / "splash.png")

    inst = OUT / "installer"
    inst.mkdir(parents=True, exist_ok=True)
    w, h = splash.size
    side = splash.crop((int(w * 0.31), 0, int(w * 0.69), h)).resize((164, 314), Image.LANCZOS)
    panel = Image.new("RGB", (164, 314), "#101218")
    panel.paste(side, (0, 0), side)
    panel.save(inst / "wizard-large.bmp")
    small = Image.new("RGB", (55, 58), "#FFFFFF")
    ico = Image.open(png_dir / "icon-48.png").convert("RGBA")
    small.paste(ico, (3, 5), ico)
    small.save(inst / "wizard-small.bmp")

    ui_assets = ROOT / "desktop" / "ui" / "src" / "assets"
    ui_assets.mkdir(parents=True, exist_ok=True)
    for name in ("mark-dark-bg.svg", "mark-light-bg.svg", "icon.svg"):
        shutil.copy(BRAND / name, ui_assets / name)
    print("wrote", OUT / "TorusPlot.ico", "sizes", ICON_SIZES)


if __name__ == "__main__":
    main()
