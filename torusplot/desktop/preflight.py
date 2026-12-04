"""Publication preflight: checks a rendered figure or composition before export.

Every check returns ``{"id", "level", "title", "detail"}`` with level ``pass`` / ``info`` /
``warn`` / ``fail``. Checks are measured on the real rendered matplotlib figure (text
extents, sizes) rather than guessed from the spec.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from matplotlib.figure import Figure
from matplotlib.text import Text

from ..plot.palettes import CVD_SAFE_PALETTES
from ..plot.styles import resolve_style
from ..spec import CompositionSpec, FigureSpec

#: Common journal widths (mm). Nature: 89 / 183; Science: 57 / 121 / 184; Cell: 85 / 114 / 174.
MAX_PRINT_WIDTH_MM = 184.0
MIN_FONT_PT = 5.0
_UNIT_HINT = re.compile(r"[\(\[].+[\)\]]|%|\bmm\b|\bnm\b|\bµm\b|\bmg\b|\bmL\b|\bdays?\b|\bh\b|\bmin\b", re.I)


def _check(cid: str, level: str, title: str, detail: str) -> dict[str, Any]:
    return {"id": cid, "level": level, "title": title, "detail": detail}


def _visible_texts(fig: Figure) -> list[Text]:
    """Text that is actually drawn. Tick labels exist for ticks outside the axis view too
    (matplotlib skips drawing them), so only tick labels inside the view interval count."""
    tick_ids: set[int] = set()
    drawn_ticks: list[Text] = []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            span = abs(hi - lo) or 1.0
            for locs, labels in ((axis.get_majorticklocs(), axis.get_majorticklabels()),
                                 (axis.get_minorticklocs(), axis.get_minorticklabels())):
                for loc, label in zip(locs, labels):
                    tick_ids.add(id(label))
                    if lo - 1e-9 * span <= loc <= hi + 1e-9 * span:
                        drawn_ticks.append(label)
    out = []
    for artist in [*fig.findobj(Text), *drawn_ticks]:
        if id(artist) in tick_ids and artist not in drawn_ticks:
            continue
        if artist in out or not artist.get_visible() or not str(artist.get_text()).strip():
            continue
        out.append(artist)
    return out


def text_overlaps(fig: Figure, limit: int = 6) -> tuple[list[tuple[str, str]], list[str]]:
    """Pairs of overlapping visible text labels, and labels cut off by the figure edge."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_box = fig.bbox
    boxes = []
    for t in _visible_texts(fig):
        try:
            box = t.get_window_extent(renderer)
        except Exception:  # noqa: BLE001 - some artists cannot measure themselves
            continue
        if box.width <= 0 or box.height <= 0:
            continue
        boxes.append((t, box.shrunk(0.92, 0.80)))
    overlaps: list[tuple[str, str]] = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            if a.overlaps(b):
                overlaps.append((boxes[i][0].get_text(), boxes[j][0].get_text()))
                if len(overlaps) >= limit:
                    break
    clipped = [t.get_text() for t, box in boxes
               if box.x0 < fig_box.x0 - 1 or box.y0 < fig_box.y0 - 1 or box.x1 > fig_box.x1 + 1
               or box.y1 > fig_box.y1 + 1]
    return overlaps, clipped[:limit]


def _font_sizes(specs: Iterable[FigureSpec]) -> dict[str, float]:
    sizes: dict[str, float] = {}
    for spec in specs:
        style = resolve_style(spec.style)
        for key in ("font_size", "tick_size", "label_size", "legend_size", "title_size"):
            value = style.get(key)
            if isinstance(value, int | float):
                sizes[f"{spec.name}: {key.replace('_', ' ')}"] = float(value)
    return sizes


def preflight(
    kind: str,
    spec: FigureSpec | CompositionSpec,
    fig: Figure,
    panel_specs: list[FigureSpec],
    *,
    tables: dict[str, Any],
    stale_results: set[str],
    render_warnings: list[str],
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    width_in, height_in = fig.get_size_inches()
    w_mm, h_mm = width_in * 25.4, height_in * 25.4

    # 1. Physical size
    if w_mm > MAX_PRINT_WIDTH_MM + 0.5:
        checks.append(_check("size", "warn", "Wider than a printed page",
                             f"{w_mm:.0f} mm wide; most journals allow at most about 183 mm (two columns)."))
    elif w_mm < 40:
        checks.append(_check("size", "warn", "Very narrow figure", f"{w_mm:.0f} mm wide; text may become cramped."))
    else:
        checks.append(_check("size", "pass", "Physical size", f"{w_mm:.1f} x {h_mm:.1f} mm."))

    # 2. Smallest text
    sizes = _font_sizes(panel_specs)
    small = {k: v for k, v in sizes.items() if v < MIN_FONT_PT}
    if small:
        listing = ", ".join(f"{k} {v:g} pt" for k, v in list(small.items())[:4])
        checks.append(_check("font-size", "warn", "Text smaller than 5 pt", f"{listing}. Journals usually require 5-7 pt."))
    elif sizes:
        checks.append(_check("font-size", "pass", "Text size", f"Smallest text {min(sizes.values()):g} pt."))

    # 3. Overlapping / clipped labels (measured)
    overlaps, clipped = text_overlaps(fig)
    if overlaps:
        pairs = "; ".join(f"'{a}' / '{b}'" for a, b in overlaps[:3])
        checks.append(_check("overlap", "warn", "Overlapping labels", f"{len(overlaps)} overlap(s), e.g. {pairs}."))
    else:
        checks.append(_check("overlap", "pass", "No overlapping labels", "No visible text labels overlap."))
    if clipped:
        checks.append(_check("clipping", "warn", "Text cut off at the edge", ", ".join(f"'{c}'" for c in clipped[:4])))

    # 4. Statistics provenance
    ids = [rid for s in panel_specs for rid in s.stat_result_ids()]
    stale = sorted({rid for rid in ids if rid in stale_results})
    if stale:
        checks.append(_check("stale", "fail", "Stale statistics",
                             f"Result(s) {stale} were computed before their data table changed. Re-run them."))
    elif ids:
        checks.append(_check("stale", "pass", "Statistics are current", f"{len(set(ids))} linked result(s)."))

    # 5. Approximate (digitized) data
    approx = sorted({s.data.table for s in panel_specs
                     if getattr(tables.get(s.data.table), "approximate", False)})
    if approx:
        checks.append(_check("approximate", "fail", "Approximate (digitized) data",
                             f"Table(s) {approx} hold values digitized from an image. Label them clearly; do not "
                             "publish them as measured data."))

    # 6. Truncated bar axes (misleading)
    for s in panel_specs:
        bars = {lay.type for lay in s.effective_layers()} & {"mean_bar", "median_bar", "stack_bar"}
        y = s.axes.y
        if bars and y.min is not None and y.min > 0 and y.scale in ("auto", "linear"):
            checks.append(_check("truncated", "warn", f"Bar axis does not start at zero ({s.name})",
                                 "Bars encode size by length; a y axis starting above zero exaggerates differences."))
        if y.scale in ("log10", "log2") and bars:
            checks.append(_check("log-bars", "warn", f"Bars on a logarithmic axis ({s.name})",
                                 "Bar length has no meaning on a log scale; consider points or a box plot."))

    # 7. Units in axis titles
    missing_units = []
    for s in panel_specs:
        label = s.axes.y.label
        if label and not _UNIT_HINT.search(label) and s.plot_type not in {"survival", "heatmap", "qq", "residuals"}:
            missing_units.append(f"{s.name}: '{label}'")
    if missing_units:
        checks.append(_check("units", "info", "Axis titles without units",
                             "Consider adding units, e.g. 'Diameter (nm)': " + "; ".join(missing_units[:3])))

    # 8. Colour accessibility
    palettes = {str(s.style.palette) for s in panel_specs if isinstance(s.style.palette, str)}
    unsafe = sorted(p for p in palettes if p not in CVD_SAFE_PALETTES)
    if unsafe:
        checks.append(_check("colour", "info", "Palette not verified colour-blind safe",
                             f"{', '.join(unsafe)}. Okabe-Ito, Torus and Torus Soft are verified distinguishable "
                             "under simulated colour-vision deficiencies."))
    elif palettes:
        checks.append(_check("colour", "pass", "Colour-blind safe palette", ", ".join(sorted(palettes))))

    # 9. Panel consistency (compositions)
    if kind == "composition" and len(panel_specs) > 1:
        fonts = {resolve_style(s.style)["font_family"] for s in panel_specs}
        presets = {s.style.preset for s in panel_specs}
        comp = spec  # type: ignore[assignment]
        if len(fonts) > 1 and not getattr(comp, "style_preset", None):
            checks.append(_check("consistency", "warn", "Panels use different fonts",
                                 f"{sorted(fonts)}. Apply one manuscript style to all panels."))
        elif len(presets) > 1 and not getattr(comp, "style_preset", None):
            checks.append(_check("consistency", "info", "Panels use different style presets", ", ".join(sorted(presets))))
        else:
            checks.append(_check("consistency", "pass", "Consistent panel styling", "One font family across panels."))

    # 10. Engine notes
    for note in render_warnings[:6]:
        checks.append(_check("engine", "info", "Rendering note", note))

    # Export guarantees (always true for TorusPlot exports, listed for the checklist)
    checks.append(_check("editable", "pass", "Editable vector text",
                         "SVG keeps text as text; PDF embeds TrueType fonts (Type 42)."))
    return checks


def summary(checks: list[dict[str, Any]]) -> dict[str, int]:
    out = {"pass": 0, "info": 0, "warn": 0, "fail": 0}
    for c in checks:
        out[c["level"]] = out.get(c["level"], 0) + 1
    return out
