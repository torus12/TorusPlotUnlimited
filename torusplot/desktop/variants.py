"""Deterministic design alternatives for one figure (works with no AI at all).

Each variant changes **presentation only**: style preset, palette, point arrangement,
bar fill, point colouring and grid. Everything that carries scientific meaning is copied
unchanged from the source figure and re-checked by :func:`assert_same_science`:

* the data binding (table, groups, columns, replicate/subject roles),
* the plot type,
* the kind of error bars (SEM / SD / CI ...) and the axis scales and limits,
* every statistics annotation (same StatResult IDs, same comparisons, same format).

The physical size is frozen to the source figure's size so alternatives are comparable.
"""

from __future__ import annotations

from typing import Any

from ..spec import FigureSpec

#: Ordered recipes. Keys: preset, palette, points, bar_fill, point_color_mode, grid, title.
RECIPES: list[dict[str, Any]] = [
    {"title": "Signature", "preset": "Torus Signature", "palette": "Signature", "points": "jitter"},
    {"title": "Editorial", "preset": "Journal Single-Column (89 mm)", "palette": "Field Editorial",
     "points": "beeswarm", "point_color_mode": "dark"},
    {"title": "Accessible", "preset": "Torus Signature", "palette": "Okabe-Ito", "points": "jitter",
     "point_color_mode": "dark"},
    {"title": "Minimal", "preset": "Minimal", "palette": "Nanomedicine", "points": "beeswarm"},
    {"title": "Outlined", "preset": "Classic Lab", "palette": "Metabolic", "points": "jitter", "bar_fill": False},
    {"title": "Monochrome", "preset": "Classic Lab", "palette": "Grayscale", "points": "jitter",
     "point_color_mode": "black"},
    {"title": "Soft", "preset": "Minimal", "palette": "Pastel", "points": "beeswarm", "point_color_mode": "dark"},
    {"title": "Presentation", "preset": "Presentation (large type)", "palette": "Torus", "points": "jitter", "grid": True},
]

MIN_VARIANTS, MAX_VARIANTS = 1, len(RECIPES)

_POINT_LAYERS = {"data_points", "data_points_jitter", "data_points_beeswarm"}


def _point_layer_types(spec: FigureSpec) -> set[str]:
    return {lay.type for lay in spec.effective_layers()} & _POINT_LAYERS


def _science_fingerprint(spec: FigureSpec) -> dict[str, Any]:
    """Everything a design variant is not allowed to change."""
    layers = spec.effective_layers()
    return {
        "plot_type": spec.plot_type,
        "data": spec.data.model_dump(mode="json"),
        "annotations": [a.model_dump(mode="json") for a in spec.annotations],
        "error_layers": sorted(lay.type for lay in layers if lay.type.endswith("_errorbar") or lay.type.endswith("_band") or lay.type == "km_ci"),
        "fit_layers": sorted(str(lay.stat_result_id) for lay in layers if lay.stat_result_id),
        "x_axis": spec.axes.x.model_dump(mode="json", include={"scale", "min", "max", "invert"}),
        "y_axis": spec.axes.y.model_dump(mode="json", include={"scale", "min", "max", "invert"}),
        "has_points": bool(_point_layer_types(spec)),
    }


class VariantError(ValueError):
    pass


def assert_same_science(source: FigureSpec, variant: FigureSpec) -> None:
    a, b = _science_fingerprint(source), _science_fingerprint(variant)
    changed = [k for k in a if a[k] != b[k]]
    if changed:
        raise VariantError(f"A design variant changed scientific content ({', '.join(changed)}); it was discarded.")


def make_variant(source: FigureSpec, recipe: dict[str, Any], size_mm: tuple[float, float] | None,
                 name: str) -> FigureSpec:
    spec = source
    if recipe.get("points") and _point_layer_types(source):
        kinds = {"data_points_jitter": "jitter", "data_points_beeswarm": "beeswarm", "data_points": "plain"}
        current = {kinds.get(t) for t in _point_layer_types(source)}
        if "plain" not in current:  # XY-style plain points stay as they are
            try:
                spec = spec.with_points(recipe["points"])
            except ValueError:
                spec = source
    style = spec.style.model_dump(mode="json")
    style.update({"preset": recipe["preset"], "palette": recipe["palette"], "colors": style.get("colors") or {}})
    for key in ("bar_fill", "point_color_mode", "grid"):
        style[key] = recipe.get(key)
    layout = spec.layout.model_dump(mode="json")
    if size_mm:
        layout["width_mm"], layout["height_mm"] = round(size_mm[0], 2), round(size_mm[1], 2)
    data = spec.model_dump(mode="json")
    data.update({"name": name, "style": style, "layout": layout})
    variant = FigureSpec.model_validate(data)
    assert_same_science(source, variant)
    return variant


def recipes(count: int) -> list[dict[str, Any]]:
    if not MIN_VARIANTS <= count <= MAX_VARIANTS:
        raise VariantError(f"Ask for {MIN_VARIANTS} to {MAX_VARIANTS} variants.")
    return RECIPES[:count]
