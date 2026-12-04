"""SVG previews for the interactive artboard, made safe to place inline in the interface.

Figures are rendered by the same engine as every export; the preview SVG keeps text as
outlines (``svg.fonttype = 'path'``) so the artboard looks exactly like the exported file
without depending on installed fonts. Before the SVG reaches the interface it is
sanitised with an allowlist:

* only the drawing elements matplotlib produces survive; scripts, ``foreignObject``,
  event-handler attributes, external links and ``<style>`` blocks (which would leak CSS
  into the page) are removed;
* ``href`` may only point inside the document or to an embedded PNG/JPEG image;
* every ``id`` is prefixed so several figures can sit on one page without clashing, and
  the engine's semantic element IDs (``bar_Control``, ``x-label`` ...) are kept in
  ``data-gid`` so the artboard can map a click to the inspector.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
from typing import Any

from matplotlib.figure import Figure

from ..plot.styles import style_context

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)

ALLOWED_TAGS = {
    "svg", "g", "path", "defs", "clipPath", "use", "rect", "circle", "ellipse", "line", "polyline",
    "polygon", "text", "tspan", "image", "linearGradient", "radialGradient", "stop", "pattern", "mask",
    "symbol", "title", "desc",
}
ALLOWED_ATTRS = {
    "id", "d", "x", "y", "x1", "x2", "y1", "y2", "cx", "cy", "r", "rx", "ry", "width", "height", "points",
    "transform", "style", "fill", "fill-opacity", "fill-rule", "stroke", "stroke-width", "stroke-opacity",
    "stroke-linecap", "stroke-linejoin", "stroke-dasharray", "stroke-dashoffset", "stroke-miterlimit",
    "opacity", "clip-path", "clip-rule", "mask", "viewBox", "preserveAspectRatio", "version",
    "font-family", "font-size", "font-weight", "font-style", "text-anchor", "dominant-baseline",
    "gradientUnits", "gradientTransform", "offset", "stop-color", "stop-opacity", "patternUnits",
    "patternContentUnits", "clipPathUnits", "maskUnits", "href", "letter-spacing", "visibility",
    "display",
}
_SAFE_DATA_IMAGE = re.compile(r"^data:image/(png|jpeg);base64,[A-Za-z0-9+/=\s]+$")
_URL_REF = re.compile(r"url\(\s*#([^)\s]+)\s*\)")
_BAD_STYLE = re.compile(r"(expression|javascript:|@import|url\(\s*['\"]?\s*(?!#))", re.IGNORECASE)


class SvgError(ValueError):
    pass


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def sanitize_svg(svg: str | bytes, prefix: str) -> dict[str, Any]:
    """Return ``{"svg": text, "width_pt": w, "height_pt": h}`` for safe inline use."""
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,40}", prefix):
        raise SvgError("Invalid SVG id prefix.")
    text = svg.decode("utf-8") if isinstance(svg, bytes) else svg
    # The DOCTYPE only names the public SVG DTD; drop it so no parser ever looks at entities.
    text = re.sub(r"<!DOCTYPE[^>]*>", "", text, count=1)
    if "<!ENTITY" in text:
        raise SvgError("SVG with entity declarations is not accepted.")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise SvgError(f"Unreadable SVG: {exc}") from exc
    if _local(root.tag) != "svg":
        raise SvgError("Not an SVG document.")

    width_pt = _points(root.get("width"))
    height_pt = _points(root.get("height"))

    def ref(name: str) -> str:
        return f"{prefix}-{name}"

    def clean(elem: ET.Element) -> None:
        for child in list(elem):
            if not isinstance(child.tag, str) or _local(child.tag) not in ALLOWED_TAGS:
                elem.remove(child)
                continue
            clean(child)
        for key in list(elem.attrib):
            local = _local(key)
            value = elem.attrib[key]
            if local not in ALLOWED_ATTRS or local.lower().startswith("on"):
                del elem.attrib[key]
                continue
            if local == "href":
                if value.startswith("#"):
                    elem.attrib[key] = "#" + ref(value[1:])
                elif not _SAFE_DATA_IMAGE.match(value):
                    del elem.attrib[key]
                continue
            if local == "id":
                elem.set("data-gid", value)
                elem.attrib[key] = ref(value)
                continue
            if local == "style" and _BAD_STYLE.search(value):
                del elem.attrib[key]
                continue
            if "url(" in value:
                elem.attrib[key] = _URL_REF.sub(lambda m: f"url(#{ref(m.group(1))})", value)

    clean(root)
    for key in ("width", "height"):
        root.attrib.pop(key, None)
    # Matplotlib's <style> block only sets these two defaults; keep them as inherited attributes.
    root.set("stroke-linejoin", "round")
    root.set("stroke-linecap", "butt")
    root.set("class", "tp-figure-svg")
    out = ET.tostring(root, encoding="unicode", short_empty_elements=True)
    return {"svg": out, "width_pt": width_pt, "height_pt": height_pt}


def _points(value: str | None) -> float | None:
    if not value:
        return None
    m = re.match(r"^\s*([0-9.]+)\s*(pt|px)?\s*$", value)
    if not m:
        return None
    number = float(m.group(1))
    return number * 0.75 if m.group(2) == "px" else number


def figure_svg(fig: Figure, prefix: str) -> dict[str, Any]:
    """Render a TorusPlot figure to a sanitised, self-contained preview SVG."""
    rc = dict(getattr(fig, "_torusplot_rc", {}))
    rc.update({"svg.fonttype": "path", "svg.hashsalt": "torusplot", "svg.image_inline": True})
    buf = io.StringIO()
    with style_context(rc):
        fig.savefig(buf, format="svg", metadata={"Date": None, "Creator": None})
    return sanitize_svg(buf.getvalue(), prefix)
