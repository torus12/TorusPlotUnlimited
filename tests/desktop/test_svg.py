"""The preview-SVG sanitiser: the only route by which engine output reaches the interface's DOM."""

from __future__ import annotations

import pytest

from torusplot.desktop.svg import SvgError, sanitize_svg

HEAD = '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="100pt" height="50pt">'


def clean(body: str, prefix: str = "f1") -> str:
    return sanitize_svg(HEAD + body + "</svg>", prefix)["svg"]


def test_scripts_foreign_objects_and_style_blocks_are_removed():
    out = clean('<script>alert(1)</script><foreignObject><div>x</div></foreignObject>'
                '<style>body{display:none}</style><g id="axes"><path d="M0 0L1 1"/></g>')
    assert "script" not in out and "foreignObject" not in out and "<style" not in out
    assert 'data-gid="axes"' in out


def test_event_handlers_and_unknown_attributes_are_removed():
    out = clean('<rect width="1" height="1" onclick="alert(1)" onload="x()" formaction="y" fill="red"/>')
    assert "onclick" not in out and "onload" not in out and "formaction" not in out
    assert 'fill="red"' in out


@pytest.mark.parametrize("href", ["https://example.com/x.svg#a", "javascript:alert(1)", "file:///C:/secret.png",
                                  "data:text/html;base64,PHNjcmlwdD4="])
def test_external_and_scriptable_links_are_dropped(href):
    out = clean(f'<image width="1" height="1" xlink:href="{href}"/><use href="{href}"/>')
    assert href.split(":")[0] + ":" not in out


def test_inline_png_and_internal_references_are_kept_and_prefixed():
    png = "data:image/png;base64,iVBORw0KGgo="
    out = clean(f'<defs><clipPath id="c1"><rect width="1" height="1"/></clipPath></defs>'
                f'<g clip-path="url(#c1)"><use xlink:href="#c1"/><image xlink:href="{png}"/></g>', prefix="fig7")
    assert 'id="fig7-c1"' in out and "url(#fig7-c1)" in out and "#fig7-c1" in out
    assert png in out


def test_dangerous_inline_style_is_removed():
    out = clean('<rect style="fill:url(https://evil.example/x)" width="1" height="1"/>'
                '<rect style="background:expression(alert(1))" width="1" height="1"/>'
                '<rect style="fill:#ff0000" width="1" height="1"/>')
    assert "evil.example" not in out and "expression" not in out
    assert "fill:#ff0000" in out


def test_entities_bad_prefix_and_non_svg_are_rejected():
    with pytest.raises(SvgError):
        sanitize_svg('<?xml version="1.0"?><!DOCTYPE svg [<!ENTITY x "y">]><svg xmlns="http://www.w3.org/2000/svg">&x;</svg>', "f")
    with pytest.raises(SvgError):
        sanitize_svg(HEAD + "</svg>", 'f" onload="x')
    with pytest.raises(SvgError):
        sanitize_svg('<html xmlns="http://www.w3.org/1999/xhtml"/>', "f")
    with pytest.raises(SvgError):
        sanitize_svg("<svg", "f")


def test_size_is_reported_in_points_and_removed_from_root():
    out = sanitize_svg('<svg xmlns="http://www.w3.org/2000/svg" width="200px" height="72pt"></svg>', "f")
    assert out["width_pt"] == pytest.approx(150.0) and out["height_pt"] == pytest.approx(72.0)
    assert 'width="200px"' not in out["svg"]
