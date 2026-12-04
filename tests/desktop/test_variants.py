"""Design variants may change presentation only; everything scientific is fingerprinted and locked."""

from __future__ import annotations

from pathlib import Path

import pytest

from torusplot.desktop import variants as V
from torusplot.mcp_server.session import TorusSession
from torusplot.spec import FigureSpec


@pytest.fixture(scope="module")
def source(tmp_path_factory: pytest.TempPathFactory) -> FigureSpec:
    s = TorusSession(Path(tmp_path_factory.mktemp("variants")))
    s.load_table("np", sample="nanoparticle_size")
    rid = s.run_analysis("np", "anova_oneway", params={})["id"]
    s.make_figure(name="F", table="np", plot_type="bar", annotate_result_id=rid)
    return s.project.figures["F"] if isinstance(s.project.figures["F"], FigureSpec) else \
        FigureSpec.model_validate(s.project.figures["F"])


def test_every_recipe_keeps_the_science(source):
    for recipe in V.RECIPES:
        variant = V.make_variant(source, recipe, (89.0, 70.0), "F")
        V.assert_same_science(source, variant)
        assert variant.style.palette == recipe["palette"]
        assert variant.layout.width_mm == 89.0 and variant.layout.height_mm == 70.0
        assert [a.model_dump() for a in variant.annotations] == [a.model_dump() for a in source.annotations]


@pytest.mark.parametrize("mutate", [
    lambda d: d.update(plot_type="box"),
    lambda d: d["annotations"].clear(),
    lambda d: d["axes"]["y"].update(min=50.0),
    lambda d: d["axes"]["y"].update(scale="log10"),
    lambda d: d["data"].update(table="other"),
])
def test_changing_science_is_detected(source, mutate):
    data = source.model_dump(mode="json")
    mutate(data)
    changed = FigureSpec.model_validate(data)
    with pytest.raises(V.VariantError):
        V.assert_same_science(source, changed)


def test_variant_count_bounds():
    assert len(V.recipes(4)) == 4 and len(V.recipes(8)) == 8
    for bad in (0, 9):
        with pytest.raises(V.VariantError):
            V.recipes(bad)
