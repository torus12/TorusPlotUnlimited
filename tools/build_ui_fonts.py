#!/usr/bin/env python
"""Subset the bundled Inter font (OFL-1.1, no Reserved Font Name) for the desktop interface.

Keeps Latin, Latin-1, Latin Extended-A, Greek, general punctuation, super/subscripts,
arrows and the math symbols scientists type (± × ÷ ≤ ≥ µ ° ‰ …), and writes WOFF files
that the bundler inlines into the single-file interface.

    python tools/build_ui_fonts.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

from fontTools import subset

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "torusplot" / "plot" / "fonts" / "Inter"
OUT = ROOT / "desktop" / "ui" / "src" / "assets" / "fonts"
RANGES = "U+0020-007E,U+00A0-017F,U+0370-03FF,U+2000-206F,U+2070-209F,U+2190-21FF,U+2200-22FF,U+00B5,U+2030,U+2122"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for weight, name in (("400", "Inter-Regular.ttf"), ("700", "Inter-Bold.ttf")):
        out = OUT / f"inter-{weight}.woff"
        args = [str(SRC / name), f"--unicodes={RANGES}", "--flavor=woff", "--layout-features=*",
                "--no-hinting", "--desubroutinize", f"--output-file={out}"]
        subset.main(args)
        print(out.name, out.stat().st_size // 1024, "KB")
    shutil.copy(SRC / "OFL.txt", OUT / "Inter-OFL.txt")


if __name__ == "__main__":
    main()
