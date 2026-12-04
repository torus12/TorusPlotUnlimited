"""Entry point frozen into TorusPlot.exe (see desktop/TorusPlot.spec)."""

import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from torusplot.desktop.app import main

    sys.exit(main())
