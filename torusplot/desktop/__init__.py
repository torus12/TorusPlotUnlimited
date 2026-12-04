"""TorusPlot Studio desktop application.

The desktop app is a native window (Microsoft WebView2 through ``pywebview``) showing the
React interface in ``desktop/ui``. The interface talks to this package through one
in-process bridge method, ``call(method, params)``, which dispatches only to the
allowlisted handlers in :mod:`torusplot.desktop.api`. There is no network listener.

Everything numerical still comes from the tested engine (``torusplot.stats``) through
:class:`torusplot.mcp_server.session.TorusSession`, which the desktop session extends.
"""

from __future__ import annotations

__all__ = ["APP_NAME", "APP_ID"]

APP_NAME = "TorusPlot Studio"
#: Stable identifier used for the app-data folder, the installer AppId and file association.
APP_ID = "TorusPlot"
