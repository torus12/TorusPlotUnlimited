"""Where the desktop app keeps its files.

* Settings and the encrypted key store: ``%APPDATA%\\TorusPlot`` (roams with the user).
* Autosave snapshots and logs: ``%LOCALAPPDATA%\\TorusPlot``.
* Projects and exports default to ``Documents\\TorusPlot`` (the real Documents folder,
  including OneDrive redirection, from the Windows known-folder API).

Nothing is ever written next to the program files. Two overrides exist:

* ``TORUSPLOT_HOME`` (tests, scripted runs): every folder lives under that directory.
* Portable mode: when a file named ``portable.txt`` sits next to ``TorusPlot.exe``, all
  data lives in a ``data`` folder beside it (the portable ZIP ships that file).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from . import APP_ID

HOME_ENV = "TORUSPLOT_HOME"


def _known_documents_folder() -> Path | None:
    """The user's Documents folder from SHGetKnownFolderPath (handles redirection)."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        from uuid import UUID

        class GUID(ctypes.Structure):
            _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD),
                        ("Data4", ctypes.c_ubyte * 8)]

        uid = UUID("{FDD39AD0-238F-46AF-ADB4-6C85480369C7}")  # FOLDERID_Documents
        guid = GUID(uid.fields[0], uid.fields[1], uid.fields[2], (ctypes.c_ubyte * 8)(*uid.bytes[8:]))
        out = ctypes.c_wchar_p()
        shell32 = ctypes.windll.shell32
        if shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(out)) != 0:
            return None
        try:
            return Path(out.value) if out.value else None
        finally:
            ctypes.windll.ole32.CoTaskMemFree(out)
    except Exception:  # noqa: BLE001 - fall back to the profile folder
        return None


def executable_dir() -> Path:
    """Folder of the running program (the frozen EXE, or the repository root from source)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class AppPaths:
    config: Path
    local: Path
    documents: Path
    portable: bool = False

    @property
    def settings_file(self) -> Path:
        return self.config / "settings.json"

    @property
    def secrets_file(self) -> Path:
        return self.config / "keys.dat"

    @property
    def autosave_dir(self) -> Path:
        return self.local / "autosave"

    @property
    def log_dir(self) -> Path:
        return self.local / "logs"

    @property
    def temp_dir(self) -> Path:
        return self.local / "temp"

    @property
    def projects_dir(self) -> Path:
        return self.documents

    @property
    def exports_dir(self) -> Path:
        return self.documents / "Exports"

    def ensure(self) -> AppPaths:
        for folder in (self.config, self.local, self.autosave_dir, self.log_dir, self.temp_dir):
            folder.mkdir(parents=True, exist_ok=True)
        return self

    @classmethod
    def under(cls, root: str | Path, portable: bool = False) -> AppPaths:
        root = Path(root).expanduser().resolve()
        return cls(config=root / "config", local=root / "local", documents=root / "Documents", portable=portable)

    @classmethod
    def default(cls) -> AppPaths:
        override = os.environ.get(HOME_ENV)
        if override:
            return cls.under(override)
        exe_dir = executable_dir()
        if getattr(sys, "frozen", False) and (exe_dir / "portable.txt").is_file():
            return cls.under(exe_dir / "data", portable=True)
        appdata = os.environ.get("APPDATA")
        local = os.environ.get("LOCALAPPDATA")
        home = Path.home()
        config = Path(appdata) / APP_ID if appdata else home / ".config" / APP_ID
        local_dir = Path(local) / APP_ID if local else home / ".local" / "share" / APP_ID
        docs = _known_documents_folder() or (home / "Documents")
        return cls(config=config, local=local_dir, documents=docs / APP_ID)
