"""Encrypted storage for bring-your-own AI API keys.

On Windows the keys are encrypted with DPAPI (``CryptProtectData``) for the current
Windows user, so the file is useless on another account or machine. Keys never leave the
Python side: the interface only learns whether a key is set.

On other platforms (development only) the store refuses to persist keys; they can still be
supplied through the usual environment variables.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ENTROPY = b"TorusPlot Studio API keys v1"


class SecretStoreError(RuntimeError):
    pass


def _dpapi(data: bytes, protect: bool) -> bytes:
    import ctypes
    from ctypes import wintypes

    class BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    def blob(raw: bytes) -> BLOB:
        buf = ctypes.create_string_buffer(raw, len(raw))
        return BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    source, entropy, out = blob(data), blob(_ENTROPY), BLOB()
    fn = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    # flags 0x1 = CRYPTPROTECT_UI_FORBIDDEN
    ok = fn(ctypes.byref(source), None, ctypes.byref(entropy), None, None, 0x1, ctypes.byref(out))
    if not ok:
        raise SecretStoreError("Windows could not " + ("encrypt" if protect else "decrypt") + " the key store.")
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        kernel32.LocalFree(out.pbData)


class SecretStore:
    """``{provider: api_key}`` encrypted at rest with DPAPI."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    @property
    def available(self) -> bool:
        return sys.platform == "win32"

    def load(self) -> dict[str, str]:
        if not self.available or not self.path.is_file():
            return {}
        try:
            raw = _dpapi(self.path.read_bytes(), protect=False)
            data = json.loads(raw.decode("utf-8"))
        except (OSError, ValueError, SecretStoreError):
            return {}
        return {str(k): str(v) for k, v in data.items() if isinstance(v, str) and v}

    def save(self, keys: dict[str, str]) -> None:
        if not self.available:
            raise SecretStoreError("Saving API keys is only supported on Windows; use environment variables.")
        clean = {k: v.strip() for k, v in keys.items() if isinstance(v, str) and v.strip()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_bytes(_dpapi(json.dumps(clean).encode("utf-8"), protect=True))
        tmp.replace(self.path)

    def set(self, provider: str, key: str | None) -> None:
        keys = self.load()
        if key:
            keys[provider] = key
        else:
            keys.pop(provider, None)
        self.save(keys)
