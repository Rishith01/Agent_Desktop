from __future__ import annotations

import os
from pathlib import Path


class SandboxViolation(PermissionError):
    pass


def is_within(path: Path, root: Path) -> bool:
    path_s = os.path.normcase(str(path))
    root_s = os.path.normcase(str(root)).rstrip("\\/")
    return path_s == root_s or path_s.startswith(root_s + os.sep)


def resolve_within(root: str | Path, candidate: str | Path) -> Path:
    raw = str(candidate)
    if not raw or "\x00" in raw:
        raise SandboxViolation(f"invalid path: {candidate!r}")
    root_path = Path(root).expanduser().resolve()
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = root_path / path
    resolved = path.resolve()
    if not is_within(resolved, root_path):
        raise SandboxViolation(f"path escapes workspace: {candidate!r}")
    return resolved
