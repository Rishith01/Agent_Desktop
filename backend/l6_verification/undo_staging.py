from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import stat
import sys
import threading
import time
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from uuid import uuid4

from pydantic import Field

from backend.core.sandbox import SandboxViolation, is_within, resolve_within
from backend.core.schemas import StrictModel, utc_now

logger = logging.getLogger(__name__)

TRASH_DIRNAME = ".omnidesk_trash"
MANIFEST_NAME = "manifest.json"
PAYLOAD_NAME = "payload"
_CHUNK = 1 << 20


class UndoError(RuntimeError):
    pass


class UndoIntegrityError(UndoError):
    pass


class UndoEntry(StrictModel):
    id: str = Field(pattern=r"^\d{20}-[0-9a-f]{8}$")
    action_id: str | None = None
    path: str
    kind: Literal["file", "dir", "absent"]
    operation: str = Field(min_length=1)
    created_at: datetime
    size_bytes: int = Field(ge=0)
    digest: str | None = None


class UndoStaging:
    def __init__(
        self,
        workspace_root: str | Path,
        *,
        max_entries: int = 200,
        max_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        if max_entries < 1 or max_bytes < 1:
            raise ValueError("limits must be positive")
        self.root = Path(workspace_root).expanduser().resolve()
        self.trash = self.root / TRASH_DIRNAME
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._lock = threading.RLock()
        self._entries: dict[str, UndoEntry] = {}
        self._last_ns = 0
        self.root.mkdir(parents=True, exist_ok=True)
        self.trash.mkdir(exist_ok=True)
        _hide_on_windows(self.trash)
        self._load_manifest()

    @property
    def manifest_path(self) -> Path:
        return self.trash / MANIFEST_NAME

    def entries(self, *, action_id: str | None = None) -> list[UndoEntry]:
        with self._lock:
            items = list(self._entries.values())
        if action_id is not None:
            items = [e for e in items if e.action_id == action_id]
        return items

    def total_bytes(self) -> int:
        with self._lock:
            return sum(e.size_bytes for e in self._entries.values())

    def stage(
        self,
        path: str | Path,
        *,
        operation: str,
        action_id: str | None = None,
    ) -> UndoEntry:
        target = self._resolve(path)
        with self._lock:
            entry_id = self._next_id()
            entry_dir = self.trash / entry_id
            payload = entry_dir / PAYLOAD_NAME
            entry_dir.mkdir()
            try:
                if target.is_dir():
                    shutil.copytree(target, payload, symlinks=True)
                    kind: Literal["file", "dir", "absent"] = "dir"
                    size = _tree_size(payload)
                    digest = _tree_digest(payload)
                elif target.exists():
                    shutil.copy2(target, payload)
                    kind = "file"
                    size = payload.stat().st_size
                    digest = _file_digest(payload)
                else:
                    kind, size, digest = "absent", 0, None
            except BaseException:
                _remove(entry_dir)
                raise
            entry = UndoEntry(
                id=entry_id,
                action_id=action_id,
                path=self._relative(target),
                kind=kind,
                operation=operation,
                created_at=utc_now(),
                size_bytes=size,
                digest=digest,
            )
            self._entries[entry_id] = entry
            self._enforce_limits(keep=entry_id)
            self._save_manifest()
            return entry

    def rollback(self, entry_id: str) -> UndoEntry:
        with self._lock:
            entry = self._entries.get(entry_id)
            if entry is None:
                raise UndoError(f"unknown undo entry: {entry_id}")
            self._restore(entry)
            self._drop(entry_id)
            self._save_manifest()
            return entry

    def rollback_action(self, action_id: str) -> list[UndoEntry]:
        with self._lock:
            targets = sorted(self.entries(action_id=action_id), key=lambda e: e.id, reverse=True)
            if not targets:
                raise UndoError(f"no undo entries for action {action_id}")
            return [self.rollback(e.id) for e in targets]

    def rollback_last(self, count: int = 1) -> list[UndoEntry]:
        with self._lock:
            ids = sorted(self._entries, reverse=True)[:count]
            return [self.rollback(entry_id) for entry_id in ids]

    def discard(self, entry_id: str) -> None:
        with self._lock:
            if entry_id not in self._entries:
                raise UndoError(f"unknown undo entry: {entry_id}")
            self._drop(entry_id)
            self._save_manifest()

    def clear(self) -> None:
        with self._lock:
            for entry_id in list(self._entries):
                self._drop(entry_id)
            self._save_manifest()

    def _next_id(self) -> str:
        ns = max(time.time_ns(), self._last_ns + 1)
        self._last_ns = ns
        return f"{ns:020d}-{uuid4().hex[:8]}"

    def _resolve(self, path: str | Path) -> Path:
        target = resolve_within(self.root, path)
        if target == self.root:
            raise SandboxViolation("cannot stage the workspace root")
        if is_within(target, self.trash):
            raise SandboxViolation("cannot stage paths inside the undo trash")
        return target

    def _relative(self, target: Path) -> str:
        return target.relative_to(self.root).as_posix()

    def _restore(self, entry: UndoEntry) -> None:
        target = self._resolve(self.root / PurePosixPath(entry.path))
        payload = self.trash / entry.id / PAYLOAD_NAME
        if entry.kind == "absent":
            _remove(target)
            return
        if entry.kind == "file":
            if not payload.is_file() or _file_digest(payload) != entry.digest:
                raise UndoIntegrityError(f"backup for {entry.path} is missing or corrupted")
        elif not payload.is_dir() or _tree_digest(payload) != entry.digest:
            raise UndoIntegrityError(f"backup for {entry.path} is missing or corrupted")

        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.with_name(f".{target.name}.omnidesk-restore-{uuid4().hex[:8]}")
        try:
            if entry.kind == "file":
                shutil.copy2(payload, staging)
            else:
                shutil.copytree(payload, staging, symlinks=True)
            _remove(target)
            os.replace(staging, target)
        except BaseException:
            _remove(staging)
            raise

    def _drop(self, entry_id: str) -> None:
        self._entries.pop(entry_id, None)
        _remove(self.trash / entry_id)

    def _enforce_limits(self, *, keep: str) -> None:
        ordered = sorted(self._entries)
        total = sum(e.size_bytes for e in self._entries.values())
        for entry_id in ordered:
            over_count = len(self._entries) > self.max_entries
            over_bytes = total > self.max_bytes
            if not (over_count or over_bytes):
                break
            if entry_id == keep:
                continue
            total -= self._entries[entry_id].size_bytes
            self._drop(entry_id)
            logger.info("undo staging evicted %s", entry_id)

    def _load_manifest(self) -> None:
        path = self.manifest_path
        if not path.exists():
            return
        try:
            raw: Any = json.loads(path.read_text(encoding="utf-8"))
            entries = [UndoEntry.model_validate(item) for item in raw["entries"]]
        except Exception:
            backup = path.with_name(f"manifest.corrupt-{time.time_ns()}.json")
            os.replace(path, backup)
            logger.exception("undo manifest unreadable; moved to %s", backup.name)
            return
        for entry in entries:
            if (self.trash / entry.id).is_dir():
                self._entries[entry.id] = entry
                self._last_ns = max(self._last_ns, int(entry.id.split("-", 1)[0]))
            else:
                logger.warning("undo entry %s has no backup on disk; dropped", entry.id)

    def _save_manifest(self) -> None:
        data = {"version": 1, "entries": [e.model_dump(mode="json") for e in self.entries()]}
        tmp = self.manifest_path.with_suffix(f".tmp-{uuid4().hex[:8]}")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(tmp, self.manifest_path)


def _file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for item in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        rel = item.relative_to(root).as_posix()
        if item.is_symlink():
            h.update(f"L:{rel}:{os.readlink(item)}\n".encode())
        elif item.is_dir():
            h.update(f"D:{rel}\n".encode())
        else:
            h.update(f"F:{rel}:{_file_digest(item)}\n".encode())
    return h.hexdigest()


def _tree_size(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink())


def _make_writable_and_retry(func: Any, path: str, _exc: Any) -> None:
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    func(path)


def _remove(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        try:
            path.unlink()
        except PermissionError:
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
            path.unlink()
    elif path.is_dir():
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=_make_writable_and_retry)
        else:
            shutil.rmtree(path, onerror=_make_writable_and_retry)


def _hide_on_windows(path: Path) -> None:
    if sys.platform != "win32":
        return
    import ctypes

    file_attribute_hidden = 0x02
    ctypes.windll.kernel32.SetFileAttributesW(str(path), file_attribute_hidden)
