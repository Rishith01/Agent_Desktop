from __future__ import annotations

import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastmcp import Context, FastMCP

from backend.core.schemas import RiskTier
from backend.l5_execution.common import action_id_from, relative, tier_meta, workspace_path
from backend.l6_verification.undo_staging import TRASH_DIRNAME, UndoStaging

READ_ONLY = {"readOnlyHint": True}
DESTRUCTIVE = {"destructiveHint": True}


class FilesTools:
    def __init__(
        self,
        root: str | Path,
        *,
        undo: UndoStaging | None = None,
        max_read_bytes: int = 1_000_000,
        max_write_bytes: int = 10_000_000,
        max_list_entries: int = 500,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.undo = undo if undo is not None else UndoStaging(self.root)
        self.max_read_bytes = max_read_bytes
        self.max_write_bytes = max_write_bytes
        self.max_list_entries = max_list_entries

    def path(self, path: str | Path) -> Path:
        return workspace_path(self.root, path)

    def list(self, path: str = ".", recursive: bool = False) -> dict[str, Any]:
        base = self.path(path)
        if not base.is_dir():
            raise NotADirectoryError(f"not a directory: {path}")
        iterator = base.rglob("*") if recursive else base.iterdir()
        entries: list[dict[str, Any]] = []
        truncated = False
        for item in sorted(iterator, key=lambda p: p.as_posix()):
            rel_parts = item.relative_to(self.root).parts
            if rel_parts and rel_parts[0] == TRASH_DIRNAME:
                continue
            if len(entries) >= self.max_list_entries:
                truncated = True
                break
            entries.append(
                {
                    "path": relative(self.root, item),
                    "type": "dir" if item.is_dir() else "file",
                    "size": item.stat().st_size if item.is_file() else None,
                }
            )
        return {"path": relative(self.root, base), "entries": entries, "truncated": truncated}

    def read(self, path: str, max_bytes: int | None = None) -> dict[str, Any]:
        target = self.path(path)
        if not target.is_file():
            raise FileNotFoundError(f"no such file: {path}")
        limit = min(max_bytes or self.max_read_bytes, self.max_read_bytes)
        size = target.stat().st_size
        with target.open("rb") as fh:
            data = fh.read(limit)
        if b"\x00" in data[:8192]:
            return {"path": relative(self.root, target), "binary": True, "size": size}
        return {
            "path": relative(self.root, target),
            "content": data.decode("utf-8", errors="replace"),
            "size": size,
            "truncated": size > limit,
        }

    def stat(self, path: str) -> dict[str, Any]:
        target = self.path(path)
        if not target.exists():
            return {"path": relative(self.root, target), "exists": False}
        info = target.stat()
        return {
            "path": relative(self.root, target),
            "exists": True,
            "type": "dir" if target.is_dir() else "file",
            "size": info.st_size,
            "modified": datetime.fromtimestamp(info.st_mtime, UTC).isoformat(),
        }

    def search(self, pattern: str, path: str = ".") -> dict[str, Any]:
        base = self.path(path)
        if ".." in Path(pattern).parts or Path(pattern).is_absolute():
            raise PermissionError("search pattern must be relative and stay inside the folder")
        matches: list[str] = []
        truncated = False
        for item in sorted(base.glob(pattern), key=lambda p: p.as_posix()):
            try:
                resolved = self.path(item)
            except PermissionError:
                continue
            if len(matches) >= self.max_list_entries:
                truncated = True
                break
            matches.append(relative(self.root, resolved))
        return {"pattern": pattern, "matches": matches, "truncated": truncated}

    def write(
        self, path: str, content: str, *, overwrite: bool = True, action_id: str | None = None
    ) -> dict[str, Any]:
        target = self.path(path)
        data = content.encode("utf-8")
        if len(data) > self.max_write_bytes:
            raise ValueError(f"content exceeds {self.max_write_bytes} bytes")
        if target.is_dir():
            raise IsADirectoryError(f"is a directory: {path}")
        if target.exists() and not overwrite:
            raise FileExistsError(f"file exists: {path}")
        self._stage_creation(target, "write", action_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.omnidesk-{uuid4().hex[:8]}.tmp")
        try:
            tmp.write_bytes(data)
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
        verified = target.read_bytes() == data
        return {"path": relative(self.root, target), "bytes": len(data), "verified": verified}

    def append(self, path: str, content: str, *, action_id: str | None = None) -> dict[str, Any]:
        target = self.path(path)
        data = content.encode("utf-8")
        if target.exists() and target.stat().st_size + len(data) > self.max_write_bytes:
            raise ValueError(f"file would exceed {self.max_write_bytes} bytes")
        self._stage_creation(target, "append", action_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("ab") as fh:
            fh.write(data)
        return {"path": relative(self.root, target), "bytes_appended": len(data)}

    def mkdir(self, path: str, *, action_id: str | None = None) -> dict[str, Any]:
        target = self.path(path)
        if target.is_file():
            raise FileExistsError(f"a file exists at {path}")
        created = not target.exists()
        if created:
            self._stage_creation(target, "mkdir", action_id)
            target.mkdir(parents=True)
        return {"path": relative(self.root, target), "created": created}

    def move(self, src: str, dst: str, *, action_id: str | None = None) -> dict[str, Any]:
        source = self.path(src)
        dest = self.path(dst)
        if not source.exists():
            raise FileNotFoundError(f"no such path: {src}")
        if dest.exists():
            raise FileExistsError(f"destination exists: {dst}")
        if dest == source or source in dest.parents:
            raise ValueError("cannot move a folder into itself")
        self.undo.stage(source, operation="move", action_id=action_id)
        self._stage_creation(dest, "move", action_id)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(dest))
        return {"from": relative(self.root, source), "to": relative(self.root, dest)}

    def copy(self, src: str, dst: str, *, action_id: str | None = None) -> dict[str, Any]:
        source = self.path(src)
        dest = self.path(dst)
        if not source.exists():
            raise FileNotFoundError(f"no such path: {src}")
        if dest.exists():
            raise FileExistsError(f"destination exists: {dst}")
        if source.is_dir() and source in dest.parents:
            raise ValueError("cannot copy a folder into itself")
        self._stage_creation(dest, "copy", action_id)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, dest)
        else:
            shutil.copy2(source, dest)
        return {"from": relative(self.root, source), "to": relative(self.root, dest)}

    def delete(self, path: str, *, action_id: str | None = None) -> dict[str, Any]:
        target = self.path(path)
        if not target.exists():
            raise FileNotFoundError(f"no such path: {path}")
        entry = self.undo.stage(target, operation="delete", action_id=action_id)
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        return {
            "path": relative(self.root, target),
            "deleted": True,
            "undo_id": entry.id,
            "verified": not target.exists(),
        }

    def _stage_creation(self, target: Path, operation: str, action_id: str | None) -> None:
        if target.exists():
            self.undo.stage(target, operation=operation, action_id=action_id)
            return
        topmost = target
        while not topmost.parent.exists() and topmost.parent != self.root:
            topmost = topmost.parent
        self.undo.stage(topmost, operation=operation, action_id=action_id)


def build_files_server(tools: FilesTools) -> FastMCP:
    mcp = FastMCP("files", instructions="Read and change files inside the OmniDesk workspace.")

    @mcp.tool(name="list", meta=tier_meta(RiskTier.READ_ONLY), annotations=READ_ONLY)
    def list_dir(path: str = ".", recursive: bool = False) -> dict[str, Any]:
        """List files and folders in a workspace folder."""
        return tools.list(path, recursive)

    @mcp.tool(name="read", meta=tier_meta(RiskTier.READ_ONLY), annotations=READ_ONLY)
    def read(path: str, max_bytes: int | None = None) -> dict[str, Any]:
        """Read a UTF-8 text file from the workspace."""
        return tools.read(path, max_bytes)

    @mcp.tool(name="stat", meta=tier_meta(RiskTier.READ_ONLY), annotations=READ_ONLY)
    def stat(path: str) -> dict[str, Any]:
        """Report whether a path exists, its type, size and modified time."""
        return tools.stat(path)

    @mcp.tool(name="search", meta=tier_meta(RiskTier.READ_ONLY), annotations=READ_ONLY)
    def search(pattern: str, path: str = ".") -> dict[str, Any]:
        """Find paths matching a glob pattern such as '**/*.py'."""
        return tools.search(pattern, path)

    @mcp.tool(name="write", meta=tier_meta(RiskTier.STANDARD))
    def write(
        path: str, content: str, overwrite: bool = True, ctx: Context | None = None
    ) -> dict[str, Any]:
        """Create or overwrite a text file. The previous version is backed up for undo."""
        return tools.write(path, content, overwrite=overwrite, action_id=action_id_from(ctx))

    @mcp.tool(name="append", meta=tier_meta(RiskTier.STANDARD))
    def append(path: str, content: str, ctx: Context | None = None) -> dict[str, Any]:
        """Append text to a file, creating it if needed."""
        return tools.append(path, content, action_id=action_id_from(ctx))

    @mcp.tool(name="mkdir", meta=tier_meta(RiskTier.STANDARD))
    def mkdir(path: str, ctx: Context | None = None) -> dict[str, Any]:
        """Create a folder (and any missing parents)."""
        return tools.mkdir(path, action_id=action_id_from(ctx))

    @mcp.tool(name="move", meta=tier_meta(RiskTier.STANDARD))
    def move(src: str, dst: str, ctx: Context | None = None) -> dict[str, Any]:
        """Move or rename a file or folder."""
        return tools.move(src, dst, action_id=action_id_from(ctx))

    @mcp.tool(name="copy", meta=tier_meta(RiskTier.STANDARD))
    def copy(src: str, dst: str, ctx: Context | None = None) -> dict[str, Any]:
        """Copy a file or folder to a new path."""
        return tools.copy(src, dst, action_id=action_id_from(ctx))

    @mcp.tool(name="delete", meta=tier_meta(RiskTier.SENSITIVE), annotations=DESTRUCTIVE)
    def delete(path: str, ctx: Context | None = None) -> dict[str, Any]:
        """Delete a file or folder. A backup is kept for undo."""
        return tools.delete(path, action_id=action_id_from(ctx))

    return mcp
