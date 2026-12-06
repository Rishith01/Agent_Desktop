from __future__ import annotations

from pathlib import Path
from typing import Any

from fastmcp import Context

from backend.core.sandbox import SandboxViolation, resolve_within
from backend.core.schemas import RiskTier
from backend.l6_verification.undo_staging import TRASH_DIRNAME

ACTION_META_KEY = "omnidesk_action_id"
TIER_META_KEY = "risk_tier"

_WINDOWS_RESERVED = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)


def tier_meta(tier: RiskTier) -> dict[str, Any]:
    return {TIER_META_KEY: int(tier)}


def action_id_from(ctx: Context | None) -> str | None:
    if ctx is None:
        return None
    try:
        meta = ctx.request_context.meta
    except Exception:
        return None
    value = meta.get(ACTION_META_KEY) if isinstance(meta, dict) else None
    return value if isinstance(value, str) else None


def workspace_path(root: Path, path: str | Path) -> Path:
    resolved = resolve_within(root, path)
    for part in resolved.relative_to(root).parts:
        if part == TRASH_DIRNAME:
            raise SandboxViolation("the undo trash is not accessible to tools")
        if ":" in part:
            raise SandboxViolation(f"invalid path component: {part!r}")
        if part.split(".")[0].lower() in _WINDOWS_RESERVED:
            raise SandboxViolation(f"reserved device name: {part!r}")
    return resolved


def relative(root: Path, path: Path) -> str:
    rel = path.relative_to(root).as_posix()
    return rel or "."
