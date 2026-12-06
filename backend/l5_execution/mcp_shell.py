from __future__ import annotations

import asyncio
import contextlib
import locale
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from fastmcp import FastMCP

from backend.core.schemas import RiskTier
from backend.l5_execution.common import relative, tier_meta, workspace_path

if TYPE_CHECKING:
    from backend.core.state import AgentState

_SEG = r"[^\n;&|]*"
_DRIVE_ROOT = r"[\"']?[a-z]:[\\/]*[\"']?(?=\s|$)"

BLOCKED_COMMANDS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (reason, re.compile(pattern, re.IGNORECASE))
    for reason, pattern in (
        (
            "recursive delete of a root, home or drive",
            rf"\brm\b{_SEG}\s-[a-z]*r[a-z]*\b{_SEG}\s[\"']?(/|~|\*|\.\.|\$home\b|[a-z]:[\\/])",
        ),
        ("delete of a drive root", rf"\b(rd|rmdir|del|erase)\b{_SEG}\s{_DRIVE_ROOT}"),
        (
            "delete inside a system folder",
            rf"\b(rd|rmdir|del|erase|rm|remove-item|ri)\b{_SEG}"
            r"(%systemroot%|%windir%|%programfiles%|%userprofile%|\$env:(systemroot|windir|"
            r"userprofile|programfiles)|[a-z]:[\\/](windows|program files|users|programdata)\b"
            r"|/(etc|usr|bin|boot|var|lib|system)\b)",
        ),
        (
            "recursive Remove-Item on a root or home",
            rf"\b(remove-item|ri)\b(?={_SEG}\s-r(ecurse)?\b)(?={_SEG}\s({_DRIVE_ROOT}|~|\$home\b"
            r"|\$env:userprofile))",
        ),
        ("disk formatting or partitioning", r"\bformat\s+[a-z]:"),
        (
            "disk formatting or partitioning",
            r"\b(format-volume|diskpart|clear-disk|initialize-disk|remove-partition|mkfs(\.\w+)?"
            r"|fdisk|wipefs)\b",
        ),
        (
            "boot, recovery or shadow-copy change",
            r"\b(bcdedit|reagentc|vssadmin\s+delete|wbadmin\s+delete|cipher\s+/w)\b",
        ),
        ("shutdown or reboot", r"\b(shutdown|stop-computer|restart-computer|logoff)\b"),
        ("shutdown or reboot", r"(^|[;&|]\s*)(sudo\s+)?(reboot|halt|poweroff|init\s+[06])\b"),
        (
            "machine-wide registry change",
            r"\breg(\.exe)?\s+(delete|add|import)\s+(hklm|hkey_local_machine)",
        ),
        ("user or group account change", rf"\bnet\s+(user|localgroup)\b{_SEG}\s/(add|delete)\b"),
        (
            "security setting change",
            r"\b(set-executionpolicy|set-mppreference|add-mppreference|takeown|netsh\s+advfirewall"
            r"|sc(\.exe)?\s+(delete|config))\b",
        ),
        (
            "download piped into an interpreter",
            r"\b(curl|wget|iwr|irm|invoke-webrequest|invoke-restmethod)\b[^\n]*\|\s*(sudo\s+)?"
            r"(sh|bash|zsh|iex|invoke-expression|powershell|pwsh|python\d?(\.\d+)?)\b",
        ),
        (
            "download piped into an interpreter",
            r"\biex\s*\(?\s*(new-object|iwr|irm|invoke-webrequest)",
        ),
        ("encoded PowerShell command", r"\s-(e|ec|enc|encodedcommand)\s+[a-z0-9+/=]{16,}"),
        ("fork bomb", r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}|%0\s*\|\s*%0"),
        ("raw disk write", r"\bdd\b[^\n]*\bof=/dev/|>\s*/dev/(sd|nvme|hd|disk)"),
        ("recursive permission change on root", r"\b(chmod|chown)\s+-r\b[^\n]*\s/(\s|$)"),
    )
)

_SECRET_ENV = re.compile(r"(?i)(api[_-]?key|token|secret|passw(or)?d|credential|private[_-]?key)")


def check_command(command: str, extra: Iterable[tuple[str, re.Pattern[str]]] = ()) -> str | None:
    for reason, pattern in (*BLOCKED_COMMANDS, *extra):
        if pattern.search(command):
            return reason
    return None


def scrubbed_env(env: dict[str, str] | None = None) -> dict[str, str]:
    source = os.environ if env is None else env
    return {k: v for k, v in source.items() if not _SECRET_ENV.search(k)}


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode(locale.getpreferredencoding(False), errors="replace")


def kill_tree(pid: int) -> None:
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            check=False,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)


class ShellTools:
    def __init__(
        self,
        root: str | Path,
        *,
        state: AgentState | None = None,
        default_timeout_s: float = 60.0,
        max_timeout_s: float = 600.0,
        max_output_bytes: int = 64_000,
        extra_blocked: Iterable[tuple[str, str]] = (),
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.state = state
        self.default_timeout_s = default_timeout_s
        self.max_timeout_s = max_timeout_s
        self.max_output_bytes = max_output_bytes
        self._extra = tuple((r, re.compile(p, re.IGNORECASE)) for r, p in extra_blocked)

    async def run(
        self,
        command: str,
        cwd: str = ".",
        timeout_s: float | None = None,
        shell: Literal["default", "powershell"] = "default",
    ) -> dict[str, Any]:
        if not command.strip():
            raise ValueError("command must not be empty")
        reason = check_command(command, self._extra)
        if reason is not None:
            raise PermissionError(f"blocked command ({reason})")
        workdir = workspace_path(self.root, cwd)
        if not workdir.is_dir():
            raise NotADirectoryError(f"not a directory: {cwd}")
        if self.state is not None:
            self.state.check_halt()
        timeout = min(timeout_s or self.default_timeout_s, self.max_timeout_s)

        proc = await self._spawn(command, workdir, shell)
        remove_cleanup = self.state.add_cleanup(lambda: kill_tree(proc.pid)) if self.state else None
        out, err = bytearray(), bytearray()
        totals = [0, 0]
        started = time.perf_counter()
        timed_out = False

        async def pump(stream: asyncio.StreamReader | None, buf: bytearray, slot: int) -> None:
            if stream is None:
                return
            while chunk := await stream.read(65536):
                totals[slot] += len(chunk)
                room = self.max_output_bytes - len(buf)
                if room > 0:
                    buf.extend(chunk[:room])

        try:
            await asyncio.wait_for(
                asyncio.gather(pump(proc.stdout, out, 0), pump(proc.stderr, err, 1), proc.wait()),
                timeout,
            )
        except TimeoutError:
            timed_out = True
        finally:
            if proc.returncode is None:
                await asyncio.to_thread(kill_tree, proc.pid)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(proc.wait(), 5)
            if remove_cleanup is not None:
                remove_cleanup()

        halted = self.state.halted if self.state is not None else False
        return {
            "command": command,
            "cwd": relative(self.root, workdir),
            "exit_code": proc.returncode,
            "stdout": _decode(bytes(out)),
            "stderr": _decode(bytes(err)),
            "timed_out": timed_out,
            "halted": halted,
            "truncated": totals[0] > len(out) or totals[1] > len(err),
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    async def _spawn(
        self, command: str, workdir: Path, shell: Literal["default", "powershell"]
    ) -> asyncio.subprocess.Process:
        kwargs: dict[str, Any] = {
            "cwd": str(workdir),
            "env": scrubbed_env(),
            "stdin": asyncio.subprocess.DEVNULL,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = (
                subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            )
        else:
            kwargs["start_new_session"] = True
        if shell == "powershell":
            exe = shutil.which("pwsh") or shutil.which("powershell")
            if exe is None:
                raise FileNotFoundError("PowerShell is not installed")
            args = [exe, "-NoProfile", "-NonInteractive", "-Command", command]
            return await asyncio.create_subprocess_exec(*args, **kwargs)
        return await asyncio.create_subprocess_shell(command, **kwargs)


def build_shell_server(tools: ShellTools) -> FastMCP:
    mcp = FastMCP("shell", instructions="Run shell commands inside the OmniDesk workspace.")

    @mcp.tool(name="run", meta=tier_meta(RiskTier.SENSITIVE), annotations={"destructiveHint": True})
    async def run(
        command: str,
        cwd: str = ".",
        timeout_s: float = 60.0,
        shell: Literal["default", "powershell"] = "default",
    ) -> dict[str, Any]:
        """Run a command (cmd/sh by default, or PowerShell) with cwd inside the workspace."""
        return await tools.run(command, cwd, timeout_s, shell)

    return mcp
