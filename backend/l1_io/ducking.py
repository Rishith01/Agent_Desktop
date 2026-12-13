from __future__ import annotations

import asyncio
import atexit
import logging
import os
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class Ducker(Protocol):
    @property
    def ducked(self) -> bool: ...

    async def duck(self) -> None: ...

    async def restore(self) -> None: ...


class NullDucker:
    ducked = False

    async def duck(self) -> None:
        return None

    async def restore(self) -> None:
        return None


def _pycaw_sessions() -> Iterable[Any]:
    from pycaw.pycaw import AudioUtilities

    return AudioUtilities.GetAllSessions()


def _com_init() -> None:
    if sys.platform == "win32":
        import comtypes

        comtypes.CoInitialize()


class PycawDucker:
    def __init__(
        self,
        *,
        factor: float = 0.2,
        sessions: Callable[[], Iterable[Any]] | None = None,
        own_pid: int | None = None,
    ) -> None:
        if not 0.0 <= factor <= 1.0:
            raise ValueError("factor must be between 0 and 1")
        self.factor = factor
        self._sessions = sessions or _pycaw_sessions
        self._own_pid = os.getpid() if own_pid is None else own_pid
        self._saved: list[tuple[Any, float]] = []
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="omnidesk-duck",
            initializer=_com_init if sessions is None else None,
        )
        atexit.register(self.restore_now)

    @property
    def ducked(self) -> bool:
        return bool(self._saved)

    async def duck(self) -> None:
        await asyncio.get_running_loop().run_in_executor(self._executor, self.duck_now)

    async def restore(self) -> None:
        await asyncio.get_running_loop().run_in_executor(self._executor, self.restore_now)

    def duck_now(self) -> None:
        if self._saved:
            return
        for session in self._sessions():
            try:
                pid = session.ProcessId
                if not pid or pid == self._own_pid:
                    continue
                volume = session.SimpleAudioVolume
                original = float(volume.GetMasterVolume())
                if original <= 0.0:
                    continue
                volume.SetMasterVolume(original * self.factor, None)
                self._saved.append((volume, original))
            except Exception as exc:
                logger.debug("could not duck an audio session (%s)", type(exc).__name__)

    def restore_now(self) -> None:
        saved, self._saved = self._saved, []
        for volume, original in saved:
            try:
                volume.SetMasterVolume(original, None)
            except Exception as exc:
                logger.debug("could not restore an audio session (%s)", type(exc).__name__)
