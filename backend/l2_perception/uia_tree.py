from __future__ import annotations

import asyncio
import hashlib
import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

from backend.l2_perception.geometry import Rect, ScreenGeometry, ensure_dpi_awareness

logger = logging.getLogger(__name__)

INTERACTIVE_TYPES = frozenset(
    {
        "ButtonControl",
        "CheckBoxControl",
        "ComboBoxControl",
        "EditControl",
        "HyperlinkControl",
        "ListItemControl",
        "MenuItemControl",
        "RadioButtonControl",
        "SliderControl",
        "SpinnerControl",
        "SplitButtonControl",
        "TabItemControl",
        "TreeItemControl",
        "DocumentControl",
    }
)


@dataclass(frozen=True, slots=True)
class UIElement:
    runtime_id: str
    name: str
    control_type: str
    rect: Rect
    automation_id: str = ""
    class_name: str = ""
    enabled: bool = True
    focused: bool = False
    offscreen: bool = False
    value: str | None = None
    depth: int = 0
    is_password: bool = False

    @property
    def interactive(self) -> bool:
        return self.control_type in INTERACTIVE_TYPES

    def key(self) -> tuple[Any, ...]:
        r = self.rect
        return (
            self.runtime_id,
            self.name,
            self.control_type,
            self.value,
            self.enabled,
            self.focused,
            (r.left, r.top, r.right, r.bottom),
        )

    def as_dict(self, geometry: ScreenGeometry | None = None) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": self.name,
            "control_type": self.control_type,
            "automation_id": self.automation_id or None,
            "value": self.value,
            "enabled": self.enabled,
            "focused": self.focused,
        }
        if geometry is not None and not self.rect.is_empty:
            data["box"] = list(geometry.rect_to_norm(self.rect))
        return data


@dataclass(frozen=True, slots=True)
class UISnapshot:
    window: str
    elements: tuple[UIElement, ...]
    truncated: bool = False

    @property
    def fingerprint(self) -> str:
        h = hashlib.sha1(usedforsecurity=False)
        h.update(self.window.encode("utf-8", "replace"))
        for element in self.elements:
            h.update(repr(element.key()).encode("utf-8", "replace"))
        return h.hexdigest()

    @property
    def focused(self) -> UIElement | None:
        return next((e for e in self.elements if e.focused), None)


def diff_snapshots(before: UISnapshot, after: UISnapshot) -> dict[str, int]:
    old = {e.key() for e in before.elements}
    new = {e.key() for e in after.elements}
    old_ids = {e.runtime_id for e in before.elements}
    new_ids = {e.runtime_id for e in after.elements}
    return {
        "added": len(new_ids - old_ids),
        "removed": len(old_ids - new_ids),
        "changed": len(new - old) - len(new_ids - old_ids),
        "window_changed": int(before.window != after.window),
    }


class UIABackend(Protocol):
    async def snapshot(self, max_depth: int, max_elements: int) -> UISnapshot: ...

    async def element_at(self, x: int, y: int) -> UIElement | None: ...


class WindowsUIABackend:
    def __init__(self) -> None:
        if sys.platform != "win32":
            raise OSError("UI Automation requires Windows")
        ensure_dpi_awareness()
        self._local = threading.local()
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="omnidesk-uia", initializer=self._init_thread
        )

    def _init_thread(self) -> None:
        import uiautomation as auto

        self._local.com = auto.UIAutomationInitializerInThread()

    async def snapshot(self, max_depth: int, max_elements: int) -> UISnapshot:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor, self._snapshot_sync, max_depth, max_elements
        )

    async def element_at(self, x: int, y: int) -> UIElement | None:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._element_at_sync, x, y)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _element_at_sync(self, x: int, y: int) -> UIElement | None:
        import uiautomation as auto

        control = auto.ControlFromPoint(x, y)
        return self._convert(auto, control, 0) if control is not None else None

    def _snapshot_sync(self, max_depth: int, max_elements: int) -> UISnapshot:
        import uiautomation as auto

        root = auto.GetForegroundControl()
        if root is None:
            return UISnapshot(window="", elements=())
        window = _safe(lambda: root.Name, "")
        elements: list[UIElement] = []
        truncated = False
        for control, depth in auto.WalkControl(root, includeTop=True, maxDepth=max_depth):
            if len(elements) >= max_elements:
                truncated = True
                break
            element = self._convert(auto, control, depth)
            if element is not None:
                elements.append(element)
        return UISnapshot(window=window, elements=tuple(elements), truncated=truncated)

    @staticmethod
    def _convert(auto: Any, control: Any, depth: int) -> UIElement | None:
        try:
            r = control.BoundingRectangle
            rect = Rect(int(r.left), int(r.top), int(r.right), int(r.bottom))
            runtime = control.GetRuntimeId() or []
            value = None
            is_password = bool(_safe(lambda: control.IsPassword, False))
            pattern = None if is_password else control.GetPattern(auto.PatternId.ValuePattern)
            if pattern is not None:
                value = _safe(lambda: str(pattern.Value)[:500], None)
            return UIElement(
                runtime_id=".".join(str(part) for part in runtime) or f"d{depth}:{id(control)}",
                name=_safe(lambda: control.Name or "", ""),
                control_type=_safe(lambda: control.ControlTypeName or "", ""),
                rect=rect,
                automation_id=_safe(lambda: control.AutomationId or "", ""),
                class_name=_safe(lambda: control.ClassName or "", ""),
                enabled=bool(_safe(lambda: control.IsEnabled, True)),
                focused=bool(_safe(lambda: control.HasKeyboardFocus, False)),
                offscreen=bool(_safe(lambda: control.IsOffscreen, False)),
                value=value,
                depth=depth,
                is_password=is_password,
            )
        except Exception:
            return None


def _safe(fn: Any, default: Any) -> Any:
    try:
        return fn()
    except Exception:
        return default


def _norm(text: str | None) -> str:
    return " ".join((text or "").replace("&", "").casefold().split())


class UIATree:
    def __init__(self, backend: UIABackend | None) -> None:
        self._backend = backend

    @property
    def available(self) -> bool:
        return self._backend is not None

    async def snapshot(self, max_depth: int = 25, max_elements: int = 600) -> UISnapshot | None:
        if self._backend is None:
            return None
        try:
            return await self._backend.snapshot(max_depth, max_elements)
        except Exception as exc:
            logger.warning("UI Automation snapshot failed (%s)", type(exc).__name__)
            return None

    async def element_at(self, x: int, y: int) -> UIElement | None:
        backend = self._backend
        if backend is None or not hasattr(backend, "element_at"):
            return None
        try:
            return await backend.element_at(x, y)
        except Exception as exc:
            logger.warning("UI Automation element_at failed (%s)", type(exc).__name__)
            return None

    async def find(
        self,
        query: str,
        *,
        control_type: str | None = None,
        snapshot: UISnapshot | None = None,
        bounds: Rect | None = None,
        limit: int = 5,
    ) -> list[UIElement]:
        q = _norm(query)
        if not q:
            return []
        snap = snapshot if snapshot is not None else await self.snapshot()
        if snap is None:
            return []
        wanted_type = _norm(control_type).replace(" ", "") if control_type else None
        scored: list[tuple[int, int, UIElement]] = []
        for index, element in enumerate(snap.elements):
            if element.rect.is_empty or element.offscreen:
                continue
            if bounds is not None and element.rect.intersect(bounds).is_empty:
                continue
            if wanted_type is not None:
                ctype = element.control_type.casefold()
                if ctype != wanted_type and ctype.removesuffix("control") != wanted_type:
                    continue
            score = _match_score(q, element)
            if score <= 0:
                continue
            score += 10 if element.enabled else -40
            score += 5 if element.interactive else 0
            scored.append((score, -index, element))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [element for _, _, element in scored[:limit]]


def _match_score(q: str, element: UIElement) -> int:
    name = _norm(element.name)
    if name == q:
        return 100
    if _norm(element.automation_id) == q:
        return 90
    if name.startswith(q):
        return 70
    if q in name.split() or (len(q) >= 3 and q in name):
        return 50
    if element.value and q in _norm(element.value):
        return 30
    return 0
