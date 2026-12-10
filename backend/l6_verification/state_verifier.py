from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

from backend.core.schemas import AgentEvent, EventType, Layer
from backend.l2_perception.screen_capture import (
    changed_fraction,
    changed_pixels,
    hamming,
    thumbnail,
)
from backend.l2_perception.uia_tree import diff_snapshots

if TYPE_CHECKING:
    from backend.core.bus import EventBus
    from backend.l2_perception.geometry import Rect
    from backend.l2_perception.screen_capture import Frame, ScreenCapture
    from backend.l2_perception.uia_tree import UIATree, UISnapshot

T = TypeVar("T")


@dataclass(frozen=True)
class Observation:
    frame: Frame | None
    ui: UISnapshot | None
    observed_at: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class Verdict:
    changed: bool | None
    reasons: tuple[str, ...]
    signals: dict[str, Any]
    elapsed_ms: float = 0.0


class StateVerifier:
    def __init__(
        self,
        *,
        capture: ScreenCapture | None = None,
        uia: UIATree | None = None,
        bus: EventBus | None = None,
        settle_s: float = 0.25,
        timeout_s: float = 1.5,
        poll_s: float = 0.15,
        dhash_threshold: int = 4,
        global_fraction: float = 0.003,
        region_min_pixels: int = 48,
        region_max_side: int = 640,
        region_padding: int = 48,
        pixel_threshold: int = 16,
    ) -> None:
        self.capture = capture
        self.uia = uia
        self.bus = bus
        self.settle_s = settle_s
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.dhash_threshold = dhash_threshold
        self.global_fraction = global_fraction
        self.region_min_pixels = region_min_pixels
        self.region_max_side = region_max_side
        self.region_padding = region_padding
        self.pixel_threshold = pixel_threshold

    async def observe(self) -> Observation:
        frame_task = self.capture.agrab() if self.capture is not None else _none()
        ui_task = self.uia.snapshot() if self.uia is not None and self.uia.available else _none()
        frame, ui = await asyncio.gather(frame_task, ui_task)
        return Observation(frame=frame, ui=ui)

    def compare(
        self, before: Observation, after: Observation, region: Rect | None = None
    ) -> Verdict:
        reasons: list[str] = []
        signals: dict[str, Any] = {}
        checked = False

        if before.ui is not None and after.ui is not None:
            checked = True
            if before.ui.fingerprint != after.ui.fingerprint:
                signals["ui"] = diff_snapshots(before.ui, after.ui)
                reasons.append("ui_tree")
            before_focus = before.ui.focused.runtime_id if before.ui.focused else None
            after_focus = after.ui.focused.runtime_id if after.ui.focused else None
            if before_focus != after_focus:
                reasons.append("focus")

        a, b = before.frame, after.frame
        if a is not None and b is not None:
            checked = True
            if a.geometry != b.geometry or a.image.size != b.image.size:
                reasons.append("geometry")
            else:
                distance = hamming(a.dhash(), b.dhash())
                signals["dhash_distance"] = distance
                if distance >= self.dhash_threshold:
                    reasons.append("screen_dhash")
                fraction = changed_fraction(a.thumbnail(), b.thumbnail(), self.pixel_threshold)
                signals["screen_changed"] = round(fraction, 5)
                if fraction >= self.global_fraction:
                    reasons.append("screen_pixels")
                if region is not None:
                    area = region.expand(self.region_padding)
                    crop_a, crop_b = a.crop(area), b.crop(area)
                    if crop_a.width and crop_a.height:
                        shrink = min(1.0, self.region_max_side / max(crop_a.size))
                        if shrink < 1.0:
                            width = max(1, round(crop_a.width * shrink))
                            crop_a, crop_b = thumbnail(crop_a, width), thumbnail(crop_b, width)
                        count = changed_pixels(crop_a, crop_b, self.pixel_threshold)
                        needed = self.region_min_pixels * (a.geometry.scale * shrink) ** 2
                        signals["region_changed_px"] = count
                        if count >= max(1.0, needed):
                            reasons.append("target_region")

        changed: bool | None = bool(reasons) if checked else None
        return Verdict(changed=changed, reasons=tuple(reasons), signals=signals)

    async def verify(
        self,
        action: Callable[[], Awaitable[T]],
        *,
        region: Rect | None = None,
        description: str = "",
        session_id: str | None = None,
        correlation_id: str | None = None,
    ) -> tuple[T, Verdict]:
        before = await self.observe()
        result = await action()
        started = time.monotonic()
        await asyncio.sleep(self.settle_s)
        while True:
            after = await self.observe()
            verdict = self.compare(before, after, region)
            elapsed = time.monotonic() - started
            if verdict.changed is not False or elapsed >= self.timeout_s:
                break
            await asyncio.sleep(self.poll_s)
        verdict = Verdict(
            changed=verdict.changed,
            reasons=verdict.reasons,
            signals=verdict.signals,
            elapsed_ms=round(elapsed * 1000, 1),
        )
        await self._publish(verdict, description, session_id, correlation_id)
        return result, verdict

    async def _publish(
        self,
        verdict: Verdict,
        description: str,
        session_id: str | None,
        correlation_id: str | None,
    ) -> None:
        if self.bus is None or verdict.changed is None:
            return
        await self.bus.publish(
            AgentEvent(
                type=EventType.STATE_VERIFIED if verdict.changed else EventType.NO_STATE_CHANGE,
                source=Layer.L6_VERIFICATION,
                session_id=session_id,
                correlation_id=correlation_id,
                payload={
                    "action": description,
                    "reasons": list(verdict.reasons),
                    "signals": verdict.signals,
                    "elapsed_ms": verdict.elapsed_ms,
                },
            )
        )


async def _none() -> None:
    return None
