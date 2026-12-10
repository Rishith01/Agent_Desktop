from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from backend.l2_perception.geometry import Rect, ScreenGeometry
from backend.l2_perception.screen_capture import ScreenCapture
from backend.l2_perception.uia_tree import UIATree, UIElement
from backend.l2_perception.vision_grounder import VisionGrounder

logger = logging.getLogger(__name__)


class TargetNotFoundError(LookupError):
    pass


@dataclass(frozen=True, slots=True)
class Target:
    source: Literal["uia", "vision", "coordinates"]
    point: tuple[int, int]
    norm_point: tuple[int, int]
    rect: Rect | None = None
    description: str = ""
    element: UIElement | None = None
    confidence: float = 1.0

    def as_dict(self, geometry: ScreenGeometry) -> dict[str, object]:
        data: dict[str, object] = {
            "source": self.source,
            "point": list(self.norm_point),
            "confidence": self.confidence,
        }
        if self.rect is not None and not self.rect.is_empty:
            data["box"] = list(geometry.rect_to_norm(self.rect))
        if self.element is not None:
            data["name"] = self.element.name
            data["control_type"] = self.element.control_type
        return data


class HybridLocator:
    def __init__(
        self,
        *,
        capture: ScreenCapture,
        uia: UIATree,
        grounder: VisionGrounder | None = None,
    ) -> None:
        self.capture = capture
        self.uia = uia
        self.grounder = grounder

    async def locate(
        self,
        description: str,
        *,
        control_type: str | None = None,
        session_id: str | None = None,
    ) -> Target:
        if not description.strip():
            raise ValueError("target description must not be empty")
        geometry = await self.capture.ageometry()
        if self.uia.available:
            matches = await self.uia.find(
                description, control_type=control_type, bounds=geometry.bounds
            )
            if matches:
                element = matches[0]
                visible = element.rect.intersect(geometry.bounds)
                point = geometry.clamp(*visible.center)
                return Target(
                    source="uia",
                    point=point,
                    norm_point=geometry.to_norm(*point),
                    rect=visible,
                    description=description,
                    element=element,
                )
        if self.grounder is None:
            raise TargetNotFoundError(f"could not find {description!r} in the UI tree")
        frame = await self.capture.agrab()
        grounding = await self.grounder.locate(frame, description, session_id=session_id)
        if grounding is None:
            raise TargetNotFoundError(f"could not find {description!r} on screen")
        g = frame.geometry
        rect = g.norm_to_rect(*grounding.box) if grounding.box is not None else None
        return Target(
            source="vision",
            point=g.from_norm(*grounding.point),
            norm_point=grounding.point,
            rect=rect,
            description=description,
            confidence=grounding.confidence,
        )

    async def at(self, nx: int, ny: int) -> Target:
        geometry = await self.capture.ageometry()
        point = geometry.from_norm(nx, ny)
        return Target(source="coordinates", point=point, norm_point=geometry.to_norm(*point))
