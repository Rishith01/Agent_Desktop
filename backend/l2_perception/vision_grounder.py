from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from backend.l2_perception.geometry import NORM_MAX

if TYPE_CHECKING:
    from backend.l2_perception.screen_capture import Frame
    from backend.l3_reasoning.gateway import ModelGateway

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You locate user-interface elements in screenshots. Coordinates are normalised to a "
    "0-1000 grid: x=0 is the left edge, x=1000 the right edge, y=0 the top, y=1000 the bottom. "
    "Reply with one JSON object and nothing else."
)
USER_PROMPT = (
    "Find this element: {description}\n"
    'Reply as {{"found": true, "point": [x, y], "box": [x1, y1, x2, y2], "confidence": 0.0-1.0}} '
    'where point is where to click, or {{"found": false}} if it is not visible.'
)

_OBJECT_RE = re.compile(r"\{.*?\}", re.DOTALL)


@dataclass(frozen=True, slots=True)
class Grounding:
    point: tuple[int, int]
    box: tuple[int, int, int, int] | None
    confidence: float
    route: str = ""


def _clamp(value: Any) -> int:
    return int(min(max(round(float(value)), 0), NORM_MAX))


def _candidates(text: str) -> list[dict[str, Any]]:
    cleaned = text.strip()
    found: list[dict[str, Any]] = []
    for chunk in (cleaned, *(m.group(0) for m in _OBJECT_RE.finditer(cleaned))):
        try:
            value = json.loads(chunk)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(value, dict):
            found.append(value)
    if not found:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if 0 <= start < end:
            try:
                value = json.loads(cleaned[start : end + 1])
                if isinstance(value, dict):
                    found.append(value)
            except (json.JSONDecodeError, ValueError):
                pass
    return found


def parse_grounding(text: str, *, route: str = "", min_confidence: float = 0.3) -> Grounding | None:
    for data in _candidates(text):
        if data.get("found") is False:
            return None
        try:
            box = None
            raw_box = data.get("box")
            if isinstance(raw_box, list | tuple) and len(raw_box) == 4:
                x1, y1, x2, y2 = (_clamp(v) for v in raw_box)
                box = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            raw_point = data.get("point")
            if isinstance(raw_point, list | tuple) and len(raw_point) == 2:
                point = (_clamp(raw_point[0]), _clamp(raw_point[1]))
            elif "x" in data and "y" in data:
                point = (_clamp(data["x"]), _clamp(data["y"]))
            elif box is not None:
                point = ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
            else:
                continue
            confidence = float(data.get("confidence", 0.5))
        except (TypeError, ValueError):
            continue
        confidence = min(max(confidence, 0.0), 1.0)
        if confidence < min_confidence:
            return None
        return Grounding(point=point, box=box, confidence=confidence, route=route)
    return None


class VisionGrounder:
    def __init__(
        self,
        gateway: ModelGateway,
        *,
        role: str = "vision",
        max_side: int = 1280,
        min_confidence: float = 0.3,
    ) -> None:
        self._gateway = gateway
        self.role = role
        self.max_side = max_side
        self.min_confidence = min_confidence

    async def locate(
        self, frame: Frame, description: str, *, session_id: str | None = None
    ) -> Grounding | None:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": USER_PROMPT.format(description=description)},
                    {"type": "image_url", "image_url": {"url": frame.to_data_url(self.max_side)}},
                ],
            },
        ]
        result = await self._gateway.complete(self.role, messages, session_id=session_id)
        grounding = parse_grounding(
            result.text, route=result.route, min_confidence=self.min_confidence
        )
        if grounding is None:
            logger.info("vision grounder found nothing for %r", description)
        return grounding
