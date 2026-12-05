from __future__ import annotations

import copy
import hashlib
from collections.abc import Awaitable, Callable, Collection, Sequence
from typing import TYPE_CHECKING, Any

from backend.l3_reasoning.gateway import Message, estimate_tokens

if TYPE_CHECKING:
    from backend.l3_reasoning.gateway import ModelGateway

Summarizer = Callable[[list[Message]], Awaitable[str]]

SUMMARY_PREFIX = "Summary of the earlier conversation:\n"
IMAGE_PLACEHOLDER = "[screenshot removed: {reason}]"
SUMMARY_INSTRUCTION = (
    "Summarise the conversation below for an autonomous desktop agent that will continue the "
    "task. Keep goals, decisions, file paths, tool results, open questions and anything the user "
    "asked for. Drop pleasantries and repeated reasoning. Be concise."
)


def image_fingerprint(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8"), usedforsecurity=False).hexdigest()


def _image_url(part: Any) -> str | None:
    if not isinstance(part, dict) or part.get("type") != "image_url":
        return None
    image = part.get("image_url")
    url = image.get("url") if isinstance(image, dict) else image
    return url if isinstance(url, str) else None


class ContextCompactor:
    def __init__(
        self,
        summarize: Summarizer | None = None,
        *,
        max_tokens: int = 24_000,
        keep_recent: int = 8,
        keep_images: int = 1,
    ) -> None:
        if keep_recent < 1 or keep_images < 0 or max_tokens < 1:
            raise ValueError("invalid compactor limits")
        self._summarize = summarize
        self.max_tokens = max_tokens
        self.keep_recent = keep_recent
        self.keep_images = keep_images

    @classmethod
    def from_gateway(
        cls, gateway: ModelGateway, *, role: str = "compactor", **kwargs: Any
    ) -> ContextCompactor:
        async def summarize(messages: list[Message]) -> str:
            transcript = "\n".join(
                f"{m.get('role', '?')}: {_text_of(m.get('content'))}" for m in messages
            )
            result = await gateway.complete(
                role,
                [
                    {"role": "system", "content": SUMMARY_INSTRUCTION},
                    {"role": "user", "content": transcript},
                ],
            )
            return result.text.strip()

        return cls(summarize, **kwargs)

    def strip_images(
        self, messages: Sequence[Message], *, verified: Collection[str] = ()
    ) -> list[Message]:
        out = copy.deepcopy(list(messages))
        verified_set = set(verified)
        locations: list[tuple[int, int]] = []
        for mi, message in enumerate(out):
            content = message.get("content")
            if isinstance(content, list):
                locations.extend((mi, pi) for pi, part in enumerate(content) if _image_url(part))
        keep = set(locations[-self.keep_images :]) if self.keep_images else set()
        for mi, pi in locations:
            part = out[mi]["content"][pi]
            url = _image_url(part)
            assert url is not None
            if image_fingerprint(url) in verified_set:
                reason = "verified"
            elif (mi, pi) not in keep:
                reason = "stale"
            else:
                continue
            out[mi]["content"][pi] = {
                "type": "text",
                "text": IMAGE_PLACEHOLDER.format(reason=reason),
            }
        return out

    def estimate(self, messages: Sequence[Message]) -> int:
        return estimate_tokens(list(messages))

    async def compact(
        self, messages: Sequence[Message], *, verified: Collection[str] = ()
    ) -> list[Message]:
        stripped = self.strip_images(messages, verified=verified)
        if self.estimate(stripped) <= self.max_tokens or self._summarize is None:
            return stripped

        lead = 0
        while lead < len(stripped) and stripped[lead].get("role") == "system":
            lead += 1
        head, body = stripped[:lead], stripped[lead:]
        if len(body) <= self.keep_recent:
            return stripped

        cut = len(body) - self.keep_recent
        while cut > 0 and body[cut].get("role") == "tool":
            cut -= 1
        old, recent = body[:cut], body[cut:]
        if not old:
            return stripped

        summary = await self._summarize(old)
        summary_message: Message = {"role": "user", "content": f"{SUMMARY_PREFIX}{summary}"}
        return [*head, summary_message, *recent]


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
            elif _image_url(part):
                parts.append("[image]")
        return " ".join(parts)
    return "" if content is None else str(content)
