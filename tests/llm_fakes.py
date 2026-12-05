from __future__ import annotations

import asyncio
from collections.abc import Callable
from types import SimpleNamespace as NS
from typing import Any

WAIT = object()


class StatusError(Exception):
    def __init__(self, status: int, message: str = "") -> None:
        super().__init__(message or f"HTTP {status}")
        self.status_code = status


class RateLimitError(StatusError):
    def __init__(self, message: str = "rate limited") -> None:
        super().__init__(429, message)


class ServiceUnavailableError(StatusError):
    def __init__(self, message: str = "service unavailable") -> None:
        super().__init__(503, message)


class APIConnectionError(Exception):
    pass


def chunk(
    content: str | None = None,
    reasoning: str | None = None,
    tool_calls: list[Any] | None = None,
    usage: tuple[int, int] | None = None,
) -> NS:
    choices = []
    if content or reasoning or tool_calls:
        choices = [
            NS(delta=NS(content=content, reasoning_content=reasoning, tool_calls=tool_calls))
        ]
    usage_obj = NS(prompt_tokens=usage[0], completion_tokens=usage[1]) if usage else None
    return NS(choices=choices, usage=usage_obj)


def tool_delta(
    index: int, *, id: str | None = None, name: str | None = None, args: str | None = None
):
    return NS(index=index, id=id, function=NS(name=name, arguments=args))


class FakeStream:
    def __init__(self, items: list[Any], delay: float = 0.0) -> None:
        self.items = items
        self.delay = delay
        self.closed = False
        self.yielded = 0

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for item in self.items:
            if self.delay:
                await asyncio.sleep(self.delay)
            if item is WAIT:
                await asyncio.sleep(3600)
            if isinstance(item, BaseException):
                raise item
            self.yielded += 1
            yield item

    async def aclose(self) -> None:
        self.closed = True


Response = BaseException | list[Any] | Callable[[dict[str, Any]], Any]


class FakeProvider:
    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.scripts: dict[str, list[Response]] = {}
        self.calls: list[dict[str, Any]] = []
        self.streams: list[FakeStream] = []

    def script(self, model: str, *responses: Response) -> FakeProvider:
        self.scripts.setdefault(model, []).extend(responses)
        return self

    @property
    def models_called(self) -> list[str]:
        return [c["model"] for c in self.calls]

    async def __call__(self, **kwargs: Any) -> FakeStream:
        self.calls.append(kwargs)
        queue = self.scripts.get(kwargs["model"])
        if not queue:
            raise AssertionError(f"no script for {kwargs['model']}")
        response = queue.pop(0) if len(queue) > 1 else queue[0]
        if callable(response) and not isinstance(response, BaseException):
            response = response(kwargs)
        if isinstance(response, BaseException):
            raise response
        stream = FakeStream(list(response), delay=self.delay)
        self.streams.append(stream)
        return stream


class MemoryKeyring:
    def __init__(self, data: dict[str, str] | None = None) -> None:
        self.data = {("omnidesk", k): v for k, v in (data or {}).items()}

    def get_password(self, service_name: str, username: str) -> str | None:
        return self.data.get((service_name, username))

    def set_password(self, service_name: str, username: str, password: str) -> None:
        self.data[(service_name, username)] = password

    def delete_password(self, service_name: str, username: str) -> None:
        del self.data[(service_name, username)]


class BrokenKeyring:
    def get_password(self, service_name: str, username: str) -> str | None:
        raise RuntimeError("no keyring backend")

    def set_password(self, service_name: str, username: str, password: str) -> None:
        raise RuntimeError(f"no keyring backend for {password}")

    def delete_password(self, service_name: str, username: str) -> None:
        raise RuntimeError("no keyring backend")


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now
