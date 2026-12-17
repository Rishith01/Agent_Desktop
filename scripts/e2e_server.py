"""Backend with a scripted planner, used by the frontend's Playwright tests."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402

from backend.api.server import AgentServer  # noqa: E402
from backend.core.settings import Settings  # noqa: E402
from backend.l3_reasoning.key_vault import KeyVault  # noqa: E402
from backend.runtime import open_runtime  # noqa: E402

ROUTES = """
[[roles.planner]]
name = "scripted"
model = "ollama_chat/scripted"
provider = "ollama"
"""


class MemoryKeyring:
    def __init__(self) -> None:
        self.data: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, user: str) -> str | None:
        return self.data.get((service, user))

    def set_password(self, service: str, user: str, password: str) -> None:
        self.data[(service, user)] = password

    def delete_password(self, service: str, user: str) -> None:
        del self.data[(service, user)]


HOLD = object()


class Stream:
    def __init__(self, items: list[NS]) -> None:
        self.items = items

    def __aiter__(self) -> Any:
        return self._gen()

    async def _gen(self) -> Any:
        for item in self.items:
            await asyncio.sleep(0.05)
            if item is HOLD:
                await asyncio.sleep(3600)
            yield item

    async def aclose(self) -> None:
        return None


def _delta(**fields: Any) -> NS:
    base = {"content": None, "reasoning_content": None, "tool_calls": None}
    base.update(fields)
    return NS(choices=[NS(delta=NS(**base))], usage=None)


def _usage(prompt: int, completion: int) -> NS:
    return NS(choices=[], usage=NS(prompt_tokens=prompt, completion_tokens=completion))


def _submit_plan(**fields: Any) -> NS:
    call = NS(index=0, id="plan_e2e", function=NS(name="submit_plan", arguments=json.dumps(fields)))
    return _delta(tool_calls=[call])


async def planner(**kwargs: Any) -> Stream:
    messages = kwargs["messages"]
    tools = [t["function"]["name"] for t in kwargs.get("tools") or []]
    if any("<steering_note>" in str(m.get("content")) for m in messages):
        steered = _submit_plan(
            mode="answer", understanding="steered", answer="Steered: only the drafts folder."
        )
        return Stream([steered, _usage(60, 8)])
    if not tools:
        return Stream([_delta(content="Wrote the note to **notes/e2e.md**."), _usage(180, 12)])
    goal = next(m["content"] for m in messages if m["role"] == "user")
    if "slow" in goal:
        return Stream(
            [
                _delta(reasoning_content="First I will look at every folder. "),
                _delta(reasoning_content="Then I will delete old files."),
                HOLD,
            ]
        )
    args = json.dumps({"path": "notes/e2e.md", "content": f"# {goal}\n"})
    step = {
        "tool": "files_write",
        "args_json": args,
        "instruction": "Write the note",
        "expect": "note saved",
        "expect_contains": "",
    }
    return Stream(
        [
            _delta(reasoning_content="The user wants a note. "),
            _delta(reasoning_content="I will write it into the workspace."),
            _submit_plan(mode="plan", understanding="Write a note", steps=[step]),
            _usage(140, 25),
        ]
    )


class ToneSource:
    async def run(self, hub: Any) -> None:
        import numpy as np

        t = np.arange(512) / 16_000
        step = 0
        while True:
            loud = 0.05 + 0.25 * abs(np.sin(step / 6))
            hub.publish((loud * np.sin(2 * np.pi * 220 * t)).astype(np.float32))
            step += 1
            await asyncio.sleep(0.032)


class ScriptedSTT:
    async def transcribe(self, audio: Any) -> Any:
        from backend.l1_io.stt import Transcript

        return Transcript(text="open my notes folder")


def dictation() -> Any:
    from backend.api.dictation import MicDictation

    async def stt() -> ScriptedSTT:
        return ScriptedSTT()

    return MicDictation(source_factory=ToneSource, stt_factory=stt)


async def main() -> None:
    port = int(os.environ.get("OMNIDESK_E2E_PORT", "8799"))
    root = Path(tempfile.mkdtemp(prefix="omnidesk-e2e-"))
    routes = root / "models.toml"
    routes.write_text(ROUTES)
    settings = Settings(
        _env_file=None,
        workspace_root=root / "ws",
        data_dir=root / "data",
        embedder="hash",
        models_config=routes,
        default_mode="auto",
    )
    vault = KeyVault(backend=MemoryKeyring(), env={})
    async with open_runtime(
        settings, hotkey=False, desktop=False, vault=vault, completion_fn=planner
    ) as rt:
        server = AgentServer(rt, dictation=dictation())
        config = uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning")
        async with server:
            print(f"e2e backend on http://127.0.0.1:{port} (workspace {root / 'ws'})", flush=True)
            await uvicorn.Server(config).serve()


if __name__ == "__main__":
    asyncio.run(main())
