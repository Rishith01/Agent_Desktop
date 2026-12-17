from __future__ import annotations

import asyncio
import contextlib
import logging
import secrets
from collections.abc import Awaitable, Callable, Iterable
from typing import TYPE_CHECKING, Any, Protocol

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from backend.core.schemas import AgentEvent, ExecutionMode

if TYPE_CHECKING:
    from backend.runtime import Runtime

logger = logging.getLogger(__name__)

DEFAULT_ORIGINS = (
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
    "http://localhost:1420",
    "http://127.0.0.1:1420",
)
KEY_PROVIDERS = ("gemini", "groq", "openrouter", "anthropic", "openai")
API_VERSION = 2
PLANNER = "planner"

ScreenFn = Callable[[], Awaitable[bytes]]


class VoiceHandle(Protocol):
    async def stop(self) -> None: ...


VoiceFactory = Callable[["AgentServer"], Awaitable[VoiceHandle]]


class KeyBody(BaseModel):
    key: str = Field(min_length=8, max_length=512)


class ToggleBody(BaseModel):
    enabled: bool


class FolderBody(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class RunPatch(BaseModel):
    folder_id: str | None


class AgentServer:
    def __init__(
        self,
        rt: Runtime,
        *,
        origins: Iterable[str] = DEFAULT_ORIGINS,
        voice_factory: VoiceFactory | None = None,
        screen: ScreenFn | None = None,
        dictation: Any = None,
    ) -> None:
        self.rt = rt
        self.origins = frozenset(origins)
        self.voice_factory = voice_factory
        self.screen = screen
        self.dictation = dictation
        self._dictation_owner: str | None = None
        self.clients: dict[str, WebSocket] = {}
        self.goal = ""
        self.last_run: dict[str, Any] | None = None
        self._run: asyncio.Task[None] | None = None
        self._voice: VoiceHandle | None = None
        self._voice_error: str | None = None
        self._voice_lock = asyncio.Lock()
        self._sub: Any = None
        self.app = self._build_app()

    @property
    def busy(self) -> bool:
        return self._run is not None and not self._run.done()

    def origin_allowed(self, origin: str | None) -> bool:
        return origin is None or origin in self.origins

    async def start(self) -> None:
        if self._sub is None:
            self._sub = self.rt.bus.subscribe(self._on_event, name="ui.events")

    async def stop(self) -> None:
        if self._sub is not None:
            self.rt.bus.unsubscribe(self._sub)
            self._sub = None
        await self.set_voice(False)
        if self.dictation is not None:
            await self.dictation.close()
        if self._run is not None and not self._run.done():
            self._run.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._run
        for ws in list(self.clients.values()):
            with contextlib.suppress(Exception):
                await ws.close(code=1001)
        self.clients.clear()

    async def __aenter__(self) -> AgentServer:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    async def snapshot(self) -> dict[str, Any]:
        state = self.rt.state
        info = state.halt_info
        totals = await self.rt.tracker.totals(session_id=state.session_id)
        return {
            "api_version": API_VERSION,
            "mic_available": self.dictation is not None,
            "mode": state.mode.value,
            "halted": state.halted,
            "halt_reason": info.reason if info else None,
            "busy": self.busy,
            "goal": self.goal if self.busy else "",
            "session_id": state.session_id,
            "pro": self.rt.gateway.pro_enabled,
            "model": self.rt.gateway.pinned(PLANNER),
            "voice": {
                "enabled": self._voice is not None,
                "available": self.voice_factory is not None,
                "error": self._voice_error,
            },
            "usage": {
                "tokens": totals.total_tokens,
                "cost_usd": round(totals.cost_usd, 6),
                "calls": totals.calls,
            },
            "pending": [
                {
                    "call": p.call.model_dump(mode="json"),
                    "summary": p.summary,
                    "timeout_s": self.rt.gate.timeout_s,
                }
                for p in self.rt.gate.pending
            ],
            "last_run": self.last_run,
        }

    async def submit(self, text: str) -> str:
        text = text.strip()
        if not text:
            return "empty"
        if self.rt.state.halted:
            return "halted"
        if self.busy:
            return "busy"
        self.goal = text
        self._run = asyncio.get_running_loop().create_task(self._execute(text))
        await self.broadcast_state()
        return "started"

    async def respond(self, text: str) -> str:
        if self.busy:
            return "I'm still working on the last task."
        if self.rt.state.halted:
            return "I'm stopped. Resume me from the app first."
        self.goal = text
        task = asyncio.get_running_loop().create_task(self._execute(text))
        self._run = task
        await self.broadcast_state()
        await task
        run = self.last_run or {}
        if run.get("status") == "completed":
            return str(run.get("text") or "Done.")
        return f"Sorry, that {run.get('status', 'failed')}."

    async def wait_idle(self) -> None:
        if self._run is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._run

    async def _execute(self, text: str) -> None:
        try:
            result = await self.rt.orchestrator.run(text)
            halted = self.rt.state.halted and result.status != "completed"
            self.last_run = {
                "run_id": result.run_id,
                "status": "halted" if halted else result.status,
                "text": result.text,
                "error": result.error,
                "steps": result.steps,
            }
        except asyncio.CancelledError:
            self.last_run = {"status": "halted", "text": "", "error": "stopped"}
            if not self.rt.state.halted:
                raise
        except Exception as exc:
            logger.exception("UI run failed")
            self.last_run = {
                "status": "failed",
                "text": "",
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            await self.broadcast({"type": "run", **(self.last_run or {})})
            await self.broadcast_state(running=False)

    async def halt(self) -> None:
        self.rt.kill_switch.trigger("stopped from the app", triggered_by="ui")
        self.rt.gate.deny_all("halted")
        await self.broadcast_state()

    async def resume(self) -> None:
        if self.rt.state.halted:
            await self.rt.state.wait_idle()
            self.rt.state.reset_halt()
        await self.broadcast_state()

    async def set_mode(self, mode: str) -> None:
        await self.rt.state.set_mode(ExecutionMode(mode))
        await self.broadcast_state()

    async def set_model(self, route: str | None, *, pro: bool | None = None) -> None:
        if route and route not in {r.name for r in self.rt.gateway.routes(PLANNER)}:
            raise ValueError(f"unknown model {route!r}")
        if pro is not None:
            self.rt.gateway.set_pro(pro)
        self.rt.gateway.pin(PLANNER, route or None)
        await self.broadcast_state()

    async def set_voice(self, enabled: bool) -> None:
        async with self._voice_lock:
            if enabled and self._voice is None:
                if self.voice_factory is None:
                    self._voice_error = "voice is not available"
                else:
                    try:
                        self._voice = await self.voice_factory(self)
                        self._voice_error = None
                    except Exception as exc:
                        logger.warning("could not start voice: %s", exc)
                        self._voice_error = str(exc) or type(exc).__name__
            elif not enabled and self._voice is not None:
                handle, self._voice = self._voice, None
                try:
                    await handle.stop()
                except Exception:
                    logger.exception("voice did not stop cleanly")
        if self.clients:
            await self.broadcast_state()

    async def steer(self, stream_id: str, cut_offset: int, text: str) -> dict[str, Any]:
        try:
            steered = await self.rt.gateway.steer(stream_id, cut_offset, text)
        except Exception as exc:
            return {"ok": False, "error": str(exc) or type(exc).__name__}
        return {"ok": True, "stream_id": steered.stream_id, "cut_offset": steered.cut_offset}

    async def broadcast_state(self, *, running: bool | None = None) -> None:
        if not self.clients:
            return
        snap = await self.snapshot()
        if running is False:
            snap["busy"] = False
            snap["goal"] = ""
        await self.broadcast({"type": "state", "state": snap})

    async def broadcast(self, payload: dict[str, Any]) -> None:
        for client_id in list(self.clients):
            await self._send(client_id, payload)

    async def _send(self, client_id: str, payload: dict[str, Any]) -> None:
        ws = self.clients.get(client_id)
        if ws is None:
            return
        try:
            await ws.send_json(payload)
        except Exception:
            self.clients.pop(client_id, None)

    async def _on_event(self, event: AgentEvent) -> None:
        if self.clients:
            await self.broadcast({"type": "event", "event": event.model_dump(mode="json")})

    async def _receive(self, client_id: str, data: Any) -> None:
        if not isinstance(data, dict):
            await self._send(client_id, {"type": "error", "error": "expected a JSON object"})
            return
        kind = data.get("type")
        try:
            if kind == "message":
                verdict = await self.submit(str(data.get("text", "")))
                await self._send(client_id, {"type": "ack", "for": "message", "verdict": verdict})
            elif kind == "approval":
                ok = self.rt.gate.resolve(
                    str(data.get("call_id", "")), bool(data.get("approved")), by="ui"
                )
                await self._send(
                    client_id,
                    {"type": "ack", "for": "approval", "call_id": data.get("call_id"), "ok": ok},
                )
            elif kind == "steer":
                result = await self.steer(
                    str(data.get("stream_id", "")),
                    int(data.get("cut_offset", -1)),
                    str(data.get("text", "")),
                )
                await self._send(client_id, {"type": "ack", "for": "steer", **result})
            elif kind == "mode":
                await self.set_mode(str(data.get("mode")))
            elif kind == "model":
                route = data.get("route")
                pro = data.get("pro")
                await self.set_model(
                    str(route) if route else None, pro=bool(pro) if pro is not None else None
                )
            elif kind == "halt":
                await self.halt()
            elif kind == "resume":
                await self.resume()
            elif kind == "voice":
                await self.set_voice(bool(data.get("enabled")))
            elif kind == "record":
                await self._record(client_id, str(data.get("action", "")))
            elif kind == "ping":
                await self._send(client_id, {"type": "pong"})
            else:
                await self._send(client_id, {"type": "error", "error": f"unknown type {kind!r}"})
        except (ValueError, KeyError) as exc:
            await self._send(client_id, {"type": "error", "error": str(exc)})
        except Exception as exc:
            logger.exception("UI message %r failed", kind)
            await self._send(client_id, {"type": "error", "error": type(exc).__name__})

    async def _record(self, client_id: str, action: str) -> None:
        if self.dictation is None:
            await self._send(
                client_id, {"type": "mic", "state": "error", "error": "microphone is not available"}
            )
            return
        if action == "start":
            self._dictation_owner = client_id

            async def send(payload: dict[str, Any]) -> None:
                if self._dictation_owner is not None:
                    await self._send(self._dictation_owner, payload)

            await self.dictation.start(send)
        elif action == "stop":
            await self.dictation.stop()
        elif action == "cancel":
            await self.dictation.cancel()
        else:
            raise ValueError(f"unknown record action {action!r}")

    def _build_app(self) -> FastAPI:
        app = FastAPI(title="OmniDesk", docs_url=None, redoc_url=None, openapi_url=None)
        app.add_middleware(
            CORSMiddleware,
            allow_origins=sorted(self.origins),
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
            allow_headers=["content-type"],
        )

        @app.middleware("http")
        async def guard(request: Request, call_next: Any) -> Response:
            if not self.origin_allowed(request.headers.get("origin")):
                return JSONResponse({"detail": "origin not allowed"}, status_code=403)
            return await call_next(request)

        @app.websocket("/ws")
        async def socket(websocket: WebSocket) -> None:
            if not self.origin_allowed(websocket.headers.get("origin")):
                await websocket.send_denial_response(Response(status_code=403))
                return
            await websocket.accept()
            client_id = secrets.token_hex(4)
            self.clients[client_id] = websocket
            await self._send(
                client_id, {"type": "hello", "client_id": client_id, "state": await self.snapshot()}
            )
            try:
                while True:
                    try:
                        data = await websocket.receive_json()
                    except (ValueError, TypeError):
                        await self._send(client_id, {"type": "error", "error": "invalid JSON"})
                        continue
                    await self._receive(client_id, data)
            except (WebSocketDisconnect, RuntimeError):
                pass
            finally:
                self.clients.pop(client_id, None)

        @app.get("/api/health")
        async def health() -> dict[str, Any]:
            return {"ok": True}

        @app.get("/api/state")
        async def state() -> dict[str, Any]:
            return await self.snapshot()

        @app.get("/api/runs")
        async def runs(limit: int = 30) -> list[dict[str, Any]]:
            items = await self.rt.sessions.list_runs(limit=max(1, min(limit, 500)))
            return [
                {
                    "id": r.id,
                    "goal": r.goal,
                    "status": r.status,
                    "steps": r.last_step,
                    "folder_id": r.folder_id,
                }
                for r in items
            ]

        @app.get("/api/runs/{run_id}")
        async def run_detail(run_id: str) -> dict[str, Any]:
            run = await self.rt.sessions.get_run(run_id)
            if run is None:
                raise HTTPException(404, "no such run")
            snapshots = [
                c.messages
                for c in await self.rt.sessions.checkpoints(run_id)
                if c.messages is not None
            ]
            source = snapshots[-1] if snapshots else run.context
            messages = [m for m in source if m.get("role") != "system"]
            last = messages[-1] if messages else {}
            if run.result_text and last.get("content") != run.result_text:
                messages.append({"role": "assistant", "content": run.result_text})
            return {
                "id": run.id,
                "goal": run.goal,
                "status": run.status,
                "result_text": run.result_text,
                "error": run.error,
                "messages": messages,
            }

        @app.delete("/api/runs/{run_id}")
        async def delete_run(run_id: str) -> dict[str, Any]:
            run = await self.rt.sessions.get_run(run_id)
            if run is None:
                raise HTTPException(404, "no such run")
            if run.status == "running" and self.busy:
                raise HTTPException(409, "this task is still running; stop it first")
            await self.rt.sessions.delete_run(run_id)
            return {"ok": True}

        @app.patch("/api/runs/{run_id}")
        async def move_run(run_id: str, body: RunPatch) -> dict[str, Any]:
            sessions = self.rt.sessions
            if body.folder_id is not None and await sessions.get_folder(body.folder_id) is None:
                raise HTTPException(404, "no such folder")
            if not await sessions.set_run_folder(run_id, body.folder_id):
                raise HTTPException(404, "no such run")
            return {"id": run_id, "folder_id": body.folder_id}

        @app.get("/api/folders")
        async def folders() -> list[dict[str, Any]]:
            return [
                {"id": f.id, "name": f.name, "created_at": f.created_at}
                for f in await self.rt.sessions.list_folders()
            ]

        @app.post("/api/folders")
        async def create_folder(body: FolderBody) -> dict[str, Any]:
            name = body.name.strip()
            if not name:
                raise HTTPException(400, "folder name is empty")
            f = await self.rt.sessions.create_folder(name)
            return {"id": f.id, "name": f.name, "created_at": f.created_at}

        @app.patch("/api/folders/{folder_id}")
        async def rename_folder(folder_id: str, body: FolderBody) -> dict[str, Any]:
            name = body.name.strip()
            if not name:
                raise HTTPException(400, "folder name is empty")
            if not await self.rt.sessions.rename_folder(folder_id, name):
                raise HTTPException(404, "no such folder")
            return {"id": folder_id, "name": name}

        @app.delete("/api/folders/{folder_id}")
        async def delete_folder(folder_id: str) -> dict[str, Any]:
            if not await self.rt.sessions.delete_folder(folder_id):
                raise HTTPException(404, "no such folder")
            return {"ok": True}

        @app.get("/api/skills")
        async def skills() -> list[dict[str, Any]]:
            return [
                {
                    "id": s.id,
                    "goal_template": s.goal_template,
                    "steps": len(s.steps),
                    "uses": s.uses,
                    "failures": s.failures,
                    "enabled": s.enabled,
                }
                for s in await self.rt.skills.all()
            ]

        @app.delete("/api/skills/{skill_id}")
        async def forget_skill(skill_id: str) -> dict[str, Any]:
            if not await self.rt.skills.forget(skill_id):
                raise HTTPException(404, "no such skill")
            return {"ok": True}

        @app.get("/api/mcp")
        async def mcp() -> list[dict[str, Any]]:
            manager = self.rt.manager
            mounted = manager.mounted()
            tools = await manager.tools()
            out = []
            for ns in manager.registered:
                out.append(
                    {
                        "namespace": ns,
                        "mounted": ns in mounted,
                        "tools": [
                            {"name": t.name, "tier": int(t.risk_tier), "description": t.description}
                            for t in tools
                            if t.namespace == ns
                        ],
                    }
                )
            return out

        @app.post("/api/mcp/{namespace}")
        async def toggle_mcp(namespace: str, body: ToggleBody) -> dict[str, Any]:
            manager = self.rt.manager
            if namespace not in manager.registered:
                raise HTTPException(404, "no such tool server")
            (manager.mount if body.enabled else manager.unmount)(namespace)
            return {"namespace": namespace, "mounted": namespace in manager.mounted()}

        @app.get("/api/models")
        async def models() -> dict[str, Any]:
            gw = self.rt.gateway
            vault = self.rt.vault
            return {
                "pro": gw.pro_enabled,
                "pinned": gw.pinned(PLANNER),
                "routes": [
                    {
                        "name": r.name,
                        "model": r.model,
                        "provider": r.provider,
                        "tier": r.tier,
                        "has_key": (not r.needs_key) or vault.has(r.provider),
                        "cooldown_s": round(gw.cooldown_remaining(r.name), 1),
                    }
                    for r in gw.routes(PLANNER)
                ],
            }

        @app.get("/api/keys")
        async def keys() -> list[dict[str, Any]]:
            providers = list(KEY_PROVIDERS)
            for r in self.rt.gateway.routes(PLANNER):
                if r.needs_key and r.provider not in providers:
                    providers.append(r.provider)
            return [{"provider": p, "set": self.rt.vault.has(p)} for p in providers]

        @app.put("/api/keys/{provider}")
        async def set_key(provider: str, body: KeyBody) -> dict[str, Any]:
            try:
                self.rt.vault.set(provider, body.key.strip())
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from None
            except Exception as exc:
                raise HTTPException(503, f"could not save the key: {type(exc).__name__}") from None
            return {"provider": provider, "set": True}

        @app.delete("/api/keys/{provider}")
        async def delete_key(provider: str) -> dict[str, Any]:
            try:
                removed = self.rt.vault.delete(provider)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from None
            except Exception as exc:
                raise HTTPException(
                    503, f"could not remove the key: {type(exc).__name__}"
                ) from None
            return {"provider": provider, "removed": removed, "set": self.rt.vault.has(provider)}

        @app.get("/api/usage")
        async def usage() -> dict[str, Any]:
            tracker = self.rt.tracker
            session = await tracker.totals(session_id=self.rt.state.session_id)
            today = await tracker.totals(since=tracker.day_start())
            return {
                "session": {"tokens": session.total_tokens, "cost_usd": session.cost_usd},
                "today": {"tokens": today.total_tokens, "cost_usd": today.cost_usd},
                "budget_usd": tracker.daily_budget_usd,
            }

        @app.get("/api/screen")
        async def screen() -> Response:
            if self.screen is None:
                raise HTTPException(503, "screen capture is not available")
            try:
                png = await self.screen()
            except Exception as exc:
                raise HTTPException(503, f"screen capture failed: {type(exc).__name__}") from None
            return Response(png, media_type="image/png", headers={"cache-control": "no-store"})

        return app


async def capture_screen() -> bytes:
    from backend.l2_perception.screen_capture import ScreenCapture

    frame = await ScreenCapture().agrab()
    return await asyncio.to_thread(frame.to_png, 1280)
