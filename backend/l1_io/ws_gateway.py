from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import secrets
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response

from backend.l1_io.channels import ApprovalRequest, IncomingMessage, Reply

if TYPE_CHECKING:
    from backend.core.schemas import AgentEvent
    from backend.l1_io.channels import ChannelBridge

logger = logging.getLogger(__name__)

SENDER = "token"


def bearer_token(websocket: WebSocket) -> str:
    header = websocket.headers.get("authorization", "")
    scheme, _, value = header.partition(" ")
    if scheme.lower() == "bearer" and value.strip():
        return value.strip()
    return websocket.query_params.get("token", "")


class CustomWSGateway:
    name = "ws"

    def __init__(
        self,
        token: str,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        forward_events: bool = True,
    ) -> None:
        if len(token) < 16:
            raise ValueError("the WebSocket token must be at least 16 characters")
        self._token = token
        self.host = host
        self.port = port
        self.forward_events = forward_events
        self.bridge: ChannelBridge | None = None
        self._clients: dict[str, WebSocket] = {}
        self._server: Any = None
        self._serve_task: asyncio.Task[None] | None = None
        self.app = self._build_app()

    def authorized(self, token: str) -> bool:
        return bool(token) and secrets.compare_digest(token.encode(), self._token.encode())

    def _build_app(self) -> FastAPI:
        app = FastAPI(title="OmniDesk gateway", docs_url=None, redoc_url=None, openapi_url=None)

        @app.get("/health")
        async def health() -> JSONResponse:
            return JSONResponse({"ok": True, "clients": len(self._clients)})

        @app.websocket("/ws")
        async def socket(websocket: WebSocket) -> None:
            if self.bridge is None or not self.authorized(bearer_token(websocket)):
                if self.bridge is not None:
                    self.bridge.reject(
                        self.name, websocket.client.host if websocket.client else "?"
                    )
                await websocket.send_denial_response(Response(status_code=403))
                return
            await websocket.accept()
            client_id = secrets.token_hex(4)
            self._clients[client_id] = websocket
            await websocket.send_json({"type": "hello", "client_id": client_id})
            try:
                while True:
                    await self._receive(client_id, await websocket.receive_json())
            except WebSocketDisconnect:
                pass
            except (ValueError, TypeError):
                with contextlib.suppress(Exception):
                    await websocket.close(code=1003)
            finally:
                self._clients.pop(client_id, None)

        return app

    async def _receive(self, client_id: str, data: Any) -> None:
        bridge = self.bridge
        if bridge is None or not isinstance(data, dict):
            return
        kind = data.get("type")
        if kind == "message" and isinstance(data.get("text"), str):
            verdict = await bridge.handle(
                IncomingMessage(
                    channel=self.name, sender_id=SENDER, chat_id=client_id, text=data["text"]
                )
            )
            await self._send(client_id, {"type": "ack", "verdict": verdict.value})
        elif kind == "approval" and isinstance(data.get("call_id"), str):
            ok = bridge.decide(self.name, SENDER, data["call_id"], bool(data.get("approved")))
            await self._send(client_id, {"type": "ack", "call_id": data["call_id"], "ok": ok})
        else:
            await self._send(client_id, {"type": "error", "error": "unknown message"})

    async def start(self, bridge: ChannelBridge) -> None:
        bridge.allowlist.set(self.name, [SENDER])
        self.bridge = bridge
        if self.port == 0:
            return
        import uvicorn

        config = uvicorn.Config(self.app, host=self.host, port=self.port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._server.install_signal_handlers = lambda: None
        self._serve_task = asyncio.get_running_loop().create_task(self._server.serve())
        while not self._server.started:
            if self._serve_task.done():
                await self._serve_task
                raise RuntimeError(f"WebSocket gateway failed to start on port {self.port}")
            await asyncio.sleep(0.02)
        logger.info("WebSocket gateway on ws://%s:%d/ws", self.host, self.port)

    async def stop(self) -> None:
        server, task = self._server, self._serve_task
        self._server = self._serve_task = None
        if server is not None:
            server.should_exit = True
        if task is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(task, 5)

    async def send(self, chat_id: str, reply: Reply) -> None:
        payload: dict[str, Any] = {"type": "reply", "text": reply.text}
        if reply.voice is not None:
            payload["voice_ogg_b64"] = base64.b64encode(reply.voice).decode()
        if reply.photo is not None:
            payload["photo_png_b64"] = base64.b64encode(reply.photo).decode()
        await self._send(chat_id, payload)

    async def request_approval(self, request: ApprovalRequest) -> None:
        await self._broadcast(
            {
                "type": "approval_request",
                "call_id": request.call_id,
                "tool": request.tool,
                "arguments": request.arguments,
                "tier": request.tier,
                "summary": request.summary,
                "timeout_s": request.timeout_s,
            }
        )

    async def approval_closed(self, call_id: str, outcome: str) -> None:
        await self._broadcast({"type": "approval_closed", "call_id": call_id, "outcome": outcome})

    async def on_event(self, event: AgentEvent) -> None:
        if self.forward_events and self._clients:
            await self._broadcast({"type": "event", "event": event.model_dump(mode="json")})

    async def _broadcast(self, payload: dict[str, Any]) -> None:
        for client_id in list(self._clients):
            await self._send(client_id, payload)

    async def _send(self, client_id: str, payload: dict[str, Any]) -> None:
        websocket = self._clients.get(client_id)
        if websocket is None:
            return
        try:
            await websocket.send_json(payload)
        except Exception:
            self._clients.pop(client_id, None)
