import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from backend.core.bus import EventBus
from backend.core.schemas import ExecutionMode
from backend.core.state import AgentState
from backend.l5_execution.mcp_browser import (
    BrowserTools,
    BrowserUnavailableError,
    build_browser_server,
)
from backend.l5_execution.mcp_manager import MCPManager
from backend.l6_verification.permission_gate import PermissionGate
from backend.l6_verification.undo_staging import UndoStaging

PDF = b"%PDF-1.4\n" + bytes(range(256)) * 2 + b"\n%%EOF\n"
LIMIT = 4096


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/doc.pdf":
            self._send(200, PDF, "application/pdf")
        elif self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/doc.pdf")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path == "/big-declared":
            self._send(200, b"x" * (LIMIT + 1), "application/octet-stream")
        elif self.path == "/big-undeclared":
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b"y" * (LIMIT + 1))
            self.close_connection = True
        else:
            self._send(404, b"not found", "text/plain")

    def _send(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
async def rig(tmp_path, server):
    ws = tmp_path / "ws"
    ws.mkdir()
    undo = UndoStaging(ws)
    tools = BrowserTools(ws, undo=undo, max_download_bytes=LIMIT)
    try:
        await tools.page()
    except BrowserUnavailableError as exc:
        pytest.skip(str(exc))
    state = AgentState(workspace_root=ws, mode=ExecutionMode.AUTO)
    async with EventBus() as bus:
        gate = PermissionGate(state, bus=bus, timeout_s=2)
        manager = MCPManager(state=state, gate=gate, bus=bus)
        manager.register("browser", build_browser_server(tools), on_close=tools.close)
        async with manager:
            yield SimpleNamespace(manager=manager, ws=ws, undo=undo, base=server, tmp=tmp_path)


async def download(rig, path, dest, **extra):
    return await rig.manager.call(
        "browser_download_file", {"url": rig.base + path, "dest": dest, **extra}
    )


async def test_downloads_pdf_into_workspace(rig):
    result = await download(rig, "/doc.pdf", "papers/doc.pdf")
    assert result.ok, result.error
    assert (rig.ws / "papers" / "doc.pdf").read_bytes() == PDF
    assert result.output["bytes"] == len(PDF)
    assert result.output["path"] == "papers/doc.pdf"
    assert result.output["content_type"] == "application/pdf"
    assert not list((rig.ws / "papers").glob(".*.tmp"))


async def test_download_follows_redirect(rig):
    result = await download(rig, "/redirect", "r.pdf")
    assert result.ok, result.error
    assert result.output["url"].endswith("/doc.pdf")
    assert (rig.ws / "r.pdf").read_bytes() == PDF


async def test_download_is_undoable_per_action(rig):
    (rig.ws / "old.pdf").write_bytes(b"old version")
    overwrite = await rig.manager.make_call(
        "browser_download_file", {"url": rig.base + "/doc.pdf", "dest": "old.pdf"}
    )
    assert (await rig.manager.call(overwrite)).ok
    created = await rig.manager.make_call(
        "browser_download_file", {"url": rig.base + "/doc.pdf", "dest": "new/dir/doc.pdf"}
    )
    assert (await rig.manager.call(created)).ok

    rig.undo.rollback_action(overwrite.id)
    assert (rig.ws / "old.pdf").read_bytes() == b"old version"
    rig.undo.rollback_action(created.id)
    assert not (rig.ws / "new").exists()


async def test_overwrite_false_keeps_existing_file(rig):
    (rig.ws / "keep.pdf").write_bytes(b"mine")
    result = await download(rig, "/doc.pdf", "keep.pdf", overwrite=False)
    assert not result.ok and "exists" in result.error
    assert (rig.ws / "keep.pdf").read_bytes() == b"mine"


@pytest.mark.parametrize("path", ["/big-declared", "/big-undeclared"])
async def test_size_limit_enforced(rig, path):
    result = await download(rig, path, "big.bin")
    assert not result.ok and "exceeds" in result.error
    assert not (rig.ws / "big.bin").exists()
    assert rig.undo.entries() == []


async def test_http_error_writes_nothing(rig):
    result = await download(rig, "/missing", "missing.pdf")
    assert not result.ok and "HTTP 404" in result.error
    assert not (rig.ws / "missing.pdf").exists()
    assert rig.undo.entries() == []


@pytest.mark.parametrize(
    "dest",
    ["../escape.pdf", "../../etc/x.pdf", ".omnidesk_trash/x.pdf", "CON", "a.pdf:stream", "."],
)
async def test_destination_sandboxed(rig, dest):
    result = await download(rig, "/doc.pdf", dest)
    assert not result.ok
    assert sorted(p.name for p in rig.tmp.iterdir()) == ["ws"]


@pytest.mark.parametrize(
    "dest", ["setup.exe", "RUN.BAT", "x.ps1", "payload.exe.", "payload.exe ", "a/b/tool.msi"]
)
async def test_executable_extensions_blocked(rig, dest):
    result = await download(rig, "/doc.pdf", dest)
    assert not result.ok and "extension not allowed" in result.error
    assert [p.name for p in rig.ws.iterdir()] == [".omnidesk_trash"]


@pytest.mark.parametrize(
    "url", ["file:///etc/passwd", "about:blank", "javascript:alert(1)", "ftp://x.example/a.pdf"]
)
async def test_non_http_sources_rejected(rig, url):
    result = await rig.manager.call("browser_download_file", {"url": url, "dest": "x.pdf"})
    assert not result.ok


async def test_tool_registered_as_tier_one_without_ctx_in_schema(rig):
    tools = {t.name: t for t in await rig.manager.tools()}
    info = tools["browser_download_file"]
    assert int(info.risk_tier) == 1
    assert set(info.input_schema["properties"]) == {"url", "dest", "overwrite"}
