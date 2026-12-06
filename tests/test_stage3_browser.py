import base64
from types import SimpleNamespace

import pytest

from backend.core.bus import EventBus
from backend.core.schemas import AgentEvent, EventType, ExecutionMode
from backend.core.state import AgentState
from backend.l5_execution.mcp_browser import (
    BrowserTools,
    BrowserUnavailableError,
    build_browser_server,
)
from backend.l5_execution.mcp_manager import MCPManager
from backend.l6_verification.permission_gate import PermissionGate

FORM_HTML = """<!doctype html>
<html><head><title>Signup</title></head><body>
<form id="f">
  <input id="name" name="name">
  <input id="email" name="email" type="email">
  <select id="plan"><option value="free">Free</option><option value="pro">Pro</option></select>
  <label><input id="terms" type="checkbox"> I agree</label>
  <button id="submit" type="submit">Send</button>
</form>
<div id="result"></div>
<a id="escape" href="{outside}">outside</a>
<script>
document.getElementById('f').addEventListener('submit', (e) => {{
  e.preventDefault();
  const v = (id) => document.getElementById(id);
  v('result').textContent =
    [v('name').value, v('email').value, v('plan').value, v('terms').checked].join('|');
}});
</script>
</body></html>"""


@pytest.fixture
async def rig(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.html"
    outside.write_text("<p>secret</p>")
    (ws / "form.html").write_text(FORM_HTML.format(outside=outside.as_uri()), encoding="utf-8")
    tools = BrowserTools(ws, headless=True)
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
            yield SimpleNamespace(
                manager=manager,
                state=state,
                gate=gate,
                bus=bus,
                ws=ws,
                outside=outside,
                form_url=(ws / "form.html").as_uri(),
            )
    assert not tools.started


async def call_ok(manager: MCPManager, name: str, **args):
    result = await manager.call(f"browser_{name}", args)
    assert result.ok, f"{name}: {result.error}"
    return result.output


async def test_fill_and_submit_local_form(rig):
    nav = await call_ok(rig.manager, "navigate", url=rig.form_url)
    assert nav["title"] == "Signup"
    await call_ok(rig.manager, "fill", selector="#name", value="Ada Lovelace")
    await call_ok(rig.manager, "fill", selector="#email", value="ada@example.com")
    selected = await call_ok(rig.manager, "select", selector="#plan", value="pro")
    assert selected["selected"] == ["pro"]
    await call_ok(rig.manager, "check", selector="#terms")
    await call_ok(rig.manager, "click", selector="#submit")

    text = await call_ok(rig.manager, "get_text", selector="#result")
    assert text["text"] == "Ada Lovelace|ada@example.com|pro|true"

    inputs = await call_ok(rig.manager, "query", selector="input")
    assert inputs["count"] == 3
    by_id = {e["id"]: e for e in inputs["elements"]}
    assert by_id["name"]["value"] == "Ada Lovelace"
    assert by_id["terms"]["checked"] is True

    shot = await call_ok(rig.manager, "screenshot")
    assert base64.b64decode(shot["png_base64"])[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "chrome://settings",
        "edge://settings",
        "about:config",
        "data:text/html,<script>alert(1)</script>",
        "ftp://example.com/file",
        "",
    ],
)
async def test_disallowed_schemes_rejected(rig, url):
    result = await rig.manager.call("browser_navigate", {"url": url})
    assert not result.ok


async def test_file_urls_outside_workspace_rejected(rig):
    result = await rig.manager.call("browser_navigate", {"url": rig.outside.as_uri()})
    assert not result.ok
    assert "escapes workspace" in result.error


async def test_link_escape_is_caught_after_click(rig):
    await call_ok(rig.manager, "navigate", url=rig.form_url)
    result = await rig.manager.call("browser_click", {"selector": "#escape"})
    assert not result.ok
    page_text = await call_ok(rig.manager, "get_text", selector="body")
    assert "secret" not in page_text["text"]


async def test_manual_mode_requires_approval_for_navigation(rig):
    await rig.state.set_mode(ExecutionMode.MANUAL)
    asked: list[AgentEvent] = []

    def deny(event: AgentEvent) -> None:
        asked.append(event)
        rig.gate.resolve(event.correlation_id, False)

    rig.bus.subscribe(deny, EventType.PERMISSION_REQUESTED)
    result = await rig.manager.call("browser_navigate", {"url": rig.form_url})
    assert result.error == "permission denied (user)"
    assert asked[0].payload["call"]["name"] == "browser_navigate"
    shot = await rig.manager.call("browser_screenshot", {})
    assert shot.ok
    assert len(asked) == 1
