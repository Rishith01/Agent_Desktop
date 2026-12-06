from __future__ import annotations

import asyncio
import base64
import logging
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

from fastmcp import FastMCP

from backend.core.sandbox import SandboxViolation
from backend.core.schemas import RiskTier
from backend.l5_execution.common import tier_meta, workspace_path

if TYPE_CHECKING:
    from playwright.async_api import Browser, BrowserContext, Page, Playwright

logger = logging.getLogger(__name__)

READ_ONLY = {"readOnlyHint": True}
ALLOWED_SCHEMES = frozenset({"http", "https", "file", "about"})
_FALLBACK_EXECUTABLES = ("msedge", "chrome", "google-chrome", "chromium", "chromium-browser")

_QUERY_JS = """
(els, limit) => els.slice(0, limit).map((e) => ({
  tag: e.tagName.toLowerCase(),
  id: e.id || null,
  name: e.getAttribute('name'),
  type: e.getAttribute('type'),
  text: (e.innerText || e.textContent || '').trim().slice(0, 200),
  value: 'value' in e ? String(e.value) : null,
  href: e.getAttribute('href'),
  checked: 'checked' in e ? e.checked : null,
  visible: !!(e.offsetWidth || e.offsetHeight || e.getClientRects().length),
}))
"""


class BrowserUnavailableError(RuntimeError):
    pass


class BrowserTools:
    def __init__(
        self,
        root: str | Path,
        *,
        headless: bool = True,
        channel: str | None = None,
        executable_path: str | None = None,
        timeout_ms: int = 10_000,
        max_text_chars: int = 20_000,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.headless = headless
        self.channel = channel
        self.executable_path = executable_path
        self.timeout_ms = timeout_ms
        self.max_text_chars = max_text_chars
        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._lock = asyncio.Lock()

    @property
    def started(self) -> bool:
        return self._page is not None

    def check_url(self, url: str) -> str:
        parsed = urlparse(url.strip())
        scheme = parsed.scheme.lower()
        if scheme not in ALLOWED_SCHEMES:
            raise SandboxViolation(f"URL scheme not allowed: {scheme or '(none)'}")
        if scheme == "about" and url.strip().lower() != "about:blank":
            raise SandboxViolation("only about:blank is allowed")
        if scheme == "file":
            local = url2pathname(unquote(parsed.path))
            if parsed.netloc and parsed.netloc.lower() != "localhost":
                local = f"//{parsed.netloc}{local}"
            workspace_path(self.root, local)
        return url.strip()

    async def page(self) -> Page:
        async with self._lock:
            if self._page is None or self._page.is_closed():
                await self._launch()
            assert self._page is not None
            return self._page

    async def close(self) -> None:
        async with self._lock:
            if self._browser is not None:
                await self._browser.close()
            if self._pw is not None:
                await self._pw.stop()
            self._pw = self._browser = self._context = self._page = None

    async def navigate(self, url: str) -> dict[str, Any]:
        target = self.check_url(url)
        page = await self.page()
        await page.goto(target, wait_until="load")
        return await self._location(page)

    async def get_text(self, selector: str = "body") -> dict[str, Any]:
        page = await self.page()
        text = await page.locator(selector).first.inner_text()
        return {
            "selector": selector,
            "text": text[: self.max_text_chars],
            "truncated": len(text) > self.max_text_chars,
        }

    async def query(self, selector: str, limit: int = 50) -> dict[str, Any]:
        page = await self.page()
        elements = await page.eval_on_selector_all(selector, _QUERY_JS, min(max(limit, 1), 200))
        return {"selector": selector, "count": len(elements), "elements": elements}

    async def click(self, selector: str) -> dict[str, Any]:
        page = await self.page()
        await page.locator(selector).first.click()
        await page.wait_for_load_state("load")
        return await self._location(page)

    async def fill(self, selector: str, value: str) -> dict[str, Any]:
        page = await self.page()
        await page.locator(selector).first.fill(value)
        return {"selector": selector, "filled": True}

    async def select(self, selector: str, value: str) -> dict[str, Any]:
        page = await self.page()
        selected = await page.locator(selector).first.select_option(value)
        return {"selector": selector, "selected": selected}

    async def check(self, selector: str, checked: bool = True) -> dict[str, Any]:
        page = await self.page()
        await page.locator(selector).first.set_checked(checked)
        return {"selector": selector, "checked": checked}

    async def press(self, selector: str, key: str) -> dict[str, Any]:
        page = await self.page()
        await page.locator(selector).first.press(key)
        await page.wait_for_load_state("load")
        return await self._location(page)

    async def screenshot(self, full_page: bool = False) -> dict[str, Any]:
        page = await self.page()
        png = await page.screenshot(full_page=full_page, type="png")
        viewport = page.viewport_size or {}
        return {
            "png_base64": base64.b64encode(png).decode("ascii"),
            "width": viewport.get("width"),
            "height": viewport.get("height"),
        }

    async def _location(self, page: Page) -> dict[str, Any]:
        try:
            self.check_url(page.url)
        except SandboxViolation:
            await page.goto("about:blank")
            raise
        return {"url": page.url, "title": await page.title()}

    async def _launch(self) -> None:
        from playwright.async_api import async_playwright

        if self._pw is None:
            self._pw = await async_playwright().start()
        attempts: list[dict[str, Any]] = []
        if self.executable_path:
            attempts.append({"executable_path": self.executable_path})
        if self.channel:
            attempts.append({"channel": self.channel})
        attempts += [{}, {"channel": "msedge"}, {"channel": "chrome"}]
        attempts += [
            {"executable_path": path}
            for name in _FALLBACK_EXECUTABLES
            if (path := shutil.which(name)) is not None
        ]
        errors: list[str] = []
        for options in attempts:
            try:
                self._browser = await self._pw.chromium.launch(headless=self.headless, **options)
                break
            except Exception as exc:
                errors.append(f"{options or 'bundled'}: {type(exc).__name__}")
        else:
            await self._pw.stop()
            self._pw = None
            raise BrowserUnavailableError(
                "no Chromium-based browser could be started; run `playwright install chromium` "
                f"({'; '.join(errors)})"
            )
        self._context = await self._browser.new_context(accept_downloads=False)
        self._context.set_default_timeout(self.timeout_ms)
        self._page = await self._context.new_page()


def build_browser_server(tools: BrowserTools) -> FastMCP:
    mcp = FastMCP("browser", instructions="Drive a sandboxed Chromium/Edge browser.")

    @mcp.tool(name="navigate", meta=tier_meta(RiskTier.STANDARD))
    async def navigate(url: str) -> dict[str, Any]:
        """Open a URL (http, https, or a file inside the workspace)."""
        return await tools.navigate(url)

    @mcp.tool(name="get_text", meta=tier_meta(RiskTier.READ_ONLY), annotations=READ_ONLY)
    async def get_text(selector: str = "body") -> dict[str, Any]:
        """Return the visible text of the first element matching a CSS selector."""
        return await tools.get_text(selector)

    @mcp.tool(name="query", meta=tier_meta(RiskTier.READ_ONLY), annotations=READ_ONLY)
    async def query(selector: str, limit: int = 50) -> dict[str, Any]:
        """Describe elements matching a CSS selector (tag, id, name, text, value, visibility)."""
        return await tools.query(selector, limit)

    @mcp.tool(name="screenshot", meta=tier_meta(RiskTier.READ_ONLY), annotations=READ_ONLY)
    async def screenshot(full_page: bool = False) -> dict[str, Any]:
        """Capture the current page as a base64 PNG."""
        return await tools.screenshot(full_page)

    @mcp.tool(name="click", meta=tier_meta(RiskTier.STANDARD))
    async def click(selector: str) -> dict[str, Any]:
        """Click the first element matching a CSS selector."""
        return await tools.click(selector)

    @mcp.tool(name="fill", meta=tier_meta(RiskTier.STANDARD))
    async def fill(selector: str, value: str) -> dict[str, Any]:
        """Type a value into an input or textarea."""
        return await tools.fill(selector, value)

    @mcp.tool(name="select", meta=tier_meta(RiskTier.STANDARD))
    async def select(selector: str, value: str) -> dict[str, Any]:
        """Choose an option in a <select> element by value or label."""
        return await tools.select(selector, value)

    @mcp.tool(name="check", meta=tier_meta(RiskTier.STANDARD))
    async def check(selector: str, checked: bool = True) -> dict[str, Any]:
        """Tick or untick a checkbox or radio button."""
        return await tools.check(selector, checked)

    @mcp.tool(name="press", meta=tier_meta(RiskTier.STANDARD))
    async def press(selector: str, key: str) -> dict[str, Any]:
        """Press a key (e.g. 'Enter') while an element is focused."""
        return await tools.press(selector, key)

    return mcp
