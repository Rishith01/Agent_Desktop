import { expect, test } from "@playwright/test";

test("manual mode: amber approval card → Allow → Verified ✓ and the token meter grows", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("connection")).toHaveText("Ready");
  const meter = page.getByTestId("token-meter");
  await expect(meter).toHaveText(/^0 tok/);

  await page.getByRole("button", { name: "Mode: Auto" }).click();
  await page.getByRole("menuitemradio", { name: /Manual/ }).click();
  await expect(page.getByRole("button", { name: "Mode: Manual" })).toBeVisible();

  await page.getByRole("textbox", { name: "Message" }).fill("Write an e2e note");
  await page.keyboard.press("Enter");

  await expect(page.getByTestId("user-message")).toHaveText("Write an e2e note");
  await expect(page.getByTestId("thinking-block")).toContainText("I will write it into the workspace.");
  const card = page.getByTestId("action-card");
  await expect(card).toHaveAttribute("data-status", "awaiting");
  await expect(card).toContainText("files_write");
  await expect(card).toContainText("Needs approval");
  await expect(card).toHaveClass(/border-manual/);

  await card.getByRole("button", { name: "Allow" }).click();

  await expect(card).toHaveAttribute("data-status", "verified");
  await expect(card).toContainText("Verified ✓");
  await expect(page.getByTestId("assistant-message")).toContainText("Wrote the note to notes/e2e.md.");
  await expect(meter).toHaveText(/^357 tok/);

  await expect(page.getByRole("button", { name: "Write an e2e note", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Write an e2e note", exact: true }).click();
  await expect(page.getByText("Viewing past run")).toBeVisible();
  await expect(page.getByTestId("action-card")).toContainText("Verified ✓");
});

test("denying an approval marks the card denied", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("connection")).toHaveText("Ready");
  await page.getByRole("button", { name: /^Mode:/ }).click();
  await page.getByRole("menuitemradio", { name: /Manual/ }).click();
  await page.getByRole("textbox", { name: "Message" }).fill("Write another note");
  await page.keyboard.press("Enter");
  const card = page.getByTestId("action-card").last();
  await expect(card).toHaveAttribute("data-status", "awaiting");
  await card.getByRole("button", { name: "Deny" }).click();
  await expect(card).toHaveAttribute("data-status", "denied");
  await card.getByRole("button", { expanded: false }).click();
  await expect(card).toContainText("Decided by ui");
});

test("steer from a clicked point in a live thought", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("connection")).toHaveText("Ready");
  await page.getByRole("textbox", { name: "Message" }).fill("slow cleanup");
  await page.keyboard.press("Enter");

  const text = page.getByTestId("thought-text");
  await expect(text).toContainText("Then I will delete old files.");
  const point = await text.evaluate((el) => {
    const node = el.firstChild as Text;
    const at = node.data.indexOf("Then");
    const range = document.createRange();
    range.setStart(node, at);
    range.setEnd(node, at + 1);
    const r = range.getBoundingClientRect();
    return { x: r.left + 1, y: r.top + r.height / 2 };
  });
  await page.mouse.click(point.x, point.y);

  await expect(page.locator(".line-through")).toHaveText("Then I will delete old files.");
  await page.getByRole("textbox", { name: "Steering note" }).fill("only the drafts folder");
  await page.keyboard.press("Enter");

  await expect(text).toContainText("First I will look at every folder. \n[steer: only the drafts folder]");
  await expect(text).not.toContainText("delete old files");
  await expect(page.getByText("steered 1×")).toBeVisible();
  await expect(page.getByTestId("assistant-message")).toHaveText("Steered: only the drafts folder.");
});
