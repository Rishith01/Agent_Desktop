import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Sidebar } from "./Sidebar";

const RUNS = [
  { id: "r1", goal: "write notes", status: "completed", steps: 2 },
  { id: "r2", goal: "open browser", status: "failed", steps: 1 },
];

let calls: Array<[string, string]> = [];

beforeEach(() => {
  calls = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const path = new URL(url).pathname;
      calls.push([init?.method ?? "GET", path]);
      let body: unknown = [];
      if (path === "/api/runs" && !init?.method) body = RUNS;
      if (path === "/api/mcp") body = [{ namespace: "shell", mounted: true, tools: [{ name: "shell_run", tier: 2, description: "" }] }];
      if (init?.method === "DELETE") body = path === "/api/runs" ? { deleted: 2 } : { ok: true };
      return new Response(JSON.stringify(body), { status: 200, headers: { "content-type": "application/json" } });
    }),
  );
});

afterEach(() => vi.unstubAllGlobals());

const renderSidebar = (onRunDeleted = vi.fn()) =>
  render(<Sidebar connected refreshKey={0} selectedRun={null} onSelectRun={vi.fn()} onNewChat={vi.fn()} onRunDeleted={onRunDeleted} />);

describe("Sidebar", () => {
  it("deletes one chat after confirming", async () => {
    const onRunDeleted = vi.fn();
    renderSidebar(onRunDeleted);
    await userEvent.click(await screen.findByRole("button", { name: "Delete write notes" }));
    await userEvent.click(screen.getByRole("button", { name: "Confirm delete write notes" }));
    await waitFor(() => expect(screen.queryByText("write notes")).toBeNull());
    expect(calls).toContainEqual(["DELETE", "/api/runs/r1"]);
    expect(onRunDeleted).toHaveBeenCalledWith("r1");
    expect(screen.getByText("open browser")).toBeInTheDocument();
  });

  it("cancels a delete and clears all chats", async () => {
    const onRunDeleted = vi.fn();
    renderSidebar(onRunDeleted);
    await userEvent.click(await screen.findByRole("button", { name: "Delete open browser" }));
    await userEvent.click(screen.getByRole("button", { name: "Cancel delete" }));
    expect(calls.some(([m]) => m === "DELETE")).toBe(false);

    await userEvent.click(screen.getByRole("button", { name: "Clear all chats" }));
    await userEvent.click(screen.getByRole("button", { name: "Yes" }));
    await waitFor(() => expect(screen.getByText("No runs yet.")).toBeInTheDocument());
    expect(calls).toContainEqual(["DELETE", "/api/runs"]);
    expect(onRunDeleted).toHaveBeenCalledWith(null);
  });

  it("explains the tool groups with friendly names", async () => {
    renderSidebar();
    expect(await screen.findByText("Commands")).toBeInTheDocument();
    expect(screen.getByText(/Switch one off and the AI can't see or use it/)).toBeInTheDocument();
    expect(screen.getByRole("switch", { name: "shell tools" })).toHaveAttribute("aria-checked", "true");
  });
});
