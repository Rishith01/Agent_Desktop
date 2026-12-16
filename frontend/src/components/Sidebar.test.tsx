import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Sidebar } from "./Sidebar";

let runs: Array<Record<string, unknown>> = [];
let folders: Array<Record<string, unknown>> = [];
let calls: Array<[string, string, unknown]> = [];
let failDelete = false;

beforeEach(() => {
  localStorage.clear();
  runs = [
    { id: "r1", goal: "write notes", status: "completed", steps: 2, folder_id: null },
    { id: "r2", goal: "open browser", status: "failed", steps: 1, folder_id: "f1" },
  ];
  folders = [{ id: "f1", name: "Work", created_at: "2026-01-01" }];
  calls = [];
  failDelete = false;
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const path = new URL(url).pathname;
      const method = init?.method ?? "GET";
      const body = init?.body ? JSON.parse(String(init.body)) : undefined;
      calls.push([method, path, body]);
      let out: unknown = { ok: true };
      let status = 200;
      if (method === "GET" && path === "/api/runs") out = runs;
      else if (method === "GET" && path === "/api/folders") out = folders;
      else if (method === "POST" && path === "/api/folders") out = { id: "f2", name: body.name, created_at: "2026-01-02" };
      else if (method === "DELETE" && path.startsWith("/api/runs/") && failDelete) {
        status = 409;
        out = { detail: "this task is still running; stop it first" };
      }
      return new Response(JSON.stringify(out), { status, headers: { "content-type": "application/json" } });
    }),
  );
});

afterEach(() => vi.unstubAllGlobals());

const renderSidebar = (onRunDeleted = vi.fn()) =>
  render(<Sidebar connected refreshKey={0} selectedRun={null} onSelectRun={vi.fn()} onNewChat={vi.fn()} onRunDeleted={onRunDeleted} />);

const chats = () => screen.getByRole("region", { name: "Chats" });
const folderArea = () => screen.getByRole("region", { name: "Folders" });

describe("Sidebar", () => {
  it("deletes a chat with one click and no confirmation", async () => {
    const onRunDeleted = vi.fn();
    renderSidebar(onRunDeleted);
    await userEvent.click(await screen.findByRole("button", { name: "Delete write notes" }));
    expect(screen.queryByText("write notes")).toBeNull();
    expect(onRunDeleted).toHaveBeenCalledWith("r1");
    expect(calls).toContainEqual(["DELETE", "/api/runs/r1", undefined]);
    expect(screen.queryByText(/clear all/i)).toBeNull();
    expect(screen.queryByRole("button", { name: /confirm/i })).toBeNull();
  });

  it("puts a chat back and explains when the delete is refused", async () => {
    failDelete = true;
    renderSidebar();
    await userEvent.click(await screen.findByRole("button", { name: "Delete write notes" }));
    await waitFor(() => expect(screen.getByText(/Could not delete "write notes": this task is still running/)).toBeInTheDocument());
    expect(await within(chats()).findByText("write notes")).toBeInTheDocument();
  });

  it("shows folders with their chats and hides skills and tools", async () => {
    renderSidebar();
    expect(await within(folderArea()).findByText("Work")).toBeInTheDocument();
    expect(within(chats()).getByText("write notes")).toBeInTheDocument();
    expect(within(chats()).queryByText("open browser")).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "Expand Work" }));
    expect(within(folderArea()).getByText("open browser")).toBeInTheDocument();
    expect(screen.queryByText(/saved skills/i)).toBeNull();
    expect(screen.queryByText(/^tools$/i)).toBeNull();
  });

  it("creates, renames and deletes folders", async () => {
    renderSidebar();
    await within(folderArea()).findByText("Work");
    await userEvent.click(screen.getByRole("button", { name: "New folder" }));
    await userEvent.type(screen.getByRole("textbox", { name: "Folder name" }), "Personal{Enter}");
    expect(await within(folderArea()).findByText("Personal")).toBeInTheDocument();
    expect(calls).toContainEqual(["POST", "/api/folders", { name: "Personal" }]);

    await userEvent.click(screen.getByRole("button", { name: "Rename Work" }));
    const box = screen.getByRole("textbox", { name: "Rename folder" });
    await userEvent.clear(box);
    await userEvent.type(box, "Office{Enter}");
    expect(within(folderArea()).getByText("Office")).toBeInTheDocument();
    expect(calls).toContainEqual(["PATCH", "/api/folders/f1", { name: "Office" }]);

    await userEvent.click(screen.getByRole("button", { name: "Delete folder Office" }));
    expect(within(folderArea()).queryByText("Office")).toBeNull();
    expect(within(chats()).getByText("open browser")).toBeInTheDocument();
    expect(calls).toContainEqual(["DELETE", "/api/folders/f1", undefined]);
  });

  it("moves chats with the menu and by dragging", async () => {
    renderSidebar();
    await userEvent.click(await screen.findByRole("button", { name: "Move write notes to a folder" }));
    await userEvent.click(screen.getByRole("menuitem", { name: "Work" }));
    expect(calls).toContainEqual(["PATCH", "/api/runs/r1", { folder_id: "f1" }]);
    expect(within(chats()).queryByText("write notes")).toBeNull();
    expect(within(folderArea()).getByText("write notes")).toBeInTheDocument();

    const data = new Map<string, string>();
    const dataTransfer = {
      setData: (k: string, v: string) => data.set(k, v),
      getData: (k: string) => data.get(k) ?? "",
      get types() {
        return [...data.keys()];
      },
      effectAllowed: "",
      dropEffect: "",
    };
    const item = within(folderArea()).getByText("write notes").closest("li")!;
    fireEvent.dragStart(item, { dataTransfer });
    fireEvent.dragOver(chats(), { dataTransfer });
    fireEvent.drop(chats(), { dataTransfer });
    expect(calls).toContainEqual(["PATCH", "/api/runs/r1", { folder_id: null }]);
    expect(within(chats()).getByText("write notes")).toBeInTheDocument();
  });

  it("resizes the folders and chats areas and remembers it", async () => {
    renderSidebar();
    const splitter = await screen.findByRole("separator", { name: "Resize folders and chats" });
    expect(splitter).toHaveAttribute("aria-valuenow", "35");
    act(() => {
      fireEvent.keyDown(splitter, { key: "ArrowDown" });
      fireEvent.keyDown(splitter, { key: "ArrowDown" });
    });
    expect(splitter).toHaveAttribute("aria-valuenow", "45");
    expect(folderArea().style.height).toBe("45%");
    expect(localStorage.getItem("omnidesk.sidebar.split")).toBe("0.45");
  });
});
