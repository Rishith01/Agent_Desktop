import { defineConfig, devices } from "@playwright/test";

const backendPort = Number(process.env.OMNIDESK_E2E_PORT ?? 8799);
const python = process.env.OMNIDESK_PYTHON ?? (process.platform === "win32" ? "python" : "python3");
const executablePath = process.env.PW_CHROMIUM_PATH;

export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  expect: { timeout: 10_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: "http://127.0.0.1:1420",
    trace: "retain-on-failure",
    ...devices["Desktop Chrome"],
    viewport: { width: 1360, height: 860 },
    launchOptions: executablePath ? { executablePath } : {},
  },
  webServer: [
    {
      command: `${python} ../scripts/e2e_server.py`,
      url: `http://127.0.0.1:${backendPort}/api/health`,
      env: { OMNIDESK_E2E_PORT: String(backendPort) },
      reuseExistingServer: false,
      timeout: 60_000,
    },
    {
      command: "npx vite --port 1420 --strictPort",
      url: "http://127.0.0.1:1420",
      env: { VITE_OMNIDESK_BACKEND: `http://127.0.0.1:${backendPort}` },
      reuseExistingServer: false,
      timeout: 60_000,
    },
  ],
});
