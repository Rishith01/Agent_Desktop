# OmniDesk desktop app (Stage 8)

Tauri v2 + React + TypeScript + Tailwind. The app talks to the Python backend
(`python -m backend.cli serve`) over `ws://127.0.0.1:8765/ws` and `http://127.0.0.1:8765/api`.

## One-time setup (Windows)

1. Install Node.js 20+ and Rust (`rustup`), plus the "Desktop development with C++" workload
   from Visual Studio Build Tools. WebView2 ships with Windows 11.
2. From this folder: `npm install`

## Run

```
npm run tauri dev
```

The app starts the backend for you (`python -m backend.cli serve` in the repo root). It uses
`.venv\Scripts\python.exe` if that exists, otherwise `python` on PATH; set `OMNIDESK_PYTHON`
to pick another interpreter, or `OMNIDESK_NO_BACKEND=1` if you start the backend yourself.
Backend logs go to `%TEMP%\omnidesk-backend.log`.

Browser-only preview (no Tauri): run `python -m backend.cli serve` in one terminal and
`npm run dev` in another, then open http://127.0.0.1:1420.

## Build an installer

```
npm run tauri build
```

## Tests

```
npm test                       # Vitest: store, socket hook, components, app flow
npx playwright install chromium
npm run e2e                    # Playwright: real backend with a scripted planner
```
