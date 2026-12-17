# OmniDesk

**An AI assistant that does tasks on your Windows PC.** Type, speak, or message it on Telegram — it works with your files, browser and apps, and asks before anything risky. Free AI services are used first, so it costs nothing to run.

## Key features

- **Desktop app** — chat window showing every step live, with a cost meter.
- **Voice and Telegram** — say "Hey Jarvis…" or message a bot from your phone.
- **Acts on your PC** — files, web browsing and downloads, commands, mouse and keyboard in any app.
- **Asks permission** — risky steps show **Allow / Deny**; no answer in 60 s means no.
- **Emergency stop** — **Ctrl + Alt + Esc** stops everything instantly.
- **Safe by design** — works only inside one folder; deleted files can be restored.
- **Checks its work** — confirms each action really happened (**Verified ✓**).
- **Steer its thinking** — click into the AI's live thoughts and correct it mid-way.
- **Learns** — repeats a task it has done before without asking the AI again; resumes interrupted tasks.
- **Dictation** — click the mic in the app (live waveform), speak, click again and the text lands in the message box; or hold a hotkey to type into any app.
- **Chat folders** — group chats into folders by dragging them; delete chats with one click.

## How it works

The backend is split into six parts ("layers"), each with one job. The **Orchestrator** is the manager that passes work between them.

```mermaid
flowchart TB
    You(["🙂 You"])
    Talk["<b>1 · Talk</b><br/>Desktop app · Voice · Telegram<br/><i>backend/l1_io</i>"]
    Boss{{"<b>Orchestrator — the manager</b><br/><i>backend/core/orchestrator.py</i>"}}
    Brain["<b>3 · Think</b><br/>AI model: Gemini, Groq, …<br/><i>backend/l3_reasoning</i>"]
    Mem["<b>4 · Remember</b><br/>past tasks, skills, progress<br/><i>backend/l4_memory</i>"]
    Gate["<b>6 · Check — before</b><br/>Is this step allowed?<br/><i>backend/l6_verification</i>"]
    Tools["<b>5 · Do</b><br/>files · browser · commands · mouse and keyboard<br/><i>backend/l5_execution</i>"]
    PC[("💻 Your PC")]
    Eyes["<b>2 · See</b><br/>screenshots and on-screen buttons<br/><i>backend/l2_perception</i>"]
    Verify["<b>6 · Check — after</b><br/>Did it really work?<br/><i>backend/l6_verification</i>"]

    You -- "① you ask" --> Talk
    Talk --> Boss
    Boss -- "② what should I do next?" --> Brain
    Brain -- "③ do this step" --> Boss
    Boss <-. "looks up and saves" .-> Mem
    Boss -- "④ may I?" --> Gate
    Gate -- "⑤ yes" --> Tools
    Tools -- "⑥ acts on" --> PC
    PC -- "⑦ result" --> Eyes
    Eyes --> Verify
    Verify -- "⑧ confirmed — back to ②<br/>until the task is done" --> Boss
    Boss -- "⑨ final answer" --> Talk
    Talk --> You
```

### One request, step by step

```mermaid
sequenceDiagram
    autonumber
    actor You
    participant App as Desktop app
    participant Boss as Orchestrator
    participant Mem as Memory
    participant AI as AI model
    participant Gate as Permission check
    participant Tool as File tool
    participant Check as Checker

    You->>App: Type the task and press Enter
    App->>Boss: Send the task
    Boss->>Mem: Have I done this before?
    Mem-->>Boss: No saved skill
    loop Until the task is done (at most 30 steps)
        Boss->>AI: Here is the task and what happened so far
        AI-->>App: Live "thinking" text
        AI-->>Boss: Next step: write notes/today.md
        Boss->>Gate: May I do this step?
        Gate->>App: Show amber card with Allow and Deny
        You->>App: Click Allow
        App->>Gate: Allowed
        Gate->>Tool: Run it
        Tool->>Check: File written
        Check-->>Boss: Confirmed, file content matches
        Boss->>Mem: Save progress checkpoint
        Boss-->>App: Card turns to Verified ✓
    end
    AI-->>Boss: Final answer
    Boss->>Mem: Save as a skill for next time
    Boss-->>App: Show the answer
    App-->>You: Done, plus updated token and cost meter
```

### How it thinks

Instead of asking the AI before every single step, the agent thinks once and then works through a plan:

1. **Plan** — one call to the strongest free model writes the whole plan, with the result each step should produce, and checks its own draft. Simple questions are answered right here.
2. **Safety review** — only if the plan deletes something or runs a command, a second model reviews it and can correct it.
3. **Run and check** — steps run one by one; each result is checked against what the plan expected, with no AI call. A small model is asked only when a step's details depend on an earlier result.
4. **Repair** — if a result doesn't match, one call fixes the remaining steps (a stronger model on the second try). After two failed fixes it stops and tells you.
5. **Answer** — a short reply that cites which step proves each claim.

A typical task uses 2–3 AI calls instead of one per step. Tasks that need exploring (an unfamiliar website) fall back to the step-by-step mode; set `OMNIDESK_REASONING=step` in `.env` to always use it.

### Who needs your permission

Each step has a **risk level**; the **mode** you pick in the app decides whether it asks you.

| Risk level | Examples | Manual | Auto | Autonomous |
|---|---|---|---|---|
| 0 — only looks | read a file, screenshot | runs | runs | runs |
| 1 — changes something | write a file, click, type | **asks** | runs | runs |
| 2 — could cause damage | delete a file, run a command | **asks** | **asks** | runs |

### Which AI answers

Models are listed in `config/models.toml` and tried in order until one answers. Providers retire models often — run `python -m backend.cli models` to see which ones work with your keys.

```mermaid
flowchart TD
    S["The manager needs the AI's next step"] --> FREE

    subgraph FREE["Free models — tried top to bottom"]
        direction TB
        G1["1. Gemini 3.8 Flash"] -- "no answer, error or no key" --> G2["2. Gemini 3.7 Flash"]
        G2 -- "no answer, error or no key" --> G3["3. Gemini 3.5 Flash"]
        G3 -- "no answer, error or no key" --> GR["4. Groq GPT-OSS 120B"]
        GR -- "no answer, error or no key" --> OR["5. OpenRouter free models"]
        OR -- "no answer, error or no key" --> OL["6. Ollama — runs offline on your PC"]
    end

    FREE -- "the first one that answers" --> OK(["Answer is used"])
    FREE -- "all six failed" --> P{"Paid models switched on<br/>in Settings → BYOK Pro?"}
    P -- "Yes" --> PAID["Try Claude, Gemini Pro, GPT<br/>with your own paid keys"]
    P -- "No" --> E(["Error shown to you"])
    PAID -- "answers" --> OK
    PAID -- "all failed" --> E
```

## Project structure

```
omnidesk-6/
├── backend/               the Python program that does the work
│   ├── core/              the manager, settings, emergency stop
│   ├── l1_io/             1 · Talk: voice, dictation, Telegram
│   ├── l2_perception/     2 · See: screenshots, finding buttons on screen
│   ├── l3_reasoning/      3 · Think: AI models, keys, cost
│   ├── l4_memory/         4 · Remember: past tasks, saved skills
│   ├── l5_execution/      5 · Do: file, browser, command, mouse/keyboard tools
│   ├── l6_verification/   6 · Check: permissions, undo, "did it work?"
│   ├── api/               link between the backend and the app
│   ├── cli.py             all terminal commands
│   └── runtime.py         builds and connects every part at start-up
├── frontend/              the desktop app (React screens + Tauri window)
├── config/models.toml     which AI models to use, in order
├── scripts/               helpers for demos and tests
├── tests/                 automatic checks
└── .env.example           template for your settings and keys
```

### Key files

| File | Role |
|---|---|
| `core/orchestrator.py` | The manager: ask AI → check permission → run tool → verify → repeat. |
| `core/bus.py` | Internal message system; everything that happens is announced and saved here. |
| `core/state.py`, `core/kill_switch.py` | Current mode, emergency stop and the Ctrl+Alt+Esc hotkey. |
| `core/sandbox.py` | Keeps file work inside the workspace folder. |
| `l1_io/voice_loop.py` | Wake word → listen → transcribe → act → speak. |
| `l1_io/stt.py`, `l1_io/tts.py` | Speech to text (Groq cloud, offline backup) and text to speech. |
| `l1_io/dictation.py` | Push-to-talk typing into any app. |
| `l1_io/channels.py`, `l1_io/telegram_adapter.py` | Telegram control, allow-list and approval buttons. |
| `l2_perception/grounding.py` | Finds where to click: Windows' button list first, screenshot + vision AI second. |
| `l3_reasoning/gateway.py` | Sends requests to AI models, switches on failure, supports steering. |
| `l3_reasoning/key_vault.py` | Stores API keys safely and hides them from logs. |
| `l4_memory/session_db.py`, `l4_memory/skill_store.py` | Saves task progress and reusable skills. |
| `l5_execution/mcp_*.py` | The tools: files, shell, browser, desktop. |
| `l6_verification/permission_gate.py` | The permission table above and the Allow/Deny prompts. |
| `l6_verification/undo_staging.py` | Moves deleted files to a restorable trash folder. |
| `api/server.py` | Local server the app talks to (only accepts the app itself). |
| `frontend/src/App.tsx` | Main app layout; screens live in `frontend/src/components/`. |
| `frontend/src-tauri/src/lib.rs` | Opens the app window and starts the backend automatically. |

## Setup

**Install once:** Windows 10/11, Python 3.11+, Node.js 22.12+, Rust (`winget install Rustlang.Rustup`) and Visual Studio C++ Build Tools. Restart the terminal afterwards.

```bat
git clone https://github.com/Rishith01/Agent_Desktop.git
cd Agent_Desktop
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
playwright install chromium
python -m backend.cli voice-setup
cd frontend && npm install && cd ..
copy .env.example .env
```

Fill in `.env` with at least one free key:

| Setting | Get it from |
|---|---|
| `GEMINI_API_KEY` | aistudio.google.com |
| `GROQ_API_KEY` | console.groq.com (also powers voice) |
| `TELEGRAM_BOT_TOKEN`, `OMNIDESK_TELEGRAM_ALLOWED_USERS` | @BotFather on Telegram (optional) |

## Launch

```bat
.venv\Scripts\activate
cd frontend
npm run tauri dev
```

The app starts the backend itself. When the top-left shows **Ready**, type a task. To install it as a normal Start-menu app, run `npm run tauri build` once and use the installer in `frontend\src-tauri\target\release\bundle\nsis\`.

**Terminal commands** (`python -m backend.cli …`): `models` (check which AI models work), `run "task"`, `resume`, `voice`, `dictate`, `remote` (Telegram only), `key set|list|delete <provider>`, `skills`, `runs --all`.

## Your data

- `C:\Users\<you>\OmniDesk_Workspace` — the only folder the agent may change (deleted files go to `.omnidesk_trash` inside it).
- `C:\Users\<you>\.omnidesk` — database and voice models.
- `%TEMP%\omnidesk-backend.log` — backend log when started by the app.

## Tests

```bat
ruff check .
python -m pytest
cd frontend && npm test && npm run e2e
```

## Troubleshooting

| Problem | Fix |
|---|---|
| App says **Backend offline** | Read `%TEMP%\omnidesk-backend.log`. |
| **Invalid API Key** in the log | Fix it in `.env`; a key saved with `key set` overrides `.env` (`key delete <provider>`). |
| Telegram bot ignores you | Add your user ID (shown in the log) to `OMNIDESK_TELEGRAM_ALLOWED_USERS`. |
| Every model fails | Run `python -m backend.cli models` and fix or remove the failing entries in `config/models.toml`. |
| `cargo` not recognised | Restart the terminal / VS Code after installing Rust. |
