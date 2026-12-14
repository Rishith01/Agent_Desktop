# OmniDesk

**An AI assistant that does tasks on your Windows PC for you.** Tell it what you want — by typing, by talking, or from Telegram on your phone — and it works with your files, your web browser and your desktop apps, asking your permission before anything risky.

It is built to cost nothing to run: it uses free AI services first and only uses paid ones if you turn that on.

---

## Contents

1. [Key features](#key-features)
2. [Words used in this guide](#words-used-in-this-guide)
3. [How it works — the big picture](#how-it-works--the-big-picture)
4. [What happens when you ask for something](#what-happens-when-you-ask-for-something)
5. [How it keeps you in control](#how-it-keeps-you-in-control)
6. [Which AI answers](#which-ai-answers)
7. [How voice works](#how-voice-works)
8. [How it clicks things on screen](#how-it-clicks-things-on-screen)
9. [Folder structure](#folder-structure)
10. [Every file explained](#every-file-explained)
11. [Setup and launch](#setup-and-launch)
12. [Command list](#command-list)
13. [Where your data lives](#where-your-data-lives)
14. [Running the tests](#running-the-tests)
15. [Troubleshooting](#troubleshooting)

---

## Key features

| Feature | What it means for you |
|---|---|
| **Desktop app** | A chat window where you type tasks and watch each step happen live. |
| **Three ways to give orders** | Type in the app, speak ("Hey Jarvis…"), or message a Telegram bot from your phone. |
| **Works on your PC** | Reads and writes files, browses websites, downloads files, runs commands, clicks and types in any Windows app. |
| **Asks before risky steps** | Each step has a risk level. Depending on the mode you pick, it pauses and shows **Allow / Deny** buttons. No answer in 60 seconds = denied. |
| **Emergency stop** | Press **Ctrl + Alt + Esc** anywhere, or the red **Stop** button, to stop everything instantly. |
| **Undo for deletions** | Deleted files go to a hidden recycle folder first, so they can be restored. |
| **Stays in its folder** | File work is locked to one workspace folder; it cannot touch files outside it. |
| **Free first** | Tries free AI services in order; if one fails or is slow, it moves to the next automatically. |
| **Steer its thinking** | While the AI is "thinking", click any point in its thoughts and type a correction; it continues from there. |
| **Checks its own work** | After each action it confirms the change really happened (shown as **Verified ✓**). |
| **Learns shortcuts** | A task that worked once is saved as a "skill" and replayed next time without asking the AI again. |
| **Picks up where it left off** | Every step is saved; an interrupted task can be resumed. |
| **Voice** | Wake word, fast speech-to-text (cloud with an offline backup), natural spoken replies, and you can interrupt it while it talks. |
| **Dictation** | Hold a hotkey, speak, and clean text is typed into whatever app you are using. |
| **Floating mini-bar** | A small always-on-top bar shows what the agent is doing, with Allow/Deny and Stop buttons. |
| **Cost meter** | Shows how many AI "tokens" (pieces of text) were used and the cost so far. |

---

## Words used in this guide

| Word | Plain meaning |
|---|---|
| **AI model** | The "brain" — a service such as Google Gemini that reads the conversation and decides the next step. |
| **Tool** | One thing the agent can physically do, e.g. "write a file" or "click at a point". |
| **Step** | One tool use. A task is usually several steps. |
| **Workspace** | The one folder the agent may work in: `C:\Users\<you>\OmniDesk_Workspace`. |
| **Risk level** | How dangerous a tool is: **0** = only looks, **1** = changes something, **2** = could cause damage (deleting, running commands). |
| **Mode** | How much freedom you give it: **Manual**, **Auto** or **Autonomous** (see [control](#how-it-keeps-you-in-control)). |
| **Skill** | A saved recipe of steps for a task that worked before. |
| **Backend** | The Python program that does the real work. It runs in the background. |
| **Frontend / app** | The window you see. It only displays things and sends your clicks to the backend. |
| **Key** | A password-like code from an AI company that lets the agent use their service. |
| **Token** | A small piece of text (about ¾ of a word). AI services count usage in tokens. |

---

## How it works — the big picture

The project is split into **six layers**. Each layer has one job, like departments in a company. The **Orchestrator** is the manager that passes work between them.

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

**In one sentence:** you ask → the manager asks the AI what to do → the permission check approves the step → a tool does it on your PC → the checker confirms it worked → repeat until done → you get the answer.

---

## What happens when you ask for something

Example: you type *"Create notes/today.md with a to-do list"* while in **Manual** mode.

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

If you click **Deny** (or wait 60 seconds), the step is skipped and the AI is told it was refused, so it can try another way or explain.

---

## How it keeps you in control

Every tool has a **risk level**. Together with the **mode** you choose (the coloured pill under the message box), it decides whether the agent must ask you first.

| Risk level | Examples | Manual 🟠 | Auto 🔵 | Autonomous 🟢 |
|---|---|---|---|---|
| **0 — only looks** | read a file, list a folder, take a screenshot | runs | runs | runs |
| **1 — changes something** | write a file, click, type, open a website | **asks you** | runs | runs |
| **2 — could cause damage** | delete a file, run a command | **asks you** | **asks you** | runs |

```mermaid
flowchart TD
    A["The AI wants to do a step"] --> B{"Is the agent stopped?<br/>Ctrl+Alt+Esc or Stop button"}
    B -- "Yes" --> X["Refused"]
    B -- "No" --> C{"Look up mode and risk level<br/>in the table above"}
    C -- "runs" --> R["Step runs"]
    C -- "asks you" --> D["Card with Allow and Deny appears<br/>in the app, the mini-bar and Telegram"]
    D -- "You click Allow" --> R
    D -- "You click Deny" --> X
    D -- "No answer in 60 seconds" --> X
    R --> V{"Checker: did it really happen?"}
    V -- "Yes" --> OK["Verified ✓"]
    V -- "No visible change" --> W["Marked so the AI can retry"]
```

Extra safety nets that are always on:

- **Workspace lock** — file tools refuse any path outside the workspace folder.
- **Undo staging** — deleted files are moved to a hidden `.omnidesk_trash` folder, not destroyed.
- **Blocked commands** — dangerous commands (like formatting a disk) are refused outright.
- **Loop detector** — if the AI repeats the same action again and again, the task is stopped.
- **No password reading** — password boxes on screen are never read.
- **Budget** — an optional daily spending limit for paid AI.

---

## Which AI answers

The list lives in `config/models.toml`. The agent tries them **top to bottom**. If one fails, has no key, or is too slow, it moves to the next. Paid ("BYOK Pro") models are only tried if you switch them on in Settings.

```mermaid
flowchart TD
    S["The manager needs the AI's next step"] --> FREE

    subgraph FREE["Free models — tried top to bottom"]
        direction TB
        G1["1. Gemini 3.8 Flash"] -- "no answer, error or no key" --> G2["2. Gemini 3.7 Flash"]
        G2 -- "no answer, error or no key" --> GR["3. Groq Llama 3.3"]
        GR -- "no answer, error or no key" --> OR["4. OpenRouter Llama"]
        OR -- "no answer, error or no key" --> OL["5. Ollama — runs offline on your PC"]
    end

    FREE -- "the first one that answers" --> OK(["Answer is used"])
    FREE -- "all five failed" --> P{"Paid models switched on<br/>in Settings → BYOK Pro?"}
    P -- "Yes" --> PAID["Try Claude, Gemini Pro, GPT<br/>with your own paid keys"]
    P -- "No" --> E(["Error shown to you"])
    PAID -- "answers" --> OK
    PAID -- "all failed" --> E
```

You can also pick one model by hand from the drop-down under the message box.

---

## How voice works

```mermaid
flowchart TB
    Mic["🎙️ Microphone is always listening"] --> Wake{"Did you say<br/>'Hey Jarvis'?"}
    Wake -- "No" --> Mic
    Wake -- "Yes" --> Rec["Record until you stop talking"]
    Rec --> STT{"Speech to text"}
    STT -- "normally" --> Cloud["Groq cloud — fast and accurate"]
    STT -. "no internet, or cloud too slow" .-> Local["Whisper on your PC — offline backup"]
    Cloud --> Boss["The manager does the task"]
    Local --> Boss
    Boss --> TTS["Text to speech — Kokoro voice"]
    TTS --> Spk["🔊 Speaker"]
    Spk --> Follow["Keeps listening 4 seconds for a follow-up,<br/>no wake word needed"]
    Follow --> Rec
    Spk -. "you start talking while it speaks" .-> Cut["It stops talking and listens to you"]
    Cut --> Rec
```

- The cloud transcriber gets a 0.5-second head start. If it has not answered by then, the offline one starts too, and the cloud answer is used if it arrives within 1.5 seconds.
- While it speaks, other apps' sound is lowered automatically.
- **Dictation** uses the same speech-to-text, but types the cleaned-up text into whatever app is open instead of giving it to the agent.

---

## How it clicks things on screen

```mermaid
flowchart TD
    A["AI says: click the Save button"] --> B["Ask Windows for the list of<br/>buttons and fields on screen"]
    B --> C{"Found a matching button?"}
    C -- "Yes" --> D["Use its exact position"]
    C -- "No" --> E["Take a screenshot and ask a<br/>vision AI where the button is"]
    E --> D
    D --> F["Move the mouse and click"]
    F --> G["Compare the screen before and after"]
    G --> H{"Did anything change?"}
    H -- "Yes" --> OK["Verified ✓"]
    H -- "No" --> NO["Tell the AI: no visible change"]
```

Positions are given on a simple 0–1000 grid (0,0 = top-left, 1000,1000 = bottom-right), so they work on any screen size and scaling.

---

## Folder structure

```
omnidesk-6/
├── backend/                 ← the Python program that does all the work
│   ├── core/                ← the manager, the message system, settings, emergency stop
│   ├── l1_io/               ← layer 1: talking to you (voice, Telegram, dictation)
│   ├── l2_perception/       ← layer 2: seeing the screen
│   ├── l3_reasoning/        ← layer 3: talking to AI models
│   ├── l4_memory/           ← layer 4: remembering tasks and skills
│   ├── l5_execution/        ← layer 5: the tools that act on your PC
│   ├── l6_verification/     ← layer 6: permission checks and double-checking results
│   ├── api/                 ← the link between the backend and the desktop app
│   ├── cli.py               ← all terminal commands (python -m backend.cli …)
│   └── runtime.py           ← builds and connects every part at start-up
├── frontend/                ← the desktop app you see
│   ├── src/                 ← the app's screens and buttons (React + TypeScript)
│   ├── src-tauri/           ← turns the web page into a real Windows app (Rust)
│   └── e2e/                 ← automatic tests that click through the real app
├── config/
│   └── models.toml          ← which AI models to use, in which order
├── scripts/                 ← small helper programs for demos and tests
├── tests/                   ← automatic checks for the backend
├── .env.example             ← template for your personal settings and keys
└── pyproject.toml           ← list of Python packages the project needs
```

| Folder | Why it exists |
|---|---|
| `backend/core` | Shared foundations every layer relies on: the manager, the message system, settings, the emergency stop. |
| `backend/l1_io` | Everything about input and output with a human: microphone, speaker, wake word, dictation, Telegram. |
| `backend/l2_perception` | Lets the agent "see": screenshots, the list of on-screen buttons, finding where to click. |
| `backend/l3_reasoning` | Talks to the AI services, switches between them, keeps keys safe, counts cost. |
| `backend/l4_memory` | A small database of past tasks, progress checkpoints and saved skills. |
| `backend/l5_execution` | The tools: files, web browser, commands, mouse and keyboard. |
| `backend/l6_verification` | Safety: permission rules, undo for deletions, "did it work?" checks, loop detection. |
| `backend/api` | A local web server the desktop app connects to. |
| `frontend` | The desktop app. |
| `config` | Settings you may edit by hand, without touching code. |
| `scripts` | Helper programs that are not part of the app itself. |
| `tests` | Automatic checks that prove each part works. |

---

## Every file explained

### Top level

| File | What it does | Why it matters |
|---|---|---|
| `README.md` | This guide. | First thing people read. |
| `.env.example` | Template listing every setting and key. Copy it to `.env` and fill it in. | Your keys and preferences live in `.env`, which is never uploaded to GitHub. |
| `.gitignore` | Tells Git which files never to upload (keys, caches, downloads). | Keeps secrets and junk out of the repository. |
| `pyproject.toml` | Project name, Python packages needed, and settings for the test and style tools. | `pip install -e .` reads it to install everything. |
| `config/models.toml` | The ordered list of AI models, with timeouts. | Change which AI is used without editing code. |

### `backend/` — start-up and commands

| File | What it does | Why it matters |
|---|---|---|
| `cli.py` | Every terminal command: `run`, `serve`, `voice`, `dictate`, `remote`, `key`, and more. Also loads your `.env`. | The front door to the whole backend. |
| `runtime.py` | Creates every part (database, AI connection, tools, safety checks) and wires them together; shuts them down cleanly. | One place that guarantees all parts are connected the same way every time. |

### `backend/core/` — foundations

| File | What it does | Why it matters |
|---|---|---|
| `orchestrator.py` | The manager. Loops: ask AI → check permission → run tool → check result → save progress, until done. Replays saved skills. | The heart of the agent. |
| `bus.py` | An internal message system. Parts announce what happened ("tool finished", "approval needed") and anyone interested hears it. Also saves every message. | Lets the app, voice, Telegram and logs all see the same live activity without being tied together. |
| `schemas.py` | Defines the exact shape of every message and record (task, tool call, result…). | Stops malformed data from spreading; catches mistakes early. |
| `settings.py` | Reads all settings from `.env` with safe defaults. | One place for every option. |
| `state.py` | Tracks the current mode, whether the agent is stopped, and all running jobs so they can be cancelled. | Makes "Stop" actually stop everything. |
| `kill_switch.py` | Registers the **Ctrl + Alt + Esc** emergency hotkey with Windows. | Works even when the app window is hidden. |
| `sandbox.py` | Checks that a file path is inside the workspace folder. | The workspace lock. |
| `winutil.py` | Small Windows helpers: copy/paste text, find which app is in front. | Needed for dictation and typing non-English text. |

### `backend/l1_io/` — talking to you

| File | What it does | Why it matters |
|---|---|---|
| `audio.py` | Reads the microphone, plays sound, and shares one microphone stream with several listeners. | Base of all voice features. |
| `vad.py` | Detects when someone is speaking and when they stopped. | Knows when your sentence is finished. |
| `wakeword.py` | Listens for "Hey Jarvis". | Voice only starts when you call it. |
| `stt.py` | Speech to text: Groq cloud (main) and Whisper on your PC (backup), raced against each other. | Accurate transcripts within about a second. |
| `tts.py` | Text to speech with the Kokoro voice (Piper as backup); speaks the first few words early. | Replies start quickly. |
| `voice_loop.py` | The full conversation loop: wake word → listen → transcribe → act → speak, with interrupting and follow-ups. | Turns the pieces into a voice assistant. |
| `voice_stack.py` | Builds the right voice parts from your settings. | One place that decides cloud vs offline. |
| `models.py` | Downloads the voice model files on first use. | Setup with one command (`voice-setup`). |
| `ducking.py` | Lowers other apps' volume while the agent speaks. | You can hear it over music. |
| `dictation.py` | Push-to-talk dictation: removes "um"/"uh", fixes punctuation, pastes into the active app. | Hands-free typing anywhere. |
| `channels.py` | A shared "remote control" hub: checks who is allowed, runs tasks, sends approval requests and replies. | Any remote channel (Telegram, others later) plugs into it. |
| `telegram_adapter.py` | The Telegram bot: text and voice messages, Allow/Deny buttons, screenshots after tasks. | Control your PC from your phone. |
| `ws_gateway.py` | A password-protected connection for other programs to control the agent. | Lets custom tools connect safely. |

### `backend/l2_perception/` — seeing the screen

| File | What it does | Why it matters |
|---|---|---|
| `geometry.py` | Converts between the 0–1000 grid and real screen pixels, including display scaling. | Clicks land in the right place on any monitor. |
| `screen_capture.py` | Takes fast screenshots and makes small "fingerprints" to compare them. | Used to see the screen and to detect changes. |
| `uia_tree.py` | Asks Windows for the list of buttons, boxes and labels on screen. | Exact, fast clicking without guessing from pictures. |
| `vision_grounder.py` | Sends a screenshot to a vision AI to find something that the button list doesn't have. | Works with apps that hide their buttons from Windows. |
| `grounding.py` | Tries the button list first and the vision AI second. | Best of both: fast when possible, still works otherwise. |

### `backend/l3_reasoning/` — talking to AI

| File | What it does | Why it matters |
|---|---|---|
| `gateway.py` | Sends the conversation to an AI model, streams its thinking, switches model on failure, and supports steering. | Every AI call goes through here. |
| `key_vault.py` | Stores keys in Windows Credential Manager (or reads them from `.env`) and hides them from logs. | Keys are never shown or leaked. |
| `usage_tracker.py` | Counts tokens and cost per task, per session and per day; enforces the budget. | The cost meter and spending limit. |
| `context_compactor.py` | When the conversation gets too long, summarises old parts and removes old screenshots. | Keeps long tasks within the AI's limits. |

### `backend/l4_memory/` — remembering

| File | What it does | Why it matters |
|---|---|---|
| `db.py` | Creates and upgrades the local database file. | Safe storage that survives restarts. |
| `session_db.py` | Saves each task, every step's progress, and edits made by steering. | Lets interrupted tasks resume and shows past runs in the app. |
| `skill_store.py` | Saves successful tasks as reusable recipes, with changeable parts (e.g. a file name). Finds them by meaning. | Repeated tasks run instantly without asking the AI. |
| `macro_recorder.py` | Records your own mouse and keyboard actions as a skill (refuses to save typed passwords). | Teach the agent by showing it. |

### `backend/l5_execution/` — tools that act

| File | What it does | Why it matters |
|---|---|---|
| `mcp_files.py` | File tools: list, read, search, write, append, make folder, move, copy, delete. | Most everyday tasks. |
| `mcp_shell.py` | Runs a command in the workspace, blocking dangerous ones. | Power tasks, always treated as high risk. |
| `mcp_browser.py` | Controls a web browser: open pages, read text, click, fill forms, download files. | Web tasks. |
| `mcp_desktop.py` | Mouse, keyboard and screen tools for any Windows app. | Lets it use apps that have no other way in. |
| `mcp_manager.py` | Keeps the list of all tools, runs them, and switches tool groups on or off. | One place where every step is executed and recorded. |
| `common.py` | Shared helpers for the tools (risk labels, workspace paths). | Keeps all tools consistent. |

### `backend/l6_verification/` — checking

| File | What it does | Why it matters |
|---|---|---|
| `permission_gate.py` | The mode × risk table; asks you when needed; denies after 60 seconds. | The Allow/Deny cards. |
| `state_verifier.py` | Compares the screen before and after a desktop action. | The **Verified ✓** for clicks and typing. |
| `loop_detector.py` | Spots the agent repeating itself and stops the task. | Prevents endless loops and wasted cost. |
| `undo_staging.py` | Moves deleted files to `.omnidesk_trash` and can restore them, checking nothing was altered. | Mistakes can be undone. |

### `backend/api/` — the link to the desktop app

| File | What it does | Why it matters |
|---|---|---|
| `server.py` | Local web server on `127.0.0.1:8765`. Streams live activity to the app and receives your messages, approvals, steering, mode and model changes. Only accepts the app itself, not random websites. | The app has no logic of its own; everything goes through here. |
| `voice.py` | Starts and stops the voice assistant when you press the microphone button in the app. | Voice from inside the app. |

### `frontend/` — the desktop app

| File | What it does |
|---|---|
| `package.json` / `package-lock.json` | The app's list of JavaScript packages and its commands (`npm run tauri dev`, `npm test`, …). |
| `index.html` | The empty page the app is drawn into. |
| `vite.config.ts` | Settings for the tool that builds the app and for the unit tests. |
| `tsconfig.json` | Settings for TypeScript's error checking. |
| `playwright.config.ts` | Starts a test backend and the app, then runs the click-through tests. |
| `README.md` | Short instructions for the app alone. |
| `e2e/approval.spec.ts` | Real-browser tests: approval → Verified ✓ → token count; Deny; steering. |
| `src/main.tsx` | Starts the app; shows the mini-bar instead when opened as the HUD window. |
| `src/App.tsx` | The main layout: sidebar, chat, message bar, side drawer, settings. |
| `src/index.css` | Colours, fonts and text styles (dark theme, purple-blue accents). |
| `src/components/Sidebar.tsx` | Past tasks, saved skills (with delete) and on/off switches for tool groups. |
| `src/components/ChatStream.tsx` | The conversation: your messages, answers, thinking blocks and step cards. |
| `src/components/ActionCard.tsx` | One step: tool name, risk level, status, details, Allow/Deny with countdown. |
| `src/components/ThinkingBlock.tsx` | The AI's live thinking, with "Steer from here". |
| `src/components/ComposerBar.tsx` | Message box, mode pill, model drop-down, voice button, cost meter, Send/Stop. |
| `src/components/ArtifactDrawer.tsx` | Right-hand panel: live view of your screen and the output of each step. |
| `src/components/SettingsVault.tsx` | Settings window: save/remove keys, paid models on/off, mini-bar on/off. |
| `src/components/FloatingHUD.tsx` | The always-on-top mini-bar. |
| `src/components/ui.tsx` | Shared small pieces: colours per mode and status, badges, buttons. |
| `src/hooks/useAgentSocket.ts` | Keeps the live connection to the backend and reconnects automatically. |
| `src/lib/store.ts` | Turns the stream of backend messages into what is shown on screen. |
| `src/lib/protocol.ts` | The exact message formats shared with the backend. |
| `src/lib/api.ts` | Requests for lists: past tasks, skills, tools, models, keys. |
| `src/lib/config.ts` | Where the backend is (`http://127.0.0.1:8765` by default). |
| `src/lib/hud.ts` | Shows or hides the mini-bar window. |
| `src/lib/runView.ts` | Rebuilds a past task's conversation for viewing. |
| `src/**/*.test.ts(x)`, `src/test/*` | Unit tests and their shared test helpers. |
| `src-tauri/tauri.conf.json` | App name, window sizes, the mini-bar window, security rules. |
| `src-tauri/src/lib.rs` | Starts the Python backend automatically when the app opens and stops it when the app closes. |
| `src-tauri/src/main.rs` | Program entry point. |
| `src-tauri/Cargo.toml`, `build.rs` | Rust build settings. |
| `src-tauri/capabilities/default.json` | What the app windows are allowed to do (show/hide/move the mini-bar). |
| `src-tauri/icons/` | App icons. |

### `scripts/` and `tests/`

| File | What it does |
|---|---|
| `scripts/demo_stage1.py` | Small demo of the message system and emergency stop. |
| `scripts/e2e_server.py` | A backend with a scripted fake AI, used by the app's click-through tests. |
| `tests/test_stageN_*.py` | Automatic checks for each build stage (0 = database … 8 = app server). |
| `tests/*_fakes.py` | Pretend AI models, desktops and voices, so tests run without internet or a real screen. |

---

## Setup and launch

### 1. Install the required programs (once)

| Program | Why | How |
|---|---|---|
| Windows 10 or 11 | The desktop tools use Windows features. | — |
| Python 3.11 or newer | Runs the backend. | python.org |
| Node.js 22.12 or newer | Builds the app. | `winget install OpenJS.NodeJS.LTS` |
| Rust | Builds the app window. | `winget install Rustlang.Rustup` |
| Visual Studio C++ Build Tools | Needed by Rust on Windows. | `winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"` |

Close and reopen your terminal (or VS Code) after installing so the new programs are found.

### 2. Get the code and install packages (once)

```bat
git clone https://github.com/Rishith01/Agent_Desktop.git
cd Agent_Desktop
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
playwright install chromium
python -m backend.cli voice-setup
cd frontend
npm install
cd ..
```

`voice-setup` downloads the voice models (only needed for voice features).

### 3. Add your settings and keys

```bat
copy .env.example .env
```

Open `.env` and fill in at least one free key:

| Key in `.env` | Where to get it (free) |
|---|---|
| `GEMINI_API_KEY` | aistudio.google.com |
| `GROQ_API_KEY` | console.groq.com (also used for fast speech-to-text) |
| `OPENROUTER_API_KEY` | openrouter.ai |
| `TELEGRAM_BOT_TOKEN` | Message **@BotFather** on Telegram (optional) |
| `OMNIDESK_TELEGRAM_ALLOWED_USERS` | Your Telegram user ID — only these people can control the bot |

Keys can also be saved in Windows Credential Manager instead: `python -m backend.cli key set gemini`. A saved key takes priority over `.env`.

### 4. Launch

**Option A — every time, from a terminal:**

```bat
cd Agent_Desktop
.venv\Scripts\activate
cd frontend
npm run tauri dev
```

**Option B — install it like a normal app (build once):**

```bat
cd Agent_Desktop\frontend
npm run tauri build
```

Then run the installer in `frontend\src-tauri\target\release\bundle\nsis\`. Afterwards open **OmniDesk** from the Start menu. Keep the project folder where it is — the app starts the backend from it.

Either way, the app starts the backend automatically. When the top-left says **Ready**, type a task. If Telegram is set up in `.env`, the bot is active whenever the app is open.

```mermaid
flowchart TB
    Open["You open the OmniDesk app"] --> Win["The app window starts"]
    Win --> Check{"Is the backend<br/>already running?"}
    Check -- "No" --> Start["The app starts the backend for you,<br/>using the project's .venv and .env"]
    Check -- "Yes" --> Connect
    Start --> Connect["App connects — top-left shows Ready"]
    Start --> TGon["Telegram bot starts too,<br/>if it is set up in .env"]
    Connect --> Use["Type a task"]
```

---

## Command list

Run these from the project folder with the virtual environment active (`.venv\Scripts\activate`).

| Command | What it does |
|---|---|
| `python -m backend.cli serve` | Start the backend for the app (the app normally does this for you). Add `--no-telegram` to skip Telegram. |
| `python -m backend.cli run "your task"` | Do one task in the terminal, without the app. |
| `python -m backend.cli resume` | Continue the last interrupted task. |
| `python -m backend.cli runs --all` | List past tasks. |
| `python -m backend.cli skills` | List saved skills (`--forget <id>` to delete one). |
| `python -m backend.cli key set\|list\|delete <provider>` | Manage saved keys. |
| `python -m backend.cli voice` | Talk to the agent ("Hey Jarvis…"). `--no-wake` to skip the wake word. |
| `python -m backend.cli dictate` | Hold **Ctrl + Alt + Space**, speak, release — text is typed into the active app. |
| `python -m backend.cli remote` | Telegram control without the app. `--ws` adds the password-protected connection on port 8766. |
| `python -m backend.cli record "goal"` | Record your own actions as a skill. |
| `python -m backend.cli voice-setup` | Download voice models. |
| `python -m backend.cli voice-bench` | Measure voice speed on your PC. |

Options for `run`, `resume`, `serve`, `remote`: `--mode manual|auto|autonomous`, `--yes` (approve everything), `--quiet` (hide thinking), `--no-desktop` (no mouse/keyboard tools), `--headful` (show the browser window), `--no-hotkey` (don't register Ctrl+Alt+Esc).

---

## Where your data lives

| Location | Contents |
|---|---|
| `C:\Users\<you>\OmniDesk_Workspace` | The only folder the agent may change. |
| `…\OmniDesk_Workspace\.omnidesk_trash` | Deleted files, restorable. |
| `C:\Users\<you>\.omnidesk` | Database (tasks, checkpoints, skills, activity), voice models. |
| Windows Credential Manager | Keys saved with `key set` or the app's Settings. |
| `.env` in the project folder | Your settings and keys (never uploaded). |
| `%TEMP%\omnidesk-backend.log` | Backend log when started by the app. |

Change the first two with `OMNIDESK_WORKSPACE_ROOT` and `OMNIDESK_DATA_DIR` in `.env`.

---

## Running the tests

```bat
ruff check .
python -m pytest
cd frontend
npm test
npm run e2e
```

| Command | Checks |
|---|---|
| `ruff check .` | Python code style and common mistakes. |
| `python -m pytest` | Every backend part, using fake AI models, so no internet or keys are needed. |
| `npm test` | The app's screens and logic. |
| `npm run e2e` | Clicks through the real app against a test backend (run `npx playwright install chromium` once first). |

---

## Troubleshooting

| You see | Fix |
|---|---|
| **Backend offline** in the app | Open `%TEMP%\omnidesk-backend.log` for the reason. Check `.venv` exists and `pip install -e ".[dev]"` was run. |
| **Invalid API Key** in the log | Fix the key in `.env`. If `python -m backend.cli key list` shows it as set, a saved key is overriding `.env`: `python -m backend.cli key delete <provider>`. |
| A task waits ~25 s then continues | The first AI model did not answer; it moved to the next one. Check that model's key and your internet. |
| `model … not found` for Ollama | Optional offline model not downloaded: `ollama pull qwen3.5:4b`, or ignore it. |
| `cargo` not recognised | Rust was installed after the terminal opened — restart VS Code / the terminal. |
| `npm` errors about "engine" or "native binding" | Node.js is too old. Install 22.12+, then delete `frontend\node_modules` and `frontend\package-lock.json` and run `npm install` again. |
| Telegram bot ignores you | Your user ID is not in `OMNIDESK_TELEGRAM_ALLOWED_USERS`. The log shows the ID it dropped. |
| Need to stop everything now | **Ctrl + Alt + Esc**. Then press **Resume** in the app to continue. |
