import asyncio
import math

import pytest

from backend.cli import main
from backend.core.schemas import ToolCall, ToolResult
from backend.l2_perception.geometry import Rect, ScreenGeometry
from backend.l4_memory.db import Database
from backend.l4_memory.macro_recorder import MacroRecorder, RawEvent, SecretInRecordingError
from backend.l4_memory.session_db import SessionDB, strip_images
from backend.l4_memory.skill_store import HashingEmbedder, Skill, SkillStore, templatize
from tests.desktop_fakes import element
from tests.orchestrator_fakes import ScriptedPlanner, call, final

WRITE = [{"tool": "files_write", "arguments": {"path": "notes/report.txt", "content": "hi there"}}]


def test_templatize_slots_paths_and_escaping():
    template, slots, steps = templatize("Write hi there into report.txt {draft}", WRITE)
    assert template == "Write {p0} into {p1} {{draft}}"
    assert slots == ("p0", "p1")
    assert steps[0]["arguments"] == {"path": "notes/{p1}", "content": "{p0}"}
    skill = Skill("s", template, slots, steps)
    values = skill.extract("write  good {morning}  into plan.md {draft}")
    assert values == {"p0": "good {morning}", "p1": "plan.md"}
    rendered = skill.render(values)
    assert rendered[0]["arguments"] == {"path": "notes/plan.md", "content": "good {morning}"}
    assert skill.extract("Write x into y.md") is None


@pytest.mark.parametrize(
    ("goal", "steps"),
    [
        ("hi there", WRITE),
        ("copy a.txt b.txt", [{"tool": "t", "arguments": {"src": "a.txt", "dst": "b.txt"}}]),
    ],
)
def test_templatize_rejects_ambiguous(goal, steps):
    assert templatize(goal, steps) is None


def test_templatize_respects_word_boundaries_and_repeats():
    steps = [
        {"tool": "files_copy", "arguments": {"src": "data.csv", "dst": "backup/data.csv"}},
        {"tool": "files_write", "arguments": {"path": "log.txt", "content": "copied data.csv"}},
    ]
    template, _, out = templatize("Back up data.csv and note it in log.txt", steps)
    assert template == "Back up {p0} and note it in {p1}"
    assert out[0]["arguments"] == {"src": "{p0}", "dst": "backup/{p0}"}
    assert out[1]["arguments"] == {"path": "{p1}", "content": "copied {p0}"}
    no_partial = templatize("Open the editor", [{"tool": "t", "arguments": {"app": "edit"}}])
    assert no_partial is not None and no_partial[1] == ()


async def test_hashing_embedder_is_normalised_and_similar_for_similar_text():
    emb = HashingEmbedder()
    a, b, c = await emb.embed(
        [
            "Create a file named p0 containing p1",
            "create a file named todo.md containing milk",
            "Send an email to my manager",
        ],
        kind="document",
    )
    assert math.isclose(sum(x * x for x in a), 1.0, rel_tol=1e-6)
    cos = lambda u, v: sum(x * y for x, y in zip(u, v, strict=True))  # noqa: E731
    assert cos(a, b) > cos(a, c)


async def test_skill_store_persistence_disable_and_forget(tmp_path):
    async with Database(tmp_path / "s.db") as db:
        store = SkillStore(db, path=tmp_path / "chroma")
        await store.start()
        skill = await store.learn("Write hi there into report.txt", WRITE)
        again = await store.learn("Write hi there into report.txt", WRITE)
        assert again.id == skill.id and len(await store.all()) == 1
        assert (await store.match("Write bye into notes.md")).params == {
            "p0": "bye",
            "p1": "notes.md",
        }
        assert await store.match("Delete my files") is None

        fresh = SkillStore(db, path=tmp_path / "chroma")
        await fresh.start()
        assert (await fresh.match("write ok into a.md")).skill.id == skill.id

        for _ in range(2):
            await fresh.record_use(skill.id, ok=False)
        assert not (await fresh.get(skill.id)).enabled
        assert await fresh.match("write ok into a.md") is None
        await fresh.learn("Write hi there into report.txt", WRITE)
        assert (await fresh.get(skill.id)).enabled

        other_embedder = SkillStore(db, path=tmp_path / "chroma", embedder=HashingEmbedder(dim=128))
        await other_embedder.start()
        assert (await other_embedder.match("write ok into a.md")).skill.id == skill.id

        assert await fresh.forget(skill.id) is True
        assert await fresh.all() == []
        assert await fresh.learn("x", []) is None


def test_strip_images():
    data = "data:image/png;base64," + "Q" * 100
    text = f'{{"png_base64": "{"Z" * 100}", "u": "{data}"}}'
    out = strip_images(text)
    assert "Z" * 100 not in out and "Q" * 100 not in out
    assert "[image omitted]" in out and '"png_base64": "[omitted]"' in out


async def test_session_db_guards(tmp_path):
    async with Database(tmp_path / "s.db") as db:
        sessions = SessionDB(db)
        run_id = await sessions.create_run("g", context=[])
        result = ToolResult(call_id="c", ok=True, output=1, duration_ms=1)
        with pytest.raises(LookupError):
            await sessions.step_done(run_id, 1, result, [])
        call_obj = ToolCall(name="files_list", risk_tier=0)
        await sessions.step_started(run_id, 1, call_obj)
        with pytest.raises(Exception, match="UNIQUE"):
            await sessions.step_started(run_id, 1, call_obj)
        await sessions.finish_run(run_id, "completed", result_text="ok")
        assert (await sessions.get_run(run_id)).result_text == "ok"
        assert await sessions.interrupted_runs() == []
        assert await sessions.get_run("nope") is None


G = ScreenGeometry(1920, 1080)
FIELD = element("File name", Rect(100, 100, 400, 120), "EditControl")
SAVE = element("Save", Rect(500, 500, 560, 530))
PASSWORD = element("Password", Rect(100, 200, 400, 220), "EditControl", is_password=True)


def recorder_for(elements):
    async def resolve(x, y):
        return next((e for e in elements if e.rect.contains(x, y)), None)

    return MacroRecorder(geometry=lambda: G, resolver=resolve)


def keys(text):
    return [RawEvent(kind="key", char=ch) for ch in text]


async def test_recorder_builds_steps_from_demonstration():
    rec = recorder_for([FIELD, SAVE])
    await rec.start()
    events = [
        RawEvent(kind="click", x=150, y=110, at=1.0),
        *keys("report.docx"),
        RawEvent(kind="key", key="backspace"),
        *keys("x"),
        RawEvent(kind="key", key="enter"),
        RawEvent(kind="click", x=520, y=510, at=5.0),
        RawEvent(kind="click", x=520, y=510, at=5.2),
        RawEvent(kind="click", x=1900, y=1000, button="right", at=9.0),
        RawEvent(kind="key", key="s", modifiers=frozenset({"ctrl"})),
        RawEvent(kind="key", key="esc", modifiers=frozenset({"ctrl", "alt"})),
        RawEvent(kind="key", key="tab"),
    ]
    for event in events:
        rec.feed(event)
    steps = await rec.stop()
    nx, ny = G.to_norm(1900, 1000)
    assert steps == [
        {
            "tool": "desktop_click",
            "arguments": {"target": "File name", "control_type": "EditControl"},
        },
        {"tool": "desktop_type", "arguments": {"text": "report.docx", "press_enter": True}},
        {
            "tool": "desktop_click",
            "arguments": {"target": "Save", "control_type": "ButtonControl", "double": True},
        },
        {"tool": "desktop_click", "arguments": {"x": nx, "y": ny, "button": "right"}},
        {"tool": "desktop_hotkey", "arguments": {"keys": ["ctrl", "s"]}},
        {"tool": "desktop_hotkey", "arguments": {"keys": ["tab"]}},
    ]


async def test_recorder_stop_combo_and_save_as_skill(tmp_path):
    rec = recorder_for([FIELD, SAVE])
    await rec.start()
    for event in [RawEvent(kind="click", x=150, y=110), *keys("q3-report.docx")]:
        rec.feed(event)
    rec.feed(RawEvent(kind="key", key="r", modifiers=frozenset({"ctrl", "alt"})))
    await asyncio.wait_for(rec.wait_stop_requested(), 1)
    steps = await rec.stop()
    assert [s["tool"] for s in steps] == ["desktop_click", "desktop_type"]
    async with Database(tmp_path / "s.db") as db:
        store = SkillStore(db, path=tmp_path / "chroma")
        await store.start()
        skill = await rec.save("Save the report as q3-report.docx", store)
        assert skill.source == "recorded"
        assert skill.goal_template == "Save the report as {p0}"
        match = await store.match("save the report as annual.docx")
        assert match.steps[1]["arguments"]["text"] == "annual.docx"
        assert match.steps[0]["arguments"]["target"] == "File name"


async def test_recorder_refuses_to_save_passwords(tmp_path):
    rec = recorder_for([PASSWORD])
    await rec.start()
    for event in [RawEvent(kind="click", x=150, y=210), *keys("hunter2")]:
        rec.feed(event)
    steps = await rec.stop()
    assert "hunter2" not in str(steps)
    assert rec.contains_secret
    async with Database(tmp_path / "s.db") as db:
        store = SkillStore(db, path=tmp_path / "chroma")
        await store.start()
        with pytest.raises(SecretInRecordingError):
            await rec.save("Log in", store)
        assert await store.all() == []


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    monkeypatch.setenv("OMNIDESK_WORKSPACE_ROOT", str(tmp_path / "ws"))
    monkeypatch.setenv("OMNIDESK_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("OMNIDESK_EMBEDDER", "hash")
    monkeypatch.setenv("OMNIDESK_DEFAULT_MODE", "auto")
    monkeypatch.setenv("OMNIDESK_REASONING", "step")
    return tmp_path


FLAGS = ["--no-desktop", "--no-hotkey", "--quiet"]


def test_cli_end_to_end_with_approval(cli_env, capsys):
    planner = ScriptedPlanner(
        call("files_write", path="hello.txt", content="hi"),
        call("files_delete", path="hello.txt"),
        final("Created and removed hello.txt."),
    )
    code = main(
        ["run", "Create hello.txt containing hi then delete it", "--yes", *FLAGS], gateway=planner
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "-> files_write" in out and "approved automatically" in out
    assert "[completed] Created and removed hello.txt." in out
    assert "planner calls: 3" in out
    assert not (cli_env / "ws" / "hello.txt").exists()

    assert main(["runs", "--all"]) == 0
    listing = capsys.readouterr().out
    assert "completed" in listing and "Create hello.txt" in listing
    run_id = listing.split()[0]
    assert main(["runs", "--steps", run_id]) == 0
    steps = capsys.readouterr().out
    assert "step 1" in steps and "files_delete" in steps

    assert main(["skills"]) == 0
    assert "{p0}" in capsys.readouterr().out

    assert main(["resume", *FLAGS], gateway=ScriptedPlanner()) == 0
    assert "Nothing to resume." in capsys.readouterr().out


def test_cli_key_list_never_prints_keys(cli_env, capsys, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_THISISSECRET0123456789")
    assert main(["key", "list"]) == 0
    out = capsys.readouterr().out
    assert "groq" in out and "set" in out
    assert "gsk_THISISSECRET" not in out
