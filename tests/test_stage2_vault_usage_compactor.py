from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import SecretStr

from backend.core.bus import EventBus
from backend.core.schemas import EventType, ModelUsage
from backend.l3_reasoning.context_compactor import (
    IMAGE_PLACEHOLDER,
    SUMMARY_PREFIX,
    ContextCompactor,
    image_fingerprint,
)
from backend.l3_reasoning.key_vault import KeyVault, KeyVaultError, redact
from backend.l3_reasoning.usage_tracker import BudgetExceededError, UsageTracker
from backend.l4_memory.db import Database
from tests.llm_fakes import BrokenKeyring, MemoryKeyring

SECRET = "AIzaSyFAKE-vault-0123456789abcdefghij"


def test_vault_keyring_beats_env_and_values_stay_secret():
    ring = MemoryKeyring({"gemini": SECRET})
    vault = KeyVault(backend=ring, env={"GEMINI_API_KEY": "env-value-123456", "GROQ_API_KEY": "g"})
    key = vault.get("Gemini")
    assert isinstance(key, SecretStr)
    assert key.get_secret_value() == SECRET
    assert SECRET not in repr(key) and SECRET not in str(key)
    assert vault.get("groq").get_secret_value() == "g"
    assert vault.get("openai") is None
    assert vault.has("gemini") and not vault.has("anthropic")

    vault.set("anthropic", SecretStr("  sk-ant-new-key-0123456789  "))
    assert ring.data[("omnidesk", "anthropic")] == "sk-ant-new-key-0123456789"
    assert vault.delete("anthropic") is True
    assert vault.delete("anthropic") is False
    with pytest.raises(ValueError):
        vault.set("gemini", "   ")
    with pytest.raises(ValueError):
        vault.get("../etc")


def test_vault_survives_missing_keyring_without_leaking():
    vault = KeyVault(backend=BrokenKeyring(), env={"OPENROUTER_API_KEY": "sk-or-env-0123456789ab"})
    assert vault.get("openrouter").get_secret_value() == "sk-or-env-0123456789ab"
    with pytest.raises(KeyVaultError) as info:
        vault.set("gemini", SECRET)
    assert SECRET not in str(info.value)
    assert info.value.__context__ is None


def test_redaction_patterns():
    vault = KeyVault(backend=MemoryKeyring({"custom": "plain-secret-value"}), env={})
    vault.get("custom")
    text = (
        "custom plain-secret-value; url ?key=AIzaSyABCDEFGHIJKLMNOPQRSTUVWX&alt=sse "
        "Authorization: Bearer abc.def.ghijklmnop sk-proj-ABCDEFGHIJKLMNOP gsk_ABCDEFGHIJKLMNOPQR "
        '{"api_key": "zzzzzzzzzzzz"}'
    )
    cleaned = vault.redact(text)
    for leaked in (
        "plain-secret-value",
        "AIzaSyABCDEFGHIJKLMNOPQRSTUVWX",
        "abc.def.ghijklmnop",
        "sk-proj-ABCDEFGHIJKLMNOP",
        "gsk_ABCDEFGHIJKLMNOPQR",
        "zzzzzzzzzzzz",
    ):
        assert leaked not in cleaned
    assert "alt=sse" in cleaned
    assert redact("nothing secret here") == "nothing secret here"


@pytest.fixture
async def db(tmp_path):
    async with Database(tmp_path / "usage.db") as database:
        yield database


def usage(cost: float, p: int = 10, c: int = 5) -> ModelUsage:
    return ModelUsage(provider="x", model="m", prompt_tokens=p, completion_tokens=c, cost_usd=cost)


async def test_tracker_records_publishes_and_totals(db):
    async with EventBus() as bus:
        seen = []
        bus.subscribe(seen.append, EventType.USAGE_RECORDED, EventType.BUDGET_EXCEEDED)
        sid = await db.create_session()
        tracker = UsageTracker(db, bus=bus, daily_budget_usd=0.01)

        await tracker.record(usage(0.004), session_id=sid)
        await tracker.record(usage(0.004, p=1, c=1))
        await tracker.ensure_within_budget()
        with pytest.raises(BudgetExceededError):
            await tracker.ensure_within_budget(estimated_cost_usd=0.003)
        assert await tracker.remaining_today() == pytest.approx(0.002)

        await tracker.record(usage(0.003))
        await tracker.record(usage(0.0))
        with pytest.raises(BudgetExceededError):
            await tracker.ensure_within_budget()

        totals = await tracker.totals()
        assert (totals.calls, totals.prompt_tokens, totals.completion_tokens) == (4, 31, 16)
        assert totals.cost_usd == pytest.approx(0.011)
        assert (await tracker.totals(session_id=sid)).calls == 1
        await bus.wait_idle()
        kinds = [e.type for e in seen]
        assert kinds.count(EventType.USAGE_RECORDED) == 4
        assert kinds.count(EventType.BUDGET_EXCEEDED) == 1


async def test_budget_resets_at_local_midnight(db):
    ist = timezone(timedelta(hours=5, minutes=30))
    now = {"t": datetime(2026, 12, 5, 18, 25, tzinfo=UTC)}
    tracker = UsageTracker(db, daily_budget_usd=0.01, tz=ist, clock=lambda: now["t"])
    assert tracker.day_start() == datetime(2026, 12, 4, 18, 30, tzinfo=UTC)

    async with db.write() as conn:
        await conn.execute(
            "INSERT INTO usage_ledger(provider, model, prompt_tokens, completion_tokens, cost_usd, "
            "created_at) VALUES ('x', 'm', 1, 1, 0.02, ?)",
            ((now["t"] - timedelta(minutes=10)).isoformat(),),
        )
    with pytest.raises(BudgetExceededError):
        await tracker.ensure_within_budget()

    now["t"] = datetime(2026, 12, 5, 18, 31, tzinfo=UTC)
    assert await tracker.spent_today() == 0
    await tracker.ensure_within_budget()


async def test_no_budget_means_no_cap(db):
    tracker = UsageTracker(db)
    await tracker.record(usage(5.0))
    await tracker.ensure_within_budget(estimated_cost_usd=100)
    assert await tracker.remaining_today() is None
    with pytest.raises(ValueError):
        UsageTracker(db, daily_budget_usd=-1)


def img(n: int) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{'A' * 50}{n}"}}


def test_strip_images_keeps_latest_and_drops_verified():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "look"}, img(1)]},
        {"role": "assistant", "content": "clicked"},
        {"role": "user", "content": [img(2), {"type": "text", "text": "after"}]},
        {"role": "user", "content": [img(3)]},
    ]
    compactor = ContextCompactor(keep_images=2)
    out = compactor.strip_images(messages)
    assert out[0]["content"][1] == {
        "type": "text",
        "text": IMAGE_PLACEHOLDER.format(reason="stale"),
    }
    assert out[2]["content"][0] == img(2)
    assert out[3]["content"][0] == img(3)
    assert messages[0]["content"][1] == img(1)

    verified = {image_fingerprint(img(3)["image_url"]["url"])}
    out = compactor.strip_images(messages, verified=verified)
    assert out[3]["content"][0]["text"] == IMAGE_PLACEHOLDER.format(reason="verified")
    assert out[2]["content"][0] == img(2)
    none_kept = ContextCompactor(keep_images=0).strip_images(messages)
    assert all(
        part.get("type") == "text"
        for m in none_kept
        if isinstance(m["content"], list)
        for part in m["content"]
    )


async def test_compact_summarizes_old_turns_and_keeps_tool_pairs():
    summarized: list[list[dict]] = []

    async def summarize(old):
        summarized.append(old)
        return "user wanted a report; agent read 3 files"

    messages = [{"role": "system", "content": "you are omnidesk"}]
    for i in range(10):
        messages.append({"role": "user", "content": f"turn {i} " + "x" * 400})
        messages.append({"role": "assistant", "content": f"reply {i} " + "y" * 400})
    messages += [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "t1"}]},
        {"role": "tool", "tool_call_id": "t1", "content": "file contents"},
        {"role": "tool", "tool_call_id": "t1", "content": "more"},
    ]
    compactor = ContextCompactor(summarize, max_tokens=500, keep_recent=2)
    out = await compactor.compact(messages)

    assert out[0] == messages[0]
    assert out[1]["content"] == SUMMARY_PREFIX + "user wanted a report; agent read 3 files"
    assert out[2]["tool_calls"] == [{"id": "t1"}]
    assert [m["role"] for m in out[3:]] == ["tool", "tool"]
    assert len(summarized[0]) == 20
    assert compactor.estimate(out) < compactor.estimate(messages)


async def test_compact_noop_under_budget():
    async def summarize(old):
        raise AssertionError("should not summarize")

    messages = [{"role": "user", "content": "short"}]
    assert await ContextCompactor(summarize).compact(messages) == messages
