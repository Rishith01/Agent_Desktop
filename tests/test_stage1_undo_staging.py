import json
import os
import stat
from pathlib import Path

import pytest

from backend.core.sandbox import SandboxViolation
from backend.l6_verification.undo_staging import (
    TRASH_DIRNAME,
    UndoError,
    UndoIntegrityError,
    UndoStaging,
)


@pytest.fixture
def ws(tmp_path) -> Path:
    root = tmp_path / "OmniDesk_Workspace"
    root.mkdir()
    return root


@pytest.fixture
def undo(ws) -> UndoStaging:
    return UndoStaging(ws)


def snapshot(root: Path) -> dict[str, bytes | None]:
    out: dict[str, bytes | None] = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if rel.split("/")[0] == TRASH_DIRNAME:
            continue
        out[rel] = p.read_bytes() if p.is_file() else None
    return out


def test_modified_binary_file_restored_byte_for_byte(undo, ws):
    target = ws / "data" / "blob.bin"
    target.parent.mkdir()
    original = os.urandom(3 * 1024 * 1024 + 17)
    target.write_bytes(original)
    os.utime(target, (1_600_000_000, 1_600_000_000))

    entry = undo.stage("data/blob.bin", operation="write")
    target.write_bytes(b"clobbered")
    undo.rollback(entry.id)

    assert target.read_bytes() == original
    assert int(target.stat().st_mtime) == 1_600_000_000
    assert undo.entries() == []
    assert not (undo.trash / entry.id).exists()


def test_deleted_file_restored(undo, ws):
    (ws / "a.txt").write_bytes(b"hello\r\nworld\x00")
    entry = undo.stage(ws / "a.txt", operation="delete")
    (ws / "a.txt").unlink()
    undo.rollback(entry.id)
    assert (ws / "a.txt").read_bytes() == b"hello\r\nworld\x00"


def test_created_file_removed_on_rollback(undo, ws):
    entry = undo.stage("new/file.txt", operation="create")
    assert entry.kind == "absent"
    (ws / "new").mkdir()
    (ws / "new" / "file.txt").write_text("x")
    undo.rollback(entry.id)
    assert not (ws / "new" / "file.txt").exists()


def test_deleted_directory_tree_restored(undo, ws):
    import shutil

    project = ws / "project"
    (project / "src" / "deep").mkdir(parents=True)
    (project / "empty").mkdir()
    (project / "src" / "main.py").write_text("print('hi')\n")
    (project / "src" / "deep" / "data.bin").write_bytes(os.urandom(4096))
    before = snapshot(ws)

    entry = undo.stage("project", operation="delete")
    assert entry.kind == "dir"
    shutil.rmtree(project)
    undo.rollback(entry.id)
    assert snapshot(ws) == before


def test_type_swaps_are_reversible(undo, ws):
    (ws / "thing").write_text("i am a file")
    entry = undo.stage("thing", operation="replace")
    (ws / "thing").unlink()
    (ws / "thing").mkdir()
    (ws / "thing" / "inner.txt").write_text("now a dir")
    undo.rollback(entry.id)
    assert (ws / "thing").read_text() == "i am a file"

    (ws / "folder").mkdir()
    (ws / "folder" / "x.txt").write_text("x")
    entry = undo.stage("folder", operation="replace")
    import shutil

    shutil.rmtree(ws / "folder")
    (ws / "folder").write_text("now a file")
    undo.rollback(entry.id)
    assert (ws / "folder" / "x.txt").read_text() == "x"


def test_rollback_action_reverts_steps_in_reverse(undo, ws):
    f = ws / "doc.txt"
    f.write_text("v1")
    for version in ("v2", "v3", "v4"):
        undo.stage("doc.txt", operation="write", action_id="act-1")
        f.write_text(version)
    undo.stage("other.txt", operation="create", action_id="act-1")
    (ws / "other.txt").write_text("side effect")
    undo.stage("doc.txt", operation="write", action_id="act-2")

    reverted = undo.rollback_action("act-1")
    assert len(reverted) == 4
    assert f.read_text() == "v1"
    assert not (ws / "other.txt").exists()
    assert [e.action_id for e in undo.entries()] == ["act-2"]
    with pytest.raises(UndoError):
        undo.rollback_action("act-1")


def test_rollback_last(undo, ws):
    f = ws / "n.txt"
    f.write_text("0")
    for i in range(1, 4):
        undo.stage("n.txt", operation="write")
        f.write_text(str(i))
    undo.rollback_last(2)
    assert f.read_text() == "1"
    assert len(undo.entries()) == 1


def test_entry_ids_strictly_increase(undo, ws):
    ids = [undo.stage(f"f{i}.txt", operation="create").id for i in range(50)]
    assert ids == sorted(ids)
    assert len(set(ids)) == 50


def test_rolling_eviction_by_count(ws):
    undo = UndoStaging(ws, max_entries=3)
    f = ws / "c.txt"
    f.write_text("start")
    ids = []
    for i in range(5):
        ids.append(undo.stage("c.txt", operation="write").id)
        f.write_text(str(i))
    assert [e.id for e in undo.entries()] == ids[-3:]
    for evicted in ids[:2]:
        assert not (undo.trash / evicted).exists()


def test_rolling_eviction_by_bytes(ws):
    undo = UndoStaging(ws, max_bytes=2500)
    for i in range(4):
        (ws / f"b{i}.bin").write_bytes(b"x" * 1000)
        undo.stage(f"b{i}.bin", operation="delete")
    assert undo.total_bytes() <= 2500
    assert [e.path for e in undo.entries()] == ["b2.bin", "b3.bin"]


def test_oversized_single_backup_is_kept(ws):
    undo = UndoStaging(ws, max_bytes=10)
    (ws / "big.bin").write_bytes(b"y" * 100)
    entry = undo.stage("big.bin", operation="delete")
    assert [e.id for e in undo.entries()] == [entry.id]


def test_manifest_survives_restart(ws):
    first = UndoStaging(ws)
    (ws / "keep.txt").write_text("original")
    entry = first.stage("keep.txt", operation="write")
    (ws / "keep.txt").write_text("changed")

    second = UndoStaging(ws)
    assert [e.id for e in second.entries()] == [entry.id]
    second.rollback(entry.id)
    assert (ws / "keep.txt").read_text() == "original"
    later = second.stage("keep.txt", operation="write")
    assert later.id > entry.id


def test_corrupt_manifest_is_quarantined(ws):
    undo = UndoStaging(ws)
    undo.manifest_path.write_text("{not json")
    fresh = UndoStaging(ws)
    assert fresh.entries() == []
    assert list(fresh.trash.glob("manifest.corrupt-*.json"))


def test_manifest_with_hostile_entry_id_rejected(ws):
    undo = UndoStaging(ws)
    (ws / "t.txt").write_text("t")
    undo.stage("t.txt", operation="write")
    data = json.loads(undo.manifest_path.read_text())
    data["entries"][0]["id"] = "../../escape"
    undo.manifest_path.write_text(json.dumps(data))
    assert UndoStaging(ws).entries() == []


def test_tampered_backup_detected_and_target_untouched(undo, ws):
    f = ws / "secret.txt"
    f.write_text("good")
    entry = undo.stage("secret.txt", operation="write")
    f.write_text("current")
    (undo.trash / entry.id / "payload").write_text("evil")
    with pytest.raises(UndoIntegrityError):
        undo.rollback(entry.id)
    assert f.read_text() == "current"
    assert [e.id for e in undo.entries()] == [entry.id]


def test_rollback_over_read_only_file(undo, ws):
    f = ws / "ro.txt"
    f.write_text("before")
    entry = undo.stage("ro.txt", operation="write")
    f.write_text("after")
    os.chmod(f, stat.S_IREAD)
    undo.rollback(entry.id)
    assert f.read_text() == "before"


@pytest.mark.parametrize(
    "bad",
    ["../escape.txt", "a/../../escape.txt", TRASH_DIRNAME, f"{TRASH_DIRNAME}/manifest.json", "."],
)
def test_sandbox_enforced(undo, bad):
    with pytest.raises(SandboxViolation):
        undo.stage(bad, operation="write")


def test_absolute_path_outside_workspace_rejected(undo, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("x")
    with pytest.raises(SandboxViolation):
        undo.stage(outside, operation="delete")


def test_discard_and_clear(undo, ws):
    a = undo.stage("a", operation="create")
    undo.stage("b", operation="create")
    undo.discard(a.id)
    assert len(undo.entries()) == 1
    undo.clear()
    assert undo.entries() == []
    assert [p.name for p in undo.trash.iterdir()] == ["manifest.json"]
    with pytest.raises(UndoError):
        undo.rollback(a.id)
