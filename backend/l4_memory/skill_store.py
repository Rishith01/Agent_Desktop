from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from backend.core.schemas import new_id, utc_now

if TYPE_CHECKING:
    from backend.l4_memory.db import Database

logger = logging.getLogger(__name__)

EmbedKind = Literal["document", "query"]
_WORD = re.compile(r"\w+", re.UNICODE)
_FORMATTER = string.Formatter()


def normalize_goal(goal: str) -> str:
    return " ".join(goal.split())


class Embedder(Protocol):
    name: str

    async def embed(self, texts: Sequence[str], *, kind: EmbedKind) -> list[list[float]]: ...


class HashingEmbedder:
    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"hash{dim}"

    async def embed(self, texts: Sequence[str], *, kind: EmbedKind) -> list[list[float]]:
        return [self._one(text) for text in texts]

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in _WORD.findall(text.casefold()):
            grams = [word] + [f"#{word[i : i + 3]}" for i in range(max(1, len(word) - 2))]
            for gram in grams:
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                value = int.from_bytes(digest, "big")
                vec[value % self.dim] += 1.0 if value >> 63 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class OllamaEmbedder:
    def __init__(
        self,
        model: str = "nomic-embed-text",
        *,
        base_url: str = "http://localhost:11434",
        timeout_s: float = 30.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.name = "ollama-" + re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")

    async def embed(self, texts: Sequence[str], *, kind: EmbedKind) -> list[list[float]]:
        import httpx

        prefix = "search_query: " if kind == "query" else "search_document: "
        payload = {"model": self.model, "input": [prefix + t for t in texts]}
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            response = await client.post(f"{self.base_url}/api/embed", json=payload)
            response.raise_for_status()
            return [list(map(float, e)) for e in response.json()["embeddings"]]


@dataclass(frozen=True)
class Skill:
    id: str
    goal_template: str
    slots: tuple[str, ...]
    steps: tuple[dict[str, Any], ...]
    source: str = "learned"
    uses: int = 0
    failures: int = 0
    enabled: bool = True

    @cached_property
    def pattern(self) -> re.Pattern[str]:
        parts: list[str] = []
        seen: set[str] = set()
        for literal, name, _, _ in _FORMATTER.parse(self.goal_template):
            parts.extend(
                r"\s+" if piece.isspace() else re.escape(piece)
                for piece in re.split(r"(\s+)", literal)
                if piece
            )
            if name is None:
                continue
            parts.append(f"(?P={name})" if name in seen else f"(?P<{name}>.+?)")
            seen.add(name)
        return re.compile("".join(parts), re.IGNORECASE | re.DOTALL)

    def extract(self, goal: str) -> dict[str, str] | None:
        match = self.pattern.fullmatch(normalize_goal(goal))
        if match is None:
            return None
        values = {k: v.strip() for k, v in match.groupdict().items()}
        if any(not v for v in values.values()):
            return None
        return values

    def render(self, values: Mapping[str, str]) -> list[dict[str, Any]]:
        missing = set(self.slots) - set(values)
        if missing:
            raise KeyError(f"missing values for {sorted(missing)}")
        return [
            {"tool": step["tool"], "arguments": _render(step["arguments"], values)}
            for step in self.steps
        ]


@dataclass(frozen=True)
class SkillMatch:
    skill: Skill
    params: dict[str, str]
    distance: float
    steps: list[dict[str, Any]] = field(default_factory=list)


def _escape(text: str) -> str:
    return text.replace("{", "{{").replace("}", "}}")


def _render(value: Any, values: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return value.format_map(values)
    if isinstance(value, list):
        return [_render(v, values) for v in value]
    if isinstance(value, dict):
        return {k: _render(v, values) for k, v in value.items()}
    return value


def _leaves(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [leaf for v in value for leaf in _leaves(v)]
    if isinstance(value, dict):
        return [leaf for v in value.values() for leaf in _leaves(v)]
    return []


def _spans(haystack: str, needle: str) -> list[tuple[int, int]]:
    spans = []
    pattern = re.compile(rf"(?<!\w){re.escape(needle)}(?!\w)", re.IGNORECASE)
    for match in pattern.finditer(haystack):
        spans.append(match.span())
    return spans


def templatize(
    goal: str, steps: Sequence[Mapping[str, Any]]
) -> tuple[str, tuple[str, ...], tuple[dict[str, Any], ...]] | None:
    text = normalize_goal(goal)
    candidates: set[str] = set()
    for step in steps:
        for leaf in _leaves(step.get("arguments", {})):
            stripped = leaf.strip()
            if len(stripped) >= 2:
                candidates.add(stripped)
            for part in re.split(r"[\\/]", stripped):
                if len(part) >= 2 and part != stripped:
                    candidates.add(part)

    claimed: list[tuple[int, int, str]] = []
    for value in sorted(candidates, key=len, reverse=True):
        spans = _spans(text, value)
        if not spans or any(s < e2 and s2 < e for s, e in spans for s2, e2, _ in claimed):
            continue
        claimed.extend((s, e, value) for s, e in spans)
    claimed.sort()

    names: dict[str, str] = {}
    for _, _, value in claimed:
        key = value.casefold()
        if key not in names:
            names[key] = f"p{len(names)}"

    pieces: list[str] = []
    cursor = 0
    previous_end: int | None = None
    for start, end, value in claimed:
        literal = text[cursor:start]
        if previous_end is not None and not literal.strip():
            return None
        pieces.append(_escape(literal))
        pieces.append("{" + names[value.casefold()] + "}")
        cursor = end
        previous_end = end
    pieces.append(_escape(text[cursor:]))
    template = "".join(pieces)
    literal_only = _FORMATTER.vformat(template, (), {n: "" for n in names.values()})
    if not _WORD.search(literal_only):
        return None

    alternation = "|".join(re.escape(raw) for raw in sorted(names, key=len, reverse=True))
    slot_re = re.compile(rf"(?<!\w)(?:{alternation})(?!\w)", re.IGNORECASE) if names else None

    def templ(value: Any) -> Any:
        if isinstance(value, str):
            if slot_re is None:
                return _escape(value)
            out: list[str] = []
            cursor = 0
            for match in slot_re.finditer(value):
                out.append(_escape(value[cursor : match.start()]))
                out.append("{" + names[match.group(0).casefold()] + "}")
                cursor = match.end()
            out.append(_escape(value[cursor:]))
            return "".join(out)
        if isinstance(value, list):
            return [templ(v) for v in value]
        if isinstance(value, dict):
            return {k: templ(v) for k, v in value.items()}
        return value

    templated = tuple(
        {"tool": str(step["tool"]), "arguments": templ(dict(step.get("arguments", {})))}
        for step in steps
    )
    return template, tuple(names.values()), templated


class SkillStore:
    def __init__(
        self,
        db: Database,
        *,
        path: str | Path,
        embedder: Embedder | None = None,
        max_distance: float = 0.6,
        candidates: int = 8,
    ) -> None:
        self.db = db
        self.path = Path(path)
        self.embedder: Embedder = embedder or HashingEmbedder()
        self.max_distance = max_distance
        self.candidates = candidates
        self._collection: Any = None

    @property
    def collection_name(self) -> str:
        return f"skills-{self.embedder.name}"[:60]

    async def start(self) -> None:
        if self._collection is None:
            self._collection = await asyncio.to_thread(self._open_collection)
        await self._reindex()

    def _open_collection(self) -> Any:
        import chromadb
        from chromadb.config import Settings

        self.path.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(
            path=str(self.path), settings=Settings(anonymized_telemetry=False)
        )
        return client.get_or_create_collection(
            self.collection_name, embedding_function=None, metadata={"hnsw:space": "cosine"}
        )

    async def _reindex(self) -> None:
        skills = await self.all()
        if not skills:
            return
        present = set((await asyncio.to_thread(self._col.get, ids=[s.id for s in skills]))["ids"])
        missing = [s for s in skills if s.id not in present]
        if missing:
            await self._index(missing)

    @property
    def _col(self) -> Any:
        if self._collection is None:
            raise RuntimeError("SkillStore.start() has not been called")
        return self._collection

    async def _index(self, skills: Sequence[Skill]) -> None:
        docs = [s.goal_template for s in skills]
        vectors = await self.embedder.embed(
            [
                _FORMATTER.vformat(d, (), {n: n for n in s.slots})
                for d, s in zip(docs, skills, strict=True)
            ],
            kind="document",
        )
        await asyncio.to_thread(
            self._col.upsert,
            ids=[s.id for s in skills],
            embeddings=vectors,
            documents=docs,
            metadatas=[{"source": s.source} for s in skills],
        )

    async def learn(
        self, goal: str, steps: Sequence[Mapping[str, Any]], *, source: str = "learned"
    ) -> Skill | None:
        if not steps:
            return None
        made = templatize(goal, steps)
        if made is None:
            logger.info("goal %r could not be turned into a reusable template", goal)
            return None
        template, slots, templated = made
        existing = await self.db.fetchone(
            "SELECT id FROM skills WHERE goal_template = ?", (template,)
        )
        skill_id = existing["id"] if existing else new_id()
        now = utc_now().isoformat()
        async with self.db.write() as conn:
            await conn.execute(
                "INSERT INTO skills(id, goal_template, slots_json, steps_json, source, created_at, "
                "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(goal_template) DO UPDATE SET "
                "steps_json = excluded.steps_json, slots_json = excluded.slots_json, "
                "source = excluded.source, failures = 0, enabled = 1, "
                "updated_at = excluded.updated_at",
                (skill_id, template, json.dumps(slots), json.dumps(templated), source, now, now),
            )
        skill = await self.get(skill_id)
        assert skill is not None
        await self._index([skill])
        return skill

    async def get(self, skill_id: str) -> Skill | None:
        row = await self.db.fetchone("SELECT * FROM skills WHERE id = ?", (skill_id,))
        return _skill(row) if row else None

    async def all(self) -> list[Skill]:
        return [
            _skill(r) for r in await self.db.fetchall("SELECT * FROM skills ORDER BY created_at")
        ]

    async def match(self, goal: str) -> SkillMatch | None:
        count = await asyncio.to_thread(self._col.count)
        if count == 0:
            return None
        [vector] = await self.embedder.embed([normalize_goal(goal)], kind="query")
        result = await asyncio.to_thread(
            self._col.query, query_embeddings=[vector], n_results=min(self.candidates, count)
        )
        for skill_id, distance in zip(result["ids"][0], result["distances"][0], strict=True):
            if distance > self.max_distance:
                continue
            skill = await self.get(skill_id)
            if skill is None or not skill.enabled:
                continue
            params = skill.extract(goal)
            if params is None:
                continue
            return SkillMatch(skill, params, float(distance), skill.render(params))
        return None

    async def record_use(self, skill_id: str, *, ok: bool) -> None:
        async with self.db.write() as conn:
            await conn.execute(
                "UPDATE skills SET uses = uses + 1, failures = failures + ?, updated_at = ? "
                "WHERE id = ?",
                (0 if ok else 1, utc_now().isoformat(), skill_id),
            )
            await conn.execute(
                "UPDATE skills SET enabled = 0 WHERE id = ? AND failures >= 2 "
                "AND failures * 2 > uses",
                (skill_id,),
            )

    async def forget(self, skill_id: str) -> bool:
        async with self.db.write() as conn:
            cursor = await conn.execute("DELETE FROM skills WHERE id = ?", (skill_id,))
            deleted = cursor.rowcount > 0
        await asyncio.to_thread(self._col.delete, ids=[skill_id])
        return deleted


def _skill(row: Any) -> Skill:
    return Skill(
        id=row["id"],
        goal_template=row["goal_template"],
        slots=tuple(json.loads(row["slots_json"])),
        steps=tuple(json.loads(row["steps_json"])),
        source=row["source"],
        uses=int(row["uses"]),
        failures=int(row["failures"]),
        enabled=bool(row["enabled"]),
    )
