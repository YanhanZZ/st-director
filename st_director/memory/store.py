"""记忆库：SQLite（标准库），零依赖。

Phase 1 只做三件事：落事实、落事件、标记冲突。

**不做破坏性更新**：发现同一 (kind, subject, predicate) 有不同取值时，两条都留着，
另开一条冲突记录等后续裁决。这样「用户改口」和「用户其实有两项」都不会被悄悄覆盖，
provenance 也完整——这对后面做 RL 的奖励计算很重要。
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

# kind 的合法取值，抽取提示词里用的就是这一套
ALLOWED_KINDS = ("user_fact", "user_preference", "promise", "in_fiction", "world_fact")

SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id     TEXT NOT NULL,
    turn_ts     TEXT NOT NULL,
    kind        TEXT NOT NULL,
    subject     TEXT NOT NULL,
    predicate   TEXT NOT NULL,
    object      TEXT NOT NULL,
    statement   TEXT NOT NULL,
    confidence  REAL NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_facts_key ON facts (kind, subject, predicate);
CREATE INDEX IF NOT EXISTS idx_facts_turn ON facts (turn_id);

CREATE TABLE IF NOT EXISTS episodes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id     TEXT NOT NULL,
    turn_ts     TEXT NOT NULL,
    summary     TEXT NOT NULL,
    actors      TEXT NOT NULL,
    valence     REAL NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_episodes_turn ON episodes (turn_id);

CREATE TABLE IF NOT EXISTS conflicts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_a      INTEGER NOT NULL REFERENCES facts(id),
    fact_b      INTEGER NOT NULL REFERENCES facts(id),
    reason      TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    resolved    INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_conflict_pair ON conflicts (fact_a, fact_b);

CREATE TABLE IF NOT EXISTS processed_turns (
    turn_id      TEXT PRIMARY KEY,
    processed_at TEXT NOT NULL,
    status       TEXT NOT NULL,
    error        TEXT,
    facts_added  INTEGER NOT NULL DEFAULT 0,
    duplicates   INTEGER NOT NULL DEFAULT 0,
    conflicts    INTEGER NOT NULL DEFAULT 0,
    raw_output   TEXT,
    attempts     INTEGER NOT NULL DEFAULT 0
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def normalize(text) -> str:
    """去掉多余空白，让「用户 是 插画师」和「用户 是插画师」算同一条。"""
    return " ".join(str(text or "").split())


@dataclass
class AddResult:
    added: int = 0
    duplicates: int = 0
    conflicts: int = 0


class MemoryStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self._migrate()
        self.conn.commit()

    def _migrate(self) -> None:
        """给早先建的库补上后加的列（schema 只增不改）。"""
        columns = {row["name"] for row in self.conn.execute("PRAGMA table_info(processed_turns)").fetchall()}
        if "attempts" not in columns:
            self.conn.execute("ALTER TABLE processed_turns ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0")

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------- 幂等 ----------

    def processed_info(self, turn_id: str) -> tuple[str, int] | None:
        """返回 (状态, 已尝试次数)；没处理过返回 None。"""
        row = self.conn.execute(
            "SELECT status, attempts FROM processed_turns WHERE turn_id = ?", (turn_id,)
        ).fetchone()
        return (row["status"], row["attempts"]) if row else None

    def processed_status(self, turn_id: str) -> str | None:
        info = self.processed_info(turn_id)
        return info[0] if info else None

    def mark_processed(
        self,
        turn_id: str,
        status: str,
        *,
        error: str | None = None,
        facts_added: int = 0,
        duplicates: int = 0,
        conflicts: int = 0,
        raw_output: str | None = None,
    ) -> None:
        self.conn.execute(
            """INSERT INTO processed_turns
               (turn_id, processed_at, status, error, facts_added, duplicates, conflicts, raw_output, attempts)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
               ON CONFLICT(turn_id) DO UPDATE SET
                 processed_at = excluded.processed_at,
                 status       = excluded.status,
                 error        = excluded.error,
                 facts_added  = excluded.facts_added,
                 duplicates   = excluded.duplicates,
                 conflicts    = excluded.conflicts,
                 raw_output   = excluded.raw_output,
                 attempts     = processed_turns.attempts + 1""",
            (turn_id, now_iso(), status, error, facts_added, duplicates, conflicts, raw_output),
        )
        self.conn.commit()

    # ---------- 写入 ----------

    def add_facts(self, turn_id: str, turn_ts: str, facts: list[dict]) -> AddResult:
        result = AddResult()
        for fact in facts:
            kind = fact["kind"]
            subject = normalize(fact["subject"])
            predicate = normalize(fact["predicate"])
            obj = normalize(fact["object"])

            dup = self.conn.execute(
                "SELECT id FROM facts WHERE kind=? AND subject=? AND predicate=? AND object=?",
                (kind, subject, predicate, obj),
            ).fetchone()
            if dup:
                result.duplicates += 1
                continue

            cursor = self.conn.execute(
                """INSERT INTO facts
                   (turn_id, turn_ts, kind, subject, predicate, object, statement, confidence, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    turn_id,
                    turn_ts,
                    kind,
                    subject,
                    predicate,
                    obj,
                    normalize(fact.get("statement")) or f"{subject}{predicate}{obj}",
                    float(fact.get("confidence", 0.5)),
                    now_iso(),
                ),
            )
            new_id = cursor.lastrowid
            result.added += 1

            # 冲突：同 (kind, subject, predicate) 但取值不同
            others = self.conn.execute(
                "SELECT id FROM facts WHERE kind=? AND subject=? AND predicate=? AND id != ?",
                (kind, subject, predicate, new_id),
            ).fetchall()
            for other in others:
                a, b = sorted((new_id, other["id"]))
                exists = self.conn.execute(
                    "SELECT 1 FROM conflicts WHERE fact_a=? AND fact_b=?", (a, b)
                ).fetchone()
                if exists:
                    continue
                self.conn.execute(
                    "INSERT INTO conflicts (fact_a, fact_b, reason, created_at) VALUES (?, ?, ?, ?)",
                    (a, b, "同一 kind+subject+predicate，取值不同", now_iso()),
                )
                result.conflicts += 1
        self.conn.commit()
        return result

    def add_episodes(self, turn_id: str, turn_ts: str, episodes: list[dict]) -> int:
        added = 0
        for episode in episodes:
            summary = normalize(episode.get("summary"))
            if not summary:
                continue
            dup = self.conn.execute(
                "SELECT 1 FROM episodes WHERE turn_id=? AND summary=?", (turn_id, summary)
            ).fetchone()
            if dup:
                continue
            actors = episode.get("actors") or []
            self.conn.execute(
                """INSERT INTO episodes (turn_id, turn_ts, summary, actors, valence, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    turn_id,
                    turn_ts,
                    summary,
                    json.dumps([normalize(a) for a in actors], ensure_ascii=False),
                    float(episode.get("valence", 0.0)),
                    now_iso(),
                ),
            )
            added += 1
        self.conn.commit()
        return added

    # ---------- 读取 ----------

    def list_facts(self, kind: str = "", limit: int = 50) -> list[dict]:
        sql = "SELECT * FROM facts"
        params: list = []
        if kind:
            sql += " WHERE kind = ?"
            params.append(kind)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]

    def list_conflicts(self, unresolved_only: bool = True, limit: int = 50) -> list[dict]:
        sql = """
            SELECT c.id, c.reason, c.created_at, c.resolved,
                   a.id AS a_id, a.statement AS a_statement, a.turn_ts AS a_ts,
                   b.id AS b_id, b.statement AS b_statement, b.turn_ts AS b_ts
            FROM conflicts c
            JOIN facts a ON a.id = c.fact_a
            JOIN facts b ON b.id = c.fact_b
        """
        if unresolved_only:
            sql += " WHERE c.resolved = 0"
        sql += " ORDER BY c.id DESC LIMIT ?"
        return [dict(row) for row in self.conn.execute(sql, (limit,)).fetchall()]

    def stats(self) -> dict:
        def count(sql: str, params: tuple = ()) -> int:
            return int(self.conn.execute(sql, params).fetchone()[0])

        by_kind = {
            row["kind"]: row["n"]
            for row in self.conn.execute(
                "SELECT kind, COUNT(*) AS n FROM facts GROUP BY kind ORDER BY n DESC"
            ).fetchall()
        }
        by_status = {
            row["status"]: row["n"]
            for row in self.conn.execute(
                "SELECT status, COUNT(*) AS n FROM processed_turns GROUP BY status"
            ).fetchall()
        }
        return {
            "facts": count("SELECT COUNT(*) FROM facts"),
            "facts_by_kind": by_kind,
            "episodes": count("SELECT COUNT(*) FROM episodes"),
            "conflicts_unresolved": count("SELECT COUNT(*) FROM conflicts WHERE resolved = 0"),
            "turns_processed": count("SELECT COUNT(*) FROM processed_turns"),
            "turns_by_status": by_status,
        }

