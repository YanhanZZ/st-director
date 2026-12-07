"""记忆库：SQLite（标准库），零依赖。

Phase 1 只做三件事：落事实、落事件、标记冲突。
Phase 2 加了两样：
- `open_loops`：还没完成、需要跟进的事（"周五面试"），检索时优先注入
- `facts.status`：用户可以在面板里否认一条事实（retracted），否认后不再注入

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
    status      TEXT NOT NULL DEFAULT 'active',
    note        TEXT,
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

CREATE TABLE IF NOT EXISTS open_loops (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id     TEXT NOT NULL,
    turn_ts     TEXT NOT NULL,
    subject     TEXT NOT NULL,
    intent      TEXT NOT NULL,
    due         TEXT,
    status      TEXT NOT NULL DEFAULT 'open',
    closed_at   TEXT,
    note        TEXT,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_open_loops_status ON open_loops (status);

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
        for table, column, ddl in (
            ("processed_turns", "attempts", "attempts INTEGER NOT NULL DEFAULT 0"),
            ("facts", "status", "status TEXT NOT NULL DEFAULT 'active'"),
            ("facts", "note", "note TEXT"),
            ("open_loops", "note", "note TEXT"),
        ):
            columns = {row["name"] for row in self.conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if column not in columns:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")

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
                "SELECT id FROM facts WHERE kind=? AND subject=? AND predicate=? AND id != ? AND status='active'",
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

    def add_open_loops(self, turn_id: str, turn_ts: str, loops: list[dict]) -> int:
        """记一条待跟进的事。同一个人 + 同一件事只留一条（还开着的那条）。"""
        added = 0
        for loop in loops:
            subject = normalize(loop.get("subject"))
            intent = normalize(loop.get("intent"))
            if not (subject and intent):
                continue
            dup = self.conn.execute(
                "SELECT 1 FROM open_loops WHERE subject=? AND intent=? AND status='open'",
                (subject, intent),
            ).fetchone()
            if dup:
                continue
            self.conn.execute(
                """INSERT INTO open_loops (turn_id, turn_ts, subject, intent, due, status, created_at)
                   VALUES (?, ?, ?, ?, ?, 'open', ?)""",
                (turn_id, turn_ts, subject, intent, loop.get("due") or None, now_iso()),
            )
            added += 1
        self.conn.commit()
        return added

    # ---------- 用户纠错 ----------

    def _resolve_conflicts_for(self, fact_id: int) -> None:
        """这条事实变了之后，重新判断它涉及的冲突还成不成立。

        两条都还在、且仍然不一致才算冲突：用户否认了其中一条，或者把它改得和另一条一致，
        冲突就自动收敛——这就是目前唯一的自动裁决规则。剩下的（谁更新、谁更可信）
        故意不猜，因为分不清「用户改口」和「这个属性本来就允许多个值」。
        """
        rows = self.conn.execute(
            "SELECT id, fact_a, fact_b FROM conflicts WHERE (fact_a=? OR fact_b=?) AND resolved=0",
            (fact_id, fact_id),
        ).fetchall()
        for row in rows:
            a = self.conn.execute("SELECT * FROM facts WHERE id=?", (row["fact_a"],)).fetchone()
            b = self.conn.execute("SELECT * FROM facts WHERE id=?", (row["fact_b"],)).fetchone()
            still = (
                a is not None
                and b is not None
                and a["status"] == "active"
                and b["status"] == "active"
                and (a["kind"], a["subject"], a["predicate"], a["object"])
                != (b["kind"], b["subject"], b["predicate"], b["object"])
            )
            if not still:
                self.conn.execute("UPDATE conflicts SET resolved=1 WHERE id=?", (row["id"],))

    def retract_fact(self, fact_id: int, note: str = "") -> bool:
        """用户否认一条事实：标记为 retracted，之后不再注入。"""
        cursor = self.conn.execute(
            "UPDATE facts SET status='retracted', note=? WHERE id=? AND status='active'",
            (note or None, fact_id),
        )
        self._resolve_conflicts_for(fact_id)
        self.conn.commit()
        return cursor.rowcount > 0

    def edit_fact(self, fact_id: int, changes: dict) -> bool:
        """用户改一条事实。只允许改内容字段，不动 provenance。"""
        allowed = {"kind", "subject", "predicate", "object", "statement", "confidence"}
        updates = {k: v for k, v in changes.items() if k in allowed}
        if not updates:
            return False
        if "kind" in updates and updates["kind"] not in ALLOWED_KINDS:
            return False
        for column in ("subject", "predicate", "object", "statement"):
            if column in updates:
                updates[column] = normalize(updates[column])
        assignments = ", ".join(f"{column}=?" for column in updates)
        cursor = self.conn.execute(
            f"UPDATE facts SET {assignments} WHERE id=?", (*updates.values(), fact_id)
        )
        if cursor.rowcount:
            # 改写后如果和另一条活跃事实完全一样了，把另一条合并掉，
            # 否则面板里会出现两条一模一样的记忆
            row = self.conn.execute(
                "SELECT kind, subject, predicate, object FROM facts WHERE id=?", (fact_id,)
            ).fetchone()
            if row:
                duplicates = self.conn.execute(
                    """
                    SELECT id FROM facts
                    WHERE kind=? AND subject=? AND predicate=? AND object=? AND id != ? AND status='active'
                    """,
                    (row["kind"], row["subject"], row["predicate"], row["object"], fact_id),
                ).fetchall()
                for duplicate in duplicates:
                    self.conn.execute(
                        "UPDATE facts SET status='retracted', note=? WHERE id=?",
                        (f"与 #{fact_id} 重复（用户改写后合并）", duplicate["id"]),
                    )
                    self._resolve_conflicts_for(duplicate["id"])
            self._resolve_conflicts_for(fact_id)
        self.conn.commit()
        return cursor.rowcount > 0

    def close_open_loop(self, loop_id: int, status: str = "done", note: str = "") -> bool:
        if status not in ("done", "dropped"):
            return False
        cursor = self.conn.execute(
            "UPDATE open_loops SET status=?, closed_at=?, note=? WHERE id=? AND status='open'",
            (status, now_iso(), note or None, loop_id),
        )
        self.conn.commit()
        return cursor.rowcount > 0

    # ---------- 读取 ----------

    def list_facts(self, kind: str = "", limit: int = 50, include_retracted: bool = True) -> list[dict]:
        sql = "SELECT * FROM facts"
        params: list = []
        conditions = []
        if kind:
            conditions.append("kind = ?")
            params.append(kind)
        if not include_retracted:
            conditions.append("status = 'active'")
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]

    def list_episodes(self, limit: int = 200) -> list[dict]:
        return [
            dict(row)
            for row in self.conn.execute("SELECT * FROM episodes ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        ]

    def list_open_loops(self, status: str = "open", limit: int = 50) -> list[dict]:
        sql = "SELECT * FROM open_loops"
        params: list = []
        if status:
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY COALESCE(due, turn_ts) ASC, id DESC LIMIT ?"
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
                "SELECT kind, COUNT(*) AS n FROM facts WHERE status='active' GROUP BY kind ORDER BY n DESC"
            ).fetchall()
        }
        by_status = {
            row["status"]: row["n"]
            for row in self.conn.execute(
                "SELECT status, COUNT(*) AS n FROM processed_turns GROUP BY status"
            ).fetchall()
        }
        return {
            "facts": count("SELECT COUNT(*) FROM facts WHERE status='active'"),
            "facts_retracted": count("SELECT COUNT(*) FROM facts WHERE status='retracted'"),
            "facts_by_kind": by_kind,
            "episodes": count("SELECT COUNT(*) FROM episodes"),
            "open_loops_open": count("SELECT COUNT(*) FROM open_loops WHERE status='open'"),
            "open_loops_total": count("SELECT COUNT(*) FROM open_loops"),
            "conflicts_unresolved": count("SELECT COUNT(*) FROM conflicts WHERE resolved = 0"),
            "turns_processed": count("SELECT COUNT(*) FROM processed_turns"),
            "turns_by_status": by_status,
        }
