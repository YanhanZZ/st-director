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
import os
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

# kind 的合法取值，抽取提示词里用的就是这一套
ALLOWED_KINDS = ("user_fact", "user_preference", "promise", "in_fiction", "world_fact")
# 这两类属于角色/剧情上下文，多角色场景下按 scope 隔离；其余属于用户真实世界档案，跨角色共享
SCOPED_FACT_KINDS = ("in_fiction", "world_fact")
# 明确单值生活状态谓词：开启 MEMORY_BITEMPORAL_AUTO_EVOLVE 时，新时间点的取值会自动闭合旧值有效期而非悬置冲突
SINGLE_VALUE_PREDICATES = frozenset(
    {"职业", "工作", "城市", "所在城市", "居住地", "现居", "住址", "公司", "单位", "学校", "学历", "年龄", "感情状态", "婚姻状况"}
)
DEFAULT_SCOPE = "default"

SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id       TEXT NOT NULL,
    turn_ts       TEXT NOT NULL,
    kind          TEXT NOT NULL,
    subject       TEXT NOT NULL,
    predicate     TEXT NOT NULL,
    object        TEXT NOT NULL,
    statement     TEXT NOT NULL,
    confidence    REAL NOT NULL,
    status        TEXT NOT NULL DEFAULT 'active',
    note          TEXT,
    scope         TEXT NOT NULL DEFAULT 'default',
    valid_from    TEXT,
    valid_until   TEXT,
    superseded_by INTEGER,
    created_at    TEXT NOT NULL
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
    status      TEXT NOT NULL DEFAULT 'active',
    note        TEXT,
    scope       TEXT NOT NULL DEFAULT 'default',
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
    scope       TEXT NOT NULL DEFAULT 'default',
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_open_loops_status ON open_loops (status);

CREATE TABLE IF NOT EXISTS conflicts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_a      INTEGER NOT NULL REFERENCES facts(id),
    fact_b      INTEGER NOT NULL REFERENCES facts(id),
    reason      TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    resolved    INTEGER NOT NULL DEFAULT 0,
    resolved_by TEXT,
    decision    TEXT,
    note        TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_conflict_pair ON conflicts (fact_a, fact_b);

CREATE TABLE IF NOT EXISTS relationship_state (
    id          INTEGER PRIMARY KEY CHECK (id = 1),
    closeness   REAL NOT NULL DEFAULT 0.1,
    trust       REAL NOT NULL DEFAULT 0.3,
    tension     REAL NOT NULL DEFAULT 0.0,
    mood        REAL NOT NULL DEFAULT 0.0,
    stage       TEXT NOT NULL DEFAULT '初识',
    turns       INTEGER NOT NULL DEFAULT 0,
    last_ts     TEXT,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS relationship_scopes (
    scope       TEXT PRIMARY KEY,
    closeness   REAL NOT NULL DEFAULT 0.1,
    trust       REAL NOT NULL DEFAULT 0.3,
    tension     REAL NOT NULL DEFAULT 0.0,
    mood        REAL NOT NULL DEFAULT 0.0,
    stage       TEXT NOT NULL DEFAULT '初识',
    turns       INTEGER NOT NULL DEFAULT 0,
    last_ts     TEXT,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS relationship_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id     TEXT NOT NULL,
    turn_ts     TEXT NOT NULL,
    reasons     TEXT NOT NULL,
    deltas      TEXT NOT NULL,
    after       TEXT NOT NULL,
    scope       TEXT NOT NULL DEFAULT 'default',
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_relationship_events_turn ON relationship_events (turn_id);

CREATE TABLE IF NOT EXISTS proactive_messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    loop_id     INTEGER,
    kind        TEXT NOT NULL,
    intent      TEXT NOT NULL,
    due         TEXT,
    directive   TEXT NOT NULL,
    draft       TEXT,
    status      TEXT NOT NULL DEFAULT 'pending',
    note        TEXT,
    scope       TEXT NOT NULL DEFAULT 'default',
    created_at  TEXT NOT NULL,
    acted_at    TEXT
);
CREATE INDEX IF NOT EXISTS idx_proactive_status ON proactive_messages (status);
CREATE UNIQUE INDEX IF NOT EXISTS idx_proactive_loop_pending
    ON proactive_messages (loop_id) WHERE status = 'pending';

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

CREATE TABLE IF NOT EXISTS interest_candidates (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    subject       TEXT NOT NULL,
    predicate     TEXT NOT NULL,
    object        TEXT NOT NULL,
    statement     TEXT NOT NULL,
    mentions      INTEGER NOT NULL DEFAULT 1,
    first_turn_id TEXT NOT NULL,
    last_turn_id  TEXT NOT NULL,
    last_ts       TEXT NOT NULL,
    promoted      INTEGER NOT NULL DEFAULT 0,
    scope         TEXT NOT NULL DEFAULT 'default',
    created_at    TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_interest_cand_key
    ON interest_candidates (subject, predicate, object, scope);

CREATE TABLE IF NOT EXISTS compiled_memory_cards (
    scope          TEXT PRIMARY KEY,
    card_text      TEXT NOT NULL,
    source_hash    TEXT NOT NULL,
    mode           TEXT NOT NULL DEFAULT 'rule',
    facts_count    INTEGER NOT NULL DEFAULT 0,
    episodes_count INTEGER NOT NULL DEFAULT 0,
    loops_count    INTEGER NOT NULL DEFAULT 0,
    updated_at     TEXT NOT NULL
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_iso_ts(value: str | None) -> datetime | None:
    """容错解析 ISO-8601 时间戳（支持末尾 Z）；解析失败返回 None。"""
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        return None


def normalize(text) -> str:
    """去掉多余空白，让「用户 是 插画师」和「用户 是插画师」算同一条。"""
    return " ".join(str(text or "").split())


def normalize_scope(scope: str | None) -> str:
    """归一化角色 / 会话隔离命名空间；留空回退到 default。"""
    cleaned = normalize(scope)
    return cleaned if cleaned else DEFAULT_SCOPE


_EPISODE_PUNCT_RE = re.compile(r"[\s，,。！？!?、：:；;\"'“”‘’()（）《》「」]+")
_EPISODE_PREFIX_RE = re.compile(r"^(?:用户|对方)?(?:说|表示|提到|称)?(?:今天|今日|现在|刚才|刚刚|最近|这会儿|今晚|今早)?")


def normalize_episode_summary(summary: str | None) -> str:
    """将事件摘要归一到核心语义文本，便于识别同日或跨轮重复事件。"""
    text = _EPISODE_PUNCT_RE.sub("", str(summary or "")).lower()
    # 剥离两次以处理「用户今天说…」或「用户说今天…」两种顺序
    for _ in range(2):
        stripped = _EPISODE_PREFIX_RE.sub("", text)
        if stripped == text:
            break
        text = stripped
    return text


@dataclass
class AddResult:
    added: int = 0
    duplicates: int = 0
    conflicts: int = 0


_INIT_LOCK = threading.Lock()
_INITIALIZED_DBS: set[tuple[str, int, int]] = set()


def _db_identity(path: Path) -> tuple[str, int, int] | None:
    if str(path) == ":memory:":
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (str(path.resolve()), st.st_dev, st.st_ino)


class MemoryStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=10.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA busy_timeout = 5000")

        ident = _db_identity(self.path)
        if ident is None or ident not in _INITIALIZED_DBS:
            with _INIT_LOCK:
                ident = _db_identity(self.path)
                if ident is None or ident not in _INITIALIZED_DBS:
                    self._init_schema()
                    ident = _db_identity(self.path)
                    if ident is not None:
                        _INITIALIZED_DBS.add(ident)

    def _init_schema(self) -> None:
        try:
            self.conn.execute("PRAGMA journal_mode = WAL")
            self.conn.execute("PRAGMA synchronous = NORMAL")
        except sqlite3.OperationalError:
            pass
        self.conn.executescript(SCHEMA)
        # 向量表在 embedding 模块里定义——它是可选增强，
        # 不该让 memory 包依赖 embedding 包（反向依赖会绕成环）。
        from ..embedding import VECTOR_SCHEMA

        self.conn.executescript(VECTOR_SCHEMA)
        self._migrate()
        self.conn.commit()

    def _migrate(self) -> None:
        """给早先建的库补上后加的列（schema 只增不改）。"""
        for table, column, ddl in (
            ("processed_turns", "attempts", "attempts INTEGER NOT NULL DEFAULT 0"),
            ("facts", "status", "status TEXT NOT NULL DEFAULT 'active'"),
            ("facts", "note", "note TEXT"),
            ("open_loops", "note", "note TEXT"),
            ("proactive_messages", "delivered_at", "delivered_at TEXT"),
            ("proactive_messages", "delivered_via", "delivered_via TEXT"),
            ("proactive_messages", "delivered_detail", "delivered_detail TEXT"),
            ("proactive_messages", "scope", "scope TEXT NOT NULL DEFAULT 'default'"),
            ("conflicts", "resolved_by", "resolved_by TEXT"),
            ("conflicts", "decision", "decision TEXT"),
            ("conflicts", "note", "note TEXT"),
            ("facts", "scope", "scope TEXT NOT NULL DEFAULT 'default'"),
            ("episodes", "status", "status TEXT NOT NULL DEFAULT 'active'"),
            ("episodes", "note", "note TEXT"),
            ("episodes", "scope", "scope TEXT NOT NULL DEFAULT 'default'"),
            ("open_loops", "scope", "scope TEXT NOT NULL DEFAULT 'default'"),
            ("relationship_events", "scope", "scope TEXT NOT NULL DEFAULT 'default'"),
            ("facts", "valid_from", "valid_from TEXT"),
            ("facts", "valid_until", "valid_until TEXT"),
            ("facts", "superseded_by", "superseded_by INTEGER"),
        ):
            columns = {row["name"] for row in self.conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if column not in columns:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_status ON episodes (status)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_facts_validity ON facts (status, valid_until)")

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

    def add_facts(
        self,
        turn_id: str,
        turn_ts: str,
        facts: list[dict],
        *,
        scope: str = DEFAULT_SCOPE,
        strict_scope: bool = False,
        auto_evolve: bool = False,
    ) -> AddResult:
        result = AddResult()
        scope_val = normalize_scope(scope)
        for fact in facts:
            kind = fact["kind"]
            subject = normalize(fact["subject"])
            predicate = normalize(fact["predicate"])
            obj = normalize(fact["object"])
            fact_scope = normalize_scope(fact.get("scope") or scope_val)
            use_scope = strict_scope or (kind in SCOPED_FACT_KINDS)

            if use_scope:
                dup = self.conn.execute(
                    "SELECT id FROM facts WHERE kind=? AND subject=? AND predicate=? AND object=? AND scope=?",
                    (kind, subject, predicate, obj, fact_scope),
                ).fetchone()
            else:
                dup = self.conn.execute(
                    "SELECT id FROM facts WHERE kind=? AND subject=? AND predicate=? AND object=?",
                    (kind, subject, predicate, obj),
                ).fetchone()
            if dup:
                result.duplicates += 1
                continue

            valid_from = fact.get("valid_from") or turn_ts or now_iso()
            valid_until = fact.get("valid_until") or None
            cursor = self.conn.execute(
                """INSERT INTO facts
                   (turn_id, turn_ts, kind, subject, predicate, object, statement, confidence, scope, valid_from, valid_until, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    turn_id,
                    turn_ts,
                    kind,
                    subject,
                    predicate,
                    obj,
                    normalize(fact.get("statement")) or f"{subject}{predicate}{obj}",
                    float(fact.get("confidence", 0.5)),
                    fact_scope,
                    valid_from,
                    valid_until,
                    now_iso(),
                ),
            )
            new_id = int(cursor.lastrowid)
            result.added += 1

            # 冲突 / 双时态演进：同 (kind, subject, predicate) 但取值不同
            if use_scope:
                others = self.conn.execute(
                    "SELECT id, turn_ts, valid_from FROM facts WHERE kind=? AND subject=? AND predicate=? AND scope=? AND id != ? AND status='active'",
                    (kind, subject, predicate, fact_scope, new_id),
                ).fetchall()
            else:
                others = self.conn.execute(
                    "SELECT id, turn_ts, valid_from FROM facts WHERE kind=? AND subject=? AND predicate=? AND id != ? AND status='active'",
                    (kind, subject, predicate, new_id),
                ).fetchall()
            can_evolve = auto_evolve and predicate in SINGLE_VALUE_PREDICATES
            for other in others:
                other_ts = str(other["valid_from"] or other["turn_ts"] or "")
                if can_evolve and valid_from and other_ts and str(valid_from) > other_ts:
                    self.conn.execute(
                        "UPDATE facts SET status='retracted', valid_until=?, superseded_by=?, note=? "
                        "WHERE id=? AND status='active'",
                        (
                            valid_from,
                            new_id,
                            f"双时态自动演进：被 #{new_id} 替代",
                            int(other["id"]),
                        ),
                    )
                    self._resolve_conflicts_for(int(other["id"]))
                    continue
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

    def add_episodes(
        self, turn_id: str, turn_ts: str, episodes: list[dict], *, scope: str = DEFAULT_SCOPE
    ) -> int:
        added = 0
        scope_val = normalize_scope(scope)
        day_prefix = str(turn_ts or "")[:10]
        for episode in episodes:
            summary = normalize(episode.get("summary"))
            if not summary:
                continue
            ep_scope = normalize_scope(episode.get("scope") or scope_val)
            dup = self.conn.execute(
                "SELECT 1 FROM episodes WHERE turn_id=? AND summary=? AND scope=? AND status='active'",
                (turn_id, summary, ep_scope),
            ).fetchone()
            if dup:
                continue
            # 1) 同日同 scope 下忽略「今天/现在/说」等时间前缀抖动的语义去重（防 swipe 重答与降级写入产生重复事件）
            # 2) 跨天仅对「完全相同的中性（valence=0）摘要」去重，保留带情绪或不同天的真实复发事件交给 consolidate(max_day_gap=2) 处理
            canon = normalize_episode_summary(summary)
            new_val = float(episode.get("valence", 0.0))
            matched = None
            if len(day_prefix) == 10 and len(canon) >= 4:
                same_day = self.conn.execute(
                    "SELECT id, summary, valence, turn_ts FROM episodes WHERE scope=? AND status='active' AND turn_ts LIKE ?",
                    (ep_scope, f"{day_prefix}%"),
                ).fetchall()
                matched = next(
                    (row for row in same_day if normalize_episode_summary(row["summary"]) == canon),
                    None,
                )
            if matched is None and abs(new_val) < 1e-6 and len(canon) >= 4:
                recent_neutral = self.conn.execute(
                    "SELECT id, summary, valence, turn_ts FROM episodes "
                    "WHERE scope=? AND status='active' AND ABS(valence) < 1e-6 ORDER BY id DESC LIMIT 30",
                    (ep_scope,),
                ).fetchall()
                matched = next(
                    (row for row in recent_neutral if row["summary"] == summary),
                    None,
                )
            if matched is not None:
                updates: list[str] = []
                params: list = []
                if abs(float(matched["valence"] or 0.0)) < 1e-6 and abs(new_val) > 1e-6:
                    updates.append("valence=?")
                    params.append(new_val)
                if turn_ts and str(turn_ts) > str(matched["turn_ts"] or ""):
                    updates.append("turn_ts=?")
                    params.append(turn_ts)
                if updates:
                    params.append(int(matched["id"]))
                    self.conn.execute(
                        f"UPDATE episodes SET {', '.join(updates)} WHERE id=?",
                        params,
                    )
                continue
            actors = episode.get("actors") or []
            self.conn.execute(
                """INSERT INTO episodes (turn_id, turn_ts, summary, actors, valence, status, scope, created_at)
                   VALUES (?, ?, ?, ?, ?, 'active', ?, ?)""",
                (
                    turn_id,
                    turn_ts,
                    summary,
                    json.dumps([normalize(a) for a in actors], ensure_ascii=False),
                    float(episode.get("valence", 0.0)),
                    ep_scope,
                    now_iso(),
                ),
            )
            added += 1
        self.conn.commit()
        return added

    def add_open_loops(
        self, turn_id: str, turn_ts: str, loops: list[dict], *, scope: str = DEFAULT_SCOPE
    ) -> int:
        """记一条待跟进的事。同一个人 + 同一件事在同一个 scope 下只留一条（还开着的那条）。"""
        added = 0
        scope_val = normalize_scope(scope)
        for loop in loops:
            subject = normalize(loop.get("subject"))
            intent = normalize(loop.get("intent"))
            if not (subject and intent):
                continue
            loop_scope = normalize_scope(loop.get("scope") or scope_val)
            dup = self.conn.execute(
                "SELECT 1 FROM open_loops WHERE subject=? AND intent=? AND status='open' AND scope=?",
                (subject, intent, loop_scope),
            ).fetchone()
            if dup:
                continue
            self.conn.execute(
                """INSERT INTO open_loops (turn_id, turn_ts, subject, intent, due, status, scope, created_at)
                   VALUES (?, ?, ?, ?, ?, 'open', ?, ?)""",
                (turn_id, turn_ts, subject, intent, loop.get("due") or None, loop_scope, now_iso()),
            )
            added += 1
        self.conn.commit()
        return added

    def record_interest_candidate(
        self,
        turn_id: str,
        turn_ts: str,
        *,
        subject: str,
        predicate: str,
        obj: str,
        statement: str,
        threshold: int = 2,
        scope: str = DEFAULT_SCOPE,
    ) -> dict:
        """记录一条瞬时消费行为候选；重复提及达到 threshold 次后自动晋升为 user_preference。"""
        subject = normalize(subject)
        predicate = normalize(predicate)
        obj = normalize(obj)
        statement = normalize(statement) or f"{subject}{predicate}{obj}"
        scope_val = normalize_scope(scope)
        if not (subject and predicate and obj) or threshold <= 0:
            return {"mentions": 0, "promoted": False, "added": 0}

        existing = self.conn.execute(
            "SELECT id, mentions, last_turn_id, promoted FROM interest_candidates "
            "WHERE subject=? AND predicate=? AND object=? AND scope=?",
            (subject, predicate, obj, scope_val),
        ).fetchone()
        if existing is None:
            mentions = 1
            promoted = 0
            cursor = self.conn.execute(
                """INSERT INTO interest_candidates
                   (subject, predicate, object, statement, mentions, first_turn_id, last_turn_id, last_ts, promoted, scope, created_at)
                   VALUES (?, ?, ?, ?, 1, ?, ?, ?, 0, ?, ?)""",
                (subject, predicate, obj, statement, turn_id, turn_id, turn_ts, scope_val, now_iso()),
            )
            cand_id = int(cursor.lastrowid)
        else:
            cand_id = int(existing["id"])
            promoted = int(existing["promoted"])
            if existing["last_turn_id"] == turn_id:
                mentions = int(existing["mentions"])
            else:
                mentions = int(existing["mentions"]) + 1
                self.conn.execute(
                    "UPDATE interest_candidates SET mentions=?, last_turn_id=?, last_ts=?, statement=? WHERE id=?",
                    (mentions, turn_id, turn_ts, statement, cand_id),
                )

        added = 0
        just_promoted = False
        if not promoted and mentions >= threshold:
            res = self.add_facts(
                turn_id,
                turn_ts,
                [
                    {
                        "kind": "user_preference",
                        "subject": subject,
                        "predicate": predicate,
                        "object": obj,
                        "statement": statement,
                        "confidence": 0.75,
                    }
                ],
                scope=scope_val,
            )
            added = res.added
            self.conn.execute("UPDATE interest_candidates SET promoted=1 WHERE id=?", (cand_id,))
            just_promoted = True

        self.conn.commit()
        return {"mentions": mentions, "promoted": just_promoted, "added": added}

    def list_interest_candidates(self, limit: int = 50, *, promoted: bool | None = None) -> list[dict]:
        sql = "SELECT * FROM interest_candidates"
        params: list = []
        if promoted is not None:
            sql += " WHERE promoted = ?"
            params.append(1 if promoted else 0)
        sql += " ORDER BY mentions DESC, id DESC LIMIT ?"
        params.append(limit)
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]

    # ---------- 关系 / 情绪状态 ----------

    def get_relationship(self, scope: str = DEFAULT_SCOPE) -> dict:
        """按 scope 取关系状态。default 走旧单行表以兼容存量库；非 default 走多角色隔离表。"""
        scope_val = normalize_scope(scope)
        if scope_val == DEFAULT_SCOPE:
            row = self.conn.execute("SELECT * FROM relationship_state WHERE id = 1").fetchone()
            if row:
                return dict(row)
            return {
                "id": 1,
                "scope": DEFAULT_SCOPE,
                "closeness": 0.1,
                "trust": 0.3,
                "tension": 0.0,
                "mood": 0.0,
                "stage": "初识",
                "turns": 0,
                "last_ts": None,
                "updated_at": None,
            }
        row = self.conn.execute(
            "SELECT * FROM relationship_scopes WHERE scope = ?", (scope_val,)
        ).fetchone()
        if row:
            return dict(row)
        return {
            "scope": scope_val,
            "closeness": 0.1,
            "trust": 0.3,
            "tension": 0.0,
            "mood": 0.0,
            "stage": "初识",
            "turns": 0,
            "last_ts": None,
            "updated_at": None,
        }

    def save_relationship(self, state: dict, *, scope: str = DEFAULT_SCOPE) -> None:
        scope_val = normalize_scope(scope)
        params = (
            float(state["closeness"]),
            float(state["trust"]),
            float(state["tension"]),
            float(state["mood"]),
            str(state["stage"]),
            int(state["turns"]),
            state.get("last_ts"),
            now_iso(),
        )
        if scope_val == DEFAULT_SCOPE:
            self.conn.execute(
                """INSERT INTO relationship_state
                   (id, closeness, trust, tension, mood, stage, turns, last_ts, updated_at)
                   VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET
                     closeness  = excluded.closeness,
                     trust      = excluded.trust,
                     tension    = excluded.tension,
                     mood       = excluded.mood,
                     stage      = excluded.stage,
                     turns      = excluded.turns,
                     last_ts    = excluded.last_ts,
                     updated_at = excluded.updated_at""",
                params,
            )
        else:
            self.conn.execute(
                """INSERT INTO relationship_scopes
                   (scope, closeness, trust, tension, mood, stage, turns, last_ts, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(scope) DO UPDATE SET
                     closeness  = excluded.closeness,
                     trust      = excluded.trust,
                     tension    = excluded.tension,
                     mood       = excluded.mood,
                     stage      = excluded.stage,
                     turns      = excluded.turns,
                     last_ts    = excluded.last_ts,
                     updated_at = excluded.updated_at""",
                (scope_val, *params),
            )
        self.conn.commit()

    def add_relationship_event(
        self,
        turn_id: str,
        turn_ts: str,
        reasons: list[str],
        deltas: dict,
        after: dict,
        *,
        scope: str = DEFAULT_SCOPE,
    ) -> None:
        """每次状态更新留一条 provenance：为什么变、变了多少、变成什么。"""
        self.conn.execute(
            """INSERT INTO relationship_events (turn_id, turn_ts, reasons, deltas, after, scope, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                turn_id,
                turn_ts,
                json.dumps(reasons, ensure_ascii=False),
                json.dumps(deltas, ensure_ascii=False),
                json.dumps(after, ensure_ascii=False),
                normalize_scope(scope),
                now_iso(),
            ),
        )
        self.conn.commit()

    def list_relationship_events(self, limit: int = 50, *, scope: str = "") -> list[dict]:
        if scope and scope != "*":
            rows = self.conn.execute(
                "SELECT * FROM relationship_events WHERE scope=? ORDER BY id DESC LIMIT ?",
                (normalize_scope(scope), limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM relationship_events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    # ---------- 主动行为 / 定时触达 ----------

    def add_proactive(
        self,
        *,
        loop_id: int | None,
        kind: str,
        intent: str,
        due: str | None,
        directive: str,
        created_at: str | None = None,
        scope: str = DEFAULT_SCOPE,
    ) -> int:
        """排一条待发的主动消息。同一条未闭合事件只允许一条 pending。

        created_at 默认取现在；评估和测试要回放「过去某个时刻排的队」，所以可以显式传。
        """
        scope_val = normalize_scope(scope)
        if loop_id is not None:
            existing = self.conn.execute(
                "SELECT id FROM proactive_messages WHERE loop_id=? AND status='pending'", (loop_id,)
            ).fetchone()
            if existing:
                return int(existing["id"])
        cursor = self.conn.execute(
            """INSERT INTO proactive_messages (loop_id, kind, intent, due, directive, status, scope, created_at)
               VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)""",
            (loop_id, kind, intent, due, directive, scope_val, created_at or now_iso()),
        )
        self.conn.commit()
        return int(cursor.lastrowid)

    def list_proactive(
        self, status: str = "pending", limit: int = 20, *, scope: str = "", strict_scope: bool = False
    ) -> list[dict]:
        sql = "SELECT * FROM proactive_messages"
        where: list[str] = []
        params: list = []
        if status:
            where.append("status = ?")
            params.append(status)
        if scope and scope != "*":
            scope_val = normalize_scope(scope)
            if strict_scope or scope_val == DEFAULT_SCOPE:
                where.append("scope = ?")
                params.append(scope_val)
            else:
                where.append("scope IN (?, ?)")
                params.extend([scope_val, DEFAULT_SCOPE])
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]

    def list_undelivered_pending(self, limit: int = 10) -> list[dict]:
        """列出尚未送达的 pending 主动消息（按 id 升序），供后台重试补拟稿与送达。"""
        rows = self.conn.execute(
            """SELECT * FROM proactive_messages
               WHERE status='pending' AND delivered_at IS NULL
               ORDER BY id ASC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def _migrate_table_scope(
        self,
        table: str,
        src: str,
        dst: str,
        *,
        active_status: str,
        select_cols: str,
        key_fn,
        dry_run: bool,
    ) -> tuple[int, int]:
        """按活跃唯一键去重迁移单张表中的 scope，返回 (迁移数, 跳过重复数)。"""
        existing = {
            k
            for r in self.conn.execute(
                f"SELECT {select_cols} FROM {table} WHERE scope=? AND status=?",
                (dst, active_status),
            ).fetchall()
            if (k := key_fn(r)) is not None
        }
        moved = skipped = 0
        for row in self.conn.execute(
            f"SELECT id, status, {select_cols} FROM {table} WHERE scope=?", (src,)
        ).fetchall():
            key = key_fn(row)
            if row["status"] == active_status and key is not None and key in existing:
                skipped += 1
                continue
            if not dry_run:
                self.conn.execute(f"UPDATE {table} SET scope=? WHERE id=?", (dst, int(row["id"])))
            if row["status"] == active_status and key is not None:
                existing.add(key)
            moved += 1
        return moved, skipped

    def migrate_scope(
        self, source_scope: str, target_scope: str, *, dry_run: bool = False
    ) -> dict:
        """把 source_scope 下的记忆迁移到 target_scope（跳过目标里已存在的活跃重复项）。"""
        src, dst = normalize_scope(source_scope), normalize_scope(target_scope)
        report = {
            "source_scope": src,
            "target_scope": dst,
            "dry_run": bool(dry_run),
            "facts": 0,
            "open_loops": 0,
            "episodes": 0,
            "proactive_messages": 0,
            "skipped_duplicates": 0,
        }
        if src == dst:
            return report

        specs = (
            ("facts", "active", "kind, subject, predicate, object", lambda r: (r["kind"], r["subject"], r["predicate"], r["object"])),
            ("open_loops", "open", "subject, intent", lambda r: (r["subject"], r["intent"])),
            ("episodes", "active", "summary", lambda r: normalize_episode_summary(r["summary"]) or None),
        )
        for table, active_status, cols, key_fn in specs:
            moved, skipped = self._migrate_table_scope(
                table, src, dst, active_status=active_status, select_cols=cols, key_fn=key_fn, dry_run=dry_run
            )
            report[table] = moved
            report["skipped_duplicates"] += skipped

        if dry_run:
            report["proactive_messages"] = int(
                self.conn.execute("SELECT COUNT(*) FROM proactive_messages WHERE scope=?", (src,)).fetchone()[0]
            )
        else:
            cur = self.conn.execute("UPDATE proactive_messages SET scope=? WHERE scope=?", (dst, src))
            report["proactive_messages"] = int(cur.rowcount or 0)
            self.conn.commit()
        return report

    def get_proactive(self, message_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM proactive_messages WHERE id=?", (message_id,)).fetchone()
        return dict(row) if row else None

    def set_proactive_status(self, message_id: int, status: str, note: str = "") -> bool:
        if status not in ("sent", "dismissed", "snoozed", "pending"):
            return False
        cursor = self.conn.execute(
            "UPDATE proactive_messages SET status=?, note=?, acted_at=? WHERE id=?",
            (status, note or None, now_iso() if status != "pending" else None, message_id),
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def mark_delivered(self, message_id: int, via: str, detail: str = "") -> bool:
        """记一次送达（webhook / macOS 通知）。

        不改 status：送达只是「通知到用户」，角色台词还没说——扩展插入聊天时才 ack sent。
        """
        cursor = self.conn.execute(
            "UPDATE proactive_messages SET delivered_at=?, delivered_via=?, delivered_detail=? WHERE id=?",
            (now_iso(), via, detail or None, message_id),
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def set_proactive_draft(self, message_id: int, draft: str) -> bool:
        cursor = self.conn.execute(
            "UPDATE proactive_messages SET draft=? WHERE id=?", (draft, message_id)
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def nudge_count(self, loop_id: int) -> int:
        """这条未闭合事件已经主动提过几次。

        已发送 / 已忽略 / **已送达**都算——否则 webhook 推送之后 status 还是 pending，
        max_nudges 永远不涨，同一件事会每 12 小时一直推下去。
        """
        row = self.conn.execute(
            """SELECT COUNT(*) AS n FROM proactive_messages
               WHERE loop_id=? AND (status IN ('sent','dismissed') OR delivered_at IS NOT NULL)""",
            (loop_id,),
        ).fetchone()
        return int(row["n"])

    def has_delivered_pending(self, loop_id: int) -> bool:
        """这条未闭合事件是否已有「已推送但用户尚未在 ST 处理」的待发消息。"""
        row = self.conn.execute(
            """SELECT 1 FROM proactive_messages
               WHERE loop_id=? AND status='pending' AND delivered_at IS NOT NULL
               LIMIT 1""",
            (loop_id,),
        ).fetchone()
        return row is not None

    def last_proactive_ts(self) -> str | None:
        row = self.conn.execute(
            "SELECT created_at FROM proactive_messages ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return row["created_at"] if row else None

    # ---------- 用户纠错 ----------

    @staticmethod
    def _still_conflicting(a, b) -> bool:
        """这两条事实现在还算不算冲突。

        口径必须和 add_facts 造冲突时**完全一致**：同一 kind + subject + predicate，
        但取值不同，且两条都还活着。

        早先这里比的是四元组「不相等」，于是谓词一改（职业 -> 工作）就算还冲突——
        属性已经分叉、根本不是同一个属性了，冲突却赖着不走。
        """
        if a is None or b is None:
            return False
        if a["status"] != "active" or b["status"] != "active":
            return False
        if (a["kind"], a["subject"], a["predicate"]) != (b["kind"], b["subject"], b["predicate"]):
            return False
        if a["kind"] in SCOPED_FACT_KINDS and a["scope"] != b["scope"]:
            return False
        return a["object"] != b["object"]

    def _sync_conflicts_for(self, fact_id: int) -> None:
        """这条事实变了之后，把它参与的冲突重新算一遍：既收敛已经不成立的，也补上新成立的。

        双向的，缺一不可：

        - **收敛**：用户否认了其中一条，或者把它改得和另一条一致（或者改到不同属性上），
          冲突自动解决。
        - **重新成立**：谓词改走又改回来，冲突要能重新出现。早先只查 resolved=0 的行，
          一旦收敛就再也回不来了。

        `resolved_by` 区分自动收敛和人工裁决：人工拍过板的冲突不会被自动逻辑推翻。

        剩下的（谁更新、谁更可信）故意不猜，因为分不清「用户改口」和「这个属性本来就
        允许多个值」——那是给未来的裁决接口留的位置。
        """
        row = self.conn.execute("SELECT * FROM facts WHERE id=?", (fact_id,)).fetchone()
        if row is None:
            return

        # 1) 已经在库的冲突：按当前状态重新判断
        existing = self.conn.execute(
            "SELECT id, fact_a, fact_b, resolved, resolved_by FROM conflicts "
            "WHERE fact_a=? OR fact_b=?",
            (fact_id, fact_id),
        ).fetchall()
        for conflict in existing:
            a = self.conn.execute("SELECT * FROM facts WHERE id=?", (conflict["fact_a"],)).fetchone()
            b = self.conn.execute("SELECT * FROM facts WHERE id=?", (conflict["fact_b"],)).fetchone()
            if self._still_conflicting(a, b):
                # 冲突仍然成立：之前被自动收敛过的要重新打开，人工裁决过的保持不动
                if conflict["resolved"] and conflict["resolved_by"] != "manual":
                    self.conn.execute(
                        "UPDATE conflicts SET resolved=0, resolved_by=NULL WHERE id=?",
                        (conflict["id"],),
                    )
            elif not conflict["resolved"]:
                self.conn.execute(
                    "UPDATE conflicts SET resolved=1, resolved_by='auto' WHERE id=?",
                    (conflict["id"],),
                )

        # 2) 改写属性之后可能撞上别的事实——这种冲突原来根本没被记录过
        if row["status"] != "active":
            return
        if row["kind"] in SCOPED_FACT_KINDS:
            others = self.conn.execute(
                "SELECT id FROM facts WHERE kind=? AND subject=? AND predicate=? AND scope=? "
                "AND object != ? AND id != ? AND status='active'",
                (row["kind"], row["subject"], row["predicate"], row["scope"], row["object"], fact_id),
            ).fetchall()
        else:
            others = self.conn.execute(
                "SELECT id FROM facts WHERE kind=? AND subject=? AND predicate=? "
                "AND object != ? AND id != ? AND status='active'",
                (row["kind"], row["subject"], row["predicate"], row["object"], fact_id),
            ).fetchall()
        for other in others:
            a, b = sorted((fact_id, other["id"]))
            conflict = self.conn.execute(
                "SELECT id, resolved, resolved_by FROM conflicts WHERE fact_a=? AND fact_b=?",
                (a, b),
            ).fetchone()
            if conflict is None:
                self.conn.execute(
                    "INSERT INTO conflicts (fact_a, fact_b, reason, created_at) VALUES (?,?,?,?)",
                    (a, b, "同一 kind+subject+predicate，取值不同", now_iso()),
                )
            elif conflict["resolved"] and conflict["resolved_by"] != "manual":
                self.conn.execute(
                    "UPDATE conflicts SET resolved=0, resolved_by=NULL WHERE id=?",
                    (conflict["id"],),
                )

    # 旧名字保留：外部和历史测试都按这个名字调
    _resolve_conflicts_for = _sync_conflicts_for

    # 裁决动作：采信哪一边 / 两边都留 / 都不留
    DECISIONS = ("trust_a", "trust_b", "keep_both", "drop_both")

    def adjudicate(self, conflict_id: int, decision: str, note: str = "") -> dict:
        """人工裁决一条冲突，并把裁决结果落到事实上。

        关键点：**裁决必须同时处理两边的事实**。只把冲突标记成已解决是不够的——
        两条互相矛盾的事实还在库里，下次抽取又会撞出新的冲突，用户裁决了个寂寞。

        四种动作：

        | decision   | 效果 |
        |---|---|
        | `trust_a`  | 采信 A：撤回 B，A 留着 |
        | `trust_b`  | 采信 B：撤回 A，B 留着 |
        | `keep_both`| 两条都留着（属性本来就允许多个值） |
        | `drop_both`| 两条都撤回（用户说这条属性记错了） |

        撤回走 `retract_fact`，所以 provenance 和面板里的「这不是真的」是同一条路径。

        裁决后冲突标记为 `resolved=1, resolved_by='manual'`——人工拍过板的，
        后面的自动收敛 / 重新打开逻辑不会推翻它。
        """
        if decision not in self.DECISIONS:
            return {"ok": False, "error": f"未知的裁决动作：{decision}"}

        row = self.conn.execute(
            "SELECT id, fact_a, fact_b FROM conflicts WHERE id=?", (conflict_id,)
        ).fetchone()
        if row is None:
            return {"ok": False, "error": "冲突不存在"}

        a = self.conn.execute("SELECT * FROM facts WHERE id=?", (row["fact_a"],)).fetchone()
        b = self.conn.execute("SELECT * FROM facts WHERE id=?", (row["fact_b"],)).fetchone()
        if a is None or b is None:
            return {"ok": False, "error": "冲突引用的事实已不存在"}

        retracted: list[int] = []
        kept: list[int] = []

        if decision in ("trust_a", "keep_both"):
            kept.append(a["id"])
        if decision in ("trust_b", "keep_both"):
            kept.append(b["id"])
        winner = a if decision == "trust_a" else (b if decision == "trust_b" else None)
        for fact in (a, b):
            if fact["id"] not in kept and fact["status"] == "active":
                reason_note = note or f"冲突 #{conflict_id} 裁决：{decision}"
                winner_ts = str((winner["valid_from"] or winner["turn_ts"]) if winner is not None else "")
                loser_ts = str(fact["valid_from"] or fact["turn_ts"] or "")
                # 采信时间更新的一方时，按双时态规则闭合旧事实有效期并记录 superseded_by，保留历史时间线；
                # 采信旧方（拒绝新方误抽）则走普通撤回，不把错误抽取混入历史。
                if winner is not None and winner_ts and loser_ts and winner_ts >= loser_ts:
                    if self.supersede_fact(fact["id"], winner["id"], valid_until=winner_ts, note=reason_note):
                        retracted.append(fact["id"])
                elif self.retract_fact(fact["id"], reason_note):
                    retracted.append(fact["id"])

        self.conn.execute(
            "UPDATE conflicts SET resolved=1, resolved_by='manual', decision=?, note=? WHERE id=?",
            (decision, note or None, conflict_id),
        )
        self.conn.commit()
        return {
            "ok": True,
            "id": conflict_id,
            "decision": decision,
            "kept": kept,
            "retracted": retracted,
        }

    def resolve_conflict(self, conflict_id: int, how: str = "manual", note: str = "") -> bool:
        """人工裁决一条冲突。

        `how` 取 'manual'（人拍板）或 'auto'（自动判定）。人工裁决过的冲突
        不会被后续的自动收敛 / 重新打开逻辑推翻——`resolved_by` 就是这个标记。
        """
        if how not in ("manual", "auto"):
            return False
        cursor = self.conn.execute(
            "UPDATE conflicts SET resolved=1, resolved_by=? WHERE id=?",
            (how, conflict_id),
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def reopen_conflict(self, conflict_id: int) -> bool:
        """把一条已裁决的冲突重新摆回待处理。

        同时把两边的事实恢复成 active——否则状态不自洽：冲突摆回去了，
        但被撤回的那条还撤着，用户重新裁决时「采信较旧的那条」已经没有对象可采信。

        恢复是安全的：这两条事实本来就是同一个属性的两个取值，用户点「撤销」
        就是想重新判一次。
        """
        row = self.conn.execute(
            "SELECT fact_a, fact_b FROM conflicts WHERE id=?", (conflict_id,)
        ).fetchone()
        if row is None:
            return False
        self.conn.execute(
            "UPDATE facts SET status='active', note=NULL, valid_until=NULL, superseded_by=NULL "
            "WHERE id IN (?, ?) AND status='retracted'",
            (row["fact_a"], row["fact_b"]),
        )
        cursor = self.conn.execute(
            "UPDATE conflicts SET resolved=0, resolved_by=NULL, decision=NULL, note=NULL WHERE id=?",
            (conflict_id,),
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def supersede_fact(
        self, old_fact_id: int, new_fact_id: int, *, valid_until: str = "", note: str = ""
    ) -> bool:
        """双时态演进：优雅闭合旧事实的有效期（valid_until / superseded_by），保留历史轨迹供时间线回溯。"""
        if int(old_fact_id) == int(new_fact_id):
            return False
        newer = self.conn.execute("SELECT id, turn_ts, valid_from FROM facts WHERE id=?", (new_fact_id,)).fetchone()
        if newer is None:
            return False
        until_ts = valid_until or newer["valid_from"] or newer["turn_ts"] or now_iso()
        cursor = self.conn.execute(
            "UPDATE facts SET status='retracted', valid_until=?, superseded_by=?, note=? "
            "WHERE id=? AND status='active'",
            (until_ts, int(new_fact_id), note or f"已演进为 #{new_fact_id}", int(old_fact_id)),
        )
        if cursor.rowcount:
            self._resolve_conflicts_for(int(old_fact_id))
        self.conn.commit()
        return cursor.rowcount > 0

    def retract_fact(self, fact_id: int, note: str = "") -> bool:
        """用户否认一条事实：标记为 retracted，之后不再注入。"""
        cursor = self.conn.execute(
            "UPDATE facts SET status='retracted', note=? WHERE id=? AND status='active'",
            (note or None, fact_id),
        )
        self._resolve_conflicts_for(fact_id)
        self.conn.commit()
        return cursor.rowcount > 0

    def restore_fact(self, fact_id: int, note: str = "") -> bool:
        """恢复一条被撤回或被替代的事实（撤销否认/演进），清空失效区间并重新同步冲突状态。"""
        cursor = self.conn.execute(
            "UPDATE facts SET status='active', note=?, valid_until=NULL, superseded_by=NULL "
            "WHERE id=? AND status='retracted'",
            (note or None, fact_id),
        )
        if cursor.rowcount:
            self._sync_conflicts_for(fact_id)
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
            # 内容变更后失效旧向量，避免混合召回继续使用改写前的向量
            from ..embedding import delete_vectors_for

            delete_vectors_for(self, "fact", fact_id)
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
                    delete_vectors_for(self, "fact", int(duplicate["id"]))
                    self._resolve_conflicts_for(duplicate["id"])
            self._resolve_conflicts_for(fact_id)
        self.conn.commit()
        return cursor.rowcount > 0

    def archive_episode(self, episode_id: int, note: str = "") -> bool:
        """归档一条重复或无用事件：标记为 archived（可逆，不物理删行），之后不再参与检索。"""
        cursor = self.conn.execute(
            "UPDATE episodes SET status='archived', note=? WHERE id=? AND status='active'",
            (note or None, episode_id),
        )
        if cursor.rowcount:
            from ..embedding import delete_vectors_for

            delete_vectors_for(self, "episode", episode_id)
        self.conn.commit()
        return cursor.rowcount > 0

    def restore_episode(self, episode_id: int, note: str = "") -> bool:
        """恢复一条已归档的事件卡片（撤销归档），重新参与检索。"""
        cursor = self.conn.execute(
            "UPDATE episodes SET status='active', note=? WHERE id=? AND status='archived'",
            (note or None, episode_id),
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def close_open_loop(
        self,
        loop_id: int,
        status: str = "done",
        note: str = "",
        *,
        cascade_episodes: bool = True,
    ) -> bool:
        if status not in ("done", "dropped"):
            return False
        loop_row = self.conn.execute(
            "SELECT id, intent, scope, turn_id, turn_ts FROM open_loops WHERE id=? AND status='open'",
            (loop_id,),
        ).fetchone()
        if loop_row is None:
            return False
        closed_ts = now_iso()
        cursor = self.conn.execute(
            "UPDATE open_loops SET status=?, closed_at=?, note=? WHERE id=? AND status='open'",
            (status, closed_ts, note or None, loop_id),
        )
        if cursor.rowcount and cascade_episodes:
            self._cascade_archive_episodes_for_loop(
                loop_id=int(loop_row["id"]),
                intent=str(loop_row["intent"] or ""),
                scope=normalize_scope(loop_row["scope"]),
                loop_turn_id=str(loop_row["turn_id"] or ""),
                closed_ts=closed_ts,
                status=status,
            )
        self.conn.commit()
        return cursor.rowcount > 0

    def _cascade_archive_episodes_for_loop(
        self,
        *,
        loop_id: int,
        intent: str,
        scope: str,
        loop_turn_id: str,
        closed_ts: str,
        status: str,
    ) -> int:
        """待办闭合时，联动归档同 scope 下指向该待办的未完成/进行态事件卡片（可逆，不删已完成记录）。"""
        from ..embedding import delete_vectors_for
        from .extract import _extract_loop_core, _topic_matches, is_completed_text

        core = _extract_loop_core(intent)
        if len(core) < 2:
            return 0
        rows = self.conn.execute(
            "SELECT id, turn_id, turn_ts, summary FROM episodes WHERE status='active' AND scope=?",
            (scope,),
        ).fetchall()
        status_zh = "完成" if status == "done" else "取消"
        ep_note = f"随待办 #{loop_id}（{intent}）{status_zh}自动归档"
        archived = 0
        for ep in rows:
            summary = str(ep["summary"] or "")
            if not summary or is_completed_text(summary):
                continue
            ep_ts = str(ep["turn_ts"] or "")
            if closed_ts and ep_ts and ep_ts > closed_ts and str(ep["turn_id"] or "") != loop_turn_id:
                continue
            if not _topic_matches(summary, core):
                continue
            ep_id = int(ep["id"])
            cur = self.conn.execute(
                "UPDATE episodes SET status='archived', note=? WHERE id=? AND status='active'",
                (ep_note, ep_id),
            )
            if cur.rowcount:
                delete_vectors_for(self, "episode", ep_id)
                archived += 1
        return archived

    # ---------- 读取 ----------

    def list_facts(
        self,
        kind: str = "",
        limit: int = 50,
        include_retracted: bool = True,
        *,
        scope: str = "",
        strict_scope: bool = False,
    ) -> list[dict]:
        sql = "SELECT * FROM facts"
        params: list = []
        conditions = []
        if kind:
            conditions.append("kind = ?")
            params.append(kind)
        if not include_retracted:
            conditions.append("status = 'active'")
        if scope and scope != "*":
            if strict_scope:
                conditions.append("scope = ?")
            else:
                conditions.append(
                    "(kind NOT IN ('in_fiction', 'world_fact') OR scope = ?)"
                )
            params.append(normalize_scope(scope))
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]

    def list_superseded_facts(
        self,
        limit: int = 100,
        *,
        scope: str = "",
        strict_scope: bool = False,
    ) -> list[dict]:
        """列出历史上曾经成立、后来被更新事实替代的双时态记录（排除被否认的错误记忆）。"""
        sql = """
            SELECT f.*, nxt.statement AS superseded_statement, nxt.object AS superseded_object
            FROM facts f
            LEFT JOIN facts nxt ON nxt.id = f.superseded_by
            WHERE f.superseded_by IS NOT NULL
        """
        params: list = []
        if scope and scope != "*":
            if strict_scope:
                sql += " AND f.scope = ?"
            else:
                sql += " AND (f.kind NOT IN ('in_fiction', 'world_fact') OR f.scope = ?)"
            params.append(normalize_scope(scope))
        sql += " ORDER BY COALESCE(f.valid_until, f.turn_ts) DESC, f.id DESC LIMIT ?"
        params.append(limit)
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]

    def list_fact_history(
        self,
        *,
        subject: str = "",
        predicate: str = "",
        kind: str = "",
        scope: str = "",
        strict_scope: bool = False,
        limit: int = 100,
    ) -> list[dict]:
        """按生效时间线列出事实演进轨迹（包含当前活跃与历史被替代事实，排除误抽否认项）。"""
        sql = """
            SELECT f.*, nxt.statement AS superseded_statement
            FROM facts f
            LEFT JOIN facts nxt ON nxt.id = f.superseded_by
            WHERE (f.status = 'active' OR f.superseded_by IS NOT NULL)
        """
        params: list = []
        if subject:
            sql += " AND f.subject = ?"
            params.append(normalize(subject))
        if predicate:
            sql += " AND f.predicate = ?"
            params.append(normalize(predicate))
        if kind:
            sql += " AND f.kind = ?"
            params.append(kind)
        if scope and scope != "*":
            if strict_scope:
                sql += " AND f.scope = ?"
            else:
                sql += " AND (f.kind NOT IN ('in_fiction', 'world_fact') OR f.scope = ?)"
            params.append(normalize_scope(scope))
        sql += " ORDER BY COALESCE(f.valid_from, f.turn_ts) ASC, f.id ASC LIMIT ?"
        params.append(limit)
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]

    def facts_as_of(
        self,
        as_of: str,
        *,
        scope: str = "",
        strict_scope: bool = False,
        limit: int = 100,
    ) -> list[dict]:
        """双时态时间点快照：返回在 `as_of`（ISO 日期或时间戳）那一刻有效的所有事实。"""
        ts = str(as_of or "").strip()
        if len(ts) == 10:
            # 传日期（YYYY-MM-DD）时按当天结束比较，确保当天写入的事实可见
            ts = f"{ts}T23:59:59Z"
        sql = """
            SELECT * FROM facts
            WHERE (status = 'active' OR superseded_by IS NOT NULL)
              AND COALESCE(valid_from, turn_ts) <= ?
              AND (valid_until IS NULL OR valid_until > ?)
        """
        params: list = [ts, ts]
        if scope and scope != "*":
            if strict_scope:
                sql += " AND scope = ?"
            else:
                sql += " AND (kind NOT IN ('in_fiction', 'world_fact') OR scope = ?)"
            params.append(normalize_scope(scope))
        sql += " ORDER BY COALESCE(valid_from, turn_ts) DESC, id DESC LIMIT ?"
        params.append(limit)
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]

    # ---------- Sleep-Time 预编译记忆卡 ----------

    def get_compiled_card(self, scope: str = DEFAULT_SCOPE) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM compiled_memory_cards WHERE scope = ?",
            (normalize_scope(scope),),
        ).fetchone()
        return dict(row) if row else None

    def save_compiled_card(
        self,
        scope: str,
        card_text: str,
        source_hash: str,
        *,
        mode: str = "rule",
        facts_count: int = 0,
        episodes_count: int = 0,
        loops_count: int = 0,
    ) -> None:
        scope_val = normalize_scope(scope)
        self.conn.execute(
            """INSERT INTO compiled_memory_cards
               (scope, card_text, source_hash, mode, facts_count, episodes_count, loops_count, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(scope) DO UPDATE SET
                 card_text      = excluded.card_text,
                 source_hash    = excluded.source_hash,
                 mode           = excluded.mode,
                 facts_count    = excluded.facts_count,
                 episodes_count = excluded.episodes_count,
                 loops_count    = excluded.loops_count,
                 updated_at     = excluded.updated_at""",
            (
                scope_val,
                card_text.strip(),
                source_hash,
                mode,
                int(facts_count),
                int(episodes_count),
                int(loops_count),
                now_iso(),
            ),
        )
        self.conn.commit()

    def delete_compiled_card(self, scope: str = DEFAULT_SCOPE) -> bool:
        cur = self.conn.execute(
            "DELETE FROM compiled_memory_cards WHERE scope = ?", (normalize_scope(scope),)
        )
        self.conn.commit()
        return cur.rowcount > 0

    def list_compiled_cards(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM compiled_memory_cards ORDER BY updated_at DESC"
        ).fetchall()
        return [dict(row) for row in rows]

    def list_active_scopes(self) -> list[str]:
        """收集记忆库里存在活跃记忆或关系状态的所有 scope。"""
        scopes: set[str] = set()
        for sql in (
            "SELECT DISTINCT scope FROM facts WHERE status='active'",
            "SELECT DISTINCT scope FROM episodes WHERE status='active'",
            "SELECT DISTINCT scope FROM open_loops WHERE status='open'",
            "SELECT DISTINCT scope FROM relationship_scopes",
        ):
            for row in self.conn.execute(sql).fetchall():
                scopes.add(normalize_scope(row["scope"]))
        if not scopes:
            rel = self.conn.execute("SELECT turns FROM relationship_state WHERE id=1").fetchone()
            if rel and int(rel["turns"] or 0) > 0:
                scopes.add(DEFAULT_SCOPE)
        return sorted(scopes)

    def memory_fingerprint(self, *, scope: str = "", strict_scope: bool = False) -> str:
        """为当前记忆快照生成确定性哈希，供 Sleep-Time 判断是否需要重新编译记忆卡。"""
        import hashlib

        h = hashlib.sha1()
        query_scope = scope if scope and scope != "*" else ""
        for row in self.list_facts(limit=100, include_retracted=False, scope=query_scope, strict_scope=strict_scope):
            h.update(f"F:{row['id']}:{row['statement']}:{row['turn_ts']}\n".encode("utf-8"))
        for row in self.list_superseded_facts(limit=20, scope=query_scope, strict_scope=strict_scope):
            h.update(f"H:{row['id']}:{row['valid_until']}:{row['superseded_by']}\n".encode("utf-8"))
        for row in self.list_episodes(limit=20, scope=query_scope):
            h.update(f"E:{row['id']}:{row['summary']}:{row['valence']}\n".encode("utf-8"))
        for row in self.list_open_loops("open", limit=20, scope=query_scope):
            h.update(f"L:{row['id']}:{row['intent']}:{row['due']}\n".encode("utf-8"))
        rel = self.get_relationship(scope=query_scope or DEFAULT_SCOPE)
        h.update(f"R:{rel.get('stage')}:{rel.get('turns')}\n".encode("utf-8"))
        return h.hexdigest()[:20]

    def list_episodes(
        self, limit: int = 200, *, scope: str = "", include_archived: bool = False
    ) -> list[dict]:
        sql = "SELECT * FROM episodes"
        params: list = []
        conditions = []
        if not include_archived:
            conditions.append("status = 'active'")
        if scope and scope != "*":
            conditions.append("scope = ?")
            params.append(normalize_scope(scope))
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]

    def list_open_loops(
        self, status: str = "open", limit: int = 50, *, scope: str = ""
    ) -> list[dict]:
        sql = "SELECT * FROM open_loops"
        params: list = []
        conditions = []
        if status:
            conditions.append("status = ?")
            params.append(status)
        if scope and scope != "*":
            conditions.append("scope = ?")
            params.append(normalize_scope(scope))
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        sql += " ORDER BY COALESCE(due, turn_ts) ASC, id DESC LIMIT ?"
        params.append(limit)
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]

    def list_conflicts(self, unresolved_only: bool = True, limit: int = 50) -> list[dict]:
        """列出冲突。

        带出两边事实的完整信息（id / 语句 / 时间 / 状态）和裁决痕迹，
        面板据此渲染「采信 A / 采信 B / 两条都留」这些按钮。
        """
        sql = """
            SELECT c.id, c.reason, c.created_at, c.resolved, c.resolved_by,
                   c.decision, c.note,
                   a.id AS a_id, a.statement AS a_statement, a.turn_ts AS a_ts,
                   a.status AS a_status, a.kind AS a_kind,
                   a.subject AS a_subject, a.predicate AS a_predicate, a.object AS a_object,
                   b.id AS b_id, b.statement AS b_statement, b.turn_ts AS b_ts,
                   b.status AS b_status, b.kind AS b_kind,
                   b.subject AS b_subject, b.predicate AS b_predicate, b.object AS b_object
            FROM conflicts c
            JOIN facts a ON a.id = c.fact_a
            JOIN facts b ON b.id = c.fact_b
        """
        if unresolved_only:
            sql += " WHERE c.resolved = 0"
        sql += " ORDER BY c.id DESC LIMIT ?"
        rows = [dict(row) for row in self.conn.execute(sql, (limit,)).fetchall()]
        for row in rows:
            # 面板按时间排「新的在前」，但 decision 里的 A/B 必须和这里一致
            row["a_newer"] = row["a_ts"] >= row["b_ts"]
        return rows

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
            "facts_superseded": count("SELECT COUNT(*) FROM facts WHERE superseded_by IS NOT NULL"),
            "facts_by_kind": by_kind,
            "episodes": count("SELECT COUNT(*) FROM episodes WHERE status='active'"),
            "episodes_archived": count("SELECT COUNT(*) FROM episodes WHERE status='archived'"),
            "open_loops_open": count("SELECT COUNT(*) FROM open_loops WHERE status='open'"),
            "open_loops_total": count("SELECT COUNT(*) FROM open_loops"),
            "conflicts_unresolved": count("SELECT COUNT(*) FROM conflicts WHERE resolved = 0"),
            "compiled_cards": count("SELECT COUNT(*) FROM compiled_memory_cards"),
            "turns_processed": count("SELECT COUNT(*) FROM processed_turns"),
            "relationship": self.get_relationship(),
            "proactive_pending": count("SELECT COUNT(*) FROM proactive_messages WHERE status='pending'"),
            "proactive_sent": count("SELECT COUNT(*) FROM proactive_messages WHERE status='sent'"),
            "turns_by_status": by_status,
        }

    def rename_scope(self, old_scope: str, new_scope: str) -> dict[str, int]:
        """将旧命名空间（如 persona:<hash>）下的记忆与状态平滑迁移到新命名空间（如角色名）。"""
        src = normalize_scope(old_scope)
        dst = normalize_scope(new_scope)
        if src == dst:
            return {"facts": 0, "episodes": 0, "open_loops": 0, "interest_candidates": 0, "relationship_scopes": 0, "relationship_events": 0}

        moved: dict[str, int] = {}
        for table in ("facts", "episodes", "open_loops", "relationship_events"):
            cur = self.conn.execute(f"UPDATE {table} SET scope=? WHERE scope=?", (dst, src))
            moved[table] = int(cur.rowcount or 0)

        # interest_candidates 带 (subject, predicate, object, scope) 唯一索引，冲突行保留目标并删除旧行
        cand_rows = self.conn.execute(
            "SELECT id, subject, predicate, object, mentions FROM interest_candidates WHERE scope=?",
            (src,),
        ).fetchall()
        cand_moved = 0
        for row in cand_rows:
            existing = self.conn.execute(
                "SELECT id, mentions FROM interest_candidates WHERE subject=? AND predicate=? AND object=? AND scope=?",
                (row["subject"], row["predicate"], row["object"], dst),
            ).fetchone()
            if existing:
                self.conn.execute(
                    "UPDATE interest_candidates SET mentions=? WHERE id=?",
                    (max(int(existing["mentions"]), int(row["mentions"])), int(existing["id"])),
                )
                self.conn.execute("DELETE FROM interest_candidates WHERE id=?", (int(row["id"]),))
            else:
                self.conn.execute(
                    "UPDATE interest_candidates SET scope=? WHERE id=?",
                    (dst, int(row["id"])),
                )
            cand_moved += 1
        moved["interest_candidates"] = cand_moved

        # relationship_scopes 主键是 scope：目标为空直接改名，目标已存在时保留轮次较多的一条
        rel_src = self.conn.execute(
            "SELECT * FROM relationship_scopes WHERE scope=?", (src,)
        ).fetchone()
        rel_moved = 0
        if rel_src:
            rel_dst = self.conn.execute(
                "SELECT * FROM relationship_scopes WHERE scope=?", (dst,)
            ).fetchone()
            if not rel_dst:
                self.conn.execute(
                    "UPDATE relationship_scopes SET scope=? WHERE scope=?", (dst, src)
                )
                rel_moved = 1
            else:
                if int(rel_src["turns"] or 0) > int(rel_dst["turns"] or 0):
                    self.conn.execute(
                        "DELETE FROM relationship_scopes WHERE scope=?", (dst,)
                    )
                    self.conn.execute(
                        "UPDATE relationship_scopes SET scope=? WHERE scope=?", (dst, src)
                    )
                    rel_moved = 1
                else:
                    self.conn.execute(
                        "DELETE FROM relationship_scopes WHERE scope=?", (src,)
                    )
        moved["relationship_scopes"] = rel_moved

        self.conn.commit()
        return moved
